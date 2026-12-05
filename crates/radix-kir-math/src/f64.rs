//! `f64` transcendentals as sequences of exact operations.
//!
//! The `f64` bounds are tight (1 ulp for `exp`, `exp2`, `log`, `log2` and
//! `rsqrt`), so every step that could lose a bit of the 53 keeps its rounding
//! error: `ln 2` is three words, the reduced argument is a double-double, and
//! the final sum is one rounding of an exactly accumulated high part and a
//! small correction. The series are Taylor expansions with exact rational
//! coefficients rounded to `f64`; their truncation is below `2^-60`.

use crate::ir::{Builder, Prog, Ty, V};

/// `ln 2` in three words: `HI` has its low 11 mantissa bits cleared, so
/// `k * HI` is exact for `|k| < 2048`; `MID` and `LO` carry the next 106 bits.
fn ln2_words() -> (f64, f64, f64) {
    // ln 2 = 0.693147180559945309417232121458176568075500134360255254120680...
    // The words come from exact integer arithmetic (tools/constants.py).
    (
        f64::from_bits(0x3fe6_2e42_fefa_3800),
        f64::from_bits(0x3d2e_f357_93c7_6730),
        f64::from_bits(0x398f_97b5_7a07_9a19),
    )
}

/// `1 / ln 2` in two words.
fn inv_ln2_words() -> (f64, f64) {
    (
        std::f64::consts::LOG2_E,
        f64::from_bits(0x3c77_77d0_ffda_0d24),
    )
}

/// Horner's rule over `f64` constants, lowest power first, fused.
fn horner(b: &mut Builder, x: V, coeffs: &[f64]) -> V {
    crate::wide::horner(b, x, coeffs)
}

/// `a + c` as a high word and its exact rounding error (`TwoSum`).
pub(crate) fn two_sum(b: &mut Builder, a: V, c: V) -> (V, V) {
    let s = b.add(a, c);
    let virtual_c = b.sub(s, a);
    let a_part = b.sub(s, virtual_c);
    let a_err = b.sub(a, a_part);
    let c_err = b.sub(c, virtual_c);
    (s, b.add(a_err, c_err))
}

/// `a + c` for `|a| >= |c|` or `a = 0` (`Fast2Sum`).
pub(crate) fn fast_two_sum(b: &mut Builder, a: V, c: V) -> (V, V) {
    let s = b.add(a, c);
    let z = b.sub(s, a);
    (s, b.sub(c, z))
}

/// `a * c` as a high word and its exact rounding error.
pub(crate) fn two_prod(b: &mut Builder, a: V, c: V) -> (V, V) {
    let p = b.mul(a, c);
    let neg_p = b.neg(p);
    (p, b.fma(a, c, neg_p))
}

fn clamp_above(b: &mut Builder, x: V, bound: f64) -> V {
    let bound = b.f64(bound);
    let past = b.gt(x, bound);
    b.select(past, bound, x)
}

fn clamp_below(b: &mut Builder, x: V, bound: f64) -> V {
    let bound = b.f64(bound);
    let past = b.lt(x, bound);
    b.select(past, bound, x)
}

/// `2^k` for an `i32` `k` in `[-1022, 1023]`.
fn pow2(b: &mut Builder, k: V) -> V {
    let bias = b.i32(1023);
    let biased = b.add(k, bias);
    let biased = b.convert(biased, Ty::U64);
    let bits = b.shl_by(biased, 52);
    b.bitcast(bits, Ty::F64)
}

/// `p * 2^k` with one final rounding, for `k` in `[-1076, 1024]`.
fn scale(b: &mut Builder, p: V, k: V) -> V {
    let k1 = b.shr_by(k, 1);
    let k2 = b.sub(k, k1);
    let s1 = pow2(b, k1);
    let s2 = pow2(b, k2);
    let half = b.mul(p, s1);
    b.mul(half, s2)
}

/// `exp(r_hi + r_lo)` for `|r_hi| <= 0.36` and a tiny `r_lo`: the series
/// `1 + r + r^2 q(r)`, with `1 + r` summed exactly and one final rounding.
fn exp_reduced(b: &mut Builder, r_hi: V, r_lo: V) -> V {
    // q(r) = (e^r - 1 - r) / r^2 = sum r^i / (i + 2)!
    let mut coeffs = Vec::new();
    let mut factorial = 2.0f64;
    for i in 0..13 {
        coeffs.push(1.0 / factorial);
        factorial *= f64::from(i + 3);
    }
    let q = horner(b, r_hi, &coeffs);
    let r_squared = b.mul(r_hi, r_hi);
    let tail = b.mul(r_squared, q);
    let one = b.f64(1.0);
    let (s, s_err) = two_sum(b, one, r_hi);
    // r_lo scaled by e^r ~ s.
    let lo_scaled = b.mul(r_lo, s);
    let low = b.add(s_err, tail);
    let low = b.add(low, lo_scaled);
    b.add(s, low)
}

/// `exp(x)`.
pub fn exp() -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let x = clamp_above(&mut b, x, 710.0);
    let x = clamp_below(&mut b, x, -746.0);
    let log2e = b.f64(std::f64::consts::LOG2_E);
    let t = b.mul(x, log2e);
    let k = b.round_even(t);
    let (hi, mid, lo) = ln2_words();
    let (hi, mid, lo) = (b.f64(hi), b.f64(mid), b.f64(lo));
    let neg_k = b.neg(k);
    // r1 = x - k hi is exact; then subtract k mid as a double-double.
    let r1 = b.fma(neg_k, hi, x);
    let (kp, kp_err) = two_prod(&mut b, k, mid);
    let neg_kp = b.neg(kp);
    let (r_hi, e) = two_sum(&mut b, r1, neg_kp);
    let r_lo = b.sub(e, kp_err);
    let k_lo = b.mul(k, lo);
    let r_lo = b.sub(r_lo, k_lo);
    let p = exp_reduced(&mut b, r_hi, r_lo);
    let ki = b.convert(k, Ty::I32);
    let result = scale(&mut b, p, ki);
    b.finish(&[result])
}

/// `exp2(x)`.
pub fn exp2() -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let x = clamp_above(&mut b, x, 1025.0);
    let x = clamp_below(&mut b, x, -1076.0);
    let k = b.round_even(x);
    let r = b.sub(x, k);
    // r ln 2 as a double-double.
    let (hi, mid, lo) = ln2_words();
    let ln2_d = b.f64(hi + mid);
    let ln2_rest = b.f64((hi - (hi + mid)) + mid + lo);
    let (th, tl) = two_prod(&mut b, r, ln2_d);
    let cross = b.mul(r, ln2_rest);
    let r_lo = b.add(tl, cross);
    let p = exp_reduced(&mut b, th, r_lo);
    let ki = b.convert(k, Ty::I32);
    let result = scale(&mut b, p, ki);
    b.finish(&[result])
}

/// `log(x)` pieces: `x = 2^n m`, `m` in `[sqrt(1/2), sqrt(2))`, `f = m - 1`
/// (exact), and `tail` with `log(m) = f + tail`.
struct LogParts {
    n: V,
    f: V,
    tail: V,
}

fn log_parts(b: &mut Builder, x: V) -> LogParts {
    // A subnormal is scaled up by 2^54 (exact) and its exponent corrected.
    let min_normal = b.f64(f64::MIN_POSITIVE);
    let subnormal = b.lt(x, min_normal);
    let scale_up = b.f64(18_014_398_509_481_984.0);
    let scaled = b.mul(x, scale_up);
    let xs = b.select(subnormal, scaled, x);
    let adjust = b.i32(54);
    let zero_i = b.i32(0);
    let correction = b.select(subnormal, adjust, zero_i);
    let bits = b.bitcast(xs, Ty::U64);
    let mantissa_mask = b.u64(0x000f_ffff_ffff_ffff);
    let one_bits = b.u64(0x3ff0_0000_0000_0000);
    let mantissa = b.and(bits, mantissa_mask);
    let m_bits = b.or(mantissa, one_bits);
    let m = b.bitcast(m_bits, Ty::F64);
    let biased = b.shr_by(bits, 52);
    let biased = b.convert(biased, Ty::I32);
    let bias = b.i32(1023);
    let e = b.sub(biased, bias);
    let sqrt2 = b.f64(std::f64::consts::SQRT_2);
    let high = b.gt(m, sqrt2);
    let half = b.f64(0.5);
    let halved = b.mul(m, half);
    let m = b.select(high, halved, m);
    let one_i = b.i32(1);
    let e_plus = b.add(e, one_i);
    let e = b.select(high, e_plus, e);
    let e = b.sub(e, correction);
    let n = b.convert(e, Ty::F64);
    let one = b.f64(1.0);
    let f = b.sub(m, one);
    // log1p(f) = f + (s (hfsq + R) - hfsq), s = f / (2 + f), z = s^2.
    let two = b.f64(2.0);
    let denominator = b.add(two, f);
    let s = b.div(f, denominator);
    let z = b.mul(s, s);
    // R = z * sum 2 z^k / (2k + 3).
    let series: Vec<f64> = (0..13).map(|k| 2.0 / f64::from(2 * k + 3)).collect();
    let h = horner(b, z, &series);
    let r = b.mul(z, h);
    let ff = b.mul(f, f);
    let neg_ff = b.neg(ff);
    let ff_err = b.fma(f, f, neg_ff);
    let hfsq = b.mul(ff, half);
    let hfsq_err = b.mul(ff_err, half);
    let inner = b.add(hfsq, r);
    let neg_hfsq = b.neg(hfsq);
    let tail = b.fma(s, inner, neg_hfsq);
    let tail = b.sub(tail, hfsq_err);
    LogParts { n, f, tail }
}

/// The special inputs of a logarithm.
fn log_specials(b: &mut Builder, x: V, result: V) -> V {
    let zero = b.f64(0.0);
    let inf = b.f64(f64::INFINITY);
    let neg_inf = b.f64(f64::NEG_INFINITY);
    let nan = b.f64(f64::NAN);
    let is_inf = b.eq(x, inf);
    let r = b.select(is_inf, inf, result);
    let is_zero = b.eq(x, zero);
    let r = b.select(is_zero, neg_inf, r);
    let negative = b.lt(x, zero);
    let r = b.select(negative, nan, r);
    let is_nan = b.ne(x, x);
    b.select(is_nan, x, r)
}

/// `log(x)`.
pub fn log() -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let parts = log_parts(&mut b, x);
    let (hi, mid, _) = ln2_words();
    let hi = b.f64(hi);
    let mid = b.f64(mid);
    let big = b.mul(parts.n, hi);
    let (s, err) = fast_two_sum(&mut b, big, parts.f);
    let (np, np_err) = two_prod(&mut b, parts.n, mid);
    let low = b.add(err, parts.tail);
    let low = b.add(low, np_err);
    let low = b.add(low, np);
    let result = b.add(s, low);
    let result = log_specials(&mut b, x, result);
    b.finish(&[result])
}

/// `log2(x)`.
pub fn log2() -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let parts = log_parts(&mut b, x);
    let (v_hi, v_lo) = fast_two_sum(&mut b, parts.f, parts.tail);
    let (c_hi, c_lo) = inv_ln2_words();
    let c_hi = b.f64(c_hi);
    let c_lo = b.f64(c_lo);
    let (p_hi, p_err) = two_prod(&mut b, v_hi, c_hi);
    let cross = b.mul(v_lo, c_hi);
    let cross = b.fma(v_hi, c_lo, cross);
    let p_lo = b.add(p_err, cross);
    let (s, err) = fast_two_sum(&mut b, parts.n, p_hi);
    let low = b.add(err, p_lo);
    let result = b.add(s, low);
    let result = log_specials(&mut b, x, result);
    b.finish(&[result])
}

/// `rsqrt(x)`: `1 / sqrt(x)` refined by one Newton step whose residual is
/// computed exactly, so the result is within a hair over half an ulp.
pub fn rsqrt() -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let root = b.sqrt(x);
    let one = b.f64(1.0);
    let y0 = b.div(one, root);
    // residual = 1 - x y0^2, with both products carried as double-doubles.
    let (p, p_err) = two_prod(&mut b, x, y0);
    let (q, q_err) = two_prod(&mut b, p, y0);
    let cross = b.mul(p_err, y0);
    let q_low = b.add(q_err, cross);
    let one_minus_q = b.sub(one, q);
    let residual = b.sub(one_minus_q, q_low);
    let half = b.f64(0.5);
    let step = b.mul(residual, half);
    let refined = b.fma(y0, step, y0);
    // Zero, infinity, negative and NaN inputs.
    let zero = b.f64(0.0);
    let inf = b.f64(f64::INFINITY);
    let nan = b.f64(f64::NAN);
    let is_zero = b.eq(x, zero);
    // 1/sqrt(+-0) = +-inf with the argument's sign bit: the infinity is built
    // from bits, not by dividing one by the input.
    let bits = b.bitcast(x, Ty::U64);
    let sign_mask = b.u64(0x8000_0000_0000_0000);
    let sign = b.and(bits, sign_mask);
    let inf_bits = b.bitcast(inf, Ty::U64);
    let signed_bits = b.or(sign, inf_bits);
    let signed_inf = b.bitcast(signed_bits, Ty::F64);
    let r = b.select(is_zero, signed_inf, refined);
    let is_inf = b.eq(x, inf);
    let r = b.select(is_inf, zero, r);
    let negative = b.lt(x, zero);
    let r = b.select(negative, nan, r);
    let is_nan = b.ne(x, x);
    let result = b.select(is_nan, x, r);
    b.finish(&[result])
}
