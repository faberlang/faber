//! `f32` transcendentals as sequences of exact operations.
//!
//! Every function here is a [`Prog`] of fused multiply-adds, exactly rounded
//! `+ - * /`, integer bit manipulation and selects. The polynomial
//! coefficients are minimax fits made by `tools/remez.py`; the range
//! reductions and the compensated sums are standard techniques (Cody-Waite
//! with an exact fused first step, `Fast2Sum`, double-float products from
//! `fma`). Nothing is copied from libdevice or any libm.
//!
//! Special values follow IEEE 754 and the C99 Annex F entries libdevice
//! follows: `exp(-inf) = 0`, `log(0) = -inf`, `log(x < 0) = NaN`, NaN in is
//! NaN out, and results that underflow into the subnormals are rounded once.

use crate::ir::{Builder, Prog, Ty, V};

/// `log2(e)` rounded to `f32`.
const LOG2E: f32 = std::f32::consts::LOG2_E;
/// `ln 2` split so that `n * LN2_HI` is exact for every `|n| < 256`: the high
/// word has its 8 low mantissa bits cleared, the low word carries the rest.
const LN2_HI_BITS: u32 = 0x3f31_7200;

fn ln2_hi() -> f32 {
    f32::from_bits(LN2_HI_BITS)
}

fn ln2_lo() -> f32 {
    (std::f64::consts::LN_2 - f64::from(ln2_hi())) as f32
}

/// `1 / ln 2` as a high and a low `f32`.
fn inv_ln2() -> (f32, f32) {
    let value = 1.0 / std::f64::consts::LN_2;
    let hi = value as f32;
    (hi, (value - f64::from(hi)) as f32)
}

/// `2 / ln 2` as a high and a low `f32`.
fn two_over_ln2() -> (f32, f32) {
    let value = 2.0 / std::f64::consts::LN_2;
    let hi = value as f32;
    (hi, (value - f64::from(hi)) as f32)
}

/// `1/3` as a high and a low `f32`.
fn one_third() -> (f32, f32) {
    let hi = 1.0f32 / 3.0;
    let value = 1.0 / 3.0f64;
    (hi, (value - f64::from(hi)) as f32)
}

/// `exp(r) - 1 - r` over `r^2` on `|r| <= ln 2 / 2`: a degree-4 minimax,
/// lowest power first (`tools/remez.py exp`).
const EXP_Q: [f32; 5] = [
    0.5,
    f32::from_bits(0x3e2a_aa6e),
    f32::from_bits(0x3d2a_aa5c),
    f32::from_bits(0x3c09_0670),
    f32::from_bits(0x3ab6_bb9f),
];

/// `(2^r - 1) / r` on `|r| <= 1/2`: a degree-5 minimax, lowest power first
/// (`tools/remez.py exp2`).
const EXP2_A: [f32; 6] = [
    f32::from_bits(0x3f31_7218),
    f32::from_bits(0x3e75_fdf0),
    f32::from_bits(0x3d63_57b6),
    f32::from_bits(0x3c1d_94f2),
    f32::from_bits(0x3aaf_844f),
    f32::from_bits(0x3922_363f),
];

/// `V(z) = (atanh(sqrt(z)) / sqrt(z) - 1 - z/3) / z^2` on `z <= 2^-5`, the
/// tail factor of [`log2_df`]'s fraction: a degree-3 minimax, lowest power
/// first, fitted in `u = 32 z` because the interval is too small for the
/// monomial basis directly (`tools/remez.py log2_df`, max error `2^-30.6`).
const LOG2_DF_V: [f32; 4] = [
    f32::from_bits(0x3e4c_cccd),
    f32::from_bits(0x3e12_494e),
    f32::from_bits(0x3de3_5a49),
    f32::from_bits(0x3dc4_6cd2),
];

/// `(log1p(f) - f + f²/2) / f³` on `[sqrt(1/2)-1, sqrt(2)-1]`,
/// degree 8 (`tools/remez.py log1p_q`).
const LOG_Q: [f32; 9] = [
    f32::from_bits(0x3eaa_aaaa),
    f32::from_bits(0xbe7f_fff3),
    f32::from_bits(0x3e4c_ce9b),
    f32::from_bits(0xbe2a_b12e),
    f32::from_bits(0x3e11_ee8d),
    f32::from_bits(0xbdfd_e269),
    f32::from_bits(0x3dee_471d),
    f32::from_bits(0xbdee_cb9d),
    f32::from_bits(0x3d96_2b9e),
];

/// `(tanh(x) - x) / x^3` as a polynomial in `x^2` on `x^2 <= 0.3025`: a
/// degree-4 minimax (`tools/remez.py tanh4`).
const TANH_P: [f32; 5] = [
    f32::from_bits(0xbeaa_aaaa),
    f32::from_bits(0x3e08_87fa),
    f32::from_bits(0xbd5c_d177),
    f32::from_bits(0x3cae_9f15),
    f32::from_bits(0xbbd8_f760),
];

/// `(erf(x) / x - 2 / sqrt(pi)) / x^2` as a polynomial in `x^2` on `[0, 1]`: a
/// degree-7 minimax (`tools/remez.py erf_small`).
const ERF_Q: [f32; 8] = [
    f32::from_bits(0xbec0_93a3),
    f32::from_bits(0x3de7_1791),
    f32::from_bits(0xbcdc_166d),
    f32::from_bits(0x3bab_2d4b),
    f32::from_bits(0xba60_0335),
    f32::from_bits(0x38fb_7752),
    f32::from_bits(0xb76d_0b33),
    f32::from_bits(0x3595_bf78),
];

/// `2 / sqrt(pi)` as a high and a low `f32`.
fn two_over_sqrt_pi() -> (f32, f32) {
    let value = 2.0 / std::f64::consts::PI.sqrt();
    let hi = value as f32;
    (hi, (value - f64::from(hi)) as f32)
}

/// `g(x) = erfc(x) exp(x^2)` on `x` in `[1, 2]`, as a polynomial in
/// `t = 2 (x - 1.5)`: degree 8, relative error (`tools/remez.py erfc_a`).
const ERFC_A: [f32; 9] = [
    f32::from_bits(0x3ea4_a6d8),
    f32::from_bits(0xbda7_8cc3),
    f32::from_bits(0x3c9b_f514),
    f32::from_bits(0xbb86_e324),
    f32::from_bits(0x3a5b_2cc0),
    f32::from_bits(0xb928_5c5d),
    f32::from_bits(0x37f7_039a),
    f32::from_bits(0xb6b8_9af8),
    f32::from_bits(0x3576_1a1c),
];

/// `g(x)` on `x` in `[2, 4]`, as a polynomial in `t = x - 3`: degree 8,
/// relative error (`tools/remez.py erfc_b`).
const ERFC_B: [f32; 9] = [
    f32::from_bits(0x3e37_4c14),
    f32::from_bits(0xbd5e_b565),
    f32::from_bits(0x3c82_1ff1),
    f32::from_bits(0xbb92_cd9a),
    f32::from_bits(0x3aa0_5154),
    f32::from_bits(0xb9a8_b9d1),
    f32::from_bits(0x38ae_4ebb),
    f32::from_bits(0xb7c9_4c7b),
    f32::from_bits(0x36c2_93d6),
];

/// Horner's rule with fused steps: `coeffs` lowest power first.
fn horner(b: &mut Builder, x: V, coeffs: &[f32]) -> V {
    let mut acc = b.f32(coeffs[coeffs.len() - 1]);
    for c in coeffs[..coeffs.len() - 1].iter().rev() {
        let c = b.f32(*c);
        acc = b.fma(acc, x, c);
    }
    acc
}

/// `a + b` as a high word and its exact rounding error, for `|a| >= |b|` or
/// `a = 0` (`Fast2Sum`).
fn fast_two_sum(b: &mut Builder, a: V, c: V) -> (V, V) {
    let s = b.add(a, c);
    let z = b.sub(s, a);
    let err = b.sub(c, z);
    (s, err)
}

/// Replace `x` with `bound` where `x` is past it (NaN stays NaN).
fn clamp_above(b: &mut Builder, x: V, bound: f32) -> V {
    let bound = b.f32(bound);
    let past = b.gt(x, bound);
    b.select(past, bound, x)
}

fn clamp_below(b: &mut Builder, x: V, bound: f32) -> V {
    let bound = b.f32(bound);
    let past = b.lt(x, bound);
    b.select(past, bound, x)
}

/// `2^k` for an `i32` `k` in `[-126, 127]`, built from its exponent field.
fn pow2(b: &mut Builder, k: V) -> V {
    let bias = b.i32(127);
    let biased = b.add(k, bias);
    let bits = b.shl_by(biased, 23);
    b.bitcast(bits, Ty::F32)
}

/// `p * 2^k` with one final rounding, for `k` in `[-160, 130]`: the scale is
/// split in two halves so neither factor over- or underflows alone, and the
/// first product is exact, so a subnormal or overflowing result rounds once.
fn scale(b: &mut Builder, p: V, k: V) -> V {
    let k1 = b.shr_by(k, 1);
    let k2 = b.sub(k, k1);
    let s1 = pow2(b, k1);
    let s2 = pow2(b, k2);
    let half = b.mul(p, s1);
    b.mul(half, s2)
}

/// `exp(x)` for a value already clamped to `[-104, 89]`.
fn exp_clamped(b: &mut Builder, x: V) -> V {
    exp_clamped_df(b, x, None)
}

/// `exp(x + x_lo)` for `x` clamped to `[-104, 89]` and `x_lo` a small
/// correction (the rounding error of `x`), added after the reduction.
fn exp_clamped_df(b: &mut Builder, x: V, x_lo: Option<V>) -> V {
    let log2e = b.f32(LOG2E);
    let t = b.mul(x, log2e);
    let k = b.round_even(t);
    // r = x - k ln 2: the first fused step is exact (see below), the second
    // rounds once.
    let hi = b.f32(ln2_hi());
    let lo = b.f32(ln2_lo());
    let nk = b.neg(k);
    let r1 = b.fma(nk, hi, x);
    let r = b.fma(nk, lo, r1);
    let r = match x_lo {
        Some(x_lo) => b.add(r, x_lo),
        None => r,
    };
    let q = horner(b, r, &EXP_Q);
    let one = b.f32(1.0);
    let a = b.fma(r, q, one);
    let p = b.fma(r, a, one);
    let ki = b.convert(k, Ty::I32);
    scale(b, p, ki)
}

/// `exp(x)`: `2^k * p(r)` with `x = k ln 2 + r`, `|r| <= ln 2 / 2`.
///
/// The reduction `x - k * ln2_hi` is exact because `ln2_hi` is the `f32`
/// nearest `ln 2`, so `k * ln2_hi` has at most 32 bits, `x` and the product
/// agree to within `ln 2 / 2`, and the exact difference is itself an `f32`
/// (`tests/exp_reduction.rs` checks a dense sample of `|x| < 104`). The
/// remaining `k * ln2_lo` rounds once.
pub fn exp() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let x = clamp_above(&mut b, x, 89.0);
    let x = clamp_below(&mut b, x, -104.0);
    let result = exp_clamped(&mut b, x);
    b.finish(&[result])
}

/// `exp2(x)`: `2^k * p(r)` with `r = x - k` exact and `|r| <= 1/2`.
pub fn exp2() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let x = clamp_above(&mut b, x, 129.0);
    let x = clamp_below(&mut b, x, -151.0);
    let k = b.round_even(x);
    let r = b.sub(x, k);
    let a = horner(&mut b, r, &EXP2_A);
    let one = b.f32(1.0);
    let p = b.fma(r, a, one);
    let ki = b.convert(k, Ty::I32);
    let result = scale(&mut b, p, ki);
    b.finish(&[result])
}

/// The pieces of `log(x)`: `x = 2^n * m` with `m` in `[sqrt(2)/2, sqrt(2))`,
/// `f = m - 1` (exact), and `tail` approximating `log(m) - f`.
struct LogParts {
    n: V,
    f: V,
    tail: V,
}

fn log_parts(b: &mut Builder, x: V) -> LogParts {
    // A subnormal is scaled up by 2^24 (exact) and its exponent corrected.
    let min_normal = b.f32_bits(0x0080_0000);
    let subnormal = b.lt(x, min_normal);
    let scale_up = b.f32(16_777_216.0);
    let scaled = b.mul(x, scale_up);
    let xs = b.select(subnormal, scaled, x);
    let bias_sub = b.i32(24);
    let zero = b.i32(0);
    let correction = b.select(subnormal, bias_sub, zero);
    // Split at sqrt(1/2): the exponent of x / sqrt(1/2) and the mantissa
    // that remains.
    let bits = b.bitcast(xs, Ty::I32);
    let sqrt_half = b.i32(0x3f35_04f3);
    let d = b.sub(bits, sqrt_half);
    let exponent = b.shr_by(d, 23);
    let shifted = b.shl_by(exponent, 23);
    let mantissa_bits = b.sub(bits, shifted);
    let m = b.bitcast(mantissa_bits, Ty::F32);
    let n_int = b.sub(exponent, correction);
    let n = b.convert(n_int, Ty::F32);
    let one = b.f32(1.0);
    let f = b.sub(m, one);
    // log1p(f) = f - f²/2 + f³ Q(f). Compensate the rounded f².
    let half = b.f32(0.5);
    let ff = b.mul(f, f);
    let hfsq = b.mul(ff, half);
    let q = horner(b, f, &LOG_Q);
    let fq = b.mul(f, q);
    let neg_hfsq = b.neg(hfsq);
    let tail = b.fma(ff, fq, neg_hfsq);
    let neg_ff = b.neg(ff);
    let ff_err = b.fma(f, f, neg_ff);
    let hfsq_err = b.mul(ff_err, half);
    let tail = b.sub(tail, hfsq_err);
    LogParts { n, f, tail }
}

/// The special inputs of a logarithm: NaN in is NaN out, `x < 0` is NaN,
/// `log(0) = -inf` and `log(inf) = inf`.
fn log_specials(b: &mut Builder, x: V, result: V) -> V {
    let zero = b.f32(0.0);
    let inf = b.f32(f32::INFINITY);
    let neg_inf = b.f32(f32::NEG_INFINITY);
    let nan = b.f32_bits(0x7fc0_0000);
    let is_inf = b.eq(x, inf);
    let r = b.select(is_inf, inf, result);
    let is_zero = b.eq(x, zero);
    let r = b.select(is_zero, neg_inf, r);
    let negative = b.lt(x, zero);
    let r = b.select(negative, nan, r);
    let is_nan = b.ne(x, x);
    b.select(is_nan, x, r)
}

/// `log(x)`: `n ln 2 + log(m)`, summed with the exponent part's exact high
/// product so the only large rounding is the final one.
pub fn log() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let parts = log_parts(&mut b, x);
    let hi = b.f32(ln2_hi());
    let lo = b.f32(ln2_lo());
    let big = b.mul(parts.n, hi);
    let small = b.mul(parts.n, lo);
    let (s, err) = fast_two_sum(&mut b, big, parts.f);
    let low = b.add(small, parts.tail);
    let low = b.add(low, err);
    let result = b.add(s, low);
    let result = log_specials(&mut b, x, result);
    b.finish(&[result])
}

/// `log2(x)`: `n + (f + tail) / ln 2`, the scaling done in double-`f32`
/// arithmetic so `n` and the fraction cancel without losing bits.
pub fn log2() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let parts = log_parts(&mut b, x);
    // v = f + tail as a high word and an exact remainder.
    let (v_hi, v_lo) = fast_two_sum(&mut b, parts.f, parts.tail);
    let (c_hi, c_lo) = inv_ln2();
    let c_hi = b.f32(c_hi);
    let c_lo = b.f32(c_lo);
    let p_hi = b.mul(v_hi, c_hi);
    let neg_p_hi = b.neg(p_hi);
    let exact = b.fma(v_hi, c_hi, neg_p_hi);
    let cross = b.mul(v_lo, c_hi);
    let cross = b.fma(v_hi, c_lo, cross);
    let p_lo = b.add(exact, cross);
    let (s, err) = fast_two_sum(&mut b, parts.n, p_hi);
    let low = b.add(err, p_lo);
    let result = b.add(s, low);
    let result = log_specials(&mut b, x, result);
    b.finish(&[result])
}

/// `log2(|x|)` as a high and a low `f32`, using [`log_parts`]' exponent split.
/// The pair has relative error below about `2^-36` away from zero, keeping
/// `y log2 |x|` accurate for `pow`'s exponents (exercised by its dense test).
///
/// With `x = 2^n m`, `f = m - 1`, the fraction is `log2(1 + f) = u + t + w`
/// with `s = f / (2 + f)`, `z = s^2`, `u = (2 / ln 2) s`, `t = u z / 3` and
/// `w = u z^2 V(z)`. Every product of two leading factors is a double-`f32`
/// product (`fma(a, b, -a*b)` for the exact rounding error, `fast_two_sum`
/// to add), so the only errors left are the division's, recovered through
/// its exact remainder, and `V`'s fitted `2^-30.6`.
fn log2_df(b: &mut Builder, x: V) -> (V, V) {
    let parts = log_parts(b, x);
    // s = f / (2 + f) as a high and a low word. Keep the rounding error in
    // `2 + f`; then the division's remaining error is recovered through its
    // exact remainder and a rounded reciprocal.
    let two = b.f32(2.0);
    let one = b.f32(1.0);
    let (d, d_lo) = fast_two_sum(b, two, parts.f);
    let s_hi = b.div(parts.f, d);
    let neg_s_hi = b.neg(s_hi);
    let rem = b.fma(neg_s_hi, d, parts.f);
    let rem = b.fma(neg_s_hi, d_lo, rem);
    let rcp = b.div(one, d);
    let s_lo = b.mul(rem, rcp);
    // u = (2 / ln 2) s, a double-f32 product.
    let (k_hi, k_lo) = two_over_ln2();
    let k_hi = b.f32(k_hi);
    let k_lo = b.f32(k_lo);
    let u_hi = b.mul(s_hi, k_hi);
    let neg_u_hi = b.neg(u_hi);
    let u_err = b.fma(s_hi, k_hi, neg_u_hi);
    let u_klo = b.mul(k_lo, s_hi);
    let u_slo = b.mul(k_hi, s_lo);
    let u_lo = b.add(u_err, u_klo);
    let u_lo = b.add(u_lo, u_slo);
    // z = s^2, a double-f32 product with the cross term against s_lo.
    let z_hi = b.mul(s_hi, s_hi);
    let neg_z_hi = b.neg(z_hi);
    let z_err = b.fma(s_hi, s_hi, neg_z_hi);
    let cross = b.mul(s_hi, s_lo);
    let cross2 = b.add(cross, cross);
    let z_lo = b.add(z_err, cross2);
    // q = u z, a double-f32 product.
    let q_hi = b.mul(u_hi, z_hi);
    let neg_q_hi = b.neg(q_hi);
    let q_err = b.fma(u_hi, z_hi, neg_q_hi);
    let q_ulo = b.mul(u_lo, z_hi);
    let q_zlo = b.mul(u_hi, z_lo);
    let q_lo = b.add(q_err, q_ulo);
    let q_lo = b.add(q_lo, q_zlo);
    // t = q / 3, a double-f32 product against both words of 1/3.
    let (c_hi, c_lo) = one_third();
    let c_hi = b.f32(c_hi);
    let c_lo = b.f32(c_lo);
    let t_hi = b.mul(q_hi, c_hi);
    let neg_t_hi = b.neg(t_hi);
    let t_err = b.fma(q_hi, c_hi, neg_t_hi);
    let t_qlo = b.mul(q_lo, c_hi);
    let t_clo = b.mul(q_hi, c_lo);
    let t_lo = b.add(t_err, t_qlo);
    let t_lo = b.add(t_lo, t_clo);
    // w = u z^2 V(z): the square's exact rounding error and each product's
    // correction keep the small tail worth its bits.
    let zz = b.mul(z_hi, z_hi);
    let neg_zz = b.neg(zz);
    let zz_err = b.fma(z_hi, z_hi, neg_zz);
    let z_cross = b.mul(z_hi, z_lo);
    let z_cross = b.add(z_cross, z_cross);
    let zz_err = b.add(zz_err, z_cross);
    let v = horner(b, z_hi, &LOG2_DF_V);
    let w0_hi = b.mul(zz, v);
    let neg_w0_hi = b.neg(w0_hi);
    let w0_err = b.fma(zz, v, neg_w0_hi);
    let w0_zerr = b.mul(zz_err, v);
    let w0_lo = b.add(w0_err, w0_zerr);
    let w_hi = b.mul(w0_hi, u_hi);
    let neg_w_hi = b.neg(w_hi);
    let w_err = b.fma(w0_hi, u_hi, neg_w_hi);
    let w_u_lo = b.mul(w0_hi, u_lo);
    let w_zv_lo = b.mul(w0_lo, u_hi);
    let w_lo = b.add(w_err, w_u_lo);
    let w_lo = b.add(w_lo, w_zv_lo);
    // Sum u + t + w as a double-f32, then the exponent n.
    let (a_hi, a_err) = fast_two_sum(b, u_hi, t_hi);
    let (frac, frac_err) = fast_two_sum(b, a_hi, w_hi);
    let low = b.add(u_lo, t_lo);
    let low = b.add(low, w_lo);
    let low = b.add(low, a_err);
    let low = b.add(low, frac_err);
    let (hi, n_err) = fast_two_sum(b, parts.n, frac);
    let lo = b.add(n_err, low);
    (hi, lo)
}

/// `tanh(x)`: an odd polynomial below 0.55, and `1 - 2 / (exp(2|x|) + 1)`
/// above, with the sign restored.
pub fn tanh() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let abs_x = b.abs(x);
    // Small: x + x^3 P(x^2).
    let y = b.mul(x, x);
    let p = horner(&mut b, y, &TANH_P);
    let cube = b.mul(x, y);
    let small = b.fma(cube, p, x);
    let edge = b.f32(0.55);
    let is_small = b.lt(abs_x, edge);
    let large_cond = b.not(is_small);
    // Large: past 10 the result is 1 either way, and the clamp keeps exp finite.
    let large = b.guarded(large_cond, |b| {
        let ax = clamp_above(b, abs_x, 10.0);
        let two = b.f32(2.0);
        let doubled = b.mul(ax, two);
        let e = exp_clamped(b, doubled);
        let one = b.f32(1.0);
        let denominator = b.add(e, one);
        let q = b.div(two, denominator);
        let magnitude = b.sub(one, q);
        let negated = b.neg(magnitude);
        let zero = b.f32(0.0);
        let negative = b.lt(x, zero);
        b.select(negative, negated, magnitude)
    });
    let result = b.select(large_cond, large, small);
    let result = keep_zero_sign(&mut b, x, result);
    b.finish(&[result])
}

/// `rsqrt(x)`: `1 / sqrt(x)` with both steps correctly rounded, so within
/// one ulp, including `rsqrt(+-0) = +-inf` and `rsqrt(inf) = 0`.
pub fn rsqrt() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let root = b.sqrt(x);
    let one = b.f32(1.0);
    let result = b.div(one, root);
    b.finish(&[result])
}

/// `erf(x)`: `x (c0 + x^2 q(x^2))` below 1, and `1 - exp(-x^2) g(|x|)` above, with the
/// sign restored. `exp(-x^2)` takes the rounding error of `x^2` as a second
/// word, so a large `x` does not lose bits in the square. Past 4 the result
/// is 1 (`erfc(4) < 2^-25`).
pub fn erf() -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let abs_x = b.abs(x);
    // Small: x (c0 + y q(y)) with c0 = 2 / sqrt(pi) carried as two words and
    // one final rounding.
    let y = b.mul(x, x);
    let q = horner(&mut b, y, &ERF_Q);
    let yq = b.mul(y, q);
    let rest = b.mul(x, yq);
    let (c0_hi, c0_lo) = two_over_sqrt_pi();
    let c0_hi = b.f32(c0_hi);
    let c0_lo = b.f32(c0_lo);
    let acc = b.fma(x, c0_lo, rest);
    let small = b.fma(x, c0_hi, acc);
    let one = b.f32(1.0);
    let is_small = b.lt(abs_x, one);
    let not_small = b.not(is_small);
    // Large: 1 - exp(-u) g(ax), u = ax^2 as a high and a low word. NaN takes
    // this path too: the comparison above is false for it.
    let large = b.guarded(not_small, |b| {
        let ax = clamp_above(b, abs_x, 4.0);
        let u = b.mul(ax, ax);
        let neg_u = b.neg(u);
        let u_err = b.fma(ax, ax, neg_u);
        let neg_u_err = b.neg(u_err);
        let e = exp_clamped_df(b, neg_u, Some(neg_u_err));
        let one_and_a_half = b.f32(1.5);
        let two = b.f32(2.0);
        let shifted = b.sub(ax, one_and_a_half);
        let ta = b.mul(shifted, two);
        let three = b.f32(3.0);
        let tb = b.sub(ax, three);
        let ga = horner(b, ta, &ERFC_A);
        let gb = horner(b, tb, &ERFC_B);
        let below_two = b.lt(ax, two);
        let g = b.select(below_two, ga, gb);
        let erfc = b.mul(e, g);
        let magnitude = b.sub(one, erfc);
        let negated = b.neg(magnitude);
        let zero = b.f32(0.0);
        let negative = b.lt(x, zero);
        b.select(negative, negated, magnitude)
    });
    let result = b.select(not_small, large, small);
    let result = keep_zero_sign(&mut b, x, result);
    b.finish(&[result])
}

/// `pow(x, y)`: `|x|^y` as `2^(y log2 |x|)` with `y log2 |x|` taken in
/// double-`f32` arithmetic from [`log2_df`]'s two words and `exp2` from the
/// [`EXP2_A`] table, rounded once to `f32`, with the C99 Annex F special
/// cases as selects: `pow(x, +-0) = 1` and `pow(1, y) = 1` for every `x` and
/// `y` (NaN included), a negative base takes the sign of an odd integer
/// exponent and is NaN for a non-integer one, and zero and infinite bases
/// and exponents follow Annex F.
pub fn pow() -> Prog {
    let mut b = Builder::new(&[Ty::F32, Ty::F32]);
    let (x, y) = (b.input(0), b.input(1));
    let abs_x = b.abs(x);
    // The magnitude |x|^y: p = y (hi + lo) as a double-f32 product, clamped,
    // then split into an integer and a fraction for exp2.
    let (log2_hi, log2_lo) = log2_df(&mut b, abs_x);
    let p_raw = b.mul(y, log2_hi);
    let hi_bound = b.f32(130.0);
    let lo_bound = b.f32(-160.0);
    let over = b.gt(p_raw, hi_bound);
    let under = b.lt(p_raw, lo_bound);
    let p_hi = b.select(over, hi_bound, p_raw);
    let p_hi = b.select(under, lo_bound, p_hi);
    let neg_p_raw = b.neg(p_raw);
    let p_err = b.fma(y, log2_hi, neg_p_raw);
    let p_ylo = b.mul(y, log2_lo);
    let p_lo = b.add(p_err, p_ylo);
    // A product past the clamp is all overflow or all underflow: its low
    // word is meaningless (and NaN for an infinite y times a zero word), so
    // drop it there and let the clamped high word alone decide.
    let clamped = b.or(over, under);
    let zero = b.f32(0.0);
    let p_lo = b.select(clamped, zero, p_lo);
    let k = b.round_even(p_hi);
    let r = b.sub(p_hi, k);
    let r = b.add(r, p_lo);
    let a = horner(&mut b, r, &EXP2_A);
    let one = b.f32(1.0);
    let p = b.fma(r, a, one);
    let ki = b.convert(k, Ty::I32);
    let magnitude = scale(&mut b, p, ki);
    // The sign: a negative base to an odd integer power is negative.
    let zero = b.f32(0.0);
    let one = b.f32(1.0);
    let half = b.f32(0.5);
    let inf = b.f32(f32::INFINITY);
    let nan = b.f32_bits(0x7fc0_0000);
    let rounded = b.round_even(y);
    let y_int = b.eq(rounded, y);
    let half_y = b.mul(y, half);
    let half_rounded = b.round_even(half_y);
    let half_int = b.eq(half_rounded, half_y);
    let not_half_int = b.not(half_int);
    let y_odd = b.and(y_int, not_half_int);
    let x_bits = b.bitcast(x, Ty::U32);
    let sign_bit = b.u32(0x8000_0000);
    let sign = b.and(x_bits, sign_bit);
    let zero_bits = b.u32(0);
    let x_negative = b.ne(sign, zero_bits);
    let flip = b.and(x_negative, y_odd);
    let negated = b.neg(magnitude);
    let result = b.select(flip, negated, magnitude);
    // A negative base with a non-integer exponent.
    let x_below = b.lt(x, zero);
    let not_int = b.not(y_int);
    let bad = b.and(x_below, not_int);
    let result = b.select(bad, nan, result);
    // Zero base: 0^y is inf for y < 0 and 0 for y > 0, signed like x for an
    // odd integer y.
    let x_zero = b.eq(abs_x, zero);
    let y_below = b.lt(y, zero);
    let zero_magnitude = b.select(y_below, inf, zero);
    let zero_negated = b.neg(zero_magnitude);
    let zero_result = b.select(flip, zero_negated, zero_magnitude);
    let result = b.select(x_zero, zero_result, result);
    // Infinite base: inf^y is 0 for y < 0 and inf for y > 0, signed likewise.
    let x_inf = b.eq(abs_x, inf);
    let inf_magnitude = b.select(y_below, zero, inf);
    let inf_negated = b.neg(inf_magnitude);
    let inf_result = b.select(flip, inf_negated, inf_magnitude);
    let result = b.select(x_inf, inf_result, result);
    // A NaN operand.
    let x_nan = b.ne(x, x);
    let y_nan = b.ne(y, y);
    let any_nan = b.or(x_nan, y_nan);
    let result = b.select(any_nan, nan, result);
    // |x| = 1 with an infinite exponent is 1; y = 0 and x = 1 are 1 always.
    let abs_y = b.abs(y);
    let y_inf = b.eq(abs_y, inf);
    let x_one = b.eq(abs_x, one);
    let one_inf = b.and(x_one, y_inf);
    let result = b.select(one_inf, one, result);
    let y_zero = b.eq(y, zero);
    let result = b.select(y_zero, one, result);
    let x_is_one = b.eq(x, one);
    let result = b.select(x_is_one, one, result);
    b.finish(&[result])
}

/// `(sin(r) - r) / r^3` as a polynomial in `r^2` on `|r| <= 0.8`: degree 3
/// (`tools/remez.py sin3`).
const SIN_S: [f32; 4] = [
    f32::from_bits(0xbe2a_aaab),
    f32::from_bits(0x3c08_8887),
    f32::from_bits(0xb950_0996),
    f32::from_bits(0x3636_cb73),
];

/// `(cos(r) - 1 + r^2 / 2) / r^4` as a polynomial in `r^2` on `|r| <= 0.8`:
/// degree 2 (`tools/remez.py cos2`).
const COS_Q: [f32; 3] = [
    f32::from_bits(0x3d2a_aaaa),
    f32::from_bits(0xbab6_0944),
    f32::from_bits(0x37cd_d833),
];

/// `2 / pi` as an `f32`.
const TWO_OVER_PI: f32 = f32::from_bits(0x3f22_f983);

/// `pi / 2` as four `f32` parts, each the rounding of what the earlier parts
/// left (`tools/constants.py`); together they carry about 103 bits.
const PIO2_PARTS: [u32; 4] = [0x3fc9_0fdb, 0xb33b_bd2e, 0xa6f7_2ced, 0x194c_5170];

/// `2 / pi` in 24-bit chunks, most significant first (`tools/constants.py`).
const TWO_OVER_PI_CHUNKS: [u32; 9] = [
    0xa2_f983, 0x6e_4e44, 0x15_29fc, 0x27_57d1, 0xf5_34dd, 0xc0_db62, 0x95_993c, 0x43_9041,
    0xfe_5163,
];

/// Arguments from here up take the Payne-Hanek path. Below it the fused
/// Cody-Waite reduction is exact enough, and its quadrant, from an `f32`
/// product, is off by one only within the polynomials' margin (`|r| <= 0.8`).
const TRIG_SPLIT: f32 = 131_072.0;

/// The quadrant and reduced angle of a large argument: `x * 2 / pi` modulo 4
/// from the chunks of `2 / pi`, in `f64` with a double-word sum.
///
/// `|x|` is `m 2^e` with a 24-bit `m`, so each product `|x| * chunk` is exact
/// in `f64` (48 bits). A product whose scale makes it a multiple of 4 drops
/// out of the reduction modulo 4 (it becomes exactly zero), so every chunk is
/// processed for every argument and none is selected by the exponent.
fn trig_reduce_large(b: &mut Builder, abs_x: V) -> (V, V) {
    let x64 = b.convert(abs_x, Ty::F64);
    let quarter = b.f64(0.25);
    let four = b.f64(-4.0);
    let mut hi = b.f64(0.0);
    let mut lo = b.f64(0.0);
    for (j, chunk) in TWO_OVER_PI_CHUNKS.iter().enumerate() {
        // chunk * 2^(-24 (j + 1)), exact.
        let exponent = 1023 - 24 * (j as u64 + 1);
        let scale = f64::from_bits(exponent << 52);
        let c = b.f64(f64::from(*chunk) * scale);
        let product = b.mul(x64, c);
        // product mod 4, exact, in [-2, 2].
        let scaled = b.mul(product, quarter);
        let rounded = b.round_even(scaled);
        let term = b.fma(four, rounded, product);
        // (hi, err) = TwoSum(hi, term).
        let sum = b.add(hi, term);
        let virtual_b = b.sub(sum, hi);
        let a_part = b.sub(sum, virtual_b);
        let a_err = b.sub(hi, a_part);
        let b_err = b.sub(term, virtual_b);
        let err = b.add(a_err, b_err);
        lo = b.add(lo, err);
        hi = sum;
    }
    let k = b.round_even(hi);
    let fraction = b.sub(hi, k);
    let fraction = b.add(fraction, lo);
    let half_pi = b.f64(std::f64::consts::FRAC_PI_2);
    let angle = b.mul(fraction, half_pi);
    let angle = b.convert(angle, Ty::F32);
    let n = b.convert(k, Ty::I32);
    (n, angle)
}

// Integer Payne-Hanek reduction for targets without f64 arithmetic. The
// product is a 24-bit significand times the first 192 bits of 2/pi; the
// 64 fractional bits below the binary point suffice for binary32 inputs.
fn trig_reduce_large_f32(b: &mut Builder, abs_x: V) -> (V, V) {
    let bits = b.bitcast(abs_x, Ty::U32);
    let mask = b.u32(0x007f_ffff);
    let mantissa = b.and(bits, mask);
    let hidden = b.u32(0x0080_0000);
    let mantissa = b.or(mantissa, hidden);
    let exponent = b.shr_by(bits, 23);
    let q_base = b.u32(342);
    let q = b.sub(q_base, exponent);
    let index = b.shr_by(q, 5);
    let mask = b.u32(31);
    let shift = b.and(q, mask);
    let thirty_two = b.u32(32);
    let back = b.sub(thirty_two, shift);
    let zero = b.u32(0);
    let one = b.u32(1);
    let mut carry = zero;
    let mut limbs = Vec::new();
    for word in [
        0x3c43_9041,
        0xdb62_9599,
        0xf534_ddc0,
        0xfc27_57d1,
        0x4e44_1529,
        0xa2f9_836e,
    ] {
        let word = b.u32(word);
        let lo = b.mul_lo(mantissa, word);
        let hi = b.mul_hi(mantissa, word);
        let sum = b.add(lo, carry);
        let overflow = b.lt(sum, lo);
        let extra = b.select(overflow, one, zero);
        carry = b.add(hi, extra);
        limbs.push(sum);
    }
    limbs.push(carry);
    // Select a limb by index; the large-argument range keeps every needed
    // limb inside this product, and out-of-range selections are zero.
    let select_limb = |b: &mut Builder, idx: V| {
        let mut value = zero;
        for (n, &limb) in limbs.iter().enumerate() {
            let n = b.u32(n as u32);
            let matches = b.eq(idx, n);
            value = b.select(matches, limb, value);
        }
        value
    };
    let prev = b.sub(index, one);
    let prev2 = b.sub(prev, one);
    let next = b.add(index, one);
    let w0 = select_limb(b, prev2);
    let w1 = select_limb(b, prev);
    let w2 = select_limb(b, index);
    let w3 = select_limb(b, next);
    let a = b.shr(w0, shift);
    let c = b.shl(w1, back);
    let low = b.or(a, c);
    let a = b.shr(w1, shift);
    let c = b.shl(w2, back);
    let high = b.or(a, c);
    let a = b.shr(w2, shift);
    let c = b.shl(w3, back);
    let quadrant = b.or(a, c);
    let half = b.u32(0x8000_0000);
    let up_bit = b.and(high, half);
    let up = b.ne(up_bit, zero);
    let neg_low = b.sub(zero, low);
    let borrow = b.ne(low, zero);
    let borrow = b.select(borrow, one, zero);
    let neg_high = b.sub(zero, high);
    let neg_high = b.sub(neg_high, borrow);
    let high = b.select(up, neg_high, high);
    let low = b.select(up, neg_low, low);
    let bump = b.select(up, one, zero);
    let quadrant = b.add(quadrant, bump);
    let quadrant = b.bitcast(quadrant, Ty::I32);
    // Split the unsigned fraction into exact 16-bit chunks, preserving the
    // addition error before multiplication by the two-word pi/2 constant.
    let upper = b.shr_by(high, 16);
    let mask16 = b.u32(0xffff);
    let lower = b.and(high, mask16);
    let tail = b.shr_by(low, 16);
    let upper = b.bitcast(upper, Ty::I32);
    let lower = b.bitcast(lower, Ty::I32);
    let tail = b.bitcast(tail, Ty::I32);
    let upper = b.convert(upper, Ty::F32);
    let lower = b.convert(lower, Ty::F32);
    let tail = b.convert(tail, Ty::F32);
    let scale16 = b.f32(1.0 / 65_536.0);
    let scale32 = b.f32(1.0 / 4_294_967_296.0);
    let scale48 = b.f32(1.0 / 281_474_976_710_656.0);
    let a = b.mul(upper, scale16);
    let low_tail = b.mul(tail, scale48);
    let c = b.fma(lower, scale32, low_tail);
    let fraction = b.add(a, c);
    // TwoSum: fraction + error is the unrounded sum of a and c.
    let virtual_c = b.sub(fraction, a);
    let virtual_a = b.sub(fraction, virtual_c);
    let error_a = b.sub(a, virtual_a);
    let error_c = b.sub(c, virtual_c);
    let error = b.add(error_a, error_c);
    let pio2_hi = b.f32(f32::from_bits(PIO2_PARTS[0]));
    let pio2_lo = b.f32(f32::from_bits(PIO2_PARTS[1]));
    let correction = b.mul(error, pio2_hi);
    let correction = b.fma(fraction, pio2_lo, correction);
    let angle = b.fma(fraction, pio2_hi, correction);
    let neg = b.neg(angle);
    let angle = b.select(up, neg, angle);
    (quadrant, angle)
}

/// `x` where `x` is a zero of either sign, else `result`: an odd function maps
/// a signed zero to itself, and the sign of a computed zero is not reliable.
fn keep_zero_sign(b: &mut Builder, x: V, result: V) -> V {
    let zero = b.f32(0.0);
    let is_zero = b.eq(x, zero);
    b.select(is_zero, x, result)
}

/// `sin(x)` or `cos(x)`: reduce to a quadrant `n` and `|r| <= pi/4`, then a
/// polynomial for `sin r` and one for `cos r`, selected and signed by `n`.
fn trig(outputs: &[bool], float_only: bool) -> Prog {
    let mut b = Builder::new(&[Ty::F32]);
    let x = b.input(0);
    let abs_x = b.abs(x);
    // Cody-Waite with a fused first step: k = round(x 2/pi), r = x - k pi/2.
    let two_over_pi = b.f32(TWO_OVER_PI);
    let t = b.mul(x, two_over_pi);
    let k = b.round_even(t);
    let neg_k = b.neg(k);
    let mut r = x;
    for part in PIO2_PARTS {
        let part = b.f32_bits(part);
        r = b.fma(neg_k, part, r);
    }
    let n_fast = b.convert(k, Ty::I32);
    // Large arguments (and infinity) take the Payne-Hanek path; a NaN has no
    // large argument and falls through the fast path as NaN.
    let split = b.f32(TRIG_SPLIT);
    let large = b.ge(abs_x, split);
    // The reduction saw |x|: for a negative x the quadrant and angle negate.
    let zero_f = b.f32(0.0);
    let negative = b.lt(x, zero_f);
    let (n_slow, r_slow) = b.guarded(large, |b| {
        let (n_slow, r_slow) = if float_only {
            trig_reduce_large_f32(b, abs_x)
        } else {
            trig_reduce_large(b, abs_x)
        };
        let zero_i = b.i32(0);
        let n_negated = b.sub(zero_i, n_slow);
        let n_slow = b.select(negative, n_negated, n_slow);
        let r_negated = b.neg(r_slow);
        let r_slow = b.select(negative, r_negated, r_slow);
        (n_slow, r_slow)
    });
    let n = b.select(large, n_slow, n_fast);
    let r = b.select(large, r_slow, r);
    // sin r and cos r.
    let y = b.mul(r, r);
    let s = horner(&mut b, y, &SIN_S);
    let r_cubed = b.mul(r, y);
    let sin_r = b.fma(r_cubed, s, r);
    let q = horner(&mut b, y, &COS_Q);
    let y_squared = b.mul(y, y);
    let half = b.f32(0.5);
    let half_y = b.mul(y, half);
    let one = b.f32(1.0);
    let base = b.sub(one, half_y);
    let cos_r = b.fma(y_squared, q, base);
    // Quadrant: sin takes n, cos takes n + 1.
    let mut results = Vec::with_capacity(outputs.len());
    for &cosine in outputs {
        let n = if cosine {
            let one = b.i32(1);
            b.add(n, one)
        } else {
            n
        };
        let one_i = b.i32(1);
        let two_i = b.i32(2);
        let zero_i = b.i32(0);
        let odd_bits = b.and(n, one_i);
        let odd = b.ne(odd_bits, zero_i);
        let flip_bits = b.and(n, two_i);
        let flip = b.ne(flip_bits, zero_i);
        let magnitude = b.select(odd, cos_r, sin_r);
        let negated = b.neg(magnitude);
        let result = b.select(flip, negated, magnitude);
        // A zero has the sign of its argument (the polynomial adds the signs away).
        let result = if cosine {
            result
        } else {
            keep_zero_sign(&mut b, x, result)
        };
        let result = if float_only {
            let inf = b.f32(f32::INFINITY);
            let is_inf = b.eq(abs_x, inf);
            let nan = b.f32(f32::NAN);
            b.select(is_inf, nan, result)
        } else {
            result
        };
        results.push(result);
    }
    b.finish(&results)
}

/// `sin(x)`, accurate for every finite `x`.
pub fn sin() -> Prog {
    trig(&[false], false)
}

/// `cos(x)`, accurate for every finite `x`.
pub fn cos() -> Prog {
    trig(&[true], false)
}

/// Compute sine and cosine with one shared range reduction.
pub fn sincos() -> Prog {
    trig(&[false, true], false)
}

/// Shared sine and cosine without double-precision operations.
pub fn sincos_f32_only() -> Prog {
    trig(&[false, true], true)
}

/// High and low words of the degree-12 fit (`tools/remez.py atan12`).
const ATAN_P: [(f32, f32); 13] = [
    (f32::from_bits(0xbeaaaaab), f32::from_bits(0x322acc19)),
    (f32::from_bits(0x3e4ccccd), f32::from_bits(0xb1c3f8fd)),
    (f32::from_bits(0xbe12491a), f32::from_bits(0x3195e7f8)),
    (f32::from_bits(0x3de38c3b), f32::from_bits(0x3102259e)),
    (f32::from_bits(0xbdba1619), f32::from_bits(0xb0a96696)),
    (f32::from_bits(0x3d9cd4f6), f32::from_bits(0xb15db55b)),
    (f32::from_bits(0xbd851cd1), f32::from_bits(0xb11a209a)),
    (f32::from_bits(0x3d5a12da), f32::from_bits(0xb006cc45)),
    (f32::from_bits(0xbd20b443), f32::from_bits(0x30f3a19d)),
    (f32::from_bits(0x3cc26fb3), f32::from_bits(0x2fb015e9)),
    (f32::from_bits(0xbc2d5168), f32::from_bits(0xaf3c9083)),
    (f32::from_bits(0x3b4470c6), f32::from_bits(0xac2313a6)),
    (f32::from_bits(0xb9d0be13), f32::from_bits(0x2d376c19)),
];

/// `pi / 2` as a high and a low `f32`, each the rounding of what the earlier
/// part left.
fn pio2_hi_lo() -> (f32, f32) {
    let value = std::f64::consts::FRAC_PI_2;
    let hi = value as f32;
    (hi, (value - f64::from(hi)) as f32)
}

/// `pi` as a high and a low `f32`, each the rounding of what the earlier
/// part left.
fn pi_hi_lo() -> (f32, f32) {
    let value = std::f64::consts::PI;
    let hi = value as f32;
    (hi, (value - f64::from(hi)) as f32)
}

/// `atan2(y, x)` for `f32` operands: the angle of the point `(x, y)`.
///
/// The smaller-to-larger ratio uses the only division. A normalized
/// residual corrects its rounding, and compensated Horner evaluates a
/// degree-12 fit in two f32 words. The final octant is selected before
/// adding its high/low pi constant and rounding. Special-value selects
/// handle equal magnitudes, and the sign of y is copied to the result.
pub fn atan2() -> Prog {
    let mut b = Builder::new(&[Ty::F32, Ty::F32]);
    let (y, x) = (b.input(0), b.input(1));
    let ay = b.abs(y);
    let ax = b.abs(x);
    let swap = b.gt(ay, ax);
    let larger = b.select(swap, ay, ax);
    let smaller = b.select(swap, ax, ay);
    let zero = b.f32(0.0);
    let one = b.f32(1.0);
    let ratio = b.div(smaller, larger);
    let equal = b.eq(smaller, larger);
    // Equal magnitudes: `0/0` is `0` and `inf/inf` is `1` (a NaN is never
    // equal to anything, so it keeps its NaN ratio).
    let larger_zero = b.eq(larger, zero);
    let tie = b.select(larger_zero, zero, one);
    let t = b.select(equal, tie, ratio);
    // Normalize the operands before recovering the division's rounding error.
    // The reciprocal is only used to correct that error, not for the quotient.
    let large_bits = b.bitcast(larger, Ty::U32);
    let exponent_mask = b.u32(0x7f80_0000);
    let exponent = b.and(large_bits, exponent_mask);
    let scale_base = b.u32(0x7f00_0000);
    let scale_bits = b.sub(scale_base, exponent);
    let scale = b.bitcast(scale_bits, Ty::F32);
    let nl = b.mul(larger, scale);
    let ns = b.mul(smaller, scale);
    let nt = b.neg(t);
    let remainder = b.fma(nt, nl, ns);
    let nl_bits = b.bitcast(nl, Ty::U32);
    let magic = b.u32(0x7ef3_11c3);
    let inv_bits = b.sub(magic, nl_bits);
    let mut inv = b.bitcast(inv_bits, Ty::F32);
    let neg_nl = b.neg(nl);
    for _ in 0..3 {
        let err = b.fma(neg_nl, inv, one);
        inv = b.fma(inv, err, inv);
    }
    let t_err = b.mul(remainder, inv);
    let min = b.f32(f32::MIN_POSITIVE);
    let max = b.f32(f32::from_bits(0x7eff_ffff));
    let normal = b.ge(larger, min);
    let bounded = b.le(larger, max);
    let valid = b.and(normal, bounded);
    // Tiny ratios already round correctly as atan(t); their normalized
    // numerator can be subnormal, so do not use its residual. The scale
    // also excludes subnormal inputs and the highest normal exponent.
    let correction_min = b.f32(1e-10);
    let large_ratio = b.ge(t, correction_min);
    let valid = b.and(valid, large_ratio);
    let t_err = b.select(valid, t_err, zero);

    // Compensated Horner: retain rounding errors of each multiply and add.
    let z = b.mul(t, t);
    let neg_z = b.neg(z);
    let z_err = b.fma(t, t, neg_z);
    let (last_hi, last_lo) = ATAN_P[ATAN_P.len() - 1];
    let mut ph = b.f32(last_hi);
    let mut pl = b.f32(last_lo);
    for &(ch, cl) in ATAN_P[..ATAN_P.len() - 1].iter().rev() {
        let product = b.mul(ph, z);
        let neg_product = b.neg(product);
        let product_err = b.fma(ph, z, neg_product);
        let ch = b.f32(ch);
        let sum = b.add(product, ch);
        let back = b.sub(sum, product);
        let p_part = b.sub(sum, back);
        let p_err = b.sub(product, p_part);
        let c_err = b.sub(ch, back);
        let add_err = b.add(p_err, c_err);
        let low = b.fma(pl, z, product_err);
        let low = b.fma(ph, z_err, low);
        let low = b.add(low, add_err);
        let cl = b.f32(cl);
        pl = b.add(low, cl);
        ph = sum;
    }
    // z*p and then t*(z*p), retaining the two product errors.
    let q = b.mul(z, ph);
    let nq = b.neg(q);
    let q_err = b.fma(z, ph, nq);
    let q_err = b.fma(z, pl, q_err);
    let q_err = b.fma(z_err, ph, q_err);
    let term = b.mul(t, q);
    let neg_term = b.neg(term);
    let term_err = b.fma(t, q, neg_term);
    let term_err = b.fma(t, q_err, term_err);
    let (a, a_err) = fast_two_sum(&mut b, t, term);
    let a_err = b.add(a_err, term_err);
    // atan'(t) = 1/(1+t*t); a short reciprocal refinement suffices for
    // the already-small quotient correction.
    let denom = b.add(one, z);
    let denom_bits = b.bitcast(denom, Ty::U32);
    let inv_bits = b.sub(magic, denom_bits);
    let mut deriv = b.bitcast(inv_bits, Ty::F32);
    let neg_denom = b.neg(denom);
    for _ in 0..3 {
        let err = b.fma(neg_denom, deriv, one);
        deriv = b.fma(deriv, err, deriv);
    }
    let a_err = b.fma(t_err, deriv, a_err);
    let x_bits = b.bitcast(x, Ty::U32);
    let sign_bit = b.u32(0x8000_0000);
    let x_sign = b.and(x_bits, sign_bit);
    let zero_bits = b.u32(0);
    let x_negative = b.ne(x_sign, zero_bits);
    // Select the final octant before rounding, so no intermediate angle is
    // rounded away before a second complement.
    let (pio2_hi, pio2_lo) = pio2_hi_lo();
    let (pi_hi, pi_lo) = pi_hi_lo();
    let phalf = b.f32(pio2_hi);
    let phalf_lo = b.f32(pio2_lo);
    let pi = b.f32(pi_hi);
    let pi_lo = b.f32(pi_lo);
    let base = b.select(swap, phalf, pi);
    let base_lo = b.select(swap, phalf_lo, pi_lo);
    let negate = b.xor(swap, x_negative);
    let neg_a = b.neg(a);
    let signed_a = b.select(negate, neg_a, a);
    let neg_err = b.neg(a_err);
    let signed_err = b.select(negate, neg_err, a_err);
    let (sum, sum_err) = fast_two_sum(&mut b, base, signed_a);
    let low = b.add(sum_err, base_lo);
    let low = b.add(low, signed_err);
    let complemented = b.add(sum, low);
    let plain = b.add(a, a_err);
    let complement_needed = b.or(swap, x_negative);
    let theta = b.select(complement_needed, complemented, plain);
    let y_bits = b.bitcast(y, Ty::U32);
    let y_sign = b.and(y_bits, sign_bit);
    let magnitude_bits = b.bitcast(theta, Ty::U32);
    let signed_bits = b.or(magnitude_bits, y_sign);
    let result = b.bitcast(signed_bits, Ty::F32);
    b.finish(&[result])
}
