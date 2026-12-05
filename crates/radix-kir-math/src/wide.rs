//! `f64` building blocks: a logarithm and an exponential accurate to a few
//! units of `2^-52`, used where an `f32` function needs more than `f32`
//! carries (`pow`, whose exponent `y log2 x` reaches 128).
//!
//! They are plain `f64` arithmetic with fused Horner steps; the series
//! coefficients are exact rationals evaluated in `f64`, so no fit is needed.

use crate::ir::{Builder, Ty, V};

/// Horner's rule over `f64` constants, lowest power first, fused.
pub fn horner(b: &mut Builder, x: V, coeffs: &[f64]) -> V {
    let mut acc = b.f64(coeffs[coeffs.len() - 1]);
    for c in coeffs[..coeffs.len() - 1].iter().rev() {
        let c = b.f64(*c);
        acc = b.fma(acc, x, c);
    }
    acc
}

/// `log2(a)` for a positive finite normal `f64` `a` (the result is meaningless,
/// but harmless, for anything else): `e + log2(m)` with `m` in
/// `[sqrt(1/2), sqrt(2))` and `log(m) = 2 s (1 + z/3 + z^2/5 + ...)`,
/// `s = (m - 1) / (m + 1)`, `z = s^2`.
pub fn log2(b: &mut Builder, a: V) -> V {
    let bits = b.bitcast(a, Ty::U64);
    let mantissa_mask = b.u64(0x000f_ffff_ffff_ffff);
    let one_bits = b.u64(0x3ff0_0000_0000_0000);
    let mantissa = b.and(bits, mantissa_mask);
    let m_bits = b.or(mantissa, one_bits);
    let m = b.bitcast(m_bits, Ty::F64);
    let biased = b.shr_by(bits, 52);
    let biased = b.convert(biased, Ty::I32);
    let bias = b.i32(1023);
    let e = b.sub(biased, bias);
    // Fold [sqrt(2), 2) down by one binade so m is near 1.
    let sqrt2 = b.f64(std::f64::consts::SQRT_2);
    let high = b.gt(m, sqrt2);
    let half = b.f64(0.5);
    let halved = b.mul(m, half);
    let m = b.select(high, halved, m);
    let one = b.i32(1);
    let e_plus = b.add(e, one);
    let e = b.select(high, e_plus, e);
    let e = b.convert(e, Ty::F64);
    let one = b.f64(1.0);
    let f = b.sub(m, one);
    let two = b.f64(2.0);
    let denominator = b.add(two, f);
    let s = b.div(f, denominator);
    let z = b.mul(s, s);
    let series: Vec<f64> = (0..14).map(|k| 1.0 / f64::from(2 * k + 1)).collect();
    let h = horner(b, z, &series);
    let two_s = b.mul(two, s);
    let ln_m = b.mul(two_s, h);
    let inv_ln2 = b.f64(std::f64::consts::LOG2_E);
    let log2_m = b.mul(ln_m, inv_ln2);
    b.add(e, log2_m)
}

/// `2^p` for `p` in `[-1000, 1000]` (callers clamp): `2^k` from the exponent
/// field times a degree-13 Taylor polynomial of `exp(r ln 2)`, `r = p - k`.
pub fn exp2(b: &mut Builder, p: V) -> V {
    let k = b.round_even(p);
    let r = b.sub(p, k);
    let mut coeffs = Vec::new();
    let mut term = 1.0f64;
    for i in 0..14 {
        coeffs.push(term);
        term *= std::f64::consts::LN_2 / f64::from(i + 1);
    }
    let poly = horner(b, r, &coeffs);
    let ki = b.convert(k, Ty::I32);
    let bias = b.i32(1023);
    let biased = b.add(ki, bias);
    let biased = b.convert(biased, Ty::U64);
    let bits = b.shl_by(biased, 52);
    let scale = b.bitcast(bits, Ty::F64);
    b.mul(poly, scale)
}
