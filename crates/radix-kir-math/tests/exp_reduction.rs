//! The first step of the `exp` reduction, `x - k * ln2_hi`, is exact.
//!
//! `ln2_hi` is the `f32` nearest `ln 2`; the fused step computes `x - k * hi`
//! with one rounding, and the claim in `f32::exp` is that the exact value is
//! already an `f32`, so nothing rounds. `f64` holds the exact value (a 24-bit
//! `x` and a 32-bit product), so the fused result must equal it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "numerical test code moves bit patterns and compares floats exactly on purpose"
)]

#[test]
fn the_first_reduction_step_is_exact() {
    let hi = std::f32::consts::LN_2;
    let log2e = std::f32::consts::LOG2_E;
    let stride = 0x0000_0101_u32; // visits every exponent and many mantissas
    let mut checked = 0u64;
    let mut bits = 0u32;
    while bits < 0x7fff_ffff {
        let x = f32::from_bits(bits);
        for x in [x, -x] {
            if (-104.0..=89.0).contains(&x) {
                let k = (x * log2e).round_ties_even();
                let fused = (-k).mul_add(hi, x);
                let exact = f64::from(x) - f64::from(k) * f64::from(hi);
                assert_eq!(f64::from(fused), exact, "x = {x:e}, k = {k}");
                checked += 1;
            }
        }
        bits += stride;
    }
    assert!(checked > 1_000_000, "{checked}");
}
