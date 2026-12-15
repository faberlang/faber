use super::{
    abs, add, approx_eq, conj, cos, div, eq, exp, ln, mul, neg, round_pair, sin, sqrt, sub,
};
use crate::FloatFormat;

#[test]
fn basic_arithmetic_f64_and_f32() {
    let a = (3.0, 4.0);
    let b = (1.0, -2.0);
    assert_eq!(add(a, b, FloatFormat::F64), (4.0, 2.0));
    assert_eq!(sub(a, b, FloatFormat::F64), (2.0, 6.0));
    assert_eq!(neg(a, FloatFormat::F64), (-3.0, -4.0));
    assert_eq!(conj(a, FloatFormat::F64), (3.0, -4.0));
    assert_eq!(mul(a, b, FloatFormat::F64), (11.0, -2.0));
    assert_eq!(div((11.0, -2.0), b, FloatFormat::F64), (3.0, 4.0));
    assert_eq!(abs(a, FloatFormat::F64), 5.0);
    assert_eq!(abs(a, FloatFormat::F32), 5.0);
}

#[test]
fn mul_scales_products_before_cancellation() {
    // (1e308 + 1e308i) * (2 + 2i): exact real component is 0.0, not inf - inf = NaN.
    let prod = mul((1e308, 1e308), (2.0, 2.0), FloatFormat::F64);
    assert_eq!(prod.0, 0.0);
    assert_eq!(prod.1, f64::INFINITY);

    // Extreme dynamic range across components: (1e308 + 1e-308i) * (1e-308 + 1e-308i) = 1 + 1i.
    let wide = mul((1e308, 1e-308), (1e-308, 1e-308), FloatFormat::F64);
    assert!((wide.0 - 1.0).abs() < 1e-12, "got {:?}", wide);
    assert!((wide.1 - 1.0).abs() < 1e-12, "got {:?}", wide);

    // Infinite operands must preserve zero components rather than producing NaN.
    let inf_mul = mul((f64::INFINITY, 0.0), (2.0, 0.0), FloatFormat::F64);
    assert_eq!(inf_mul, (f64::INFINITY, 0.0));
    let inf_zero = mul((f64::INFINITY, 0.0), (0.0, 0.0), FloatFormat::F64);
    assert!(inf_zero.0.is_nan() && inf_zero.1.is_nan());
}

#[test]
fn smith_division_avoids_overflow() {
    let big = (1e200, 1e200);
    let q = div(big, big, FloatFormat::F64);
    assert!(approx_eq(q, (1.0, 0.0), 1e-12, 0.0));

    let tiny = (1e-200, 2e-200);
    let q_tiny = div(tiny, tiny, FloatFormat::F64);
    assert!(approx_eq(q_tiny, (1.0, 0.0), 1e-12, 0.0));

    // Extreme finite operands near f64::MAX must not overflow intermediate sums.
    let extreme = (1e308, 1e308);
    let q_extreme = div(extreme, extreme, FloatFormat::F64);
    assert!(q_extreme.0.is_finite() && q_extreme.1.is_finite());
    assert!(approx_eq(q_extreme, (1.0, 0.0), 1e-12, 0.0));

    // Subnormal finite operands must not underflow intermediate sums.
    let sub = (1e-320, 1e-320);
    let q_sub = div(sub, sub, FloatFormat::F64);
    assert!(approx_eq(q_sub, (1.0, 0.0), 1e-12, 0.0));

    // Extreme dynamic range across numerator components must not erase a representable component.
    let q_wide_re = div((1e308, 1e-308), (1e-308, 0.0), FloatFormat::F64);
    assert_eq!(q_wide_re.0, f64::INFINITY);
    assert!((q_wide_re.1 - 1.0).abs() < 1e-12, "got {:?}", q_wide_re);

    let q_wide_im = div((1e-308, 1e308), (0.0, 1e-308), FloatFormat::F64);
    assert_eq!(q_wide_im.0, f64::INFINITY);
    assert!((q_wide_im.1 + 1.0).abs() < 1e-12, "got {:?}", q_wide_im);

    // Opposite overflowing terms must cancel cleanly rather than producing NaN.
    let q_cancel = div((1e308, -1e308), (0.25, 0.25), FloatFormat::F64);
    assert_eq!(q_cancel.0, 0.0);
    assert_eq!(q_cancel.1, f64::NEG_INFINITY);

    // Extreme dynamic range across denominator components must preserve small contribution.
    let q_denom_re = div((1e308, 0.0), (1e100, 1e-300), FloatFormat::F64);
    assert!(
        (q_denom_re.0 - 1e208).abs() / 1e208 < 1e-12,
        "got {:?}",
        q_denom_re
    );
    assert!(
        (q_denom_re.1 + 1e-192).abs() / 1e-192 < 1e-12,
        "got {:?}",
        q_denom_re
    );

    let q_denom_im = div((1e308, 0.0), (1e-300, 1e100), FloatFormat::F64);
    assert!(
        (q_denom_im.0 - 1e-192).abs() / 1e-192 < 1e-12,
        "got {:?}",
        q_denom_im
    );
    assert!(
        (q_denom_im.1 + 1e208).abs() / 1e208 < 1e-12,
        "got {:?}",
        q_denom_im
    );

    // Finite / infinite must produce zero components, not NaN (even for 1e308 / (inf + inf*i)).
    let q_fin_inf = div((1.0, 1.0), (f64::INFINITY, 0.0), FloatFormat::F64);
    assert_eq!(q_fin_inf, (0.0, 0.0));
    let q_fin_inf2 = div((1.0, 1.0), (f64::INFINITY, f64::INFINITY), FloatFormat::F64);
    assert_eq!(q_fin_inf2, (0.0, 0.0));
    let q_huge_inf = div(
        (1e308, 1e308),
        (f64::INFINITY, f64::INFINITY),
        FloatFormat::F64,
    );
    assert_eq!(q_huge_inf, (0.0, 0.0));

    // Infinite / finite nonzero must produce infinite component without spurious NaN.
    let q_inf_fin = div((f64::INFINITY, 0.0), (2.0, 0.0), FloatFormat::F64);
    assert_eq!(q_inf_fin, (f64::INFINITY, 0.0));
    let q_inf_im = div((f64::INFINITY, 0.0), (0.0, 2.0), FloatFormat::F64);
    assert_eq!(q_inf_im, (0.0, f64::NEG_INFINITY));

    // Infinite / infinite is indeterminate NaN.
    let q_inf_inf = div((f64::INFINITY, 0.0), (f64::INFINITY, 0.0), FloatFormat::F64);
    assert!(q_inf_inf.0.is_nan() && q_inf_inf.1.is_nan());
}

#[test]
fn sqrt_extreme_finite_and_infinite_values() {
    let s = sqrt((1e308, 1e308), FloatFormat::F64);
    assert!(s.0.is_finite() && s.1.is_finite());
    assert!(approx_eq(
        mul(s, s, FloatFormat::F64),
        (1e308, 1e308),
        1e-12,
        0.0
    ));

    let s_neg = sqrt((-1e308, 1e308), FloatFormat::F64);
    assert!(s_neg.0.is_finite() && s_neg.1.is_finite());
    assert!(approx_eq(
        mul(s_neg, s_neg, FloatFormat::F64),
        (-1e308, 1e308),
        1e-12,
        0.0
    ));

    // Extreme dynamic range must preserve representable small component (~5e-255).
    let s_wide = sqrt((1e308, 1e-100), FloatFormat::F64);
    assert!((s_wide.0 - 1e154).abs() / 1e154 < 1e-12, "got {:?}", s_wide);
    assert!(
        (s_wide.1 - 5e-255).abs() / 5e-255 < 1e-12,
        "got {:?}",
        s_wide
    );

    let s_wide_neg = sqrt((-1e308, 1e-100), FloatFormat::F64);
    assert!(
        (s_wide_neg.0 - 5e-255).abs() / 5e-255 < 1e-12,
        "got {:?}",
        s_wide_neg
    );
    assert!(
        (s_wide_neg.1 - 1e154).abs() / 1e154 < 1e-12,
        "got {:?}",
        s_wide_neg
    );

    // Subnormal inputs must not underflow.
    let s_sub = sqrt((1e-320, 1e-320), FloatFormat::F64);
    assert!(s_sub.0 > 0.0 && s_sub.1 > 0.0);
}

#[test]
fn elementary_identities_and_branch_cuts() {
    let pi = std::f64::consts::PI;
    // Euler's identity: exp(i * pi) = -1 + 0i
    let e_ipi = exp((0.0, pi), FloatFormat::F64);
    assert!((e_ipi.0 + 1.0).abs() < 1e-15);
    assert!(e_ipi.1.abs() < 1e-15);

    // ln(-1 + 0i) = 0 + pi*i
    let ln_neg1 = ln((-1.0, 0.0), FloatFormat::F64);
    assert!(ln_neg1.0.abs() < 1e-15);
    assert!((ln_neg1.1 - pi).abs() < 1e-15);

    // sqrt(3 + 4i) = 2 + i
    assert_eq!(sqrt((3.0, 4.0), FloatFormat::F64), (2.0, 1.0));
    // sqrt(-4 + 0i) = 0 + 2i, sqrt(-4 - 0i) = 0 - 2i
    assert_eq!(sqrt((-4.0, 0.0), FloatFormat::F64), (0.0, 2.0));
    assert_eq!(sqrt((-4.0, -0.0), FloatFormat::F64), (0.0, -2.0));

    // sin^2(z) + cos^2(z) == 1
    let z = (0.7, -1.2);
    let s = sin(z, FloatFormat::F64);
    let c = cos(z, FloatFormat::F64);
    let sum = add(
        mul(s, s, FloatFormat::F64),
        mul(c, c, FloatFormat::F64),
        FloatFormat::F64,
    );
    assert!(approx_eq(sum, (1.0, 0.0), 1e-12, 0.0));
}

#[test]
fn param_float_e4m3_rounding() {
    let e4m3 = FloatFormat::new(true, 4, 3).expect("valid e4m3");
    let rounded = round_pair(1.1, -2.3, e4m3);
    assert_eq!(rounded, (1.125, -2.25));
    let sum = add((1.0, 0.5), (0.1, 0.1), e4m3);
    assert_eq!(sum, (1.125, 0.625));
}

#[test]
fn equality_and_approx_eq() {
    assert!(eq((0.0, -0.0), (-0.0, 0.0)));
    assert!(!eq((f64::NAN, 0.0), (f64::NAN, 0.0)));
    assert!(approx_eq((1.0, 2.0), (1.0 + 1e-10, 2.0 - 1e-10), 1e-9, 0.0));
    assert!(!approx_eq((1.0, 2.0), (1.01, 2.0), 1e-9, 0.0));
    assert!(!approx_eq((f64::NAN, 0.0), (1.0, 0.0), 1e-9, 0.0));
    // Non-identical infinities must never compare approximately equal.
    assert!(!approx_eq((f64::INFINITY, 0.0), (1.0, 0.0), 1e-9, 0.0));
    assert!(!approx_eq(
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0),
        1e-9,
        0.0
    ));
    assert!(!approx_eq(
        (f64::INFINITY, 1.0),
        (f64::INFINITY, 2.0),
        1e-9,
        0.0
    ));
    assert!(approx_eq(
        (f64::INFINITY, 0.0),
        (f64::INFINITY, 0.0),
        1e-9,
        0.0
    ));
    // Opposite extreme finite values must not overflow distance to infinity.
    assert!(!approx_eq((1e308, 0.0), (-1e308, 0.0), 1e-9, 0.0));
}

#[test]
fn ln_extreme_finite_and_subnormal_values() {
    let pi = std::f64::consts::PI;
    let big = ln((1.7e308, 1.7e308), FloatFormat::F64);
    assert!(
        big.0.is_finite(),
        "ln(1.7e308 + 1.7e308i).re must be finite, got {}",
        big.0
    );
    let expected_re = 1.7e308_f64.ln() + std::f64::consts::SQRT_2.ln();
    assert!((big.0 - expected_re).abs() < 1e-11);
    assert!((big.1 - pi / 4.0).abs() < 1e-15);

    let sub = ln((1e-320, 1e-320), FloatFormat::F64);
    assert!(
        sub.0.is_finite(),
        "ln(1e-320 + 1e-320i).re must be finite, got {}",
        sub.0
    );
    assert!((sub.1 - pi / 4.0).abs() < 1e-15);

    let zero = ln((0.0, 0.0), FloatFormat::F64);
    assert_eq!(zero, (f64::NEG_INFINITY, 0.0));

    let inf = ln((f64::INFINITY, 0.0), FloatFormat::F64);
    assert_eq!(inf, (f64::INFINITY, 0.0));
}

#[test]
fn exp_and_trig_overflow_and_zero_components() {
    // exp(1000 + 0i) = (+inf, +0.0), never (+inf, NaN)
    let pos_zero = exp((1000.0, 0.0), FloatFormat::F64);
    assert_eq!(pos_zero.0, f64::INFINITY);
    assert_eq!(pos_zero.1, 0.0);
    assert!(pos_zero.1.is_sign_positive());

    let neg_zero = exp((1000.0, -0.0), FloatFormat::F64);
    assert_eq!(neg_zero.0, f64::INFINITY);
    assert_eq!(neg_zero.1, 0.0);
    assert!(neg_zero.1.is_sign_negative());

    // exp(-inf + 1i) = (0, 0)
    let neg_inf = exp((f64::NEG_INFINITY, 1.0), FloatFormat::F64);
    assert_eq!(neg_inf, (0.0, 0.0));

    // exp(710 + (pi/2)i): exp(710) overflows f64, yet cos(pi/2)*exp(710) stays finite.
    let half_pi = exp((710.0, std::f64::consts::FRAC_PI_2), FloatFormat::F64);
    assert!(half_pi.0.is_finite());
    assert_eq!(half_pi.1, f64::INFINITY);

    // sin(0 + 1000i) = (0.0, +inf), never (NaN, +inf)
    let s = sin((0.0, 1000.0), FloatFormat::F64);
    assert_eq!(s.0, 0.0);
    assert_eq!(s.1, f64::INFINITY);

    // cos(0 + 1000i) = (+inf, -0.0), never (+inf, NaN)
    let c = cos((0.0, 1000.0), FloatFormat::F64);
    assert_eq!(c.0, f64::INFINITY);
    assert_eq!(c.1, 0.0);

    // sin(1e-300 + 720i): cosh(720) overflows f64, yet sin(1e-300)*cosh(720) is finite (~2.47e12).
    let s_prescaled = sin((1e-300, 720.0), FloatFormat::F64);
    assert!(s_prescaled.0.is_finite() && s_prescaled.0 > 0.0);
    let expected_s = 0.5 * (240.0_f64.exp().powi(3) * 1e-300);
    // Use log check: ln(out_re) ≈ 720 - ln(2) + ln(1e-300)
    let expected_ln = 720.0 - std::f64::consts::LN_2 + 1e-300_f64.ln();
    assert!(
        (s_prescaled.0.ln() - expected_ln).abs() < 1e-12,
        "got {:?} (expected exp({expected_ln}), rough={expected_s})",
        s_prescaled
    );
    assert_eq!(s_prescaled.1, f64::INFINITY);

    let c_prescaled = cos((1e-300, 720.0), FloatFormat::F64);
    assert_eq!(c_prescaled.0, f64::INFINITY);
    assert!(c_prescaled.1.is_finite() && c_prescaled.1 < 0.0);
    assert!(((-c_prescaled.1).ln() - expected_ln).abs() < 1e-12);
}

#[test]
fn division_extreme_cancellation_both_denominator_branches() {
    smith_division_avoids_overflow();
    // The pre-existing exponent-separated evaluation remains the bitwise baseline
    // for ordinary operands, including the final narrowed-format rounding.
    for (a, b) in [((3.25, -7.5), (1.5, 0.75)), ((-2.25, 4.125), (0.5, -3.0))] {
        let (major, minor, real_major) = if (b.0 as f64).abs() >= (b.1 as f64).abs() {
            (b.0, b.1, true)
        } else {
            (b.1, b.0, false)
        };
        let (e, d, r, re) = super::scaled_denominator(major, minor);
        let direct = |x| super::scaled_div_term(x, d, -e);
        let ratio = |x| super::scaled_ratio_div_term(x, r, re, d, -e);
        let old = if real_major {
            (
                super::combine_scaled(direct(a.0), ratio(a.1)),
                super::combine_scaled(direct(a.1), ratio(-a.0)),
            )
        } else {
            (
                super::combine_scaled(ratio(a.0), direct(a.1)),
                super::combine_scaled(ratio(a.1), direct(-a.0)),
            )
        };
        for format in [
            FloatFormat::F64,
            FloatFormat::F32,
            FloatFormat::F16,
            FloatFormat::BF16,
        ] {
            let got = div(a, b, format);
            assert_eq!(got.0.to_bits(), format.round_f64(old.0).to_bits());
            assert_eq!(got.1.to_bits(), format.round_f64(old.1).to_bits());
        }
    }
    let s = 2.0_f64.powi(1022);
    let u = 2.0_f64.powi(-52);
    let a = (1.25 + 3.0 * u) * s;
    let b = -2.0 * (1.25 + 2.0 * u) * s;
    let expected = 2.0_f64.powi(970) / 1.25;
    assert_eq!(
        div((a, b), (1.0, 0.5), FloatFormat::F64).0.to_bits(),
        expected.to_bits()
    );
    assert_eq!(
        div((b, a), (0.5, 1.0), FloatFormat::F64).0.to_bits(),
        expected.to_bits()
    );
}
