//! Target-neutral complex arithmetic, elementary math, and rounding over `(f64, f64)`.
//!
//! Ownership: this module defines the reference semantics for scalar `complex<T>` operations
//! parameterized by the component [`FloatFormat`]. Both the MIR interpreter and the Cranelift
//! host runtime (`runtime/clif/src/complex.rs`) follow these exact formulas so host
//! backends agree bit-for-bit across `f16`, `bf16`, `f32`, `f64`, and signed IEEE `float[E, M]`.
//!
//! Invariants:
//! - Every operation evaluates in `f64` and rounds its result component(s) once into `format`.
//! - Division uses guarded Baudin–Smith scaling and exponent-separated fallback to avoid spurious `c² + d²` overflow/underflow.
//! - `sqrt` computes the principal branch (`re >= 0`, preserving the sign of `im`) via `hypot`.
//! - `ln` computes the principal branch with argument in `(-π, π]`.
//! - `approx_eq` measures complex Euclidean distance `|a - b| <= max(rel * max(|a|, |b|), abs)`.

use crate::FloatFormat;

/// Round both components of a complex pair into `format`.
#[must_use]
pub fn round_pair(re: f64, im: f64, format: FloatFormat) -> (f64, f64) {
    (format.round_f64(re), format.round_f64(im))
}

/// Complex addition `(a.re + b.re, a.im + b.im)` rounded to `format`.
#[must_use]
pub fn add(a: (f64, f64), b: (f64, f64), format: FloatFormat) -> (f64, f64) {
    round_pair(a.0 + b.0, a.1 + b.1, format)
}

/// Complex subtraction `(a.re - b.re, a.im - b.im)` rounded to `format`.
#[must_use]
pub fn sub(a: (f64, f64), b: (f64, f64), format: FloatFormat) -> (f64, f64) {
    round_pair(a.0 - b.0, a.1 - b.1, format)
}

/// Complex negation `(-a.re, -a.im)` rounded to `format`.
#[must_use]
pub fn neg(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    round_pair(-a.0, -a.1, format)
}

/// Complex conjugate `(a.re, -a.im)` rounded to `format`.
#[must_use]
pub fn conj(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    round_pair(a.0, -a.1, format)
}

/// Represent `x * y` as `(mantissa, exp)` without intermediate overflow or underflow,
/// assuming both operands are finite.
fn scaled_mul_term(x: f64, y: f64) -> (f64, i32) {
    if x == 0.0 || y == 0.0 {
        (x * y, 0)
    } else {
        let ex = binary_exp(x.abs());
        let ey = binary_exp(y.abs());
        (scale_pow2(x, -ex) * scale_pow2(y, -ey), ex + ey)
    }
}

/// Scale a finite pair `(x, y)` so `max(|x|, |y|) < 2.0`, preventing intermediate overflow
/// when combining it with unit-direction signs for infinite operands.
fn normalize_finite_pair(x: f64, y: f64) -> (f64, f64) {
    let m = x.abs().max(y.abs());
    if m == 0.0 {
        (x, y)
    } else {
        let e = binary_exp(m);
        (scale_pow2(x, -e), scale_pow2(y, -e))
    }
}

/// Complex multiplication `(a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re)` rounded to `format`.
///
/// Scales finite product terms independently before combining so extreme cancellations like
/// `(1e308 + 1e308i) * (2 + 2i)` yield `(0.0, +∞)` rather than `(NaN, +∞)`, and handles
/// infinite operands explicitly without turning `∞ * 0` zero-components into spurious `NaN`s.
#[must_use]
pub fn mul(a: (f64, f64), b: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (ar, ai) = a;
    let (br, bi) = b;
    let (re, im) = if ar.is_finite() && ai.is_finite() && br.is_finite() && bi.is_finite() {
        let re = combine_scaled(scaled_mul_term(ar, br), scaled_mul_term(-ai, bi));
        let im = combine_scaled(scaled_mul_term(ar, bi), scaled_mul_term(ai, br));
        (re, im)
    } else if ar.is_nan()
        || ai.is_nan()
        || br.is_nan()
        || bi.is_nan()
        || (ar == 0.0 && ai == 0.0)
        || (br == 0.0 && bi == 0.0)
    {
        (f64::NAN, f64::NAN)
    } else {
        let a_inf = ar.is_infinite() || ai.is_infinite();
        let b_inf = br.is_infinite() || bi.is_infinite();
        let (a0, a1) = if a_inf {
            (
                if ar.is_infinite() {
                    1.0_f64.copysign(ar)
                } else {
                    0.0_f64.copysign(ar)
                },
                if ai.is_infinite() {
                    1.0_f64.copysign(ai)
                } else {
                    0.0_f64.copysign(ai)
                },
            )
        } else {
            normalize_finite_pair(ar, ai)
        };
        let (b0, b1) = if b_inf {
            (
                if br.is_infinite() {
                    1.0_f64.copysign(br)
                } else {
                    0.0_f64.copysign(br)
                },
                if bi.is_infinite() {
                    1.0_f64.copysign(bi)
                } else {
                    0.0_f64.copysign(bi)
                },
            )
        } else {
            normalize_finite_pair(br, bi)
        };
        let re_dir = a0 * b0 - a1 * b1;
        let im_dir = a0 * b1 + a1 * b0;
        let out_re = if re_dir == 0.0 {
            0.0_f64.copysign(re_dir)
        } else {
            f64::INFINITY.copysign(re_dir)
        };
        let out_im = if im_dir == 0.0 {
            0.0_f64.copysign(im_dir)
        } else {
            f64::INFINITY.copysign(im_dir)
        };
        (out_re, out_im)
    };
    round_pair(re, im, format)
}

/// Extract the unbiased IEEE binary64 exponent of a positive finite value.
fn binary_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    if raw_exp == 0 {
        // Subnormal: normalize by 2^64 before reading the biased exponent.
        let norm = x * f64::from_bits((1023 + 64) << 52);
        let norm_exp = ((norm.to_bits() >> 52) & 0x7FF) as i32;
        norm_exp - 1023 - 64
    } else {
        raw_exp - 1023
    }
}

/// Exact power-of-2 scaling `x * 2^exp` with no intermediate rounding for normal results.
fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    const P512: f64 = f64::from_bits((1023 + 512) << 52);
    const N512: f64 = f64::from_bits((1023 - 512) << 52);
    while exp > 512 {
        x *= P512;
        exp -= 512;
    }
    while exp < -512 {
        x *= N512;
        exp += 512;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "exp is bounded to -512..=512 so (1023 + exp) is in 511..=1535"
    )]
    let factor = f64::from_bits(((1023 + exp) as u64) << 52);
    x * factor
}

/// Represent `(x / denom) * 2^shift` as `(mantissa, exp)` without intermediate overflow or
/// underflow, assuming `x` is finite and `denom` is in `[1.0, 4.0)`.
fn scaled_div_term(x: f64, denom: f64, shift: i32) -> (f64, i32) {
    if x == 0.0 {
        (x / denom, 0)
    } else {
        let ex = binary_exp(x.abs());
        (scale_pow2(x, -ex) / denom, ex + shift)
    }
}

/// Represent `((x * ratio_m * 2^ratio_e) / denom) * 2^shift` as `(mantissa, exp)` without
/// intermediate overflow or underflow, assuming `x` is finite, `ratio_m` is `0.0` or in
/// `(0.5, 2.0)`, and `denom` is in `[1.0, 4.0)`.
fn scaled_ratio_div_term(x: f64, ratio_m: f64, ratio_e: i32, denom: f64, shift: i32) -> (f64, i32) {
    if x == 0.0 || ratio_m == 0.0 {
        ((x * ratio_m) / denom, 0)
    } else {
        let ex = binary_exp(x.abs());
        let m = (scale_pow2(x, -ex) * ratio_m) / denom;
        (m, ex + ratio_e + shift)
    }
}

/// Normalize `(minor / major)` as `(ratio_m, ratio_e)` and compute `major_s * (1 + ratio^2)`
/// without underflowing `minor` when `|minor| << |major|`.
fn scaled_denominator(major: f64, minor: f64) -> (i32, f64, f64, i32) {
    let eb = binary_exp(major.abs());
    let major_s = scale_pow2(major, -eb);
    if minor == 0.0 {
        return (eb, major_s, 0.0, 0);
    }
    let e_minor = binary_exp(minor.abs());
    let minor_u = scale_pow2(minor, -e_minor);
    let ratio_m = minor_u / major_s;
    let ratio_e = e_minor - eb;
    let denom = if ratio_e < -30 {
        major_s
    } else {
        let ratio = scale_pow2(ratio_m, ratio_e);
        major_s + scale_pow2(minor, -eb) * ratio
    };
    (eb, denom, ratio_m, ratio_e)
}

/// Extreme-range scaled Smith evaluation (Baudin–Smith); retain the exponent-separated
/// path when normalizing a pair or forming a ratio product would lose information.
fn robust_div_extreme(ar: f64, ai: f64, br: f64, bi: f64) -> Option<(f64, f64)> {
    let n = ar.abs().max(ai.abs());
    let d = br.abs().max(bi.abs());
    if n == 0.0
        || (n >= 2.0_f64.powi(-900)
            && n < 2.0_f64.powi(900)
            && d >= 2.0_f64.powi(-900)
            && d < 2.0_f64.powi(900))
    {
        return None;
    }
    let en = binary_exp(n);
    let (a, b) = (scale_pow2(ar, -en), scale_pow2(ai, -en));
    // A subnormal scaled component may have lost significant bits.
    if (ar != 0.0 && !a.is_normal()) || (ai != 0.0 && !b.is_normal()) {
        return None;
    }
    let real_major = br.abs() >= bi.abs();
    let (major, minor) = if real_major { (br, bi) } else { (bi, br) };
    let (ed, denom, rm, re) = scaled_denominator(major, minor);
    let r = scale_pow2(rm, re);
    if minor != 0.0 && !r.is_normal() {
        return None;
    }
    let (x, y) = if real_major {
        (b * r, a * r)
    } else {
        (a * r, b * r)
    };
    if (b != 0.0 && r != 0.0 && !(b * r).is_normal())
        || (a != 0.0 && r != 0.0 && !(a * r).is_normal())
    {
        return None;
    }
    let (nr, ni) = if real_major {
        (a + x, b - y)
    } else {
        (x + b, y - a)
    };
    let (qr, qi) = (nr / denom, ni / denom);
    // Do not discard a tiny intermediate before a subsequent up-scaling.
    if en > ed && ((nr != 0.0 && !qr.is_normal()) || (ni != 0.0 && !qi.is_normal())) {
        return None;
    }
    Some((scale_pow2(qr, en - ed), scale_pow2(qi, en - ed)))
}

/// Combine `m1 * 2^e1 + m2 * 2^e2` without premature overflow, underflow, or `∞ - ∞` cancellation.
fn combine_scaled(t1: (f64, i32), t2: (f64, i32)) -> f64 {
    let (m1, e1) = t1;
    let (m2, e2) = t2;
    if m1 == 0.0 && m2 == 0.0 {
        return m1 + m2;
    }
    if m1 == 0.0 {
        return scale_pow2(m2, e2);
    }
    if m2 == 0.0 {
        return scale_pow2(m1, e1);
    }
    let (big_m, big_e, small_m, small_e) = if e1 >= e2 {
        (m1, e1, m2, e2)
    } else {
        (m2, e2, m1, e1)
    };
    let diff = big_e - small_e;
    if diff > 60 {
        scale_pow2(big_m, big_e)
    } else {
        scale_pow2(big_m + scale_pow2(small_m, -diff), big_e)
    }
}

/// Overflow- and underflow-safe complex division using guarded Baudin–Smith scaling and exponent-separated fallback,
/// rounded to `format`.
#[must_use]
pub fn div(a: (f64, f64), b: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (ar, ai) = a;
    let (br, bi) = b;
    let (re, im) = if br == 0.0 && bi == 0.0 {
        (ar / br, ai / br)
    } else if ar.is_finite() && ai.is_finite() && br.is_finite() && bi.is_finite() {
        if let Some(result) = robust_div_extreme(ar, ai, br, bi) {
            result
        } else if br.abs() >= bi.abs() {
            let (eb, denom, ratio_m, ratio_e) = scaled_denominator(br, bi);
            let shift = -eb;
            let re = combine_scaled(
                scaled_div_term(ar, denom, shift),
                scaled_ratio_div_term(ai, ratio_m, ratio_e, denom, shift),
            );
            let im = combine_scaled(
                scaled_div_term(ai, denom, shift),
                scaled_ratio_div_term(-ar, ratio_m, ratio_e, denom, shift),
            );
            (re, im)
        } else {
            let (eb, denom, ratio_m, ratio_e) = scaled_denominator(bi, br);
            let shift = -eb;
            let re = combine_scaled(
                scaled_ratio_div_term(ar, ratio_m, ratio_e, denom, shift),
                scaled_div_term(ai, denom, shift),
            );
            let im = combine_scaled(
                scaled_ratio_div_term(ai, ratio_m, ratio_e, denom, shift),
                scaled_div_term(-ar, denom, shift),
            );
            (re, im)
        }
    } else if (br.is_infinite() || bi.is_infinite()) && ar.is_finite() && ai.is_finite() {
        let (ar_s, ai_s) = normalize_finite_pair(ar, ai);
        let cr = if br.is_infinite() {
            1.0_f64.copysign(br)
        } else {
            0.0_f64.copysign(br)
        };
        let ci = if bi.is_infinite() {
            1.0_f64.copysign(bi)
        } else {
            0.0_f64.copysign(bi)
        };
        (0.0 * (ar_s * cr + ai_s * ci), 0.0 * (ai_s * cr - ar_s * ci))
    } else if (ar.is_infinite() || ai.is_infinite()) && br.is_finite() && bi.is_finite() {
        let (br_s, bi_s) = normalize_finite_pair(br, bi);
        let ar_s = if ar.is_infinite() {
            1.0_f64.copysign(ar)
        } else {
            0.0_f64.copysign(ar)
        };
        let ai_s = if ai.is_infinite() {
            1.0_f64.copysign(ai)
        } else {
            0.0_f64.copysign(ai)
        };
        let re_dir = ar_s * br_s + ai_s * bi_s;
        let im_dir = ai_s * br_s - ar_s * bi_s;
        let out_re = if re_dir == 0.0 {
            0.0_f64.copysign(re_dir)
        } else {
            f64::INFINITY.copysign(re_dir)
        };
        let out_im = if im_dir == 0.0 {
            0.0_f64.copysign(im_dir)
        } else {
            f64::INFINITY.copysign(im_dir)
        };
        (out_re, out_im)
    } else {
        (f64::NAN, f64::NAN)
    };
    round_pair(re, im, format)
}

/// Complex modulus `hypot(re, im)` rounded to `format`.
#[must_use]
pub fn abs(a: (f64, f64), format: FloatFormat) -> f64 {
    format.round_f64(a.0.hypot(a.1))
}

/// Multiply a trigonometric factor by a hyperbolic factor without turning `0.0 * ±∞` into `NaN`.
fn mul_trig_hyp(trig: f64, hyp: f64) -> f64 {
    if trig == 0.0 && hyp.is_infinite() {
        0.0_f64.copysign(trig * hyp.signum())
    } else {
        trig * hyp
    }
}

/// Multiply a trigonometric factor by `exp(x) * 2^exp_bias` without premature overflow or `0 * ∞`.
///
/// For `x > 709.0`, splits `exp(x)` into three sub-overflow factors `(x / 3.0).exp()` and
/// combines their binary exponents with `trig`'s own exponent so extreme pairs like
/// `1e-300 * 0.5 * exp(720)` evaluate finitely to full precision.
fn mul_trig_exp_scaled(trig: f64, x: f64, exp_bias: i32) -> f64 {
    if trig.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if trig == 0.0 {
        return 0.0_f64.copysign(trig);
    }
    if x == f64::NEG_INFINITY {
        return 0.0_f64.copysign(trig);
    }
    if !x.is_finite() || x > 1500.0 {
        return f64::INFINITY.copysign(trig);
    }
    if x <= 709.0 {
        let factor = scale_pow2(x.exp(), exp_bias);
        return trig * factor;
    }
    let et = binary_exp(trig.abs());
    let t_u = scale_pow2(trig, -et);
    let h = (x / 3.0).exp();
    let eh = binary_exp(h);
    let h_u = scale_pow2(h, -eh);
    scale_pow2(t_u * h_u * h_u * h_u, et + 3 * eh + exp_bias)
}

/// Multiply a trigonometric factor by `cosh(y)` without premature hyperbolic overflow or `0 * ∞`.
fn mul_trig_cosh(trig: f64, y: f64) -> f64 {
    if y.is_finite() && y.abs() > 709.0 {
        mul_trig_exp_scaled(trig, y.abs(), -1)
    } else {
        mul_trig_hyp(trig, y.cosh())
    }
}

/// Multiply a trigonometric factor by `sinh(y)` without premature hyperbolic overflow or `0 * ∞`.
fn mul_trig_sinh(trig: f64, y: f64) -> f64 {
    if y.is_finite() && y.abs() > 709.0 {
        let signed_trig = if y.is_sign_negative() { -trig } else { trig };
        mul_trig_exp_scaled(signed_trig, y.abs(), -1)
    } else {
        mul_trig_hyp(trig, y.sinh())
    }
}

/// Complex exponential `exp(re) * (cos(im) + i*sin(im))` rounded to `format`.
///
/// Handles signed-zero imaginary parts and large positive/negative real parts explicitly
/// so `exp(1000 + 0i)` yields `(+∞, 0.0)` rather than `(+∞, NaN)`.
#[must_use]
pub fn exp(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (re, im) = a;
    let (out_re, out_im) = if re.is_nan() {
        if im == 0.0 {
            (f64::NAN, im)
        } else {
            (f64::NAN, f64::NAN)
        }
    } else if im == 0.0 {
        (re.exp(), im)
    } else if re == f64::NEG_INFINITY {
        if im.is_finite() {
            let (s, c) = im.sin_cos();
            (0.0_f64.copysign(c), 0.0_f64.copysign(s))
        } else {
            (0.0, 0.0)
        }
    } else if !im.is_finite() {
        if re == f64::INFINITY {
            (f64::INFINITY, f64::NAN)
        } else {
            (f64::NAN, f64::NAN)
        }
    } else {
        let (s, c) = im.sin_cos();
        (mul_trig_exp_scaled(c, re, 0), mul_trig_exp_scaled(s, re, 0))
    };
    round_pair(out_re, out_im, format)
}

/// Principal complex natural logarithm `(ln(|z|), atan2(im, re))` rounded to `format`.
///
/// Prescales finite nonzero inputs by a power of 2 before `hypot` so extreme finite values
/// like `(1.7e308, 1.7e308)` or subnormals compute finite `ln(|z|)` without overflow/underflow.
#[must_use]
pub fn ln(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (re, im) = a;
    let (out_re, out_im) = if re.is_nan() || im.is_nan() {
        (f64::NAN, f64::NAN)
    } else if re.is_infinite() || im.is_infinite() {
        (f64::INFINITY, im.atan2(re))
    } else if re == 0.0 && im == 0.0 {
        (f64::NEG_INFINITY, im.atan2(re))
    } else {
        let max_mag = re.abs().max(im.abs());
        let e = binary_exp(max_mag);
        let re_s = scale_pow2(re, -e);
        let im_s = scale_pow2(im, -e);
        let log_mag = re_s.hypot(im_s).ln() + f64::from(e) * std::f64::consts::LN_2;
        (log_mag, im.atan2(re))
    };
    round_pair(out_re, out_im, format)
}

/// Principal complex square root (`re >= 0`, `sign(im_out) == sign(im)`) rounded to `format`.
#[must_use]
pub fn sqrt(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (re, im) = a;
    let (out_re, out_im) = if re == 0.0 && im == 0.0 {
        (0.0, im)
    } else if re.is_nan() || im.is_nan() {
        (f64::NAN, f64::NAN)
    } else if im.is_infinite() {
        (f64::INFINITY, im)
    } else if re.is_infinite() {
        if re > 0.0 {
            (
                f64::INFINITY,
                if im.is_sign_negative() { -0.0 } else { 0.0 },
            )
        } else {
            (
                0.0,
                if im.is_sign_negative() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
            )
        }
    } else {
        let max_mag = re.abs().max(im.abs());
        let half_exp = binary_exp(max_mag) / 2;
        let re_s = scale_pow2(re, -2 * half_exp);
        let im_s = scale_pow2(im, -2 * half_exp);
        let radius = re_s.hypot(im_s);
        if re >= 0.0 {
            let t = (0.5 * (radius + re_s)).sqrt();
            if t == 0.0 {
                (0.0, im)
            } else {
                let out_re = scale_pow2(t, half_exp);
                let out_im = if im == 0.0 {
                    im
                } else {
                    let (m, e) = scaled_div_term(im, 2.0 * t, -half_exp);
                    scale_pow2(m, e)
                };
                (out_re, out_im)
            }
        } else {
            let t = (0.5 * (radius - re_s)).sqrt();
            let signed_t = if im.is_sign_negative() { -t } else { t };
            if t == 0.0 {
                (0.0, scale_pow2(signed_t, half_exp))
            } else {
                let out_re = if im == 0.0 {
                    0.0
                } else {
                    let (m, e) = scaled_div_term(im.abs(), 2.0 * t, -half_exp);
                    scale_pow2(m, e)
                };
                let out_im = scale_pow2(signed_t, half_exp);
                (out_re, out_im)
            }
        }
    };
    round_pair(out_re, out_im, format)
}

/// Complex sine `(sin(re)*cosh(im), cos(re)*sinh(im))` rounded to `format`.
#[must_use]
pub fn sin(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (s, c) = a.0.sin_cos();
    round_pair(mul_trig_cosh(s, a.1), mul_trig_sinh(c, a.1), format)
}

/// Complex cosine `(cos(re)*cosh(im), -sin(re)*sinh(im))` rounded to `format`.
#[must_use]
pub fn cos(a: (f64, f64), format: FloatFormat) -> (f64, f64) {
    let (s, c) = a.0.sin_cos();
    round_pair(mul_trig_cosh(c, a.1), mul_trig_sinh(-s, a.1), format)
}

/// Exact IEEE componentwise equality (`a.re == b.re && a.im == b.im`).
#[must_use]
pub fn eq(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 == b.0 && a.1 == b.1
}

/// Fuzzy complex equality `|a - b| <= max(rel * max(|a|, |b|), abs)`.
///
/// Any NaN returns `false`. Non-identical infinite values return `false` rather than
/// comparing `∞ <= ∞`.
#[must_use]
pub fn approx_eq(a: (f64, f64), b: (f64, f64), rel: f64, abs_tol: f64) -> bool {
    if a.0.is_nan() || a.1.is_nan() || b.0.is_nan() || b.1.is_nan() {
        return false;
    }
    if a.0 == b.0 && a.1 == b.1 {
        return true;
    }
    if !a.0.is_finite() || !a.1.is_finite() || !b.0.is_finite() || !b.1.is_finite() {
        return false;
    }
    let max_mag = a.0.abs().max(a.1.abs()).max(b.0.abs()).max(b.1.abs());
    let (a0, a1, b0, b1, tol) = if max_mag > 1e300 {
        (
            a.0 * 0.25,
            a.1 * 0.25,
            b.0 * 0.25,
            b.1 * 0.25,
            abs_tol * 0.25,
        )
    } else {
        (a.0, a.1, b.0, b.1, abs_tol)
    };
    let distance = (a0 - b0).hypot(a1 - b1);
    let scale = a0.hypot(a1).max(b0.hypot(b1));
    let limit = (rel * scale).max(tol);
    distance <= limit
}

#[cfg(test)]
#[path = "complex_math_test.rs"]
mod complex_math_test;
