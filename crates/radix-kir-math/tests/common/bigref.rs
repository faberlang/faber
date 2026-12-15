//! A 256-bit fixed-point reference for the `f64` functions: slow, plain and
//! correct to far more than `f64` carries, so an error in ulps is measured
//! against the true value rather than against another `f64` library.

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Fractional bits of every fixed-point value.
const P: usize = 256;

/// A value `num / 2^P * 2^exp`.
#[derive(Clone)]
pub struct Value {
    num: BigInt,
    exp: i64,
}

fn one() -> BigInt {
    BigInt::one() << P
}

fn mul(a: &BigInt, b: &BigInt) -> BigInt {
    (a * b) >> P
}

fn div(a: &BigInt, b: &BigInt) -> BigInt {
    (a << P) / b
}

/// `x` exactly (or to 2^-256 for a value below 2^-200) as fixed point.
fn fixed_of(x: f64) -> BigInt {
    assert!(x.is_finite());
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 { -1 } else { 1 };
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = (bits & 0x000f_ffff_ffff_ffff) as i64;
    let (mantissa, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), biased - 1075)
    };
    // mantissa * 2^exponent * 2^P
    let shift = exponent + P as i64;
    let value = if shift >= 0 {
        BigInt::from(mantissa) << shift as usize
    } else {
        BigInt::from(mantissa) >> (-shift) as usize
    };
    value * sign
}

/// `ln 2` as fixed point, computed once.
fn ln2() -> BigInt {
    static LN2: std::sync::OnceLock<BigInt> = std::sync::OnceLock::new();
    LN2.get_or_init(compute_ln2).clone()
}

/// `2 atanh(1/3)`.
fn compute_ln2() -> BigInt {
    let mut total = BigInt::zero();
    let mut term: BigInt = one() / BigInt::from(3);
    let mut k = 0u32;
    while !term.is_zero() {
        total += &term / BigInt::from(2 * k + 1);
        term /= BigInt::from(9);
        k += 1;
    }
    total * 2
}

/// `exp(x)` for fixed-point `x`: `2^k exp(r)`.
fn exp_fixed(x: &BigInt) -> Value {
    let l = ln2();
    // k = round(x / ln 2)
    let quotient = div(x, &l);
    let half = one() >> 1;
    let k_fixed: BigInt = &quotient + &half;
    let k_big: BigInt = k_fixed >> P;
    let k: i64 = k_big.to_i64().expect("a small exponent");
    let r = x - &l * BigInt::from(k);
    let mut term = one();
    let mut sum = one();
    for n in 1..90 {
        term = mul(&term, &r) / BigInt::from(n);
        sum += &term;
        if term.is_zero() {
            break;
        }
    }
    Value { num: sum, exp: k }
}

/// `exp(x)`.
pub fn exp(x: f64) -> Value {
    exp_fixed(&fixed_of(x))
}

/// `exp2(x)`.
pub fn exp2(x: f64) -> Value {
    exp_fixed(&mul(&fixed_of(x), &ln2()))
}

/// `ln(m)` for fixed-point `m` in `[0.7, 1.5]`: `2 atanh((m - 1) / (m + 1))`.
fn ln_near_one(m: &BigInt) -> BigInt {
    let s = div(&(m - one()), &(m + one()));
    let s2 = mul(&s, &s);
    let mut power = s.clone();
    let mut total = BigInt::zero();
    // |s| < 0.18, so s^2 < 0.033 and 64 terms pass 2^-256.
    for k in 0..64u32 {
        total += &power / BigInt::from(2 * k + 1);
        power = mul(&power, &s2);
    }
    total * 2
}

/// `x = m 2^e` with `m` in `[sqrt(1/2), sqrt(2))`, as fixed point and `e`.
fn split(x: f64) -> (BigInt, i64) {
    assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let (mantissa, mut e) = if biased == 0 {
        // Subnormal: normalise.
        let shift = fraction.leading_zeros() as i64 - 11;
        (fraction << shift, -1022 - shift)
    } else {
        (fraction | (1 << 52), biased - 1023)
    };
    // mantissa is 53 bits: m = mantissa / 2^52 in [1, 2).
    let mut m = BigInt::from(mantissa) << (P - 52);
    let sqrt2 = BigInt::from(1_518_500_249_988_564u64) << (P - 50); // ~sqrt(2), only a split point
    if m > sqrt2 {
        m >>= 1;
        e += 1;
    }
    (m, e)
}

/// `ln(x)` as a fixed-point value.
pub fn ln(x: f64) -> Value {
    let (m, e) = split(x);
    let total = ln_near_one(&m) + ln2() * BigInt::from(e);
    Value { num: total, exp: 0 }
}

/// `log2(x)`.
pub fn log2(x: f64) -> Value {
    let (m, e) = split(x);
    let ln_m = ln_near_one(&m);
    let log2_m = div(&ln_m, &ln2());
    Value {
        num: log2_m + (BigInt::from(e) << P),
        exp: 0,
    }
}

/// `1 / sqrt(x)`.
pub fn rsqrt(x: f64) -> Value {
    let (m, mut e) = split(x);
    // x = m 2^e; make e even so the root of 2^e is exact: m' = m or 2m.
    let mut m = m;
    if e % 2 != 0 {
        m <<= 1;
        e -= 1;
    }
    // sqrt(m) in fixed point: isqrt(m << P).
    let root = (&m << P).sqrt();
    Value {
        num: div(&one(), &root),
        exp: -e / 2,
    }
}

impl Value {
    /// The error of `got` against this value, in ulps of the value (the spacing
    /// of `f64` there); infinity for a mismatch of class.
    pub fn error_ulps(&self, got: f64) -> f64 {
        self.error_in(got, 52, -1074)
    }

    /// The error of an `f32` `got` against this value, in ulps of `f32` at the
    /// value: the spacing of `f32` in the value's binade, floored at the
    /// subnormal spacing `2^-149`, which is the measure `error_ulps` in
    /// `common/mod.rs` applies the documented `f32` bound under. Infinity for
    /// a mismatch of class.
    pub fn error_f32_ulps(&self, got: f32) -> f64 {
        self.error_in(f64::from(got), 23, -149)
    }

    /// The value rounded to `f64` (nearest, ties to even), for a tolerance
    /// comparison that a few `f64` ulps cannot turn.
    pub fn to_f64(&self) -> f64 {
        let magnitude = self.num.abs();
        // Keep the top 53 bits and round the rest away: nearest, ties to even.
        let shift = (magnitude.bits() as i64 - 53).max(0);
        let mut top = (&magnitude >> shift as usize).to_u64().expect("53 bits");
        if shift > 0 {
            let rest = &magnitude & ((BigInt::one() << shift as usize) - BigInt::one());
            let half = BigInt::one() << (shift - 1) as usize;
            if rest > half || (rest == half && top & 1 == 1) {
                top += 1;
            }
        }
        // Two power-of-two factors of a size `powi` reaches without overflowing
        // its reciprocal: each step is exact, so the product rounds once.
        let scale = i32::try_from(shift + self.exp - P as i64).expect("a small exponent");
        let value = f64::from(top as f64) * 2f64.powi(scale / 2) * 2f64.powi(scale - scale / 2);
        if self.num.is_negative() {
            -value
        } else {
            value
        }
    }

    /// The error of `got` in units of `2^(eb - frac)`, where `eb` is the
    /// binary exponent of the value and the unit is floored at `2^floor`
    /// (the smallest subnormal spacing of the width); infinity for a mismatch
    /// of class.
    fn error_in(&self, got: f64, frac: i64, floor: i64) -> f64 {
        if got.is_nan() {
            return f64::INFINITY;
        }
        let negative = self.num.is_negative();
        let magnitude = self.num.abs();
        if magnitude.is_zero() {
            return if got == 0.0 { 0.0 } else { f64::INFINITY };
        }
        // Binary exponent of the value: 2^eb <= |value| < 2^(eb+1).
        let eb = magnitude.bits() as i64 - 1 - P as i64 + self.exp;
        if eb >= -floor - frac + 2 {
            // Past the largest finite of the width (`eb` at `emax + 1`):
            // infinity is right (the half-ulp edge below the power of two is
            // not distinguished here).
            return if got
                == if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                } {
                0.0
            } else {
                f64::INFINITY
            };
        }
        if got.is_infinite() {
            return f64::INFINITY;
        }
        let u = (eb - frac).max(floor);
        // Compare in units of 2^u (an integer scale), with 64 extra bits.
        let want = scaled(&magnitude, self.exp - P as i64 - u + 64);
        let (gm, ge) = decompose(got.abs());
        let have = scaled(&gm, ge - u + 64);
        let signs_agree = (got < 0.0) == negative || got == 0.0;
        if !signs_agree {
            return f64::INFINITY;
        }
        let diff = (want - have).abs();
        diff.to_f64().expect("a finite difference") / 2f64.powi(64)
    }
}

/// `value * 2^shift` as an integer (truncating for a negative shift).
fn scaled(value: &BigInt, shift: i64) -> BigInt {
    if shift >= 0 {
        value << shift as usize
    } else {
        value >> (-shift) as usize
    }
}

/// `x = mantissa * 2^exponent` for a non-negative finite `x`.
fn decompose(x: f64) -> (BigInt, i64) {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = (bits & 0x000f_ffff_ffff_ffff) as i64;
    if biased == 0 {
        (BigInt::from(fraction), -1074)
    } else {
        (BigInt::from(fraction | (1 << 52)), biased - 1075)
    }
}
