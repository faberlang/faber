//! Shared integer-only rounding of rational values to binary formats.

use crate::Magnus;
use std::cmp::Ordering;

/// Binary format bounded by the range and precision of binary64.
#[derive(Clone, Copy)]
pub struct BinaryFormat {
    /// Significand precision including its leading bit.
    pub mantissa_bits: u32,
    /// Minimum normal exponent.
    pub emin: i32,
    /// Maximum normal exponent.
    pub emax: i32,
}

/// Round `num / den` (both positive or `num` zero) to nearest even in
/// `format`: pick the quantum `2^k` of the binade holding the value (clamped
/// at the subnormal quantum), divide once, round the quotient with the
/// remainder, and scale back by the exact power of two.
pub fn round_positive(num: &Magnus, den: &Magnus, format: BinaryFormat) -> Option<f64> {
    if !(2..=53).contains(&format.mantissa_bits)
        || format.emin < -1022
        || format.emax > 1023
        || format.emin > format.emax
        || i64::from(format.emin) - i64::from(format.mantissa_bits - 1) < -1074
        || num.is_negative()
        || den.is_negative()
        || den.is_zero()
    {
        return None;
    }
    if num.is_zero() {
        return Some(0.0);
    }
    let diff = i64::try_from(num.bit_len()).ok()? - i64::try_from(den.bit_len()).ok()?;
    // Bit lengths locate the binade to within one exponent. An exact shifted comparison
    // chooses the quantum without introducing a float approximation near a rounding tie.
    let at_least_binade = if diff >= 0 {
        *num >= den.shl(diff.unsigned_abs()).ok()?
    } else {
        num.shl(diff.unsigned_abs()).ok()? >= *den
    };
    let exponent = if at_least_binade { diff } else { diff - 1 };
    if exponent > i64::from(format.emax) {
        // Out of range: the shift below is bounded only while `exponent <= emax`,
        // and the numerator can have any length.
        return Some(f64::INFINITY);
    }
    let quantum = exponent.max(i64::from(format.emin)) - i64::from(format.mantissa_bits - 1);
    let (scaled_num, scaled_den) = if quantum < 0 {
        (num.shl(quantum.unsigned_abs()).ok()?, den.clone())
    } else {
        (num.clone(), den.shl(quantum.unsigned_abs()).ok()?)
    };
    let (quotient, remainder) = scaled_num.div_mod_floor(&scaled_den).ok()?;
    let mut significand = quotient.to_u64()?;
    // The remainder distinguishes a strict half-way crossing from a tie; only an odd
    // retained significand rounds upward on a tie, preserving nearest-even directly.
    match remainder.shl(1).ok()?.cmp(&scaled_den) {
        Ordering::Greater => significand += 1,
        Ordering::Equal if significand & 1 == 1 => significand += 1,
        _ => {}
    }
    if significand == 0 {
        // Below half of the smallest subnormal.
        return Some(0.0);
    }
    let top = i64::from(significand.ilog2()) + quantum;
    if top > i64::from(format.emax) {
        // The rounding above carried past the format's largest finite value.
        return Some(f64::INFINITY);
    }
    // `significand <= 2^53` converts exactly, and `significand * 2^quantum`
    // is representable in `format`, hence in `f64`.
    #[allow(clippy::cast_precision_loss)]
    let value = significand as f64;
    Some(value * power_of_two(i32::try_from(quantum).ok()?))
}

/// `2^k` for `k` in `[-1074, 1023]`, exact (subnormal below `-1022`).
fn power_of_two(k: i32) -> f64 {
    if k >= -1022 {
        f64::from_bits(u64::try_from(k + 1023).unwrap_or(0) << 52)
    } else {
        f64::from_bits(1_u64 << u32::try_from(k + 1074).unwrap_or(0))
    }
}

/// Classification of an imported binary value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryImport {
    /// Finite values, including both zeros (which become rational zero).
    Finite(crate::Rational),
    /// Positive infinity.
    PositiveInfinity,
    /// Negative infinity.
    NegativeInfinity,
    /// A NaN, regardless of payload or sign.
    NaN,
}

impl crate::Rational {
    /// Import the exact finite dyadic value, classifying nonfinite inputs separately.
    #[must_use]
    pub fn from_f64(value: f64) -> BinaryImport {
        Self::from_binary_bits(value.to_bits(), true, 11, 52)
            .unwrap_or_else(|| std::process::abort())
    }

    /// Import a finite binary32 value exactly, or classify a nonfinite value.
    #[must_use]
    pub fn from_f32(value: f32) -> BinaryImport {
        Self::from_binary_bits(u64::from(value.to_bits()), true, 8, 23)
            .unwrap_or_else(|| std::process::abort())
    }

    /// Import an IEEE binary16 encoding, including its nonfinite encodings.
    #[must_use]
    pub fn from_f16_bits(bits: u16) -> BinaryImport {
        Self::from_binary_bits(u64::from(bits), true, 5, 10)
            .unwrap_or_else(|| std::process::abort())
    }

    /// Import a bfloat16 encoding, including its nonfinite encodings.
    #[must_use]
    pub fn from_bf16_bits(bits: u16) -> BinaryImport {
        Self::from_binary_bits(u64::from(bits), true, 8, 7).unwrap_or_else(|| std::process::abort())
    }

    /// Import a supported binary encoding exactly; invalid formats or excess bits return None.
    #[must_use]
    pub fn from_binary_bits(
        bits: u64,
        signed: bool,
        exponent_bits: u32,
        fraction_bits: u32,
    ) -> Option<BinaryImport> {
        if !(1..=11).contains(&exponent_bits)
            || fraction_bits > 52
            || (fraction_bits > 0 && exponent_bits < 2)
            || exponent_bits + fraction_bits + u32::from(signed) > 64
        {
            return None;
        }
        let total = exponent_bits + fraction_bits + u32::from(signed);
        if total < 64 && bits >> total != 0 {
            return None;
        }
        let negative = signed && (bits >> (exponent_bits + fraction_bits)) != 0;
        let fraction_mask = (1_u64 << fraction_bits) - 1;
        let field = (bits >> fraction_bits) & ((1_u64 << exponent_bits) - 1);
        let fraction = bits & fraction_mask;
        let max_field = (1_u64 << exponent_bits) - 1;
        if field == max_field {
            return Some(if fraction_bits == 0 || fraction != 0 {
                BinaryImport::NaN
            } else if negative {
                BinaryImport::NegativeInfinity
            } else {
                BinaryImport::PositiveInfinity
            });
        }
        let bias = (1_i32 << (exponent_bits - 1)) - 1;
        let (significand, exponent) = if fraction_bits == 0 {
            (1, i32::try_from(field).ok()? - bias)
        } else if field == 0 {
            (fraction, 1 - bias - i32::try_from(fraction_bits).ok()?)
        } else {
            (
                fraction | (1_u64 << fraction_bits),
                i32::try_from(field).ok()? - bias - i32::try_from(fraction_bits).ok()?,
            )
        };
        let num = Magnus::from_u64(significand);
        let (num, den) = if exponent >= 0 {
            (num.shl(exponent.unsigned_abs().into()).ok()?, Magnus::one())
        } else {
            (num, Magnus::one().shl(exponent.unsigned_abs().into()).ok()?)
        };
        Some(BinaryImport::Finite(
            Self::new(if negative { -num } else { num }, den).ok()?,
        ))
    }

    /// Round to an exponent-only format using its explicit bias and exponent range.
    #[must_use]
    pub fn round_binary_exponent_only(
        &self,
        bias: i32,
        emax: i32,
        max_exp_field: u64,
        signed: bool,
    ) -> Option<f64> {
        if !signed && self.numerator().is_negative() {
            return Some(f64::NAN);
        }
        let mag = round_positive_exponent_only(
            &self.numerator().abs(),
            self.denominator(),
            bias,
            emax,
            max_exp_field,
        )?;
        Some(if self.numerator().is_negative() {
            -mag
        } else {
            mag
        })
    }

    /// Round to a signed or unsigned binary format; negative unsigned inputs yield NaN.
    /// The returned binary64 is an exact representation of the rounded destination value.
    #[must_use]
    pub fn round_binary_with_sign(&self, format: BinaryFormat, signed: bool) -> Option<f64> {
        let value = self.round_binary(format)?;
        Some(if !signed && self.numerator().is_negative() {
            f64::NAN
        } else {
            value
        })
    }

    /// Round once to a binary format representable in binary64. The result is widened exactly.
    /// Unsupported formats return None.
    #[must_use]
    pub fn round_binary(&self, format: BinaryFormat) -> Option<f64> {
        let magnitude = round_positive(&self.numerator().abs(), self.denominator(), format)?;
        Some(if self.numerator().is_negative() {
            -magnitude
        } else {
            magnitude
        })
    }
}

/// Exact nearest-even rounding of positive `num / den` into an exponent-only (`M == 0`)
/// format: compares against `1.5 * 2^p = 3 * 2^(p - 1)` without intermediate float rounding.
pub fn round_positive_exponent_only(
    num: &Magnus,
    den: &Magnus,
    bias: i32,
    emax: i32,
    max_exp_field: u64,
) -> Option<f64> {
    if !(0..=1023).contains(&bias)
        || !(-1022..=1023).contains(&emax)
        || emax != bias
        || max_exp_field != u64::try_from(2 * bias + 1).ok()?
        || !(max_exp_field + 1).is_power_of_two()
        || num.is_negative()
        || den.is_negative()
        || den.is_zero()
    {
        return None;
    }
    if num.is_zero() {
        return Some(f64::NAN);
    }
    let diff = i64::try_from(num.bit_len()).ok()? - i64::try_from(den.bit_len()).ok()?;
    let at_least_binade = if diff >= 0 {
        *num >= den.shl(diff.unsigned_abs()).ok()?
    } else {
        num.shl(diff.unsigned_abs()).ok()? >= *den
    };
    let p = if at_least_binade { diff } else { diff - 1 };
    let bias = i64::from(bias);
    let max_e = i64::try_from(max_exp_field).ok()? - 1;
    let e_raw = p + bias;
    // Apply the ruled M == 0 domain limits before rounding:
    // underflow strictly below `2^(-bias - 1)` and overflow strictly past `2^emax`
    // both yield NaN; `[2^(-bias - 1), 2^(-bias))` encodes to `2^(-bias)`.
    if e_raw < -1 || e_raw > max_e {
        return Some(f64::NAN);
    }
    if e_raw == -1 {
        return Some(power_of_two(i32::try_from(-bias).ok()?));
    }
    if e_raw == max_e {
        let is_exact_max = if p >= 0 {
            *num == den.shl(p.unsigned_abs()).ok()?
        } else {
            num.shl(p.unsigned_abs()).ok()? == *den
        };
        return Some(if is_exact_max {
            power_of_two(emax)
        } else {
            f64::NAN
        });
    }
    // Compare `num / den` against `3 * 2^(p - 1)`.
    let three = Magnus::from(3_u64);
    let rhs_base = den.clone() * three;
    let cmp = if p >= 1 {
        let rhs = rhs_base.shl((p - 1).unsigned_abs()).ok()?;
        num.cmp(&rhs)
    } else {
        let lhs = num.shl((1 - p).unsigned_abs()).ok()?;
        lhs.cmp(&rhs_base)
    };
    let e_rounded = match cmp {
        Ordering::Less => e_raw,
        Ordering::Greater => e_raw + 1,
        Ordering::Equal => {
            if (e_raw & 1) != 0 {
                e_raw + 1
            } else {
                e_raw
            }
        }
    };
    Some(power_of_two(i32::try_from(e_rounded - bias).ok()?))
}

#[cfg(test)]
#[path = "binary_rational_test.rs"]
mod tests;
