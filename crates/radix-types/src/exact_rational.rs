//! Exact arithmetic for literal-only float folding and numeric conversion.
//!
//! `ExactRational` stores an integer numerator over a positive denominator using the shared
//! `Magnus` bignum. Decimal text and finite binary floats enter without rounding; arithmetic
//! stays exact until a consumer selects a float width. Each conversion rounds directly to
//! that width, nearest with ties to even, including subnormals and overflow to infinity.
//! It does not round through an intermediate float width. Exact zero has no negative sign;
//! a negative nonzero value can still round to negative zero on underflow.
//!
//! Bounded constructors and arithmetic return `None` for invalid arithmetic or when stored
//! components/intermediate products exceed `CEILING_BITS`. This is a folding refusal, not
//! a diagnostic: `radix-semantic`'s float-literal fold leaves refused expressions unchanged.
//! Integer construction, negation, comparisons, and rounding are not ceiling-enforcing APIs.
//! Ratios are not reduced, so the budget can refuse an unreduced intermediate even when its
//! mathematical value is small. Operations allocate memory but perform no I/O.

use std::cmp::Ordering;

use handroll::Magnus;

use crate::numeric_width::NumericWidth;

/// Maximum numerator/denominator bit length accepted by bounded folding operations.
///
/// Products are checked before cancellation; this is a work budget, not a numeric range.
/// [`ExactRational::from_integer`] deliberately bypasses it.
pub const CEILING_BITS: u64 = 1 << 20;

/// An exact signed rational with a strictly positive denominator.
///
/// Fractions are not reduced. Equality and ordering cross-multiply, so distinct stored
/// ratios denoting the same number compare equal; comparisons do not apply the fold cap.
/// There are no NaN, infinity, or signed-zero rational values. Private fields preserve the
/// nonzero-denominator invariant through the constructors.
#[derive(Debug, Clone)]
pub struct ExactRational {
    num: Magnus,
    den: Magnus,
}

/// The target format of a correctly rounded conversion.
#[derive(Clone, Copy)]
struct Format {
    /// Significand bits including the implicit leading one.
    mantissa_bits: u32,
    /// Exponent of the smallest normal number.
    emin: i32,
    /// Exponent of the largest finite number.
    emax: i32,
}

const F16: Format = Format {
    mantissa_bits: 11,
    emin: -14,
    emax: 15,
};
const BF16: Format = Format {
    mantissa_bits: 8,
    emin: -126,
    emax: 127,
};
const F32: Format = Format {
    mantissa_bits: 24,
    emin: -126,
    emax: 127,
};
const F64: Format = Format {
    mantissa_bits: 53,
    emin: -1022,
    emax: 1023,
};

impl ExactRational {
    /// The integer `value`.
    ///
    /// Takes ownership and uses denominator one without applying [`CEILING_BITS`]. Later
    /// bounded operations still check their intermediate products; construction itself
    /// neither rejects a large integer nor promises it can be folded further.
    #[must_use]
    pub fn from_integer(value: Magnus) -> Self {
        Self {
            num: value,
            den: Magnus::one(),
        }
    }

    /// Take ownership of `num / den`, moving any denominator sign into the numerator.
    ///
    /// Returns `None` for zero `den` or either component exceeding [`CEILING_BITS`].
    /// Does not reduce common factors before checking the cap.
    #[must_use]
    pub fn from_ratio(num: Magnus, den: Magnus) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        Self::capped(num, den)
    }

    /// Parse decimal text without binary rounding, accepting an optional leading sign.
    ///
    /// The mantissa may contain one decimal point and must contain at least one ASCII digit:
    /// `.5` and `5.` are accepted. An optional `e`/`E` exponent is a signed `i64` integer.
    /// No whitespace, separators, or radix prefixes are accepted. Returns `None` for invalid
    /// text, exponent/scale overflow, or a power of ten or component beyond [`CEILING_BITS`].
    /// Even a zero mantissa can be refused if its scale requires an over-budget power.
    #[must_use]
    pub fn from_decimal_text(text: &str) -> Option<Self> {
        let (negative, unsigned) = match text.as_bytes().first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
            Some(at) => (&unsigned[..at], Some(&unsigned[at + 1..])),
            None => (unsigned, None),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = format!("{whole}{fraction}");
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let exponent: i64 = match exponent {
            Some(text) => text.parse().ok()?,
            None => 0,
        };
        let magnitude = Magnus::parse_decimal(&digits).ok()?;
        let scale = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
        let power = Magnus::from_u64(10)
            .potentia_within(&Magnus::from_u64(scale.unsigned_abs()), CEILING_BITS)
            .ok()?;
        let signed = if negative { -magnitude } else { magnitude };
        if scale >= 0 {
            Self::capped(signed.mul_within(&power, CEILING_BITS).ok()?, Magnus::one())
        } else {
            Self::capped(signed, power)
        }
    }

    /// Preserve a finite `f64`'s exact binary value, not the decimal text used to create it.
    ///
    /// Both signed zeros become the same rational zero. Returns `None` for NaN and `±∞`;
    /// finite binary64 components fit within [`CEILING_BITS`].
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        let exponent_field = i64::try_from((bits >> 52) & 0x7FF).ok()?;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (mantissa, exponent) = if exponent_field == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1_u64 << 52), exponent_field - 1075)
        };
        let magnitude = Magnus::from_u64(mantissa);
        let (num, den) = if exponent >= 0 {
            (magnitude.shl(exponent.unsigned_abs()).ok()?, Magnus::one())
        } else {
            (magnitude, Magnus::one().shl(exponent.unsigned_abs()).ok()?)
        };
        Self::capped(if bits >> 63 == 1 { -num } else { num }, den)
    }

    /// Enforce the component budget and normalize the denominator sign.
    ///
    /// Callers must already exclude a zero denominator; this helper does not check it.
    /// No reduction is attempted, keeping budget refusal independent of a costly gcd.
    fn capped(num: Magnus, den: Magnus) -> Option<Self> {
        if num.exceeds_ceiling(CEILING_BITS) || den.exceeds_ceiling(CEILING_BITS) {
            return None;
        }
        Some(if den.is_negative() {
            Self {
                num: -num,
                den: -den,
            }
        } else {
            Self { num, den }
        })
    }

    /// Whether the value is exactly zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.num.is_negative()
    }

    /// `self + rhs`; `None` past the cap.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Option<Self> {
        let left = self.num.mul_within(&rhs.den, CEILING_BITS).ok()?;
        let right = rhs.num.mul_within(&self.den, CEILING_BITS).ok()?;
        Self::capped(
            left + right,
            self.den.mul_within(&rhs.den, CEILING_BITS).ok()?,
        )
    }

    /// `self - rhs`; `None` past the cap.
    #[must_use]
    pub fn sub(&self, rhs: &Self) -> Option<Self> {
        self.add(&rhs.neg())
    }

    /// `self * rhs`; `None` past the cap.
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Option<Self> {
        Self::capped(
            self.num.mul_within(&rhs.num, CEILING_BITS).ok()?,
            self.den.mul_within(&rhs.den, CEILING_BITS).ok()?,
        )
    }

    /// `self / rhs`; `None` for a zero divisor or past the cap.
    #[must_use]
    pub fn div(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() {
            return None;
        }
        Self::capped(
            self.num.mul_within(&rhs.den, CEILING_BITS).ok()?,
            self.den.mul_within(&rhs.num, CEILING_BITS).ok()?,
        )
    }

    /// Negate the numerator without applying the fold cap; zero remains signless.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            num: -&self.num,
            den: self.den.clone(),
        }
    }

    /// Compute `self - rhs * floor(self / rhs)` exactly.
    ///
    /// A nonzero remainder has the divisor's sign and magnitude below `abs(rhs)`.
    /// Returns `None` for a zero divisor or an over-budget intermediate operation.
    #[must_use]
    pub fn rem_floor(&self, rhs: &Self) -> Option<Self> {
        let quotient = self.div(rhs)?;
        let floor = quotient.num.div_floor(&quotient.den).ok()?;
        self.sub(&rhs.mul(&Self::from_integer(floor))?)
    }

    /// Cross-products for value ordering; positive denominators preserve comparison direction.
    /// Unlike folding arithmetic, comparison does not reject on the component budget.
    fn cross(&self, rhs: &Self) -> (Magnus, Magnus) {
        (&self.num * &rhs.den, &rhs.num * &self.den)
    }

    /// Nearest `f64`, ties to even; `±∞` past the format's range.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        self.round(F64)
    }

    /// Nearest `f32`, ties to even, rounded once from the exact value.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // the value is already an exact f32
    pub fn to_f32(&self) -> f32 {
        self.round(F32) as f32
    }

    /// Nearest `f16` (IEEE binary16), ties to even, widened exactly to `f32`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // the value is already an exact f16
    pub fn to_f16(&self) -> f32 {
        self.round(F16) as f32
    }

    /// Nearest `bf16`, ties to even, widened exactly to `f32`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // the value is already an exact bf16
    pub fn to_bf16(&self) -> f32 {
        self.round(BF16) as f32
    }

    /// Round directly to any binary float width (`f16`, `bf16`, `f32`, `f64`, or parameterized
    /// `float[S, E, M]`), nearest with ties to even.
    ///
    /// Returns the rounded value widened exactly to `f64`, including signed underflow zero
    /// and overflow infinity (or `NaN` for exponent-only `M == 0` underflow/overflow or
    /// negative input into unsigned `S == 0`). Returns `None` for every non-float width.
    /// This conversion does not apply the folding component cap.
    #[must_use]
    pub fn round_to_width(&self, width: NumericWidth) -> Option<f64> {
        let float_fmt = width.float_format()?;
        if !float_fmt.is_signed() && self.num.is_negative() {
            return Some(f64::NAN);
        }
        if float_fmt.is_exponent_only() {
            let mag = round_positive_exponent_only(&self.num.abs(), &self.den, float_fmt)
                .unwrap_or(f64::NAN);
            return Some(if self.num.is_negative() { -mag } else { mag });
        }
        let format = Format {
            mantissa_bits: float_fmt.precision_bits(),
            emin: float_fmt.emin(),
            emax: float_fmt.emax(),
        };
        Some(self.round(format))
    }

    /// Round the magnitude once, then restore the numerator's sign, including underflow zero.
    fn round(&self, format: Format) -> f64 {
        // Preserve an internal conversion failure as NaN, never a plausible wrong number.
        // Positive denominators exclude division by zero. Quantum scaling is bounded by
        // the float format, though the initial binade comparison uses input-sized shifts.
        let magnitude = round_positive(&self.num.abs(), &self.den, format).unwrap_or(f64::NAN);
        if self.num.is_negative() {
            -magnitude
        } else {
            magnitude
        }
    }
}

/// Round `num / den` (both positive or `num` zero) to nearest even in
/// `format`: pick the quantum `2^k` of the binade holding the value (clamped
/// at the subnormal quantum), divide once, round the quotient with the
/// remainder, and scale back by the exact power of two.
fn round_positive(num: &Magnus, den: &Magnus, format: Format) -> Option<f64> {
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
        // and `ExactRational::from_integer` admits an integer of any length.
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

/// Exact nearest-even rounding of positive `num / den` into an exponent-only (`M == 0`)
/// format: compares against `1.5 * 2^p = 3 * 2^(p - 1)` without intermediate float rounding.
fn round_positive_exponent_only(
    num: &Magnus,
    den: &Magnus,
    format: crate::FloatFormat,
) -> Option<f64> {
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
    let bias = i64::from(format.bias());
    let max_e = i64::try_from(format.max_exp_field()).ok()? - 1;
    let e_raw = p + bias;
    // Apply the ruled M == 0 domain limits before rounding:
    // underflow strictly below `2^(-bias - 1)` and overflow strictly past `2^emax`
    // both yield NaN; `[2^(-bias - 1), 2^(-bias))` encodes to `2^(-bias)`.
    if e_raw < -1 || e_raw > max_e {
        return Some(f64::NAN);
    }
    if e_raw == -1 {
        return Some(crate::float_format::pow2_f64(-format.bias()));
    }
    if e_raw == max_e {
        let is_exact_max = if p >= 0 {
            *num == den.shl(p.unsigned_abs()).ok()?
        } else {
            num.shl(p.unsigned_abs()).ok()? == *den
        };
        return Some(if is_exact_max {
            crate::float_format::pow2_f64(format.emax())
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
    Some(crate::float_format::pow2_f64(
        i32::try_from(e_rounded - bias).ok()?,
    ))
}

/// `2^k` for `k` in `[-1074, 1023]`, exact (subnormal below `-1022`).
fn power_of_two(k: i32) -> f64 {
    if k >= -1022 {
        f64::from_bits(u64::try_from(k + 1023).unwrap_or(0) << 52)
    } else {
        f64::from_bits(1_u64 << u32::try_from(k + 1074).unwrap_or(0))
    }
}

impl PartialEq for ExactRational {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ExactRational {}

impl PartialOrd for ExactRational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExactRational {
    fn cmp(&self, other: &Self) -> Ordering {
        let (left, right) = self.cross(other);
        left.cmp(&right)
    }
}

#[cfg(test)]
#[path = "exact_rational_test.rs"]
mod tests;
