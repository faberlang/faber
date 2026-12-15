//! Inclusive integer intervals used by semantic range-based result typing.
//!
//! The typechecker supplies ordered endpoint pairs from bounded integer widths or constants
//! and receives interval estimates and a selected power-of-two byte container width
//! (`8, 16, 32, 64, 128, 256, ...` bits, up to `MAX_STATIC_BIT_WIDTH = 65535`).
//! This module owns endpoint arithmetic, not expression traversal, exact constant folding,
//! runtime traps, or store/conversion checks; those decisions live in `radix-semantic`'s
//! `typecheck/integer_range.rs` and `typecheck/store.rs`.
//!
//! [`IntRange`] provides a zero-allocation `i128` fast path for intervals that fit `i128`;
//! [`ExactRange`] provides exact arbitrary-precision interval endpoints via [`Magnus`] so
//! wide widths (`u128`, `i256`, `u256`, `i512`, `signed[200]`, …) and wide intermediates
//! (`u64 + u64`, `u128 + u128`, …) infer their true power-of-two byte container without
//! prematurely saturating at 64 or 128 bits.

use crate::numeric_width::{MAX_STATIC_BIT_WIDTH, NumericWidth};
use handroll::Magnus;

/// Inclusive `(minimum, maximum)` endpoints in the `i128` fast-path carrier.
///
/// Callers must provide `minimum <= maximum`; `(v, v)` is a singleton.
pub type IntRange = (i128, i128);

/// Arbitrary-precision inclusive `[lo, hi]` integer interval backed by [`Magnus`].
///
/// Callers must provide `lo <= hi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactRange {
    /// Inclusive lower bound.
    pub lo: Magnus,
    /// Inclusive upper bound.
    pub hi: Magnus,
}

/// Round a required bit width up to the smallest power-of-two byte container
/// (`8, 16, 32, 64, 128, 256, ...`, capped at `MAX_STATIC_BIT_WIDTH = 65535`).
#[must_use]
const fn smallest_pow2_byte_bits(needed: u64) -> u16 {
    if needed <= 8 {
        return 8;
    }
    if needed > 32_768 {
        return MAX_STATIC_BIT_WIDTH;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        needed.next_power_of_two() as u16
    }
}

/// Choose the smallest power-of-two byte-container unsigned integer width for `needed` bits.
#[must_use]
const fn unsigned_pow2_width(needed: u64) -> NumericWidth {
    match smallest_pow2_byte_bits(needed) {
        8 => NumericWidth::U8,
        16 => NumericWidth::U16,
        32 => NumericWidth::U32,
        64 => NumericWidth::U64,
        other => NumericWidth::UnsignedBits(other),
    }
}

/// Choose the smallest power-of-two byte-container signed integer width for `needed` bits.
#[must_use]
const fn signed_pow2_width(needed: u64) -> NumericWidth {
    match smallest_pow2_byte_bits(needed) {
        8 => NumericWidth::I8,
        16 => NumericWidth::I16,
        32 => NumericWidth::I32,
        64 => NumericWidth::I64,
        other => NumericWidth::SignedBits(other),
    }
}

/// Choose the smallest power-of-two byte container (`8, 16, 32, 64, 128` bits) containing `range`.
///
/// Nonnegative intervals select `u8`, `u16`, `u32`, `u64`, or `u128`; intervals with a negative
/// minimum select `i8`, `i16`, `i32`, `i64`, or `i128`. For intervals exceeding `i128` (such as
/// `u128 + u128` or `u64 * u64`), use [`smallest_width_exact`].
#[must_use]
pub fn smallest_width(range: IntRange) -> NumericWidth {
    let (lo, hi) = range;
    if lo >= 0 {
        let bits = if hi == 0 {
            0
        } else {
            u64::from(128 - hi.cast_unsigned().leading_zeros())
        };
        return unsigned_pow2_width(bits);
    }
    // Signed `W`-bit container holds `[-2^(W-1), 2^(W-1) - 1]`.
    let neg_bits = if lo == i128::MIN {
        128
    } else {
        let mag = (-lo - 1).cast_unsigned();
        u64::from(128 - mag.leading_zeros()) + 1
    };
    let pos_bits = if hi <= 0 {
        0
    } else {
        u64::from(128 - hi.cast_unsigned().leading_zeros()) + 1
    };
    signed_pow2_width(neg_bits.max(pos_bits))
}

/// Choose the smallest power-of-two byte container (`8, 16, 32, 64, 128, 256, ...` bits, up to
/// `MAX_STATIC_BIT_WIDTH`) containing the exact interval `[lo, hi]`, or `NumericWidth::Inf`
/// when the interval exceeds `MAX_STATIC_BIT_WIDTH`.
#[must_use]
pub fn smallest_width_exact(lo: &Magnus, hi: &Magnus) -> NumericWidth {
    if !lo.is_negative() {
        let needed = hi.bit_len();
        if needed > u64::from(MAX_STATIC_BIT_WIDTH) {
            return NumericWidth::Inf;
        }
        return unsigned_pow2_width(needed);
    }
    let neg_bits = ((-lo) - Magnus::one()).bit_len().saturating_add(1);
    let pos_bits = if hi.is_negative() {
        0
    } else {
        hi.bit_len().saturating_add(1)
    };
    let needed = neg_bits.max(pos_bits);
    if needed > u64::from(MAX_STATIC_BIT_WIDTH) {
        return NumericWidth::Inf;
    }
    signed_pow2_width(needed)
}

impl ExactRange {
    /// Construct a singleton interval `[v, v]`.
    #[must_use]
    pub fn singleton(value: Magnus) -> Self {
        Self {
            lo: value.clone(),
            hi: value,
        }
    }

    /// Construct an interval from an `i128` pair.
    #[must_use]
    pub fn from_int_range((lo, hi): IntRange) -> Self {
        Self {
            lo: Magnus::from_i128(lo),
            hi: Magnus::from_i128(hi),
        }
    }

    /// Construct the exact declared interval for a fixed integer width (`signed[2..=65535]` or
    /// `unsigned[1..=65535]`), or `None` for floats, `d64`, and `inf`.
    #[must_use]
    pub fn from_width(width: NumericWidth) -> Option<Self> {
        let (lo, hi) = width.integer_bounds_magnus()?;
        Some(Self { lo, hi })
    }

    /// Convert back to an `i128` pair if both endpoints fit `i128`.
    #[must_use]
    pub fn to_int_range(&self) -> Option<IntRange> {
        Some((self.lo.to_i128()?, self.hi.to_i128()?))
    }

    /// Choose the smallest power-of-two byte container containing this interval.
    #[must_use]
    pub fn smallest_width(&self) -> NumericWidth {
        smallest_width_exact(&self.lo, &self.hi)
    }

    /// Smallest interval containing both `self` and `other`.
    #[must_use]
    pub fn hull(&self, other: &Self) -> Self {
        Self {
            lo: if self.lo <= other.lo {
                self.lo.clone()
            } else {
                other.lo.clone()
            },
            hi: if self.hi >= other.hi {
                self.hi.clone()
            } else {
                other.hi.clone()
            },
        }
    }

    /// Exact interval sum `[a.lo + b.lo, a.hi + b.hi]`.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            lo: &self.lo + &other.lo,
            hi: &self.hi + &other.hi,
        }
    }

    /// Exact interval difference `[a.lo - b.hi, a.hi - b.lo]`.
    #[must_use]
    pub fn sub(&self, other: &Self) -> Self {
        Self {
            lo: &self.lo - &other.hi,
            hi: &self.hi - &other.lo,
        }
    }

    /// Interval product from the four corner products, or `None` when the product could
    /// exceed `MAX_STATIC_BIT_WIDTH` bits so callers widen to unbounded `inf` rather than
    /// truncating at an artificial bit cap.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Option<Self> {
        let a_bits = self.lo.bit_len().max(self.hi.bit_len());
        let b_bits = other.lo.bit_len().max(other.hi.bit_len());
        if a_bits.saturating_add(b_bits) > u64::from(MAX_STATIC_BIT_WIDTH) + 1 {
            return None;
        }
        let p00 = &self.lo * &other.lo;
        let p01 = &self.lo * &other.hi;
        let p10 = &self.hi * &other.lo;
        let p11 = &self.hi * &other.hi;
        let min01 = if p00 <= p01 { p00.clone() } else { p01.clone() };
        let min23 = if p10 <= p11 { p10.clone() } else { p11.clone() };
        let max01 = if p00 >= p01 { p00 } else { p01 };
        let max23 = if p10 >= p11 { p10 } else { p11 };
        Some(Self {
            lo: if min01 <= min23 { min01 } else { min23 },
            hi: if max01 >= max23 { max01 } else { max23 },
        })
    }

    /// Interval floor division estimate using nonzero divisor endpoint quotients.
    #[must_use]
    pub fn floor_div(&self, other: &Self) -> Self {
        if !self.lo.is_negative() && !other.lo.is_negative() {
            return Self {
                lo: Magnus::zero(),
                hi: self.hi.clone(),
            };
        }
        // Zero divisors trap; positive divisors in an interval starting at zero
        // have the same lower bound as the interval starting at one.
        let divisor_lo = if other.lo.is_zero() && other.hi >= Magnus::one() {
            Magnus::one()
        } else {
            other.lo.clone()
        };
        if divisor_lo >= Magnus::one() || other.hi <= -Magnus::one() {
            let corners = [
                self.lo.div_floor(&divisor_lo),
                self.lo.div_floor(&other.hi),
                self.hi.div_floor(&divisor_lo),
                self.hi.div_floor(&other.hi),
            ];
            if let [Ok(a), Ok(b), Ok(c), Ok(d)] = corners {
                return Self {
                    lo: a.clone().min(b.clone()).min(c.clone()).min(d.clone()),
                    hi: a.max(b).max(c).max(d),
                };
            }
        }
        let a0 = self.lo.abs();
        let a1 = self.hi.abs();
        let m = if a0 >= a1 { a0 } else { a1 };
        Self {
            lo: -m.clone(),
            hi: m,
        }
    }

    /// Interval floor remainder `[min(0, b.lo + 1), max(0, b.hi - 1)]`.
    #[must_use]
    pub fn floor_rem(&self, other: &Self) -> Self {
        let lo_cand = &other.lo + &Magnus::one();
        let hi_cand = &other.hi - &Magnus::one();
        Self {
            lo: if lo_cand.is_negative() {
                lo_cand
            } else {
                Magnus::zero()
            },
            hi: if !hi_cand.is_negative() {
                hi_cand
            } else {
                Magnus::zero()
            },
        }
    }

    /// Exact interval negation `[-a.hi, -a.lo]`.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            lo: -&self.hi,
            hi: -&self.lo,
        }
    }

    /// Exact two's-complement bitwise complement `[-a.hi - 1, -a.lo - 1]`.
    #[must_use]
    pub fn bit_not(&self) -> Self {
        let one = Magnus::one();
        Self {
            lo: (-&self.hi) - &one,
            hi: (-&self.lo) - &one,
        }
    }

    /// Exact interval absolute value.
    #[must_use]
    pub fn abs(&self) -> Self {
        let lo_abs = self.lo.abs();
        let hi_abs = self.hi.abs();
        let spans_zero = !self.lo.is_negative() == false && !self.hi.is_negative();
        let lower = if spans_zero {
            Magnus::zero()
        } else if lo_abs <= hi_abs {
            lo_abs.clone()
        } else {
            hi_abs.clone()
        };
        let upper = if lo_abs >= hi_abs { lo_abs } else { hi_abs };
        Self {
            lo: lower,
            hi: upper,
        }
    }

    /// Exact interval for `a ^ n` with a constant nonnegative exponent `n`, or `None`
    /// when the power could exceed `MAX_STATIC_BIT_WIDTH` bits so callers widen to
    /// unbounded `inf` rather than truncating at an artificial bit cap.
    #[must_use]
    pub fn pow_const(&self, n: i128) -> Option<Self> {
        let n = n.clamp(0, MAX_CONST_EXPONENT);
        if n == 0 {
            return Some(Self::singleton(Magnus::one()));
        }
        #[allow(clippy::cast_sign_loss)]
        let exp_u64 = n as u64;
        let max_bits = self.lo.bit_len().max(self.hi.bit_len());
        if max_bits.saturating_mul(exp_u64) > u64::from(MAX_STATIC_BIT_WIDTH) + 1 {
            return None;
        }
        let exp = Magnus::from_u64(exp_u64);
        let lo_pow = self
            .lo
            .potentia_within(&exp, u64::from(MAX_STATIC_BIT_WIDTH) + 1)
            .ok();
        let hi_pow = self
            .hi
            .potentia_within(&exp, u64::from(MAX_STATIC_BIT_WIDTH) + 1)
            .ok();
        let (Some(lo), Some(hi)) = (lo_pow, hi_pow) else {
            return None;
        };
        if n % 2 == 1 || !self.lo.is_negative() {
            Some(Self { lo, hi })
        } else if !self.hi.is_negative() {
            let upper = if lo >= hi { lo } else { hi };
            Some(Self {
                lo: Magnus::zero(),
                hi: upper,
            })
        } else {
            Some(Self { lo: hi, hi: lo })
        }
    }

    /// Typing estimate for a nonconstant integer exponent: at least 64-bit container preserving
    /// sign and never narrower than `self`.
    #[must_use]
    pub fn pow_unbounded(&self) -> Self {
        let base_cap = Self::from_int_range(pow_unbounded((
            if self.lo.is_negative() { -1 } else { 0 },
            0,
        )));
        self.hull(&base_cap)
    }

    /// Compute the exact left-shift interval `a << n`, or `None` when the upper shift
    /// bound could exceed `MAX_STATIC_BIT_WIDTH` bits.
    ///
    /// Never under-approximates runtime shift counts: for example, `1 << u8` has
    /// `count.hi == 255`, yielding `[1, 2^255]` (`u256`), whereas `1 << u16` or
    /// `1 << i64` exceeds `MAX_STATIC_BIT_WIDTH` and returns `None` so callers widen
    /// to unbounded `inf` rather than truncating at an artificial bit cap.
    #[must_use]
    pub fn shl(&self, count: &Self) -> Option<Self> {
        if self.lo.is_zero() && self.hi.is_zero() {
            return Some(Self::singleton(Magnus::zero()));
        }
        if count.hi.is_negative() {
            return Some(self.clone());
        }
        let shift_hi = count.hi.to_u64()?;
        let max_operand_bits = self.lo.bit_len().max(self.hi.bit_len());
        let sign_extra = u64::from(self.lo.is_negative());
        if max_operand_bits
            .saturating_add(shift_hi)
            .saturating_add(sign_extra)
            > u64::from(MAX_STATIC_BIT_WIDTH)
        {
            return None;
        }
        let shift_lo = if count.lo.is_negative() {
            0
        } else {
            count.lo.to_u64().unwrap_or(shift_hi).min(shift_hi)
        };
        let ceiling = u64::from(MAX_STATIC_BIT_WIDTH) + 1;
        let lo_shift = if self.lo.is_negative() {
            shift_hi
        } else {
            shift_lo
        };
        let hi_shift = if !self.hi.is_negative() {
            shift_hi
        } else {
            shift_lo
        };
        let lo = self.lo.shl_within(lo_shift, ceiling).ok()?;
        let hi = self.hi.shl_within(hi_shift, ceiling).ok()?;
        Some(Self { lo, hi })
    }

    /// Arithmetic right shift `a >> n`: stays within `[min(0, a.lo), max(0, a.hi)]`.
    #[must_use]
    pub fn shr(&self) -> Self {
        Self {
            lo: if self.lo.is_negative() {
                self.lo.clone()
            } else {
                Magnus::zero()
            },
            hi: if !self.hi.is_negative() {
                self.hi.clone()
            } else {
                Magnus::zero()
            },
        }
    }

    /// Bitwise AND estimate: `[0, min(a.hi, b.hi)]` when nonnegative, else hull.
    #[must_use]
    pub fn bit_and(&self, other: &Self) -> Self {
        match (!self.lo.is_negative(), !other.lo.is_negative()) {
            (true, true) => Self {
                lo: Magnus::zero(),
                hi: if self.hi <= other.hi {
                    self.hi.clone()
                } else {
                    other.hi.clone()
                },
            },
            (true, false) => Self {
                lo: Magnus::zero(),
                hi: self.hi.clone(),
            },
            (false, true) => Self {
                lo: Magnus::zero(),
                hi: other.hi.clone(),
            },
            (false, false) => self.hull(other),
        }
    }
}

/// Test endpoints against the legacy combined signed/unsigned 64-bit range `[-2^63, 2^64 - 1]`.
///
/// Assumes an ordered interval.
#[must_use]
pub fn fits_container(range: IntRange) -> bool {
    range.0 >= i128::from(i64::MIN) && range.1 <= i128::from(u64::MAX)
}

/// Return the smallest interval containing both ordered input intervals.
/// Disjoint inputs include the gap; no reachability information is retained.
#[must_use]
pub fn hull(a: IntRange, b: IntRange) -> IntRange {
    (a.0.min(b.0), a.1.max(b.1))
}

/// Estimate `a + b` as `[a0 + b0, a1 + b1]` with saturating endpoints.
/// Ordered inputs produce ordered output; exact when neither endpoint saturates.
#[must_use]
pub fn add(a: IntRange, b: IntRange) -> IntRange {
    (a.0.saturating_add(b.0), a.1.saturating_add(b.1))
}

/// Estimate `a - b` as `[a0 - b1, a1 - b0]` with saturating endpoints.
/// Opposite corners account for the reversed order of the subtracted operand.
#[must_use]
pub fn sub(a: IntRange, b: IntRange) -> IntRange {
    (a.0.saturating_sub(b.1), a.1.saturating_sub(b.0))
}

/// Estimate `a * b` by the minimum and maximum of the four saturating corner products.
/// Testing all corners handles either sign without assuming nonnegative operands.
#[must_use]
pub fn mul(a: IntRange, b: IntRange) -> IntRange {
    let (a0, a1) = a;
    let (b0, b1) = b;
    let p00 = a0.saturating_mul(b0);
    let p01 = a0.saturating_mul(b1);
    let p10 = a1.saturating_mul(b0);
    let p11 = a1.saturating_mul(b1);
    (
        p00.min(p01).min(p10).min(p11),
        p00.max(p01).max(p10).max(p11),
    )
}

/// Estimate floor division without validating the divisor.
///
/// Returns `[0, a1]` for nonnegative inputs, corner floors for nonzero divisors
/// of one sign, or `[-M, M]` otherwise, where `M` is the largest saturating
/// absolute dividend endpoint. This estimate does not validate zero divisors.
#[must_use]
pub fn floor_div(a: IntRange, b: IntRange) -> IntRange {
    const fn floor_quotient(x: i128, y: i128) -> i128 {
        if x == i128::MIN && y == -1 {
            return i128::MAX;
        }
        let q = x / y;
        if (x % y != 0) && ((x < 0) != (y < 0)) {
            q - 1
        } else {
            q
        }
    }
    if a.0 >= 0 && b.0 >= 0 {
        return (0, a.1);
    }
    let divisor_lo = if b.0 == 0 && b.1 >= 1 { 1 } else { b.0 };
    if divisor_lo >= 1 || b.1 <= -1 {
        let corners = [
            floor_quotient(a.0, divisor_lo),
            floor_quotient(a.0, b.1),
            floor_quotient(a.1, divisor_lo),
            floor_quotient(a.1, b.1),
        ];
        return (
            corners[0].min(corners[1]).min(corners[2]).min(corners[3]),
            corners[0].max(corners[1]).max(corners[2]).max(corners[3]),
        );
    }
    let m = a.0.saturating_abs().max(a.1.saturating_abs());
    (-m, m)
}

/// Estimate floor remainder as `[min(0, b0 + 1), max(0, b1 - 1)]`.
#[must_use]
pub fn floor_rem(_a: IntRange, b: IntRange) -> IntRange {
    (0.min(b.0.saturating_add(1)), 0.max(b.1.saturating_sub(1)))
}

/// Negate an ordered interval as `[-a1, -a0]`, saturating at `i128` limits.
#[must_use]
pub fn neg(a: IntRange) -> IntRange {
    (a.1.saturating_neg(), a.0.saturating_neg())
}

/// Estimate bitwise complement by reversing endpoints and applying `-x - 1`.
#[must_use]
pub fn bit_not(a: IntRange) -> IntRange {
    (
        a.1.saturating_neg().saturating_sub(1),
        a.0.saturating_neg().saturating_sub(1),
    )
}

/// Estimate absolute value, including zero exactly when the input interval spans zero.
#[must_use]
pub fn abs(a: IntRange) -> IntRange {
    let (lo, hi) = (a.0.saturating_abs(), a.1.saturating_abs());
    let lower = if a.0 <= 0 && a.1 >= 0 { 0 } else { lo.min(hi) };
    (lower, lo.max(hi))
}

/// Maximum exponent evaluated by [`pow_const`], bounding its repeated-multiplication work.
pub const MAX_CONST_EXPONENT: i128 = 128;

/// Evaluate a small nonnegative power with bounded work and saturation at each product.
fn saturating_pow(base: i128, exponent: i128) -> i128 {
    (0..exponent).fold(1_i128, |acc, _| acc.saturating_mul(base))
}

/// Estimate `a ^ n` for a constant exponent, using saturating endpoint powers.
#[must_use]
pub fn pow_const(a: IntRange, n: i128) -> IntRange {
    let n = n.clamp(0, MAX_CONST_EXPONENT);
    if n == 0 {
        return (1, 1);
    }
    let (lo, hi) = (saturating_pow(a.0, n), saturating_pow(a.1, n));
    if n % 2 == 1 || a.0 >= 0 {
        (lo, hi)
    } else if a.1 <= 0 {
        (hi, lo)
    } else {
        (0, lo.max(hi))
    }
}

/// Return the typing estimate for a nonconstant integer exponent.
#[must_use]
pub fn pow_unbounded(a: IntRange) -> IntRange {
    (
        if a.0 < 0 { i128::from(i64::MIN) } else { 0 },
        i128::from(u64::MAX),
    )
}

/// Shift scale with negative counts treated as zero and early saturation at 126.
fn pow2(n: i128) -> i128 {
    if n >= 126 {
        i128::MAX
    } else {
        1_i128 << n.max(0)
    }
}

/// Estimate left shift by multiplying endpoints by count-dependent powers of two.
#[must_use]
pub fn shl(a: IntRange, n: IntRange) -> IntRange {
    let lo = if a.0 < 0 {
        a.0.saturating_mul(pow2(n.1))
    } else {
        a.0.saturating_mul(pow2(n.0))
    };
    let hi = if a.1 >= 0 {
        a.1.saturating_mul(pow2(n.1))
    } else {
        a.1.saturating_mul(pow2(n.0))
    };
    (lo, hi)
}

/// Estimate bitwise AND using a nonnegative operand's maximum, or the input hull.
#[must_use]
pub fn bit_and(a: IntRange, b: IntRange) -> IntRange {
    match (a.0 >= 0, b.0 >= 0) {
        (true, true) => (0, a.1.min(b.1)),
        (true, false) => (0, a.1),
        (false, true) => (0, b.1),
        (false, false) => hull(a, b),
    }
}

#[cfg(test)]
#[path = "numeric_range_test.rs"]
mod tests;
