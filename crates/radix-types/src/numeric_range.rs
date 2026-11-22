//! Inclusive integer intervals used by semantic range-based result typing.
//!
//! The typechecker supplies ordered endpoint pairs from bounded integer widths or constants
//! and receives interval estimates and a selected width. This module owns endpoint arithmetic,
//! not expression traversal, exact constant folding, runtime traps, or store/conversion checks;
//! those decisions live in `radix-semantic`'s `typecheck/integer_range.rs` and `typecheck/store.rs`.
//!
//! Endpoints use saturating `i128` arithmetic to keep oversized intermediate calculations from
//! overflowing. Saturation is a finite analysis limit, not an infinity value or a proof that
//! the selected 64-bit carrier holds every mathematical result. Ordered inputs are assumed,
//! not validated; division, power, and bitwise operations use the specific estimates below.
//! Callers retain responsibility for invalid divisors/counts and out-of-range stores.
//! All queries are pure, with no arenas, diagnostics, file access, or process effects.

use crate::numeric_width::NumericWidth;

/// Inclusive `(minimum, maximum)` endpoints in the analysis's `i128` carrier.
///
/// Callers must provide `minimum <= maximum`; `(v, v)` is a singleton, and there is no
/// empty-interval or unbounded sentinel. An interval need not make every interior value
/// reachable. Saturated endpoints are finite limits, not exact arbitrary-precision bounds.
pub type IntRange = (i128, i128);

/// Choose the first bounded integer width containing `range`, up to the 64-bit cap.
///
/// Nonnegative intervals try `u8`, `u16`, `u32`, then `u64`; intervals with a negative
/// minimum try the signed chain. If none fits, returns `u64` or `i64` respectively anyway.
/// A result is therefore a capped typing choice, not a representability proof. The caller
/// must supply an ordered interval and separately check stores that can exceed the carrier.
#[must_use]
pub fn smallest_width(range: IntRange) -> NumericWidth {
    let (lo, hi) = range;
    if lo >= 0 {
        for width in [
            NumericWidth::U8,
            NumericWidth::U16,
            NumericWidth::U32,
            NumericWidth::U64,
        ] {
            if width.integer_range().is_some_and(|(_, max)| hi <= max) {
                return width;
            }
        }
        return NumericWidth::U64;
    }
    for width in [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
    ] {
        if width
            .integer_range()
            .is_some_and(|(min, max)| lo >= min && hi <= max)
        {
            return width;
        }
    }
    NumericWidth::I64
}

/// Test endpoints against the combined signed/unsigned envelope `[-2^63, 2^64 - 1]`.
///
/// Assumes an ordered interval. Success does not imply that one width contains the entire
/// interval: `(-1, u64::MAX)` passes despite fitting neither `i64` nor `u64`.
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

/// Estimate floor division without dividing endpoints or validating the divisor.
///
/// Returns `[0, a1]` for nonnegative inputs, otherwise `[-M, M]` where `M` is the largest
/// saturating absolute dividend endpoint. This deliberately ignores tighter divisor bounds.
/// Zero divisors are not diagnosed; callers must handle them separately. The symmetric
/// estimate cannot express `abs(i128::MIN)` exactly and is intended for bounded-width inputs.
#[must_use]
pub fn floor_div(a: IntRange, b: IntRange) -> IntRange {
    if a.0 >= 0 && b.0 >= 0 {
        return (0, a.1);
    }
    let m = a.0.saturating_abs().max(a.1.saturating_abs());
    (-m, m)
}

/// Estimate floor remainder as `[min(0, b0 + 1), max(0, b1 - 1)]`.
///
/// Endpoint increments/decrements saturate. The dividend is unused because floor remainder
/// follows the divisor's sign and has smaller magnitude. Zero divisors are not rejected.
#[must_use]
pub fn floor_rem(_a: IntRange, b: IntRange) -> IntRange {
    (0.min(b.0.saturating_add(1)), 0.max(b.1.saturating_sub(1)))
}

/// Negate an ordered interval as `[-a1, -a0]`, saturating at `i128` limits.
/// In particular, the mathematical negation of `i128::MIN` is capped at `i128::MAX`.
#[must_use]
pub fn neg(a: IntRange) -> IntRange {
    (a.1.saturating_neg(), a.0.saturating_neg())
}

/// Estimate bitwise complement by reversing endpoints and applying `-x - 1`.
/// Negation and subtraction saturate separately; this is not an exact complement for
/// an endpoint equal to `i128::MIN`.
#[must_use]
pub fn bit_not(a: IntRange) -> IntRange {
    (
        a.1.saturating_neg().saturating_sub(1),
        a.0.saturating_neg().saturating_sub(1),
    )
}

/// Estimate absolute value, including zero exactly when the input interval spans zero.
/// Endpoint magnitudes saturate, so `abs(i128::MIN)` is capped at `i128::MAX`.
#[must_use]
pub fn abs(a: IntRange) -> IntRange {
    let (lo, hi) = (a.0.saturating_abs(), a.1.saturating_abs());
    let lower = if a.0 <= 0 && a.1 >= 0 { 0 } else { lo.min(hi) };
    (lower, lo.max(hi))
}

/// Maximum exponent evaluated by [`pow_const`], bounding its repeated-multiplication work.
/// Larger supplied exponents are clamped, not rejected or evaluated exactly.
pub const MAX_CONST_EXPONENT: i128 = 128;

/// Evaluate a small nonnegative power with bounded work and saturation at each product.
/// `pow_const` clamps the exponent first; a negative count would fold zero times and
/// return the empty product `1`.
fn saturating_pow(base: i128, exponent: i128) -> i128 {
    (0..exponent).fold(1_i128, |acc, _| acc.saturating_mul(base))
}

/// Estimate `a ^ n` for a constant exponent, using saturating endpoint powers.
///
/// Exponents are clamped to `0..=MAX_CONST_EXPONENT`; negative inputs therefore produce
/// `(1, 1)`, not an error. Callers needing the source exponent's actual power must establish
/// that it is in range. Odd powers preserve endpoint order; even powers reverse a negative
/// interval and include zero when the base interval spans it.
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

/// Return the capped typing estimate for a nonconstant integer exponent.
///
/// Uses `[i64::MIN, u64::MAX]` if the base can be negative, otherwise `[0, u64::MAX]`.
/// This is a fixed analysis envelope, not a bound on arbitrary mathematical powers.
#[must_use]
pub fn pow_unbounded(a: IntRange) -> IntRange {
    (
        if a.0 < 0 { i128::from(i64::MIN) } else { 0 },
        i128::from(u64::MAX),
    )
}

/// Shift scale with negative counts treated as zero and early saturation at 126.
fn pow2(n: i128) -> i128 {
    // The estimate switches to the analysis ceiling at 126, even though
    // 2^126 itself is representable. Smaller counts alone reach the shift operation.
    if n >= 126 {
        i128::MAX
    } else {
        1_i128 << n.max(0)
    }
}

/// Estimate left shift by multiplying endpoints by count-dependent powers of two.
///
/// Both inputs must be ordered. The larger count magnifies a negative lower bound or a
/// nonnegative upper bound; the smaller count gives the opposite extrema. Counts below
/// zero act as zero, counts at least 126 use `i128::MAX` as scale, and products saturate.
/// Source-level negative-count rejection is the caller's responsibility.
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
///
/// If either operand is nonnegative, the result starts at zero and ends at the smaller
/// applicable maximum. If both may be negative, the implementation returns [`hull`]; that
/// fallback is not a general containment guarantee for signed bit patterns.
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
