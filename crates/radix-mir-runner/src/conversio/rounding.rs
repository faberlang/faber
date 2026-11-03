//! Rounding policy for float and decimal conversions to integers.
//!
//! Conversion parameters contain symbols from the runner's interner. This module recognizes the
//! first rounding hint and applies it to an `f64` or an exact `i128` quotient; it does not choose a
//! destination width or a default mode. Scalar and unbounded conversion rows in `scalar.rs` and
//! `inf.rs` supply defaults and check the rounded result for range and finiteness. Decimal callers
//! supply an exact carrier and power-of-ten divisor; quotient rounding avoids a lossy float
//! intermediate. These helpers neither read type tables nor evaluate recovery operands and have
//! no host effects: non-finite floats pass through, and checked quotient failures return `None`.
//! The shared half-even helper still panics for the signed-division overflow pair, as noted below.

use super::{Runner, Symbol};
use crate::value::round_half_even_quotient;

/// How a conversion discards the fractional part before its destination-range check.
///
/// Absence of a hint is not a mode: scalar callers choose truncation for binary floats and
/// half-even for decimals.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum RoundingMode {
    /// Toward negative infinity.
    Floor,
    /// Toward positive infinity.
    Ceil,
    /// Nearest, ties to the even neighbour.
    HalfEven,
    /// Toward zero.
    Trunc,
}

impl RoundingMode {
    /// Recognize the lower-case or title-case spelling of a rounding hint.
    ///
    /// Returns `None` for any other word; unrelated conversion hints can share the parameter list.
    pub(super) fn from_hint(name: &str) -> Option<Self> {
        match name {
            "floor" | "Floor" => Some(Self::Floor),
            "ceil" | "Ceil" => Some(Self::Ceil),
            "half_even" | "HalfEven" => Some(Self::HalfEven),
            "trunc" | "Trunc" => Some(Self::Trunc),
            _ => None,
        }
    }

    /// Round a float to an integral float without checking any destination width.
    ///
    /// NaN and infinities pass through unchanged, so callers must reject them before an integer
    /// cast. This operation preserves the host rounding functions' signed-zero results; it does
    /// not turn a zero result into an integer carrier.
    pub(crate) fn round_float(self, value: f64) -> f64 {
        match self {
            Self::Floor => value.floor(),
            Self::Ceil => value.ceil(),
            Self::HalfEven => value.round_ties_even(),
            Self::Trunc => value.trunc(),
        }
    }

    /// Round the exact quotient `numerator / denominator` to an integer.
    ///
    /// Both signs of denominator are supported; operands need not have been reduced to lowest
    /// terms. Returns `None` for a zero denominator or checked arithmetic failure. This is a
    /// mathematical quotient operation, not integer division followed by float rounding, so large
    /// carriers retain their exact remainder and midpoint parity. Floor, ceil, and truncation
    /// return `None` for an unrepresentable quotient; half-even delegates to the shared helper,
    /// whose division has the exception below.
    ///
    /// # Panics
    /// `HalfEven` panics for `numerator == i128::MIN` and `denominator == -1`, because the shared
    /// quotient helper performs native signed division before its checked rounding step.
    pub(crate) fn round_quotient(self, numerator: i128, denominator: i128) -> Option<i128> {
        if denominator == 0 {
            return None;
        }
        match self {
            Self::HalfEven => round_half_even_quotient(numerator, denominator),
            Self::Trunc => numerator.checked_div(denominator),
            Self::Floor | Self::Ceil => {
                let quotient = numerator.checked_div(denominator)?;
                if numerator.checked_rem(denominator)? == 0 {
                    return Some(quotient);
                }
                // The truncated quotient sits toward zero; the exact value is
                // above it when the signs agree and below it when they differ.
                let exact_is_positive = (numerator < 0) == (denominator < 0);
                match (self, exact_is_positive) {
                    (Self::Ceil, true) => quotient.checked_add(1),
                    (Self::Floor, false) => quotient.checked_sub(1),
                    _ => Some(quotient),
                }
            }
        }
    }
}

impl<H: super::super::Host + ?Sized> Runner<'_, H> {
    /// Resolve the first recognized rounding hint in parameter order.
    ///
    /// Symbols must belong to this runner's interner. Empty parameters or a list containing only
    /// unrelated hints return `None`, leaving the default to the conversion caller. If multiple
    /// rounding hints reach execution, the first wins; this scan does not diagnose conflicts.
    pub(super) fn rounding_hint(&self, params: &[Symbol]) -> Option<RoundingMode> {
        params
            .iter()
            .find_map(|param| RoundingMode::from_hint(self.interner.resolve(*param)))
    }
}
