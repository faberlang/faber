//! Parameterized fixed-point decimal formats (`decimal[W, S]` and `decimal[S]`).
//!
//! Every admitted format satisfies:
//! - carrier bit width `W` in `2..=64` (signed two's-complement integer carrier);
//! - decimal scale `S >= 0` with `10^S <= 2^(W - 1) - 1` (e.g. `S in 0..=18` at `W = 64`).
//!
//! The stored value of carrier `c` is `c * 10^-S`, with `c` in `[-2^(W - 1), 2^(W - 1) - 1]`.
//! Canonical shorthand `d64` unifies identically with `decimal[64, 8]` and `decimal[8]`.

use serde::{Deserialize, Serialize};

/// Parameterized fixed-point decimal format `(bits, scale)`.
///
/// Always constructible through [`DecimalFormat::new`] so invariants hold; the
/// fields remain private to prevent invalid formats from entering `NumericWidth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DecimalFormat {
    bits: u8,
    scale: u8,
}

impl DecimalFormat {
    /// Canonical built-in 64-bit scale-8 decimal (`d64`, `decimal[64, 8]`, `decimal[8]`).
    pub const D64: Self = Self { bits: 64, scale: 8 };

    /// Minimum admitted two's-complement carrier width.
    pub const MIN_BITS: u8 = 2;

    /// Maximum admitted two's-complement carrier width.
    pub const MAX_BITS: u8 = 64;

    /// Maximum scale representable in any admitted width (`10^18 <= 2^63 - 1`).
    pub const MAX_SCALE: u8 = 18;

    /// Construct a validated fixed-point decimal format, or `None` if out of bounds.
    ///
    /// Admits `bits in 2..=64` and `scale` such that `10^scale <= 2^(bits - 1) - 1`.
    #[must_use]
    pub const fn new(bits: u8, scale: u8) -> Option<Self> {
        if bits < Self::MIN_BITS || bits > Self::MAX_BITS {
            return None;
        }
        let max_carrier: u64 = (1_u64 << (bits - 1)) - 1;
        let Some(unit) = 10_u64.checked_pow(scale as u32) else {
            return None;
        };
        if unit > max_carrier {
            return None;
        }
        Some(Self { bits, scale })
    }

    /// Two's-complement carrier bit width `W` (`2..=64`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Fractional decimal digit scale `S` (`0..=18`).
    #[must_use]
    pub const fn scale(self) -> u8 {
        self.scale
    }

    /// Fractional decimal digit scale as `u32`.
    #[must_use]
    pub const fn scale_u32(self) -> u32 {
        self.scale as u32
    }

    /// Inclusive two's-complement carrier bounds `[-2^(W - 1), 2^(W - 1) - 1]`.
    #[must_use]
    pub const fn carrier_range(self) -> (i128, i128) {
        let half = 1_i128 << (self.bits - 1);
        (-half, half - 1)
    }

    /// Exact scale factor `10^S` fitting in `i128`.
    #[must_use]
    pub const fn scale_factor(self) -> i128 {
        10_i128.pow(self.scale as u32)
    }

    /// Canonical source spelling using `head` (`"decimal"` in `en`, `"decimalis"` in `la`).
    ///
    /// Built-in `d64` (`decimal[64, 8]`) formats as `"d64"`; 64-bit carriers drop the
    /// defaulted leading width as `<head>[S]`; narrower carriers spell `<head>[W, S]`.
    #[must_use]
    pub fn format_spelling(self, head: &str) -> String {
        if self == Self::D64 {
            return "d64".to_owned();
        }
        if self.bits == 64 {
            format!("{head}[{}]", self.scale)
        } else {
            format!("{head}[{}, {}]", self.bits, self.scale)
        }
    }
}

#[cfg(test)]
#[path = "decimal_format_test.rs"]
mod tests;
