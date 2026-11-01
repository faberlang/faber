//! Scalar display rules shared by every execution route: the MIR runner
//! renders values with these helpers at compile time, and generated
//! programs call the runtime crate's `faber::display` — a faithful copy of
//! this module — at run time, so both routes print the same characters.
//!
//! This crate is the authority; the runtime copy is expected to become a
//! generated or committed artifact. Pure functions only: no I/O, no locale
//! lookup (the caller supplies [`DisplayTokens`] for the words that vary by
//! locale).

use crate::display_tokens::DisplayTokens;
use std::fmt::Display;

/// Float display contract: a value whose fractional part is exactly zero
/// still renders with one trailing digit (`5.0`); every other value renders
/// via its native `to_string`.
///
/// Implementations must agree with the MIR runner's
/// `display_float_at_width`, which is the oracle for both widths: the two
/// float types differ on purpose, because an `f32` prints its shortest
/// round-trip digits while an `f64` prints its exact decimal expansion.
pub trait FractusDisplay: Copy + Display {
    /// Whether the fractional part is exactly zero. Non-finite values never
    /// take the whole-number branch: `fract()` of an infinity or NaN is NaN,
    /// which compares unequal to `0.0`.
    fn has_zero_fraction(self) -> bool;

    /// The text of a value with a zero fraction. An `f64` prints its exact
    /// decimal expansion with one fraction digit; an `f32` prints its
    /// shortest round-trip digits plus `.0`, never the exact binary
    /// expansion.
    fn display_whole(self) -> String;
}

impl FractusDisplay for f32 {
    fn has_zero_fraction(self) -> bool {
        self.fract() == 0.0
    }

    fn display_whole(self) -> String {
        // `{self}` is the shortest round-trip form, so `f32::MAX` prints as
        // `340282350000000000000000000000000000000` and only the `.0` marks
        // the value whole. An exact expansion would print 39 significant
        // digits of binary noise.
        format!("{self}.0")
    }
}

impl FractusDisplay for f64 {
    fn has_zero_fraction(self) -> bool {
        self.fract() == 0.0
    }

    fn display_whole(self) -> String {
        // `:.1` rounds the exact decimal expansion to one fraction digit;
        // the test pins `1e21` printing all 22 digits plus `.0`.
        format!("{self:.1}")
    }
}

/// Render a `fractus` with the Faber display contract: a zero fraction
/// prints through [`FractusDisplay::display_whole`], anything else (fractions,
/// infinities, NaN) prints through the native `to_string`.
pub fn display_fractus<T: FractusDisplay>(value: T) -> String {
    if value.has_zero_fraction() {
        value.display_whole()
    } else {
        value.to_string()
    }
}

/// Render a `bivalens` as the boolean text of `tokens` (`verum` / `falsum` in
/// Latin, `true` / `false` in English). The caller owns the locale choice:
/// the runner passes the program's print tokens.
#[must_use]
pub fn display_bivalens(value: bool, tokens: &DisplayTokens) -> &str {
    if value { &tokens.true_ } else { &tokens.false_ }
}

/// Pass through a `textus` payload. The identity is deliberate: it keeps the
/// runner's display dispatch shaped like the runtime display contract, which
/// has a hook for every scalar kind, even where no transformation is needed.
#[must_use]
pub fn display_text_payload(value: &str) -> &str {
    value
}

#[cfg(test)]
#[path = "display_test.rs"]
mod tests;
