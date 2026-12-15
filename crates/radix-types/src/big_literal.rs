//! Exact integer literal parsing shared by semantic lowering and constant folding.
//!
//! Input is decimal text or a hexadecimal, octal, or binary spelling with a radix prefix.
//! Optional `_` digit separators are stripped before parsing. Output is an owned, non-negative
//! [`Magnus`]; invalid text returns `None` without diagnostics. There is no fixed-width range
//! check or folding budget here.
//!
//! The lexer preserves authored literal spelling on big-integer tokens; `radix-semantic`
//! literal lowering uses this parser to normalize large integers to decimal HIR payloads.
//! Arithmetic and rendering belong to `handroll`; this module only selects the radix and
//! excludes source-level signs. It allocates memory but performs no I/O.

use handroll::Radix;

/// Shared arbitrary-precision integer and its arithmetic/parsing error type, owned by `handroll`.
pub use handroll::{Magnus, MagnusError};

/// Parse an unsigned integer spelling into an exact owned value.
///
/// Accepts ASCII decimal digits or a `0x`, `0o`, or `0b` prefix (either case) followed by
/// digits of that radix. Leading zeros and `_` digit separators are accepted. Signs,
/// whitespace, empty digits, and out-of-radix digits return `None`; even a sign after the
/// prefix is refused. Values fitting `u64` are accepted too. No bit-length ceiling is imposed
/// by this wrapper; callers that bound constant-folding work must apply their own budget.
#[must_use]
pub fn parse_big_literal(text: &str) -> Option<Magnus> {
    let (radix, digits) = match text.get(..2) {
        Some("0x" | "0X") => (Radix::Hex, &text[2..]),
        Some("0o" | "0O") => (Radix::Oct, &text[2..]),
        Some("0b" | "0B") => (Radix::Bin, &text[2..]),
        _ => (Radix::Dec, text),
    };
    // Magnus accepts signed numbers, but a source literal's sign belongs to unary syntax.
    if digits.is_empty() || digits.starts_with(['+', '-']) {
        return None;
    }
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    if clean.is_empty() {
        return None;
    }
    Magnus::parse_radix(&clean, radix).ok()
}

#[cfg(test)]
#[path = "big_literal_test.rs"]
mod tests;
