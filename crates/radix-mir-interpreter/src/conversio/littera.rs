//! Unicode-scalar and decimal-digit conversion rows for `littera`.
//!
//! The parent dispatcher supplies an evaluated `Value`, hint symbols from the runner's interner,
//! and an optional recovery operand from the active MIR frame. A character arrives as `Char` or
//! as the byte carrier of an ASCII character. Ordinary integer input must name a single decimal
//! digit; `code` instead selects Unicode-scalar construction or extraction. Typechecking owns
//! which source/target pairs admit that hint; these helpers do not repeat target-width checks.
//!
//! Successful results are `Char`, `Int` for digits, or `UInt` for code points. Text must contain
//! exactly one Unicode scalar, not one byte or one grapheme cluster; no normalization is applied.
//! ASCII carriers must already satisfy their semantic byte range. Invalid input takes the
//! fallback or returns a conversion error at the supplied span. Local operations have no host
//! effects, but fallback evaluation delegates to the runner and may execute effectful MIR.
//! Whole-string and bounded-ASCII conversions remain in `scalar.rs`.

use super::{MirOperand, Runner, RunnerError, Span, Symbol, Value};
use radix_runtime_contract::trap::text as trap_text;

impl<H: super::super::Host + ?Sized> Runner<'_, H> {
    /// Build one Unicode scalar from a character, single-scalar string, or integer digit.
    ///
    /// Without `code`, integer carriers must be in 0..=9. With `code`, only `Int`/`UInt` carriers
    /// are accepted; their value must fit u32 and exclude surrogates and values above U+10FFFF.
    /// The caller supplies hints interned in this runner's interner; empty hints select digits.
    /// `Char` and single-scalar strings are accepted only without `code`: the code-point row
    /// requires an integer even when another carrier already denotes a valid character.
    /// Existing ASCII bytes are widened without another ASCII-range check.
    ///
    /// # Errors
    ///
    /// Empty/multiscalar text, invalid code points, out-of-range digits, and unsupported carriers
    /// take recovery if present, otherwise a conversion error. Recovery is evaluated lazily and
    /// returned without character validation; the caller must provide a correctly typed operand.
    /// Errors from recovery evaluation propagate.
    pub(crate) fn convert_to_littera(
        &mut self,
        value: Value,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let converted = if self.has_code_point_hint(params) {
            // `code` changes the interpretation of an integer, not the accepted text spelling.
            // Checked narrowing before `from_u32` excludes negative and oversized carriers.
            integer_value(&value)
                .and_then(|n| u32::try_from(n).ok())
                .and_then(char::from_u32)
        } else {
            match value {
                Value::Char(ch) => Some(ch),
                Value::Ascii(byte) => Some(char::from(byte)),
                Value::Str(text) => only_scalar(&text),
                other => integer_value(&other)
                    .and_then(|n| u32::try_from(n).ok())
                    .and_then(|digit| char::from_digit(digit, 10)),
            }
        };
        match converted {
            Some(ch) => Ok(Value::Char(ch)),
            None => self.recover_or_fail(recovery, span, trap_text::LITTERA_CONVERSION_FAILED),
        }
    }

    /// Read a radix-10 digit as `Int`, or a `code` scalar value as `UInt`.
    ///
    /// The parent selects this row only for character sources. There is no target type argument:
    /// typechecking must establish the permitted numeric target, including u32 for `code`.
    /// The digit row uses Rust's `char::to_digit(10)`, so only ASCII `0` through `9` qualify,
    /// not every Unicode character in a decimal-digit category. Neither row applies a numeric
    /// destination policy or narrows the returned carrier.
    ///
    /// # Errors
    ///
    /// A nondigit without `code` evaluates recovery or returns a conversion error. The code-point
    /// path is infallible for a Rust `char`; recovery errors propagate on the digit path.
    pub(crate) fn convert_littera_to_numerus(
        &mut self,
        ch: char,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if self.has_code_point_hint(params) {
            return Ok(Value::UInt(u64::from(u32::from(ch))));
        }
        match ch.to_digit(10) {
            Some(digit) => Ok(Value::Int(i64::from(digit))),
            None => self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("littera", "numerus"),
            ),
        }
    }

    /// Recognize `code` or `Code` anywhere in the interned parameter list.
    /// Empty lists and all other spellings return false; duplicate hints are not diagnosed.
    pub(super) fn has_code_point_hint(&self, params: &[Symbol]) -> bool {
        params
            .iter()
            .any(|param| radix_types::is_code_point_hint(self.interner.resolve(*param)))
    }
}

/// Extract a character carrier, widening ASCII bytes directly to the corresponding scalar.
///
/// Returns `None` for all other carriers, including a string containing just one scalar. The
/// caller, not this helper, establishes that the semantic source type uses a character row.
pub(super) fn littera_value(value: &Value) -> Option<char> {
    match value {
        Value::Char(ch) => Some(*ch),
        Value::Ascii(byte) => Some(char::from(*byte)),
        _ => None,
    }
}

/// Read only bounded integer carriers; i128 holds both their signed and unsigned ranges.
/// `None` includes `Magnus`, floats, and booleans: this row never rounds or coerces them.
fn integer_value(value: &Value) -> Option<i128> {
    match value {
        Value::Int(n) => Some(i128::from(*n)),
        Value::UInt(n) => Some(i128::from(*n)),
        _ => None,
    }
}

/// Reject empty strings and multiple scalars, including decomposed multiscalar graphemes.
fn only_scalar(text: &str) -> Option<char> {
    let mut chars = text.chars();
    let first = chars.next()?;
    chars.next().is_none().then_some(first)
}
