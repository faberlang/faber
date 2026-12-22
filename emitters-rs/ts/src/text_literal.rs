//! TypeScript spelling of Faber `text` literals.
//!
//! The lexer keeps a literal's source escapes verbatim in the interner
//! payload, so a backend decodes the payload (the contract the MIR runner
//! follows) before it spells the value in its own string syntax. Spelling the
//! raw payload directly would escape the source's backslashes a second time
//! (`say \"hi\"` would reach the program as `say \\\"hi\\\"`).

use std::fmt::Write as _;

/// Spell `text` as a double-quoted JavaScript string literal.
///
/// Escapes the delimiter, the backslash, every control character, and U+2028 /
/// U+2029 (legal inside a string literal since ES2019 but a line terminator in
/// older engines and in many tools). Everything else is written as is.
pub(crate) fn ts_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') => {
                // Every such char is in the BMP, so `\uXXXX` is exact.
                write!(out, "\\u{:04x}", u32::from(ch)).ok();
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Spell the lexer payload of a `text` literal as a JavaScript string
/// literal: decode the source escapes first, then escape for JavaScript.
pub(crate) fn ts_text_literal(raw_payload: &str) -> String {
    ts_string_literal(&radix_lexer::string_literal::decode_textus_literal(
        raw_payload,
    ))
}

#[cfg(test)]
#[path = "text_literal_test.rs"]
mod tests;
