//! Decode preserved Faber text payloads for emitters that need literal contents.
//!
//! The input is the raw interner payload without source delimiters, not a target-language quoted
//! string. The owned output is decoded UTF-8 text, possibly containing NUL; target quoting and
//! byte layout remain the emitter's responsibility. The C emitter also uses this for literal
//! fragments of interpolation. No interner or other side table is accessed here.
//!
//! This is a permissive, pure renderer, not source validation: unknown escapes and malformed
//! Unicode prefixes are retained rather than diagnosed. Unicode scalar acceptance is delegated
//! to `radix_lexer::string_literal::try_decode_textus_literal`; delimiter-specific validation
//! belongs upstream. There is no I/O, shared state mutation or process execution.

use radix_lexer::string_literal::{NEWLINE_GLYPH, try_decode_textus_literal};

/// Decode one layer of escapes from a raw `textus` payload into an owned string.
///
/// Pass literal contents, not surrounding quotes and not an already decoded value. Empty input
/// yields an empty string. This function accepts all supported escaped delimiters regardless of
/// the authored delimiter and additionally decodes an escaped apostrophe.
///
/// Decodes `\\`, `\"`, `\'`, `\n`, `\t`, `\r`, `\»`, an escaped backtick and `\u{H…}`.
/// A bare newline glyph (`↵`, U+21B5) becomes LF, matching
/// [`decode_textus_literal`](radix_lexer::string_literal::decode_textus_literal).
/// An escaped glyph (`\↵`) stays a backslash plus the glyph. Unicode acceptance uses the
/// lexer's scalar decoder; this helper does not apply the lexer's delimiter-specific escape
/// validation. Unknown escape pairs and malformed `\u` prefixes are retained, as is a trailing
/// backslash. `\0` stays two characters; use `\u{0}` for NUL. Later valid escapes are still
/// decoded after malformed prefixes. The operation returns no diagnostics.
#[must_use]
pub fn unescape_faber_text(raw: &str) -> String {
    let mut decoded = String::new();
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            decoded.push(if ch == NEWLINE_GLYPH { '\n' } else { ch });
            continue;
        }
        let Some(next) = chars.next() else {
            decoded.push('\\');
            break;
        };
        match next {
            '\\' => decoded.push('\\'),
            '"' => decoded.push('"'),
            '\'' => decoded.push('\''),
            '»' => decoded.push('»'),
            '`' => decoded.push('`'),
            'n' => decoded.push('\n'),
            't' => decoded.push('\t'),
            'r' => decoded.push('\r'),
            'u' => match unicode_escape(&mut chars) {
                // A rejected prefix leaves the iterator untouched, so the
                // brace body is copied verbatim by later iterations instead
                // of being swallowed with the backslash.
                Some(scalar) => decoded.push(scalar),
                None => decoded.push_str("\\u"),
            },
            other => {
                decoded.push('\\');
                decoded.push(other);
            }
        }
    }
    decoded
}

/// Read `{H…}` after `\u`; `chars` advances only when the escape is well formed.
fn unicode_escape(chars: &mut std::str::Chars<'_>) -> Option<char> {
    // `{`, at most six hex digits, `}`: eight characters bound the scan. Work from the remaining
    // slice so rejection leaves the iterator untouched and the caller can preserve the prefix.
    let rest = chars.as_str();
    let (close, _) = rest.char_indices().take(8).find(|&(_, ch)| ch == '}')?;
    let decoded = try_decode_textus_literal(&format!("\\u{}", &rest[..=close])).ok()?;
    *chars = rest[close + 1..].chars();
    // An accepted `\u{…}` is exactly one scalar, so extracting after the
    // advance cannot strand the iterator past an empty payload.
    decoded.chars().next()
}

#[cfg(test)]
#[path = "text_literal_test.rs"]
mod tests;
#[cfg(test)]
#[path = "text_literal_unicode_escape_test.rs"]
mod unicode_escape_tests;
