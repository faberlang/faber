//! Escape validation and decoding for raw strings and backtick-template payloads.
//!
//! Inputs are UTF-8 contents without opening or closing delimiters; offsets returned by
//! validation are bytes relative to that payload, not to the source file. No interner or
//! source map is needed here. The scanner in `scan.rs` finds literal boundaries and calls
//! [`first_invalid_escape`] on terminated text and template literals before emitting raw
//! payload symbols. Delimiter-specific admission and decoding are separate operations:
//! the decoders do not enforce the delimiter's escape vocabulary.
//!
//! Decoding allocates owned text without Unicode normalization or template interpolation.
//! The permissive decoder preserves unknown escapes; the fallible decoder rejects only
//! malformed Unicode escapes. Callers needing full lexical validation must also use
//! [`first_invalid_escape`]. Errors and offsets are returned as data; these routines do no
//! I/O and emit no diagnostics themselves. Semantic analysis and later literal consumers
//! use the decoded contents; `ascii_literal` and `octeti_literal` own their own validation.

/// A malformed Unicode escape found by the fallible payload decoder.
///
/// This is not the full lexical error vocabulary: delimiter and unknown-escape
/// checks use [`first_invalid_escape`] instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextusLiteralError {
    /// `\u` lacks braces or 1–6 hexadecimal digits, or names a non-scalar value.
    ///
    /// Surrogates and values above `10FFFF` are rejected. The error carries no
    /// location; use [`first_invalid_escape`] when a payload byte offset is needed.
    InvalidUnicodeEscape,
}

/// Delimiter that owns a literal's escape contract.
///
/// Among delimiter characters, a literal accepts only its own closing delimiter
/// after a backslash: `\"` inside `"…"`, `\»` inside `«…»`, or ``\` `` inside
/// a backtick template. The other two are unknown escapes, rejected by
/// [`first_invalid_escape`]. This selection affects validation, not decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextDelimiter {
    /// Double-quoted short string; admits `\"` as its delimiter escape.
    Quote,
    /// Guillemet block string; admits `\»`, not `\«`, as its delimiter escape.
    Guillemet,
    /// Backtick-delimited template; admits an escaped backtick as its delimiter escape.
    Backtick,
}

/// Decode delimiter-free literal contents, preserving unrecognized escape pairs.
///
/// Decodes `\\`, `\"`, `\»`, ``\` ``, `\n`, `\t`, `\r`, and valid
/// `\u{…}` scalar escapes. All three escaped closing delimiters are decoded
/// regardless of the authored delimiter. This does not validate literal admission;
/// use [`first_invalid_escape`] with the actual delimiter before decoding source.
///
/// An unknown escape retains its backslash and following character; a trailing
/// backslash is retained too. A malformed `\u` retains that prefix and resumes
/// ordinary decoding at the following character. Empty input gives an empty
/// owned string. The input is neither stripped of delimiters nor normalized.
///
/// # Panics
///
/// This function's permissive mode cannot reject Unicode escapes; a panic
/// indicates an internal mismatch with that escape-validation invariant.
#[must_use]
pub fn decode_textus_literal(raw: &str) -> String {
    decode_escapes(raw, false).expect("permissive decoding cannot reject Unicode escapes")
}

/// Decode delimiter-free literal contents, rejecting malformed Unicode escapes.
///
/// Uses the same replacements as [`decode_textus_literal`], including all three
/// escaped closing delimiters. Other unknown escapes and a trailing backslash
/// are still preserved, not rejected. Success therefore proves only that every
/// encountered `\u` escape was a scalar escape, not full lexical validity.
/// Empty input produces an empty owned string; the source is not normalized.
///
/// # Errors
///
/// Returns [`TextusLiteralError::InvalidUnicodeEscape`] when a `\u` escape is
/// not `\u{H…}` with 1–6 hex digits naming a Unicode scalar.
pub fn try_decode_textus_literal(raw: &str) -> Result<String, TextusLiteralError> {
    decode_escapes(raw, true)
}

/// Find the first escape sequence in `raw` the delimiter does not allow.
///
/// After a backslash the only valid continuations are `\\`, the literal's own
/// delimiter, `n`, `t`, `r`, and `u{…}` with 1–6 hex digits naming a Unicode
/// scalar. Anything else is invalid, including a trailing backslash.
///
/// `None` means every escape is allowed, including when `raw` is empty or has no
/// escapes. This checks escapes only: it does not find delimiters, forbid raw
/// newlines, or validate template placeholders.
///
/// `Some((offset, character))` identifies the first offending backslash by its
/// payload-relative UTF-8 byte offset and the character following it. Malformed
/// Unicode escapes report `'u'`; a trailing backslash reports `'\\'`. No source
/// span or diagnostic is constructed.
#[must_use]
pub fn first_invalid_escape(raw: &str, delimiter: TextDelimiter) -> Option<(usize, char)> {
    let own = match delimiter {
        TextDelimiter::Quote => '"',
        TextDelimiter::Guillemet => '»',
        TextDelimiter::Backtick => '`',
    };

    let mut chars = raw.char_indices();
    while let Some((offset, ch)) = chars.next() {
        if ch != '\\' {
            continue;
        }
        let Some((_, escaped)) = chars.next() else {
            return Some((offset, '\\'));
        };
        if escaped == 'u' {
            // Validate the complete scalar escape without allocating decoded text.
            // Its braced hexadecimal tail cannot itself contain a valid escape.
            let mut rest = raw[offset + ch.len_utf8() + escaped.len_utf8()..].chars();
            if unicode_escape(&mut rest).is_none() {
                return Some((offset, 'u'));
            }
            continue;
        }
        let allowed = matches!(escaped, '\\' | 'n' | 't' | 'r') || escaped == own;
        if !allowed {
            return Some((offset, escaped));
        }
    }
    None
}

/// Shared replacement engine; `strict` changes only malformed Unicode handling.
///
/// Unknown pairs stay intact so decoding alone does not silently discard a
/// backslash that lexical validation would reject. With `strict == false` no
/// branch returns `Err`; the infallible wrapper asserts this invariant.
fn decode_escapes(raw: &str, strict: bool) -> Result<String, TextusLiteralError> {
    let mut decoded = String::new();
    let mut chars = raw.chars();

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let Some(next) = chars.next() else {
                decoded.push('\\');
                break;
            };
            match next {
                '\\' => decoded.push('\\'),
                '"' => decoded.push('"'),
                '»' => decoded.push('»'),
                '`' => decoded.push('`'),
                'n' => decoded.push('\n'),
                't' => decoded.push('\t'),
                'r' => decoded.push('\r'),
                'u' => match unicode_escape(&mut chars) {
                    Some(scalar) => decoded.push(scalar),
                    None if strict => return Err(TextusLiteralError::InvalidUnicodeEscape),
                    None => decoded.push_str("\\u"),
                },
                _ => {
                    decoded.push('\\');
                    decoded.push(next);
                }
            }
        } else {
            decoded.push(ch);
        }
    }

    Ok(decoded)
}

/// Read `{H…}` immediately after a consumed `\u`, accepting one Unicode scalar.
///
/// Accepts 1–6 ASCII hexadecimal digits, with either case and leading zeroes.
/// On `Some`, advances `chars` through the closing brace. On `None` (missing
/// braces, invalid digit count or digit, surrogate, or out-of-range value),
/// leaves `chars` untouched so permissive decoding can retain the source tail.
/// Shared with the ASCII decoder, which applies its narrower scalar range.
pub(crate) fn unicode_escape(chars: &mut std::str::Chars<'_>) -> Option<char> {
    const MAX_DIGITS: usize = 6;

    // Commit the iterator only after validating both syntax and scalar range;
    // otherwise permissive callers would lose bytes from the malformed escape.
    let mut ahead = chars.clone();
    if ahead.next()? != '{' {
        return None;
    }

    let mut value: u32 = 0;
    let mut digits = 0;
    loop {
        let ch = ahead.next()?;
        if ch == '}' {
            break;
        }
        digits += 1;
        if digits > MAX_DIGITS {
            return None;
        }
        value = value * 16 + ch.to_digit(16)?;
    }
    if digits == 0 {
        return None;
    }

    let scalar = char::from_u32(value)?;
    *chars = ahead;
    Some(scalar)
}

#[cfg(test)]
#[path = "string_literal_test.rs"]
mod tests;
