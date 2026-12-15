//! Escape validation and decoding for raw strings and backtick-template payloads.
//!
//! Inputs are UTF-8 contents without opening or closing delimiters; offsets returned by
//! validation are bytes relative to that payload, not to the source file. No interner or
//! source map is needed here. The scanner in `scan.rs` finds literal boundaries and calls
//! [`first_invalid_escape`] on terminated text and template literals before emitting raw
//! payload symbols. Delimiter-specific admission and decoding are separate operations:
//! the decoders do not enforce the delimiter's escape vocabulary.
//!
//! Guillemet literals `«…»` are backslash-raw: the scanner strips balanced nesting and the
//! leading-newline dedent, then [`canonical_guillemet_payload`] re-encodes the value in the
//! short-string escape vocabulary, so every consumer decoding a `String` symbol agrees.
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
/// after a backslash: `\"` inside `"…"` or ``\` `` inside a backtick template.
/// The other two are unknown escapes, rejected by [`first_invalid_escape`]. This
/// selection affects validation, not decoding; `«…»` is backslash-raw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextDelimiter {
    /// Double-quoted short string; admits `\"` as its delimiter escape.
    Quote,
    /// Guillemet block string; backslash-raw, so no escape is admitted and this
    /// delimiter is never validated by [`first_invalid_escape`].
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
/// This does not panic: permissive escape decoding cannot reject a Unicode escape;
/// if an internal mismatch violates that invariant, the original text is returned.
#[must_use]
pub fn decode_textus_literal(raw: &str) -> String {
    decode_escapes(raw, false).unwrap_or_else(|_| raw.to_owned())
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
        } else if ch == NEWLINE_GLYPH {
            decoded.push('\n');
        } else {
            decoded.push(ch);
        }
    }

    Ok(decoded)
}

/// Inline newline glyph `↵` (`U+21B5`); expands to LF in `"…"` and `«…»` literals.
pub const NEWLINE_GLYPH: char = '↵';

/// Outcome of decoding a terminated guillemet payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuillemetDecode {
    /// Canonical short-string spelling of the literal's value.
    Canonical(String),
    /// A one-based interior line is indented less than, or with other whitespace
    /// than, the closing `»` line's prefix.
    UnderIndented { line: u32 },
}

/// Expand the newline glyph within one piece of already-split text.
fn expand_newline_glyph(text: &str) -> String {
    if text.contains(NEWLINE_GLYPH) {
        text.chars()
            .map(|c| if c == NEWLINE_GLYPH { '\n' } else { c })
            .collect()
    } else {
        text.to_owned()
    }
}

/// Spell `↵` as `\u{21B5}` so the shared decoder leaves a backtick `forma`
/// payload's glyph literal (forma does not expand the glyph).
///
/// Escape pairing is honoured: an escaped glyph (`\↵`, an unknown escape the
/// permissive decoder preserves) becomes `\\\u{21B5}`.
#[must_use]
pub fn canonical_backtick_payload(raw: &str) -> String {
    if !raw.contains(NEWLINE_GLYPH) {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            out.push(ch);
            match chars.next() {
                Some(NEWLINE_GLYPH) => out.push_str(r"\\u{21B5}"),
                Some(next) => out.push(next),
                None => {}
            }
        } else if ch == NEWLINE_GLYPH {
            out.push_str(r"\u{21B5}");
        } else {
            out.push(ch);
        }
    }
    out
}

/// Apply leading-newline dedent on physical lines, then expand `↵` per line.
///
/// The glyph is expanded only within the resulting lines, never before the
/// physical-break detection, so `«↵…»` does not trigger dedent and a glyph
/// inside a dedented line is not itself dedented or indent-checked. `raw` is
/// the balanced text between the outer `«` and `»`; nested guillemets stay in
/// the value. The result is re-encoded in the short-string escape vocabulary
/// (backslash doubled, `"` kept raw) so [`decode_textus_literal`] yields it.
#[must_use]
pub fn canonical_guillemet_payload(raw: &str) -> GuillemetDecode {
    let Some(rest) = raw.strip_prefix("\r\n").or_else(|| raw.strip_prefix('\n')) else {
        return finish(expand_newline_glyph(raw));
    };
    // The closing line is the text after the last physical break in `rest`;
    // with no break at all, `rest` itself is that line.
    let (body, base) = match rest.rfind('\n') {
        Some(break_at) => {
            let body = &rest[..break_at];
            // A `\r` immediately before the break belongs to it (`\r\n`).
            (
                body.strip_suffix('\r').unwrap_or(body),
                &rest[break_at + 1..],
            )
        }
        None => ("", rest),
    };
    if !base.chars().all(|c| c == ' ' || c == '\t') {
        // Text shares the closing line: only the opening break was stripped.
        return finish(expand_newline_glyph(rest));
    }
    let mut out = String::with_capacity(body.len());
    let mut number: u32 = 1;
    for line in body.split_inclusive('\n') {
        let (content, terminator) = match line.strip_suffix('\n') {
            Some(without) => match without.strip_suffix('\r') {
                Some(content) => (content, "\r\n"),
                None => (without, "\n"),
            },
            None => (line, ""),
        };
        let blank = content.is_empty() || content.chars().all(|c| c == ' ' || c == '\t');
        match (blank, content.strip_prefix(base)) {
            (true, None) => {}
            (_, Some(stripped)) => out.push_str(&expand_newline_glyph(stripped)),
            (false, None) => return GuillemetDecode::UnderIndented { line: number },
        }
        out.push_str(terminator);
        number += 1;
    }
    finish(out)
}

/// Double backslashes so short-string decoding returns the value verbatim.
fn finish(text: String) -> GuillemetDecode {
    GuillemetDecode::Canonical(if text.contains('\\') {
        text.replace('\\', "\\\\")
    } else {
        text
    })
}

/// Encode a decoded value as a `"…"` literal body, escaping every special character.
#[must_use]
pub fn encode_textus_literal(decoded: &str) -> String {
    let mut out = String::with_capacity(decoded.len());
    for ch in decoded.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            NEWLINE_GLYPH => out.push_str("\\u{21B5}"),
            _ => out.push(ch),
        }
    }
    out
}

/// Whether `text` is spelled verbatim inside `«…»` with the same value.
///
/// Guillemets must stay balanced and the text must not open with a line break
/// (which would trigger the dedent) or contain the newline glyph.
#[must_use]
pub fn guillemet_raw_safe(text: &str) -> bool {
    let mut depth: i32 = 0;
    for ch in text.chars() {
        match ch {
            '«' => depth += 1,
            '»' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            NEWLINE_GLYPH => return false,
            _ => {}
        }
    }
    depth == 0 && !text.starts_with(['\n', '\r'])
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
