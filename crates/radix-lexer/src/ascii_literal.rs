//! Decoding and payload validation for single-quoted `ascii` literals.
//!
//! The scanner in `scan.rs` finds delimiters and interns the undecoded interior
//! as `TokenKind::AsciiString`. This module accepts that interior without quotes
//! and returns an owned ASCII string or a payload error, without source spans,
//! diagnostics, I/O, or interner mutation. Empty payloads are valid.
//!
//! Escaped controls are allowed; raw controls other than tab, carriage return,
//! and line feed are rejected. Payload validation does not prove that the source
//! was a terminated single-line literal: that remains the scanner's responsibility.
//! Semantic literal checking in `radix-semantic` turns these errors into spanned
//! diagnostics and checks destination capacity; decoding itself imposes no capacity.

/// First failure encountered while decoding an `ascii` payload.
///
/// Errors describe payload content, not source offsets. Callers retaining a
/// literal's token span can attach it when constructing diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsciiLiteralError {
    /// Unknown or incomplete escape, malformed Unicode escape, or escaped value above `0x7F`.
    InvalidEscape,
    /// Unescaped non-ASCII scalar, carrying the offending character.
    ///
    /// A non-ASCII control is reported as `UnescapedControl` instead.
    NonAsciiScalar(char),
    /// Raw control other than line feed, carriage return, or tab, carrying that character.
    UnescapedControl(char),
}

/// Decode an `ascii` literal's interior into an owned string of bytes in `0..=0x7F`.
///
/// Supply the undecoded payload with its surrounding single quotes already
/// removed. This function does not recognize delimiters: an unescaped quote in
/// `raw` is treated as payload text. Empty input returns an empty string.
///
/// Accepted escapes are `\\`, `\'`, `\n`, `\t`, `\r`, and `\u{H…}` with one to
/// six hexadecimal digits naming an ASCII scalar. Unicode escapes may encode
/// any ASCII control, including NUL and DEL. Raw tab, carriage return, and line
/// feed also pass through, even though the scanner rejects source newlines in
/// single-quoted literals. No Unicode normalization is performed.
///
/// # Errors
///
/// Returns the first [`AsciiLiteralError`] in payload order, discarding partial
/// output. Escape syntax and escaped values above `0x7F` yield `InvalidEscape`;
/// raw controls are checked before other raw non-ASCII scalars.
pub fn decode_ascii_literal(raw: &str) -> Result<String, AsciiLiteralError> {
    let mut decoded = String::new();
    let mut chars = raw.chars();

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let Some(next) = chars.next() else {
                return Err(AsciiLiteralError::InvalidEscape);
            };
            let scalar = match next {
                '\\' => '\\',
                '\'' => '\'',
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'u' => {
                    // Share Unicode escape syntax with text literals, but enforce the
                    // narrower ASCII range before admitting escaped controls below.
                    let Some(scalar) = crate::textus_literal::unicode_escape(&mut chars) else {
                        return Err(AsciiLiteralError::InvalidEscape);
                    };
                    if scalar as u32 > 0x7F {
                        return Err(AsciiLiteralError::InvalidEscape);
                    }
                    scalar
                }
                _ => return Err(AsciiLiteralError::InvalidEscape),
            };
            decoded.push(scalar);
            continue;
        }

        // Only raw controls are restricted here. Escaped controls have already
        // taken the branch above, so an explicit escape can represent any ASCII byte.
        if ch.is_control() && ch != '\n' && ch != '\r' && ch != '\t' {
            return Err(AsciiLiteralError::UnescapedControl(ch));
        }

        if ch as u32 > 0x7F {
            return Err(AsciiLiteralError::NonAsciiScalar(ch));
        }

        decoded.push(ch);
    }

    Ok(decoded)
}

#[cfg(test)]
#[path = "ascii_literal_test.rs"]
mod tests;
