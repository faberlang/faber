//! Hexadecimal payload decoding for pipe-delimited byte literals.
//!
//! The scanner in `scan.rs` matches pipes and interns their raw interior as
//! `TokenKind::OctetiString`; this module accepts the interior without pipes
//! and returns owned bytes in digit-pair order. ASCII whitespace is ignored,
//! even between two nibbles of a byte; the remaining text must be even-length
//! ASCII hexadecimal. Empty or whitespace-only input produces no bytes.
//!
//! Errors carry payload facts, not spans. Semantic literal checking in
//! `radix-semantic` attaches diagnostics; MIR lowering also uses this decoder
//! to materialize byte constants. There is no I/O, diagnostic emission, interner
//! mutation, destination-capacity check, or character-encoding interpretation.

/// Failure validating hexadecimal text, without a source position or partial output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OctetiLiteralError {
    /// First character that is neither an ASCII hex digit nor ASCII whitespace.
    ///
    /// The payload is the offending scalar; Unicode whitespace is not accepted.
    InvalidCharacter(char),
    /// An odd number of hex digits remains after removing ASCII whitespace.
    OddDigitCount,
}

/// Decode a pipe literal's undecoded interior into bytes, most-significant nibble first.
///
/// Supply `raw` without its surrounding pipes. Upper- and lowercase ASCII hex
/// digits are equivalent. `char::is_ascii_whitespace` characters are removed
/// before pairing, so `A B` decodes to the single byte `0xAB`; separators need
/// not fall on byte boundaries. Empty or whitespace-only input returns an empty
/// vector. There is no `0x` prefix, escape, or Unicode normalization support.
///
/// # Errors
///
/// Returns [`OctetiLiteralError::InvalidCharacter`] at the first disallowed
/// scalar, before checking digit parity. If all characters are allowed but
/// the digit count is odd, returns [`OctetiLiteralError::OddDigitCount`]. No
/// partially decoded bytes are returned.
pub fn decode_hex_bytes(raw: &str) -> Result<Vec<u8>, OctetiLiteralError> {
    let mut digits = String::new();

    // Filtering first permits whitespace inside a byte pair and makes invalid
    // characters take precedence over an otherwise odd digit count.
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if ch.is_ascii_hexdigit() {
            digits.push(ch);
        } else {
            return Err(OctetiLiteralError::InvalidCharacter(ch));
        }
    }

    if !digits.len().is_multiple_of(2) {
        return Err(OctetiLiteralError::OddDigitCount);
    }

    let mut bytes = Vec::with_capacity(digits.len() / 2);
    let mut hex = digits.chars();
    while let (Some(hi), Some(lo)) = (hex.next(), hex.next()) {
        bytes.push(hex_pair_byte(hi, lo)?);
    }

    Ok(bytes)
}

/// Combine two hexadecimal digits, reporting the high digit's failure first.
///
/// The caller has already checked ASCII hex syntax and even length. Keeping
/// conversion fallible here avoids a panic if this helper's inputs change.
fn hex_pair_byte(hi: char, lo: char) -> Result<u8, OctetiLiteralError> {
    let Some(hi) = hi.to_digit(16) else {
        return Err(OctetiLiteralError::InvalidCharacter(hi));
    };
    let Some(lo) = lo.to_digit(16) else {
        return Err(OctetiLiteralError::InvalidCharacter(lo));
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hex nibbles 0..=15 bound (hi << 4) | lo to u8"
    )]
    Ok(((hi << 4) | lo) as u8)
}

#[cfg(test)]
#[path = "byte_literal_test.rs"]
mod tests;
