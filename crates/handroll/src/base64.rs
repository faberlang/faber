//! Standard Base64 (RFC 4648 §4) with MIME-style line wrapping.
//!
//! Decoding is strict about the alphabet and padding and lenient only about line breaks: every
//! ASCII whitespace byte is skipped, so a payload may be hard-wrapped at any width. Encoding wraps at
//! [`MIME_LINE_WIDTH`] characters, the width an email body uses. There is no URL-safe alphabet.

/// Characters per line in a wrapped encoding (RFC 2045).
pub const MIME_LINE_WIDTH: usize = 76;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Why a payload is not valid Base64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base64Error {
    /// A byte outside the alphabet, padding, and whitespace, at this offset in the input.
    InvalidByte { offset: usize },
    /// The number of non-whitespace characters is not a multiple of four.
    Truncated,
    /// `=` appears before the end, more than twice, or with nonzero leftover bits.
    InvalidPadding,
}

impl std::fmt::Display for Base64Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidByte { offset } => write!(f, "byte {offset} is not a Base64 character"),
            Self::Truncated => {
                f.write_str("the payload length is not a multiple of four characters")
            }
            Self::InvalidPadding => f.write_str("the `=` padding is misplaced"),
        }
    }
}

impl std::error::Error for Base64Error {}

/// Decode a standard-alphabet payload, skipping ASCII whitespace (line breaks included).
///
/// # Errors
///
/// Returns [`Base64Error`] for a byte outside the alphabet, a truncated final group, or misplaced
/// padding or nonzero padding bits.
pub fn decode(text: &str) -> Result<Vec<u8>, Base64Error> {
    let mut sextets = Vec::with_capacity(text.len());
    let mut padding = 0usize;
    for (offset, byte) in text.bytes().enumerate() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        if byte == b'=' {
            padding += 1;
            continue;
        }
        if padding > 0 {
            return Err(Base64Error::InvalidPadding);
        }
        let value = sextet(byte).ok_or(Base64Error::InvalidByte { offset })?;
        sextets.push(value);
    }
    if !(sextets.len() + padding).is_multiple_of(4) {
        return Err(Base64Error::Truncated);
    }
    let tail = sextets.len() % 4;
    if padding > 2 || (tail == 0 && padding != 0) || (tail != 0 && tail + padding != 4) {
        return Err(Base64Error::InvalidPadding);
    }
    let mut bytes = Vec::with_capacity(sextets.len() * 3 / 4);
    for group in sextets.chunks(4) {
        let word = group.iter().enumerate().fold(0u32, |word, (index, value)| {
            word | (u32::from(*value) << (18 - 6 * index))
        });
        let produced = group.len() - 1;
        // EDGE: canonical encodings leave the unused low bits of a short group at zero.
        if produced < 3 && word & (0x00ff_ffff >> (8 * produced)) != 0 {
            return Err(Base64Error::InvalidPadding);
        }
        bytes.extend(word.to_be_bytes()[1..=produced].iter().copied());
    }
    Ok(bytes)
}

/// Encode with padding, wrapped at [`MIME_LINE_WIDTH`] characters per line, each line ending in
/// `\n`. Empty input encodes to the empty string.
#[must_use]
pub fn encode_wrapped(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let word = chunk.iter().enumerate().fold(0u32, |word, (index, byte)| {
            word | (u32::from(*byte) << (16 - 8 * index))
        });
        for index in 0..4 {
            if index <= chunk.len() {
                let value = (word >> (18 - 6 * index)) & 0x3f;
                encoded.push(char::from(ALPHABET[value as usize]));
            } else {
                encoded.push('=');
            }
        }
    }
    let mut wrapped = String::with_capacity(encoded.len() + encoded.len() / MIME_LINE_WIDTH + 1);
    for line in encoded.as_bytes().chunks(MIME_LINE_WIDTH) {
        wrapped.extend(line.iter().map(|byte| char::from(*byte)));
        wrapped.push('\n');
    }
    wrapped
}

fn sextet(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
#[path = "base64_test.rs"]
mod tests;
