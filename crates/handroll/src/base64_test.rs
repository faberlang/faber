//! RFC 4648 vectors, MIME wrapping, and strict rejection.

use super::{Base64Error, MIME_LINE_WIDTH, decode, encode_wrapped};

const VECTORS: [(&str, &str); 7] = [
    ("", ""),
    ("f", "Zg=="),
    ("fo", "Zm8="),
    ("foo", "Zm9v"),
    ("foob", "Zm9vYg=="),
    ("fooba", "Zm9vYmE="),
    ("foobar", "Zm9vYmFy"),
];

#[test]
fn rfc_4648_vectors_round_trip() {
    for (plain, encoded) in VECTORS {
        assert_eq!(decode(encoded), Ok(plain.as_bytes().to_vec()), "{encoded}");
        assert_eq!(encode_wrapped(plain.as_bytes()).trim_end(), encoded);
    }
}

#[test]
fn encoding_wraps_at_the_mime_width_and_decoding_ignores_line_breaks() {
    let bytes: Vec<u8> = (0..=255).collect();
    let wrapped = encode_wrapped(&bytes);
    assert!(wrapped.lines().all(|line| line.len() <= MIME_LINE_WIDTH));
    assert_eq!(wrapped.lines().next().map(str::len), Some(MIME_LINE_WIDTH));
    assert_eq!(decode(&wrapped), Ok(bytes.clone()));
    assert_eq!(decode(&wrapped.replace('\n', "\r\n")), Ok(bytes));
}

#[test]
fn rejects_bad_bytes_truncation_and_padding() {
    assert_eq!(decode("Zm9v!"), Err(Base64Error::InvalidByte { offset: 4 }));
    assert_eq!(decode("Zm9"), Err(Base64Error::Truncated));
    assert_eq!(decode("Zg=a"), Err(Base64Error::InvalidPadding));
    assert_eq!(decode("Z==="), Err(Base64Error::InvalidPadding));
    assert_eq!(decode("Zm9v===="), Err(Base64Error::InvalidPadding));
    // `Zh==` carries nonzero leftover bits; the canonical spelling of "f" is `Zg==`.
    assert_eq!(decode("Zh=="), Err(Base64Error::InvalidPadding));
}
