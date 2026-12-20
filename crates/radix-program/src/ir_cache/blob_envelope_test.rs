use std::io::Cursor;

use super::{
    BlobCodec, BlobEnvelopeError, BlobEnvelopeHeader, BlobEnvelopeLimits, ENVELOPE_FLAGS_NONE,
    ENVELOPE_HEADER_LEN, ENVELOPE_MAGIC, ENVELOPE_SCHEMA_VERSION, decode_v2_header,
    decode_v2_to_vec, encode_v2_envelope, stream_decode_v2_reader,
};

fn realistic_hir_fixture() -> Vec<u8> {
    let mut s = String::from("+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(\n  artifact\n");
    for i in 0..200 {
        s.push_str(&format!(
            "  (decl (id {i}) (name \"fn_{i}\") (kind function) (vis public) (params (param x int)) (ret int) (body (ret (binop add (var x) (lit int 1)))))\n"
        ));
    }
    s.push_str(")\n");
    s.into_bytes()
}

fn pseudo_random_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push((state >> 24) as u8);
    }
    out
}

#[test]
fn compressible_hir_uses_zstd_with_large_reduction() {
    let raw = realistic_hir_fixture();
    let prepared = encode_v2_envelope(&raw).expect("encode");
    assert_eq!(prepared.codec, BlobCodec::Zstd);
    let ratio = raw.len() as f64 / prepared.bytes.len() as f64;
    assert!(
        ratio >= 5.0,
        "expected >=5x compression on HIR fixture, got {ratio:.2}x ({} -> {})",
        raw.len(),
        prepared.bytes.len()
    );

    let (header, decoded) = decode_v2_to_vec(
        &mut Cursor::new(&prepared.bytes),
        prepared.stored_len(),
        BlobEnvelopeLimits::default(),
        Some(raw.len() as u64),
    )
    .expect("decode");
    assert_eq!(header.codec, BlobCodec::Zstd);
    assert_eq!(header.uncompressed_len, raw.len() as u64);
    assert_eq!(decoded, raw);
}

#[test]
fn empty_tiny_and_incompressible_payloads_fall_back_to_raw() {
    let cases = vec![
        Vec::new(),
        b"tiny".to_vec(),
        b"just under threshold bytes 1234567890".to_vec(),
        pseudo_random_bytes(4096),
    ];

    for raw in cases {
        let prepared = encode_v2_envelope(&raw).expect("encode");
        assert_eq!(prepared.codec, BlobCodec::Raw);
        assert_eq!(prepared.bytes.len(), ENVELOPE_HEADER_LEN + raw.len());

        let (header, decoded) = decode_v2_to_vec(
            &mut Cursor::new(&prepared.bytes),
            prepared.stored_len(),
            BlobEnvelopeLimits::default(),
            Some(raw.len() as u64),
        )
        .expect("decode");
        assert_eq!(header.codec, BlobCodec::Raw);
        assert_eq!(header.stored_payload_len, raw.len() as u64);
        assert_eq!(decoded, raw);
    }
}

#[test]
fn header_validation_rejects_bad_magic_version_codec_flags_and_raw_mismatch() {
    let valid = BlobEnvelopeHeader {
        version: ENVELOPE_SCHEMA_VERSION,
        codec: BlobCodec::Zstd,
        flags: ENVELOPE_FLAGS_NONE,
        uncompressed_len: 100,
        stored_payload_len: 20,
    }
    .to_bytes();

    // Bad magic
    let mut bad_magic = valid;
    bad_magic[0..4].copy_from_slice(b"XXXX");
    assert!(matches!(
        decode_v2_header(&bad_magic),
        Err(BlobEnvelopeError::BadMagic { .. })
    ));

    // Unsupported version
    let mut bad_version = valid;
    bad_version[4..6].copy_from_slice(&99_u16.to_le_bytes());
    assert!(matches!(
        decode_v2_header(&bad_version),
        Err(BlobEnvelopeError::UnsupportedVersion { found: 99 })
    ));

    // Unknown codec
    let mut bad_codec = valid;
    bad_codec[6] = 42;
    assert!(matches!(
        decode_v2_header(&bad_codec),
        Err(BlobEnvelopeError::UnknownCodec { tag: 42 })
    ));

    // Non-zero flags
    let mut bad_flags = valid;
    bad_flags[7] = 1;
    assert!(matches!(
        decode_v2_header(&bad_flags),
        Err(BlobEnvelopeError::UnsupportedFlags { flags: 1 })
    ));

    // Raw payload length mismatch
    let mut raw_mismatch = valid;
    raw_mismatch[6] = BlobCodec::Raw.tag();
    assert!(matches!(
        decode_v2_header(&raw_mismatch),
        Err(BlobEnvelopeError::RawLengthMismatch { .. })
    ));

    // Sanity: valid magic constant matches
    assert_eq!(&valid[0..4], &ENVELOPE_MAGIC);
}

#[test]
fn oversized_uncompressed_and_stored_lengths_fail_before_allocation() {
    let raw = realistic_hir_fixture();
    let mut env = encode_v2_envelope(&raw).expect("encode").bytes;
    let file_len = env.len() as u64;

    // Tamper header to claim u64::MAX uncompressed length — must reject without OOM.
    env[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&env),
            file_len,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::UncompressedLengthTooLarge { .. })
    ));

    // Custom tight bound
    let tight = BlobEnvelopeLimits {
        max_stored_bytes: 100,
        max_uncompressed_bytes: 1000,
    };
    assert!(matches!(
        decode_v2_to_vec(&mut Cursor::new(&env), file_len, tight, None),
        Err(BlobEnvelopeError::StoredLengthTooLarge { .. })
    ));

    // Tamper header to claim slightly different uncompressed length than expected digest
    let mut mismatch_env = encode_v2_envelope(&raw).expect("encode").bytes;
    let wrong_len = (raw.len() as u64) + 1;
    mismatch_env[8..16].copy_from_slice(&wrong_len.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&mismatch_env),
            mismatch_env.len() as u64,
            BlobEnvelopeLimits::default(),
            Some(raw.len() as u64),
        ),
        Err(BlobEnvelopeError::ExpectedLengthMismatch { .. })
    ));
}

#[test]
fn truncated_header_truncated_stream_trailing_garbage_and_multi_frame_fail_closed() {
    let raw = realistic_hir_fixture();
    let prepared = encode_v2_envelope(&raw).expect("encode");

    // Truncated header
    let short_header = &prepared.bytes[..10];
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(short_header),
            short_header.len() as u64,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::TruncatedHeader { actual: 10 })
    ));

    // Truncated compressed payload with header updated to match truncated length
    let mut trunc = prepared.bytes[..prepared.bytes.len() - 5].to_vec();
    let trunc_payload_len = (trunc.len() - ENVELOPE_HEADER_LEN) as u64;
    trunc[16..24].copy_from_slice(&trunc_payload_len.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&trunc),
            trunc.len() as u64,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::TruncatedPayload { .. })
    ));

    // Trailing garbage bytes past header stored_payload_len
    let mut with_extra = prepared.bytes.clone();
    with_extra.push(0xAA);
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&with_extra),
            with_extra.len() as u64,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::FileLengthMismatch { .. })
    ));

    // Trailing garbage bytes included inside stored_payload_len (after valid zstd frame)
    let mut trailing_inside = prepared.bytes.clone();
    trailing_inside.push(0xBB);
    let new_payload_len = (trailing_inside.len() - ENVELOPE_HEADER_LEN) as u64;
    trailing_inside[16..24].copy_from_slice(&new_payload_len.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&trailing_inside),
            trailing_inside.len() as u64,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::TrailingBytes { .. })
    ));

    // Concatenated second valid zstd frame included inside stored_payload_len
    let mut two_frames = prepared.bytes.clone();
    two_frames.extend_from_slice(&prepared.bytes[ENVELOPE_HEADER_LEN..]);
    let two_payload_len = (two_frames.len() - ENVELOPE_HEADER_LEN) as u64;
    two_frames[16..24].copy_from_slice(&two_payload_len.to_le_bytes());
    assert!(matches!(
        stream_decode_v2_reader(
            &mut Cursor::new(&two_frames),
            two_frames.len() as u64,
            BlobEnvelopeLimits::default(),
            None,
            |_| {},
        ),
        Err(BlobEnvelopeError::TrailingBytes { .. })
    ));
}

#[test]
fn decoded_length_mismatch_against_header_fails_closed() {
    let raw = realistic_hir_fixture();
    let mut env = encode_v2_envelope(&raw).expect("encode").bytes;
    let file_len = env.len() as u64;

    // Claim 1 fewer uncompressed byte than the valid zstd stream actually produces.
    let shorter = (raw.len() as u64) - 1;
    env[8..16].copy_from_slice(&shorter.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&env),
            file_len,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::DecodedLengthMismatch { .. })
    ));

    // Claim 1 more uncompressed byte than the valid zstd stream actually produces.
    let longer = (raw.len() as u64) + 1;
    env[8..16].copy_from_slice(&longer.to_le_bytes());
    assert!(matches!(
        decode_v2_to_vec(
            &mut Cursor::new(&env),
            file_len,
            BlobEnvelopeLimits::default(),
            None,
        ),
        Err(BlobEnvelopeError::DecodedLengthMismatch { .. })
    ));
}
