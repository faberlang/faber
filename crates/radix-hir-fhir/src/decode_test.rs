use super::*;
use crate::test_support::stub_artifact;
use postcard::to_allocvec as encode;

#[test]
fn decode_rejects_garbage_bytes_fail_closed() {
    let result = decode(b"\x00\x01\x02\xff\xfe\xfd");
    assert!(result.is_err(), "garbage bytes must fail closed");
}

#[test]
fn decode_rejects_truncated_payload() {
    let bytes = encode(&stub_artifact()).expect("encode artifact");
    let truncated = &bytes[..bytes.len() / 2];
    assert!(
        matches!(decode(truncated), Err(HirArtifactError::TruncatedArtifact)),
        "mid-payload truncation must be classified as Truncated"
    );
}

#[test]
fn encoded_artifact_carries_the_derived_shape_hash_right_after_the_version() {
    let bytes = encode(&stub_artifact()).expect("encode artifact");
    let (version, rest) = postcard::take_from_bytes::<u32>(&bytes).expect("version");
    let (hash, _rest) = postcard::take_from_bytes::<u64>(rest).expect("hash");
    assert_eq!(version, SCHEMA_VERSION);
    assert_eq!(hash, wire_shape_hash());
}

#[test]
fn binary_decoder_rejects_foreign_schema_before_reading_shape() {
    for version in [SCHEMA_VERSION - 1, SCHEMA_VERSION + 1] {
        let bytes = encode(&version).expect("encode version");
        assert!(
            matches!(decode(&bytes), Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) if found == version && expected == SCHEMA_VERSION)
        );
    }
}

#[test]
fn binary_decoder_rejects_foreign_shape_before_reading_payload() {
    let foreign = wire_shape_hash() ^ 1;
    let mut bytes = encode(&SCHEMA_VERSION).expect("encode version");
    bytes.extend(encode(&foreign).expect("encode shape"));
    assert!(
        matches!(decode(&bytes), Err(HirArtifactError::UnsupportedWireShape { found, expected }) if found == foreign && expected == wire_shape_hash())
    );
}
