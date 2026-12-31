use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;

use tempfile::TempDir;

use super::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, BlobStore,
    BlobStoreError, BlobVerifyOutcome, TMP_DIR_NAME,
};
use crate::ir_cache::{PayloadDigest, PayloadEncoding, Sha256Hex, StoreContractError};

fn make_store() -> (TempDir, BlobStore) {
    let dir = TempDir::new().expect("create temp dir");
    let store = BlobStore::new(dir.path().join("cache/v1"));
    (dir, store)
}

fn forge_digest(raw: &str, byte_len: u64) -> PayloadDigest {
    let sha256: Sha256Hex =
        serde_json::from_value(serde_json::Value::String(raw.to_owned())).expect("forge sha256");
    PayloadDigest {
        sha256,
        byte_len,
        encoding: PayloadEncoding::Text,
    }
}

#[test]
fn round_trip_publish_verify_and_read_including_empty_and_large_payloads() {
    let (_dir, store) = make_store();
    let payloads: &[(&[u8], PayloadEncoding)] = &[
        (b"", PayloadEncoding::Text),
        (b"(hir (module main))", PayloadEncoding::CompactText),
        (&[0xAB_u8; 40 * 1024], PayloadEncoding::Bfab),
    ];

    for (bytes, encoding) in payloads {
        let (digest, outcome) = store
            .publish_bytes(bytes, *encoding)
            .expect("publish payload bytes");
        assert!(matches!(outcome, BlobPublishOutcome::Published { .. }));

        let hex = digest.sha256.as_str();
        let expected_path = store
            .root()
            .join(BLOBS_DIR_NAME)
            .join(&hex[..2])
            .join(format!("{hex}.{BLOB_EXTENSION}"));
        assert_eq!(outcome.path(), expected_path.as_path());
        assert_eq!(
            store.blob_path(&digest.sha256).expect("blob path"),
            expected_path
        );
        assert!(expected_path.is_file());

        assert_eq!(
            store.verify_blob(&digest).expect("verify blob"),
            BlobVerifyOutcome::Valid
        );
        assert!(store.has_verified(&digest).expect("has verified"));

        let read = store.read_verified(&digest).expect("read verified");
        assert!(read.is_hit());
        assert_eq!(read.miss_reason(), None);
        assert_eq!(read.into_option().as_deref(), Some(*bytes));

        let second = store.publish(&digest, bytes).expect("idempotent republish");
        assert_eq!(
            second,
            BlobPublishOutcome::AlreadyPresent {
                path: expected_path
            }
        );
    }

    let tmp_entries: Vec<_> = fs::read_dir(store.tmp_dir())
        .expect("read tmp dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect tmp entries");
    assert!(
        tmp_entries.is_empty(),
        "staging directory must be empty after successful publishes"
    );
}

#[test]
fn missing_root_and_missing_blob_report_clean_miss_without_creating_dirs() {
    let (_dir, store) = make_store();
    let digest = PayloadDigest::compute(b"absent", PayloadEncoding::Text);

    assert!(!store.root().exists());
    assert_eq!(
        store.read_verified(&digest).expect("read missing root"),
        BlobReadOutcome::Miss(BlobMissReason::Missing)
    );
    assert_eq!(
        store.verify_blob(&digest).expect("verify missing root"),
        BlobVerifyOutcome::Miss(BlobMissReason::Missing)
    );
    assert!(
        !store
            .has_verified(&digest)
            .expect("has verified missing root")
    );
    assert!(
        !store.root().exists(),
        "reads must not create the store root directory"
    );
}

#[test]
fn publish_rejects_mismatched_length_or_digest_without_writing_blob() {
    let (_dir, store) = make_store();
    let bytes = b"canonical hir bytes";
    let valid = PayloadDigest::compute(bytes, PayloadEncoding::Text);

    let wrong_len = PayloadDigest {
        sha256: valid.sha256.clone(),
        byte_len: valid.byte_len + 1,
        encoding: valid.encoding,
    };
    assert_eq!(
        store.publish(&wrong_len, bytes),
        Err(BlobStoreError::LengthMismatch {
            expected: valid.byte_len + 1,
            actual: valid.byte_len,
        })
    );

    let other_digest = PayloadDigest::compute(b"different hir bytes", PayloadEncoding::Text);
    let wrong_sha = PayloadDigest {
        sha256: other_digest.sha256.clone(),
        byte_len: valid.byte_len,
        encoding: valid.encoding,
    };
    assert_eq!(
        store.publish(&wrong_sha, bytes),
        Err(BlobStoreError::DigestMismatch {
            expected: other_digest.sha256,
            actual: valid.sha256.clone(),
        })
    );
    assert!(!store.has_verified(&valid).expect("has verified"));
    assert!(!store.blobs_dir().exists());
}

#[test]
fn truncated_and_oversized_entries_are_rejected_and_healed_on_republish() {
    let (_dir, store) = make_store();
    let bytes = b"complete payload bytes for truncation check";
    let (digest, published) = store
        .publish_bytes(bytes, PayloadEncoding::Text)
        .expect("initial publish");
    let path = published.path().to_path_buf();

    // Truncate to a strict prefix.
    fs::write(&path, &bytes[..10]).expect("truncate blob");
    assert_eq!(
        store.read_verified(&digest).expect("read truncated"),
        BlobReadOutcome::Miss(BlobMissReason::LengthMismatch {
            expected: digest.byte_len,
            actual: 10,
        })
    );
    assert_eq!(
        store.verify_blob(&digest).expect("verify truncated"),
        BlobVerifyOutcome::Miss(BlobMissReason::LengthMismatch {
            expected: digest.byte_len,
            actual: 10,
        })
    );
    assert!(!store.has_verified(&digest).expect("has verified truncated"));

    // Republish heals the truncated file atomically.
    let healed = store.publish(&digest, bytes).expect("heal truncated");
    assert!(matches!(
        healed,
        BlobPublishOutcome::ReplacedCorrupt {
            reason: BlobMissReason::LengthMismatch { actual: 10, .. },
            ..
        }
    ));
    assert_eq!(
        store.read_verified(&digest).expect("read healed"),
        BlobReadOutcome::Hit(bytes.to_vec())
    );

    // Append trailing garbage.
    let mut extended = bytes.to_vec();
    extended.extend_from_slice(b"EXTRA");
    fs::write(&path, &extended).expect("extend blob");
    assert_eq!(
        store.read_verified(&digest).expect("read oversized"),
        BlobReadOutcome::Miss(BlobMissReason::LengthMismatch {
            expected: digest.byte_len,
            actual: extended.len() as u64,
        })
    );
    let healed_extended = store.publish(&digest, bytes).expect("heal oversized");
    assert!(matches!(
        healed_extended,
        BlobPublishOutcome::ReplacedCorrupt { .. }
    ));
    assert_eq!(
        store.read_verified(&digest).expect("read healed oversized"),
        BlobReadOutcome::Hit(bytes.to_vec())
    );
}

#[test]
fn wrong_digest_same_length_is_rejected_and_healed_on_republish() {
    let (_dir, store) = make_store();
    let bytes = b"exact-length-verified-payload";
    let (digest, published) = store
        .publish_bytes(bytes, PayloadEncoding::Text)
        .expect("initial publish");
    let path = published.path().to_path_buf();

    let mut corrupted = bytes.to_vec();
    corrupted[0] ^= 0x01;
    let corrupted_sha = Sha256Hex::of_bytes(&corrupted);
    fs::write(&path, &corrupted).expect("corrupt blob in place");

    assert_eq!(
        store.read_verified(&digest).expect("read corrupted"),
        BlobReadOutcome::Miss(BlobMissReason::DigestMismatch {
            expected: digest.sha256.clone(),
            actual: corrupted_sha.clone(),
        })
    );
    assert_eq!(
        store.verify_blob(&digest).expect("verify corrupted"),
        BlobVerifyOutcome::Miss(BlobMissReason::DigestMismatch {
            expected: digest.sha256.clone(),
            actual: corrupted_sha.clone(),
        })
    );
    assert!(!store.has_verified(&digest).expect("has verified corrupted"));

    let healed = store.publish(&digest, bytes).expect("heal wrong digest");
    assert_eq!(
        healed,
        BlobPublishOutcome::ReplacedCorrupt {
            path,
            reason: BlobMissReason::DigestMismatch {
                expected: digest.sha256.clone(),
                actual: corrupted_sha,
            },
        }
    );
    assert_eq!(
        store.read_verified(&digest).expect("read healed"),
        BlobReadOutcome::Hit(bytes.to_vec())
    );
}

#[test]
fn path_traversal_and_malformed_digests_are_refused_before_fs_access() {
    let (_dir, store) = make_store();
    let bad_inputs = [
        "",
        "ab",
        "../../etc/passwd",
        "a/b",
        "a\\b",
        &"A".repeat(64),
        &"a".repeat(63),
        &"a".repeat(65),
        &format!("{}g", "a".repeat(63)),
        &format!("{}\0", "a".repeat(63)),
    ];

    for raw in bad_inputs {
        let forged = forge_digest(raw, 0);
        assert!(
            matches!(
                store.blob_path(&forged.sha256),
                Err(BlobStoreError::InvalidDigest(
                    StoreContractError::InvalidDigest { .. }
                ))
            ),
            "blob_path must reject `{raw:?}`"
        );
        assert!(
            matches!(
                store.publish(&forged, b""),
                Err(BlobStoreError::InvalidDigest(
                    StoreContractError::InvalidDigest { .. }
                ))
            ),
            "publish must reject `{raw:?}`"
        );
        assert!(
            matches!(
                store.read_verified(&forged),
                Err(BlobStoreError::InvalidDigest(
                    StoreContractError::InvalidDigest { .. }
                ))
            ),
            "read_verified must reject `{raw:?}`"
        );
        assert!(
            matches!(
                store.verify_blob(&forged),
                Err(BlobStoreError::InvalidDigest(
                    StoreContractError::InvalidDigest { .. }
                ))
            ),
            "verify_blob must reject `{raw:?}`"
        );
        assert!(
            matches!(
                store.has_verified(&forged),
                Err(BlobStoreError::InvalidDigest(
                    StoreContractError::InvalidDigest { .. }
                ))
            ),
            "has_verified must reject `{raw:?}`"
        );
    }
    assert!(!store.root().exists());
}

#[test]
fn non_regular_entries_are_refused_on_read_and_publish() {
    let (_dir, store) = make_store();
    let bytes = b"directory-collision";
    let digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
    let blob_path = store.blob_path(&digest.sha256).expect("blob path");

    // Place a directory where the blob file belongs.
    fs::create_dir_all(&blob_path).expect("create dir at blob path");
    assert_eq!(
        store.read_verified(&digest).expect("read dir blob"),
        BlobReadOutcome::Miss(BlobMissReason::NotRegularFile {
            path: blob_path.clone()
        })
    );
    assert!(matches!(
        store.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));

    // Place a regular file where `blobs/` belongs in a separate store.
    let (_dir2, store2) = make_store();
    fs::create_dir_all(store2.root()).expect("create root");
    fs::write(store2.blobs_dir(), b"not-a-dir").expect("write file at blobs path");
    assert_eq!(
        store2.read_verified(&digest).expect("read file blobs dir"),
        BlobReadOutcome::Miss(BlobMissReason::NotRegularFile {
            path: store2.blobs_dir()
        })
    );
    assert!(matches!(
        store2.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));
}

#[cfg(unix)]
#[test]
fn symlinks_on_blob_file_shard_dir_blobs_dir_and_tmp_dir_are_rejected() {
    use std::os::unix::fs::symlink;

    let (temp, store) = make_store();
    let bytes = b"symlink-escape-payload";
    let digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
    let blob_path = store.blob_path(&digest.sha256).expect("blob path");
    let shard_dir = blob_path.parent().expect("shard dir").to_path_buf();

    // 1. Live symlink at blob file pointing to an outside file with matching bytes.
    let outside_file = temp.path().join("outside.blob");
    fs::write(&outside_file, bytes).expect("write outside file");
    fs::create_dir_all(&shard_dir).expect("create shard dir");
    symlink(&outside_file, &blob_path).expect("symlink blob file");
    assert_eq!(
        store.read_verified(&digest).expect("read symlink blob"),
        BlobReadOutcome::Miss(BlobMissReason::SymlinkEscape {
            path: blob_path.clone()
        })
    );
    assert!(matches!(
        store.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));
    assert_eq!(fs::read(&outside_file).expect("read outside"), bytes);

    // 2. Dangling symlink at blob file must still report SymlinkEscape, not Missing.
    fs::remove_file(&blob_path).expect("remove live symlink");
    symlink(temp.path().join("does-not-exist"), &blob_path).expect("dangling symlink");
    assert_eq!(
        store.read_verified(&digest).expect("read dangling symlink"),
        BlobReadOutcome::Miss(BlobMissReason::SymlinkEscape {
            path: blob_path.clone()
        })
    );
    assert!(matches!(
        store.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));

    // 3. Symlink at shard directory.
    let (_temp2, store2) = make_store();
    let outside_dir = temp.path().join("outside_shard");
    fs::create_dir_all(&outside_dir).expect("create outside shard");
    fs::create_dir_all(store2.blobs_dir()).expect("create blobs dir");
    let shard_link = store2.blobs_dir().join(&digest.sha256.as_str()[..2]);
    symlink(&outside_dir, &shard_link).expect("symlink shard dir");
    assert_eq!(
        store2.read_verified(&digest).expect("read symlink shard"),
        BlobReadOutcome::Miss(BlobMissReason::SymlinkEscape {
            path: shard_link.clone()
        })
    );
    assert!(matches!(
        store2.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));

    // 4. Symlink at `blobs/`.
    let (_temp3, store3) = make_store();
    fs::create_dir_all(store3.root()).expect("create store3 root");
    symlink(&outside_dir, store3.blobs_dir()).expect("symlink blobs dir");
    assert_eq!(
        store3.read_verified(&digest).expect("read symlink blobs"),
        BlobReadOutcome::Miss(BlobMissReason::SymlinkEscape {
            path: store3.blobs_dir()
        })
    );
    assert!(matches!(
        store3.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));

    // 5. Symlink at `tmp/`.
    let (_temp4, store4) = make_store();
    fs::create_dir_all(store4.root()).expect("create store4 root");
    symlink(&outside_dir, store4.tmp_dir()).expect("symlink tmp dir");
    assert!(matches!(
        store4.publish(&digest, bytes),
        Err(BlobStoreError::UnsafePath { .. })
    ));
}

#[test]
fn concurrent_identical_publishers_both_succeed_and_reader_gets_verified_bytes() {
    for round in 0..8 {
        let (_dir, store) = make_store();
        let payload = format!("concurrent-payload-round-{round}-{}", "x".repeat(4096)).into_bytes();
        let digest = PayloadDigest::compute(&payload, PayloadEncoding::CompactText);

        let store_a = Arc::new(store.clone());
        let store_b = Arc::new(store.clone());
        let digest_a = digest.clone();
        let digest_b = digest.clone();
        let payload_a = payload.clone();
        let payload_b = payload.clone();
        let barrier = Arc::new(Barrier::new(2));
        let barrier_a = Arc::clone(&barrier);
        let barrier_b = Arc::clone(&barrier);

        let handle_a = thread::spawn(move || {
            barrier_a.wait();
            store_a.publish(&digest_a, &payload_a)
        });
        let handle_b = thread::spawn(move || {
            barrier_b.wait();
            store_b.publish(&digest_b, &payload_b)
        });

        let outcome_a = handle_a
            .join()
            .expect("thread a panicked")
            .expect("writer a publish");
        let outcome_b = handle_b
            .join()
            .expect("thread b panicked")
            .expect("writer b publish");

        assert_eq!(outcome_a.path(), outcome_b.path());
        assert_eq!(
            store.read_verified(&digest).expect("read after race"),
            BlobReadOutcome::Hit(payload)
        );
        let tmp_entries: Vec<_> = fs::read_dir(store.tmp_dir())
            .expect("read tmp dir after race")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect tmp entries");
        assert!(
            tmp_entries.is_empty(),
            "concurrent publishers must clean up all staging files"
        );
    }
}

#[test]
fn interrupted_write_in_tmp_is_a_miss_and_unrelated_files_survive() {
    let (_dir, store) = make_store();
    let keep_bytes = b"unrelated-verified-blob";
    let (keep_digest, keep_outcome) = store
        .publish_bytes(keep_bytes, PayloadEncoding::Text)
        .expect("publish unrelated blob");

    let target_bytes = b"interrupted-before-rename-payload";
    let target_digest = PayloadDigest::compute(target_bytes, PayloadEncoding::Text);

    // Simulate a writer that crashed after writing partial bytes into `<root>/tmp/`.
    let tmp_dir = store.root().join(TMP_DIR_NAME);
    fs::create_dir_all(&tmp_dir).expect("ensure tmp dir");
    let stray_tmp = tmp_dir.join(format!(
        "stage-99999-0-{}.tmp",
        &target_digest.sha256.as_str()[..12]
    ));
    fs::write(&stray_tmp, &target_bytes[..7]).expect("write stray partial temp file");

    let unrelated_tmp = tmp_dir.join("unrelated-note.txt");
    fs::write(&unrelated_tmp, b"keep-me").expect("write unrelated file in tmp");

    // Readers must not accept or surface the partial temp file.
    assert_eq!(
        store
            .read_verified(&target_digest)
            .expect("read interrupted target"),
        BlobReadOutcome::Miss(BlobMissReason::Missing)
    );
    assert!(
        !store
            .blob_path(&target_digest.sha256)
            .expect("target path")
            .exists()
    );

    // Unrelated verified blob and unrelated files survive untouched.
    assert_eq!(
        store
            .read_verified(&keep_digest)
            .expect("read unrelated blob"),
        BlobReadOutcome::Hit(keep_bytes.to_vec())
    );
    assert!(keep_outcome.path().is_file());
    assert_eq!(
        fs::read(&unrelated_tmp).expect("read unrelated tmp"),
        b"keep-me"
    );
    assert_eq!(
        fs::read(&stray_tmp).expect("stray tmp untouched by read"),
        &target_bytes[..7]
    );

    // Later clean publication of target succeeds without disturbing unrelated files.
    let published = store
        .publish(&target_digest, target_bytes)
        .expect("publish after interrupted write");
    assert!(matches!(published, BlobPublishOutcome::Published { .. }));
    assert_eq!(
        store
            .read_verified(&target_digest)
            .expect("read published target"),
        BlobReadOutcome::Hit(target_bytes.to_vec())
    );
    assert_eq!(
        store
            .read_verified(&keep_digest)
            .expect("unrelated blob still intact"),
        BlobReadOutcome::Hit(keep_bytes.to_vec())
    );
    assert_eq!(
        fs::read(&unrelated_tmp).expect("unrelated tmp still intact"),
        b"keep-me"
    );
}

#[test]
fn v2_store_compresses_hir_text_and_passes_through_incompressible_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = BlobStore::new_v2(dir.path());

    let mut hir_text = String::from("+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(\n");
    for i in 0..250 {
        hir_text.push_str(&format!(
            "  (node (id {i}) (kind call) (callee \"helper\") (arg (var x)) (arg (lit int 1)))\n"
        ));
    }
    hir_text.push_str(")\n");
    let hir_bytes = hir_text.as_bytes();

    let (hir_digest, hir_outcome) = store
        .publish_bytes(hir_bytes, PayloadEncoding::Text)
        .expect("publish compressed hir");
    assert!(matches!(hir_outcome, BlobPublishOutcome::Published { .. }));
    assert_eq!(hir_digest.byte_len, hir_bytes.len() as u64);

    let on_disk_len = fs::metadata(hir_outcome.path()).expect("stat").len();
    let ratio = hir_bytes.len() as f64 / on_disk_len as f64;
    assert!(
        ratio >= 5.0,
        "expected >=5x on-disk compression, got {ratio:.2}x ({} -> {on_disk_len})",
        hir_bytes.len()
    );
    let header = crate::ir_cache::inspect_v2_envelope_file(hir_outcome.path()).expect("header");
    assert_eq!(header.codec, crate::ir_cache::BlobCodec::Zstd);
    assert_eq!(header.uncompressed_len, hir_bytes.len() as u64);

    assert_eq!(
        store.read_verified(&hir_digest).expect("read v2 hir"),
        BlobReadOutcome::Hit(hir_bytes.to_vec())
    );
    assert!(store.has_verified(&hir_digest).expect("verify v2 hir"));

    // Tiny bytes use raw passthrough automatically.
    let tiny = b"small";
    let (tiny_digest, tiny_outcome) = store
        .publish_bytes(tiny, PayloadEncoding::Text)
        .expect("publish tiny");
    let tiny_header =
        crate::ir_cache::inspect_v2_envelope_file(tiny_outcome.path()).expect("tiny header");
    assert_eq!(tiny_header.codec, crate::ir_cache::BlobCodec::Raw);
    assert_eq!(
        store.read_verified(&tiny_digest).expect("read tiny"),
        BlobReadOutcome::Hit(tiny.to_vec())
    );

    // Idempotent republish returns AlreadyPresent.
    assert!(matches!(
        store
            .publish(&hir_digest, hir_bytes)
            .expect("republish idempotent"),
        BlobPublishOutcome::AlreadyPresent { .. }
    ));
}

#[test]
fn v2_store_fails_closed_on_envelope_and_digest_corruption_and_heals_on_republish() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = BlobStore::new_v2(dir.path());

    let mut payload = String::new();
    for i in 0..120 {
        payload.push_str(&format!("(stmt {i} (assign x (+ x 1)))\n"));
    }
    let bytes = payload.as_bytes();
    let (digest, outcome) = store
        .publish_bytes(bytes, PayloadEncoding::Text)
        .expect("publish v2");
    let blob_path = outcome.path().to_path_buf();
    let valid_env = fs::read(&blob_path).expect("read valid envelope");

    // 1. Bad magic
    let mut bad_magic = valid_env.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    fs::write(&blob_path, &bad_magic).expect("write bad magic");
    assert!(matches!(
        store.read_verified(&digest).expect("read bad magic"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 2. Unsupported envelope version
    let mut bad_ver = valid_env.clone();
    bad_ver[4..6].copy_from_slice(&7_u16.to_le_bytes());
    fs::write(&blob_path, &bad_ver).expect("write bad version");
    assert!(matches!(
        store.read_verified(&digest).expect("read bad version"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 3. Unknown codec tag
    let mut bad_codec = valid_env.clone();
    bad_codec[6] = 9;
    fs::write(&blob_path, &bad_codec).expect("write bad codec");
    assert!(matches!(
        store.read_verified(&digest).expect("read bad codec"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 4. Oversized declared uncompressed length (fails before allocating)
    let mut huge = valid_env.clone();
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&blob_path, &huge).expect("write huge header");
    assert!(matches!(
        store.read_verified(&digest).expect("read huge header"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 5. Truncated compressed stream
    let trunc = &valid_env[..valid_env.len() - 4];
    fs::write(&blob_path, trunc).expect("write truncated");
    assert!(matches!(
        store.read_verified(&digest).expect("read truncated"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 6. Trailing garbage bytes
    let mut trailing = valid_env.clone();
    trailing.push(0xFF);
    fs::write(&blob_path, &trailing).expect("write trailing");
    assert!(matches!(
        store.read_verified(&digest).expect("read trailing"),
        BlobReadOutcome::Miss(BlobMissReason::InvalidEnvelope { .. })
    ));

    // 7. Valid envelope containing different bytes of the exact same uncompressed length (SHA-256 mismatch)
    let mut altered = bytes.to_vec();
    altered[0] = b'[';
    let altered_env = crate::ir_cache::encode_v2_envelope(&altered)
        .expect("encode altered")
        .bytes;
    fs::write(&blob_path, &altered_env).expect("write altered");
    assert!(matches!(
        store.read_verified(&digest).expect("read altered"),
        BlobReadOutcome::Miss(BlobMissReason::DigestMismatch { .. })
    ));

    // Republish heals the corrupt v2 blob atomically.
    let healed = store.publish(&digest, bytes).expect("republish heal");
    assert!(matches!(healed, BlobPublishOutcome::ReplacedCorrupt { .. }));
    assert_eq!(
        store.read_verified(&digest).expect("read healed"),
        BlobReadOutcome::Hit(bytes.to_vec())
    );
}
