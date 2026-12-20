//! Unit tests for `clean_ir_cache_at`, wasm fragment trimming, and symlink/unexpected-file safety.

use std::fs;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use radix::program::ir_cache::{
    GenerationStore, MaintenanceError, PINS_DIR_NAME, STORE_RELATIVE_ROOT,
};

use super::{
    CHECK_DIR_NAME, TEST_DIR_NAME, WASM_FRAGMENTS_DIR_NAME, clean_ir_cache_at,
    measure_wasm_fragments_bytes_if_exists, trim_wasm_fragments_to_budget,
};

const EMITTER_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn clean_removes_wasm_fragments_check_and_test_while_preserving_unexpected_and_symlinks() {
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join(STORE_RELATIVE_ROOT);
    let outside = tmp.path().join("outside-keep.txt");
    fs::write(&outside, b"do not touch").unwrap();

    // Top-level head.json
    fs::create_dir_all(&store_root).unwrap();
    fs::write(store_root.join("head.json"), b"{}").unwrap();

    // wasm-fragments/<sha256>/<digest>.fwlf + stale tmp + unexpected file + symlink
    let frag_dir = store_root.join(WASM_FRAGMENTS_DIR_NAME).join(EMITTER_SHA);
    fs::create_dir_all(&frag_dir).unwrap();
    let fwlf_path = frag_dir.join("aaaa.fwlf");
    let fwlf_tmp_path = frag_dir.join("aaaa.fwlf.tmp-1234");
    let unexpected_frag = frag_dir.join("keep.txt");
    let symlink_frag = frag_dir.join("link.fwlf");
    fs::write(&fwlf_path, vec![1u8; 64]).unwrap();
    fs::write(&fwlf_tmp_path, vec![2u8; 32]).unwrap();
    fs::write(&unexpected_frag, b"unexpected").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, &symlink_frag).unwrap();

    // check/ and test/ child stores
    let valid_gen_name = format!("{EMITTER_SHA}.json");
    for child in [CHECK_DIR_NAME, TEST_DIR_NAME] {
        let child_root = store_root.join(child);
        fs::create_dir_all(child_root.join("generations")).unwrap();
        fs::write(child_root.join("head.json"), b"{}").unwrap();
        fs::write(child_root.join("generations").join(&valid_gen_name), b"{}").unwrap();
        fs::write(child_root.join("keep-in-child.txt"), b"stay").unwrap();
    }

    assert_eq!(
        measure_wasm_fragments_bytes_if_exists(&store_root).unwrap(),
        96
    );

    let report = clean_ir_cache_at(&store_root, Duration::from_secs(0), SystemTime::now()).unwrap();
    assert_eq!(report.bytes_after, 0);
    assert!(report.bytes_before >= 96);

    assert!(!fwlf_path.exists());
    assert!(!fwlf_tmp_path.exists());
    assert_eq!(fs::read(&unexpected_frag).unwrap(), b"unexpected");
    #[cfg(unix)]
    {
        assert!(
            fs::symlink_metadata(&symlink_frag)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&outside).unwrap(), b"do not touch");
    }

    for child in [CHECK_DIR_NAME, TEST_DIR_NAME] {
        let child_root = store_root.join(child);
        assert!(!child_root.join("head.json").exists());
        assert!(
            !child_root
                .join("generations")
                .join(&valid_gen_name)
                .exists()
        );
        assert_eq!(
            fs::read(child_root.join("keep-in-child.txt")).unwrap(),
            b"stay"
        );
    }
}

#[test]
fn clean_preserves_wasm_fragments_when_parent_store_has_unreadable_pin() {
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join(STORE_RELATIVE_ROOT);
    let pins_dir = store_root.join(PINS_DIR_NAME);
    fs::create_dir_all(&pins_dir).unwrap();
    fs::write(pins_dir.join("active.json"), b"{not-json").unwrap();

    let frag_dir = store_root.join(WASM_FRAGMENTS_DIR_NAME).join(EMITTER_SHA);
    fs::create_dir_all(&frag_dir).unwrap();
    let fwlf_path = frag_dir.join("pinned.fwlf");
    fs::write(&fwlf_path, vec![7u8; 40]).unwrap();

    let report = clean_ir_cache_at(&store_root, Duration::from_secs(0), SystemTime::now()).unwrap();
    assert_eq!(report.unreadable_pins, 1);
    assert!(fwlf_path.is_file());
    // 40-byte .fwlf preserved + 9-byte unreadable pin retained by clean_store_with_hook.
    assert_eq!(report.bytes_after, 49);
}

#[cfg(unix)]
#[test]
fn clean_refuses_symlinked_substore_directories() {
    for child in [WASM_FRAGMENTS_DIR_NAME, CHECK_DIR_NAME, TEST_DIR_NAME] {
        let tmp = tempfile::tempdir().unwrap();
        let store_root = tmp.path().join(STORE_RELATIVE_ROOT);
        let outside_dir = tmp.path().join("outside");
        fs::create_dir_all(&store_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(outside_dir.join("victim.txt"), b"safe").unwrap();
        std::os::unix::fs::symlink(&outside_dir, store_root.join(child)).unwrap();

        let err = clean_ir_cache_at(&store_root, Duration::from_secs(0), SystemTime::now())
            .expect_err("symlinked child store directory must be refused");
        assert!(
            matches!(err, MaintenanceError::UnsafePath { .. }),
            "{child}: {err:?}"
        );
        assert_eq!(fs::read(outside_dir.join("victim.txt")).unwrap(), b"safe");
    }
}

#[test]
fn trim_wasm_fragments_evicts_oldest_entries_only() {
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join(STORE_RELATIVE_ROOT);
    let frag_dir = store_root.join(WASM_FRAGMENTS_DIR_NAME).join(EMITTER_SHA);
    fs::create_dir_all(&frag_dir).unwrap();

    let older = frag_dir.join("0001.fwlf");
    let newer = frag_dir.join("0002.fwlf");
    let unexpected = frag_dir.join("notes.txt");
    fs::write(&older, vec![1u8; 50]).unwrap();
    fs::write(&newer, vec![2u8; 50]).unwrap();
    fs::write(&unexpected, b"keep-me").unwrap();

    let old_file = fs::File::options().write(true).open(&older).unwrap();
    old_file
        .set_modified(UNIX_EPOCH + Duration::from_secs(10))
        .unwrap();
    let new_file = fs::File::options().write(true).open(&newer).unwrap();
    new_file
        .set_modified(UNIX_EPOCH + Duration::from_secs(20))
        .unwrap();

    let remaining = trim_wasm_fragments_to_budget(&store_root, 60).unwrap();
    assert_eq!(remaining, 50);
    assert!(!older.exists());
    assert!(newer.is_file());
    assert_eq!(fs::read(&unexpected).unwrap(), b"keep-me");
    // Ensure unused store import check stays clean:
    let _ = GenerationStore::new(&store_root);
}
