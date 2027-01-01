//! Unit tests for legacy `clean_ir_cache_at`, wasm fragment trimming, and `cache_doctor::audit_cache`.

use std::fs;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use radix::program::ir_cache::{
    ArtifactTier, DerivationKey, EntryMetadata, GenerationManifest, GenerationStore, HirInitMode,
    LogicalModuleId, MaintenanceError, ModuleArtifactRecord, PINS_DIR_NAME, PackageInstanceId,
    PayloadEncoding, ProviderCarriageMode, STORE_RELATIVE_ROOT, STORE_V2_RELATIVE_ROOT, Sha256Hex,
    TierPolicy, TierProfile, V2HeadRoute, V2Store, WASM_FRAG_STAGE_DIR_PREFIX,
};

use super::cache_doctor::{DoctorSeverity, audit_cache};
use super::{
    CHECK_DIR_NAME, TEST_DIR_NAME, WASM_FRAGMENTS_DIR_NAME, clean_ir_cache_at,
    measure_wasm_fragments_bytes_if_exists, trim_wasm_fragments_to_budget,
};

const EMITTER_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn seed_valid_v2_store(package_root: &std::path::Path) -> V2Store {
    let store = V2Store::for_package(package_root);
    let pkg = PackageInstanceId::new("doctor_demo", "0.1.0", "root").unwrap();
    let profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    let (digest, _) = store
        .publish_blob_bytes(b"(hir valid payload)", PayloadEncoding::Text)
        .unwrap();
    let module = LogicalModuleId::new(pkg.clone(), "src/main.fab").unwrap();
    let record = ModuleArtifactRecord {
        module: module.clone(),
        display_name: Some("src/main.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile,
        derivation_key: DerivationKey::parse("k", Sha256Hex::of_bytes(b"seed").as_str()).unwrap(),
        payload_digest: digest,
        metadata_digest: None,
    };
    let manifest = GenerationManifest::build(
        pkg,
        EntryMetadata {
            entry_module: Some(module),
            edition: "balbus".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        Sha256Hex::of_bytes(b"inputs"),
        vec![record],
        Vec::new(),
    )
    .unwrap();
    store
        .commit_generation_for(&V2HeadRoute::wasm_build(), &manifest)
        .unwrap();
    store
}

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
    let _ = GenerationStore::new(&store_root);
}

#[test]
fn doctor_reports_absent_and_healthy_v2_stores() {
    let tmp = tempfile::tempdir().unwrap();
    let absent = audit_cache(tmp.path());
    assert!(!absent.exists);
    assert!(absent.healthy);
    assert_eq!(absent.error_count, 0);
    assert!(!tmp.path().join(STORE_V2_RELATIVE_ROOT).exists());

    let _store = seed_valid_v2_store(tmp.path());
    let healthy = audit_cache(tmp.path());
    assert!(healthy.exists);
    assert!(healthy.healthy, "findings: {:?}", healthy.findings);
    assert_eq!(healthy.error_count, 0);
    assert_eq!(healthy.checked_heads, 1);
    assert_eq!(healthy.checked_generations, 1);
    assert_eq!(healthy.checked_blobs, 1);
}

#[test]
fn doctor_detects_corrupt_blob_bad_head_orphan_stage_and_bad_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let store = seed_valid_v2_store(tmp.path());

    // Corrupt a real blob file by flipping its final byte.
    let blobs_dir = store.root().join("blobs");
    let mut blob_path = None;
    for shard in fs::read_dir(&blobs_dir).unwrap().flatten() {
        for entry in fs::read_dir(shard.path()).unwrap().flatten() {
            blob_path = Some(entry.path());
        }
    }
    let blob_path = blob_path.expect("seeded blob");
    let mut data = fs::read(&blob_path).unwrap();
    let last = data.len() - 1;
    data[last] ^= 0xff;
    fs::write(&blob_path, data).unwrap();

    // Plant a mismatched route head pointing to a missing generation.
    fs::write(
        store.heads_dir().join("check.json"),
        format!(
            r#"{{"schema_version":2,"sequence":1,"generation_id":"{}","route":"run"}}"#,
            EMITTER_SHA
        ),
    )
    .unwrap();

    // Plant corrupt budget-state.json.
    fs::write(store.root().join("budget-state.json"), b"{not-json").unwrap();

    // Plant an orphaned wasm fragment staging directory (warning, not error).
    fs::create_dir_all(
        store
            .root()
            .join("tmp")
            .join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}999-1")),
    )
    .unwrap();

    let report = audit_cache(tmp.path());
    assert!(!report.healthy);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.area == "blobs" && f.severity == DoctorSeverity::Error),
        "expected blob error: {:?}",
        report.findings
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.area == "heads" && f.severity == DoctorSeverity::Error),
        "expected head error: {:?}",
        report.findings
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.area == "budget_state" && f.severity == DoctorSeverity::Error),
        "expected budget_state error: {:?}",
        report.findings
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.area == "tmp" && f.severity == DoctorSeverity::Warning),
        "expected orphan stage dir warning: {:?}",
        report.findings
    );
}

#[cfg(unix)]
#[test]
fn doctor_flags_missing_lockfiles_and_symlinked_ancestor_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let pkg = tmp.path().join("pkg");
    let store_root = pkg.join(STORE_V2_RELATIVE_ROOT);
    fs::create_dir_all(&store_root).unwrap();

    let missing_locks = audit_cache(&pkg);
    assert!(missing_locks.exists);
    assert!(
        missing_locks
            .findings
            .iter()
            .any(|f| f.area == "locks" && f.severity == DoctorSeverity::Warning),
        "expected missing lock warning: {:?}",
        missing_locks.findings
    );

    let sym_pkg = tmp.path().join("sym-pkg");
    let outside = tmp.path().join("outside-ir");
    fs::create_dir_all(outside.join("v2")).unwrap();
    fs::create_dir_all(sym_pkg.join("target/faber")).unwrap();
    std::os::unix::fs::symlink(&outside, sym_pkg.join("target/faber/ir")).unwrap();

    let sym_report = audit_cache(&sym_pkg);
    assert!(sym_report.root_unsafe);
    assert!(!sym_report.healthy);
    assert!(
        sym_report
            .findings
            .iter()
            .any(|f| f.area == "root" && f.severity == DoctorSeverity::Error),
        "expected symlinked ancestor error: {:?}",
        sym_report.findings
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn doctor_reports_intact_legacy_raw_outputs_as_info_with_clean_hint() {
    use radix::program::ir_cache::{BlobStore, PackageRouteKind};

    use super::super::ir_cache_output::{
        EMITTED_OUTPUT_SCHEMA_VERSION, EmittedOutputFile, EmittedOutputKey, EmittedOutputRecord,
        OutputTargetOptions, outputs_store_root,
    };
    use super::OUTPUT_INDEX_DIR_NAME;

    let tmp = tempfile::tempdir().unwrap();
    let store = seed_valid_v2_store(tmp.path());
    let outputs_root = outputs_store_root(store.root());
    let raw_store = BlobStore::new(&outputs_root);

    let (wasm_digest, _) = raw_store
        .publish_bytes(
            b"\0asm\x01\0\0\0legacy-raw-emitted-output-bytes",
            PayloadEncoding::Bfab,
        )
        .unwrap();
    let (tiny_digest, _) = raw_store
        .publish_bytes(b"tiny", PayloadEncoding::Text)
        .unwrap();
    let key = EmittedOutputKey::compute(
        Sha256Hex::of_bytes(b"exact-key"),
        Sha256Hex::of_bytes(b"emitter-bin"),
        OutputTargetOptions {
            target: "wasm".to_owned(),
            route: PackageRouteKind::Build,
            verb: "build".to_owned(),
            files_bundle: false,
            runnable: true,
            output_extension: "wasm".to_owned(),
            emit_library: false,
            browser_glue: false,
            entry_file_name: Some("app.wasm".to_owned()),
            experimental_bfab: false,
            with_tests: false,
            pass_pipeline_fingerprint: None,
        },
    )
    .unwrap();
    let record = EmittedOutputRecord::build(
        key.clone(),
        vec![
            EmittedOutputFile {
                rel_path: "app.wasm".to_owned(),
                digest: wasm_digest,
                unix_mode: None,
            },
            EmittedOutputFile {
                rel_path: "note.txt".to_owned(),
                digest: tiny_digest,
                unix_mode: None,
            },
        ],
        None,
        Some("app.wasm".to_owned()),
    )
    .unwrap();
    let record_json = serde_json::to_vec(&record).unwrap();
    let (record_digest, _) = raw_store
        .publish_bytes(&record_json, PayloadEncoding::Text)
        .unwrap();

    let index_dir = outputs_root.join(OUTPUT_INDEX_DIR_NAME);
    fs::create_dir_all(&index_dir).unwrap();
    let pointer = serde_json::json!({
        "schema_version": EMITTED_OUTPUT_SCHEMA_VERSION,
        "output_key_digest": key.digest.as_str(),
        "record_blob_digest": record_digest,
    });
    fs::write(
        index_dir.join(format!("{}.json", key.digest.as_str())),
        serde_json::to_vec(&pointer).unwrap(),
    )
    .unwrap();

    let report = audit_cache(tmp.path());
    assert!(report.healthy, "findings: {:?}", report.findings);
    assert_eq!(report.error_count, 0);
    assert_eq!(report.checked_output_blobs, 3);
    assert_eq!(report.checked_output_indexes, 1);

    let blob_infos: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.area == "outputs_blobs" && f.severity == DoctorSeverity::Info)
        .collect();
    assert_eq!(blob_infos.len(), 1, "findings: {:?}", report.findings);
    assert!(
        blob_infos[0].message.contains("faber cache clean"),
        "missing clean hint: {:?}",
        blob_infos[0]
    );

    let index_infos: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.area == "outputs_index" && f.severity == DoctorSeverity::Info)
        .collect();
    assert_eq!(index_infos.len(), 1, "findings: {:?}", report.findings);
    assert!(
        index_infos[0].message.contains("faber cache clean"),
        "missing clean hint: {:?}",
        index_infos[0]
    );
}

#[test]
fn doctor_reports_corrupt_or_mismatched_non_fbrb_output_blob_as_error() {
    use radix::program::ir_cache::BLOB_EXTENSION;

    use super::OUTPUTS_DIR_NAME;

    let tmp = tempfile::tempdir().unwrap();
    let store = seed_valid_v2_store(tmp.path());
    let outputs_blobs = store.root().join(OUTPUTS_DIR_NAME).join("blobs");

    // 1. Digest-mismatched non-FBRB garbage (>= 24 bytes).
    let mismatch_sha = Sha256Hex::of_bytes(b"expected-content-for-mismatch");
    let mismatch_path = outputs_blobs
        .join(&mismatch_sha.as_str()[..2])
        .join(format!("{}.{BLOB_EXTENSION}", mismatch_sha.as_str()));
    fs::create_dir_all(mismatch_path.parent().unwrap()).unwrap();
    fs::write(&mismatch_path, b"corrupt-non-fbrb-garbage-bytes-1234567890").unwrap();

    // 2. Digest-mismatched short non-FBRB garbage (< 24 bytes).
    let short_sha = Sha256Hex::of_bytes(b"expected-content-for-short");
    let short_path = outputs_blobs
        .join(&short_sha.as_str()[..2])
        .join(format!("{}.{BLOB_EXTENSION}", short_sha.as_str()));
    fs::create_dir_all(short_path.parent().unwrap()).unwrap();
    fs::write(&short_path, b"short-bad").unwrap();

    // 3. Truncated FBRB envelope header (< 24 bytes starting with magic).
    let fbrb_bytes = b"FBRB\x01\x00\x00\x00xx";
    let fbrb_sha = Sha256Hex::of_bytes(fbrb_bytes);
    let fbrb_path = outputs_blobs
        .join(&fbrb_sha.as_str()[..2])
        .join(format!("{}.{BLOB_EXTENSION}", fbrb_sha.as_str()));
    fs::create_dir_all(fbrb_path.parent().unwrap()).unwrap();
    fs::write(&fbrb_path, fbrb_bytes).unwrap();

    // 4. Intact raw file placed in non-output `v2/blobs/` must remain an Error.
    let raw_ir_bytes = b"intact-raw-bytes-in-non-output-blobs-area";
    let raw_ir_sha = Sha256Hex::of_bytes(raw_ir_bytes);
    let raw_ir_path = store
        .root()
        .join("blobs")
        .join(&raw_ir_sha.as_str()[..2])
        .join(format!("{}.{BLOB_EXTENSION}", raw_ir_sha.as_str()));
    fs::create_dir_all(raw_ir_path.parent().unwrap()).unwrap();
    fs::write(&raw_ir_path, raw_ir_bytes).unwrap();

    let report = audit_cache(tmp.path());
    assert!(!report.healthy);
    assert!(
        report.error_count >= 4,
        "expected >= 4 errors: {:?}",
        report.findings
    );

    for bad_path in [&mismatch_path, &short_path, &fbrb_path] {
        let expected_path = bad_path.display().to_string();
        assert!(
            report.findings.iter().any(|f| {
                f.area == "outputs_blobs"
                    && f.severity == DoctorSeverity::Error
                    && f.path.as_deref() == Some(expected_path.as_str())
                    && f.message.contains("invalid v2 blob envelope")
            }),
            "missing invalid v2 blob envelope error for {expected_path}: {:?}",
            report.findings
        );
    }
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.area == "outputs_blobs" && f.severity == DoctorSeverity::Info),
        "unexpected outputs_blobs info finding: {:?}",
        report.findings
    );
    let raw_ir_display = raw_ir_path.display().to_string();
    assert!(
        report.findings.iter().any(|f| {
            f.area == "blobs"
                && f.severity == DoctorSeverity::Error
                && f.path.as_deref() == Some(raw_ir_display.as_str())
                && f.message.contains("invalid v2 blob envelope")
        }),
        "non-output raw blob must remain an error: {:?}",
        report.findings
    );
}
