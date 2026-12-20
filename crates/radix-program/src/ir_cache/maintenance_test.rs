use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime};

use tempfile::TempDir;

use super::{
    CacheControlMode, CacheDegradationReason, CacheOpOutcome, CleanHookReport, FaultInjection,
    MaintenanceError, ManagedCache, StorageBudget, StoreFaultPolicy, clean_store, clean_store_at,
    clean_store_with_hook, collect_garbage, collect_garbage_at, maybe_collect_garbage,
    measure_store_bytes_if_exists,
};
use crate::ir_cache::{
    ArtifactTier, BlobReadOutcome, COMMIT_LOCK_FILE_NAME, DerivationKey, EntryMetadata,
    GenerationManifest, GenerationMissReason, GenerationOpenOutcome, GenerationStore,
    GenerationStoreError, HirInitMode, LogicalModuleId, MergeConflictPolicy, ModuleArtifactRecord,
    PINS_DIR_NAME, PackageInstanceId, PayloadEncoding, ProviderCarriageMode, STORE_RELATIVE_ROOT,
    Sha256Hex, TMP_DIR_NAME, TierPolicy, TierProfile,
};

fn make_workspace() -> (TempDir, PathBuf, GenerationStore) {
    let dir = TempDir::new().expect("create temp dir");
    let store_root = dir.path().join(STORE_RELATIVE_ROOT);
    let store = GenerationStore::new(&store_root);
    (dir, store_root, store)
}

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("sample_app", "0.1.0", "root").expect("app package")
}

fn hir_profile() -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    }
}

fn entry_for(package: &PackageInstanceId, source_path: &str) -> EntryMetadata {
    EntryMetadata {
        entry_module: Some(LogicalModuleId::new(package.clone(), source_path).expect("entry mod")),
        edition: "balbus".to_owned(),
        package_kind: Some("bin".to_owned()),
    }
}

fn make_artifact(
    store: &GenerationStore,
    package: &PackageInstanceId,
    source_path: &str,
    seed: &[u8],
    payload: &[u8],
) -> ModuleArtifactRecord {
    let module = LogicalModuleId::new(package.clone(), source_path).expect("module");
    let (payload_digest, _) = store
        .publish_blob_bytes(payload, PayloadEncoding::Text)
        .expect("publish blob");
    let derivation_key = DerivationKey::parse("derivation_key", Sha256Hex::of_bytes(seed).as_str())
        .expect("derivation key");
    ModuleArtifactRecord {
        module,
        display_name: Some(source_path.to_owned()),
        tier: ArtifactTier::Hir,
        profile: hir_profile(),
        derivation_key,
        payload_digest,
        metadata_digest: None,
    }
}

fn make_manifest(
    package: &PackageInstanceId,
    entry_path: &str,
    inputs_seed: &[u8],
    artifacts: Vec<ModuleArtifactRecord>,
) -> GenerationManifest {
    GenerationManifest::build(
        package.clone(),
        entry_for(package, entry_path),
        Sha256Hex::of_bytes(inputs_seed),
        artifacts,
        Vec::new(),
    )
    .expect("build manifest")
}

fn set_mtime(path: &Path, time: SystemTime) {
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open file for set_modified");
    file.set_modified(time).expect("set file modified time");
}

#[test]
fn maintenance_on_missing_root_is_noop_without_creating_dirs() {
    let (_dir, store_root, store) = make_workspace();
    assert!(!store_root.exists());

    let gc = collect_garbage(&store, StorageBudget::default()).expect("gc on missing root");
    assert_eq!(gc.bytes_before, 0);
    assert_eq!(gc.bytes_after, 0);
    assert_eq!(gc.generations_removed, 0);
    assert_eq!(gc.blobs_removed, 0);
    assert_eq!(gc.tmp_files_removed, 0);
    assert!(!gc.over_budget_due_to_pins);
    assert!(!store_root.exists());

    let clean = clean_store(&store, Duration::from_secs(60)).expect("clean on missing root");
    assert_eq!(clean.bytes_before, 0);
    assert_eq!(clean.bytes_after, 0);
    assert!(!clean.head_removed);
    assert!(!store_root.exists());
}

#[test]
fn collect_garbage_evicts_oldest_unreferenced_entries_under_budget() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    let old_payload = vec![b'a'; 2048];
    let new_payload = vec![b'b'; 2048];
    let live_payload = vec![b'c'; 512];

    let art_old = make_artifact(&store, &pkg, "src/old.fab", b"old", &old_payload);
    let art_new = make_artifact(&store, &pkg, "src/new.fab", b"new", &new_payload);
    let art_live = make_artifact(&store, &pkg, "src/live.fab", b"live", &live_payload);

    let gen_old = make_manifest(&pkg, "src/old.fab", b"in-old", vec![art_old.clone()]);
    let gen_new = make_manifest(&pkg, "src/new.fab", b"in-new", vec![art_new.clone()]);
    let gen_live = make_manifest(&pkg, "src/live.fab", b"in-live", vec![art_live.clone()]);

    store.commit_generation(&gen_old).expect("commit old");
    store.commit_generation(&gen_new).expect("commit new");
    store.commit_generation(&gen_live).expect("commit live");

    // Assign deterministic ages: old < new < live.
    let now = SystemTime::now();
    let t_old = now - Duration::from_secs(3600);
    let t_new = now - Duration::from_secs(1800);

    let old_gen_path = store.generation_path(&gen_old.generation_id).expect("path");
    let new_gen_path = store.generation_path(&gen_new.generation_id).expect("path");
    let old_blob_path = store
        .blobs()
        .blob_path(&art_old.payload_digest.sha256)
        .expect("path");
    let new_blob_path = store
        .blobs()
        .blob_path(&art_new.payload_digest.sha256)
        .expect("path");
    set_mtime(&old_gen_path, t_old);
    set_mtime(&new_gen_path, t_new);
    set_mtime(&old_blob_path, t_old);
    set_mtime(&new_blob_path, t_new);

    let total_before = measure_store_bytes_if_exists(&store_root).expect("measure before");
    let removed_old_bytes = fs::metadata(&old_gen_path).expect("meta").len()
        + fs::metadata(&old_blob_path).expect("meta").len();
    let budget_fitting_live_and_new = total_before - removed_old_bytes;

    // Budget fits live + new once old generation and old blob are evicted.
    let report = collect_garbage_at(
        &store,
        StorageBudget::new(budget_fitting_live_and_new, Duration::from_secs(300)),
        now,
    )
    .expect("collect garbage");

    assert_eq!(report.bytes_before, total_before);
    assert!(report.bytes_after <= budget_fitting_live_and_new);
    assert_eq!(report.generations_removed, 2);
    assert_eq!(report.blobs_removed, 1);
    assert!(!report.over_budget_due_to_pins);
    assert!(store_root.join(COMMIT_LOCK_FILE_NAME).is_file());
    assert!(store.head_path().is_file());

    // Oldest unreferenced blob removed; newer unreferenced blob and live head preserved.
    assert!(!old_blob_path.exists());
    assert!(new_blob_path.exists());
    assert!(
        store
            .blobs()
            .has_verified(&art_live.payload_digest)
            .expect("live blob")
    );
}

#[test]
fn collect_garbage_reports_over_budget_due_to_pins_without_deleting_pinned_entries() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    let pinned_bytes = vec![b'p'; 1024];
    let unref_bytes = vec![b'u'; 1024];

    let art_pinned = make_artifact(&store, &pkg, "src/pinned.fab", b"pinned", &pinned_bytes);
    let art_unref = make_artifact(&store, &pkg, "src/unref.fab", b"unref", &unref_bytes);
    let gen_pinned = make_manifest(&pkg, "src/pinned.fab", b"in-pin", vec![art_pinned.clone()]);
    let gen_head = make_manifest(&pkg, "src/unref.fab", b"in-head", vec![art_unref.clone()]);

    store.commit_generation(&gen_pinned).expect("commit pinned");
    let pinned = store
        .open_pinned_generation()
        .expect("open pin")
        .expect("pinned");

    // Advance head so gen_pinned is kept solely because of the active pin.
    store.commit_generation(&gen_head).expect("commit head");

    // Add an orphan blob not referenced by head or pins.
    let (orphan_digest, _) = store
        .publish_blob_bytes(&vec![b'o'; 512], PayloadEncoding::Text)
        .expect("orphan blob");

    let report = collect_garbage(&store, StorageBudget::new(64, Duration::from_secs(3600)))
        .expect("collect garbage");
    assert_eq!(report.blobs_removed, 1);
    assert_eq!(report.pinned_generations_preserved, 1);
    assert!(report.over_budget_due_to_pins);
    assert!(
        !store
            .blobs()
            .blob_path(&orphan_digest.sha256)
            .expect("orphan path")
            .exists()
    );
    assert!(
        matches!(pinned.read_artifact(&art_pinned).expect("read"), BlobReadOutcome::Hit(ref b) if b == &pinned_bytes)
    );
    assert!(store_root.join(COMMIT_LOCK_FILE_NAME).is_file());
    drop(pinned);
}

#[test]
fn stale_tmp_files_are_swept_while_fresh_staging_files_survive() {
    let (_dir, store_root, store) = make_workspace();
    let tmp_dir = store_root.join(TMP_DIR_NAME);
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    let now = SystemTime::now();
    let stale_file = tmp_dir.join("blob-stage-stale.tmp");
    let fresh_file = tmp_dir.join("blob-stage-fresh.tmp");
    fs::write(&stale_file, b"abandoned partial staging bytes").expect("write stale");
    fs::write(&fresh_file, b"active in-flight staging bytes").expect("write fresh");
    set_mtime(&stale_file, now - Duration::from_secs(600));
    set_mtime(&fresh_file, now - Duration::from_secs(5));

    let gc = collect_garbage_at(
        &store,
        StorageBudget::new(u64::MAX, Duration::from_secs(60)),
        now,
    )
    .expect("gc tmp sweep");
    assert_eq!(gc.tmp_files_removed, 1);
    assert!(!stale_file.exists());
    assert!(fresh_file.exists());

    // clean_store respects the same grace age so active staging files are not nuked.
    let stale_file_2 = tmp_dir.join("head-stage-stale.tmp");
    fs::write(&stale_file_2, b"old abandoned head staging").expect("write stale 2");
    set_mtime(&stale_file_2, now - Duration::from_secs(120));

    let clean = clean_store_at(&store, Duration::from_secs(60), now).expect("clean tmp sweep");
    assert_eq!(clean.tmp_files_removed, 1);
    assert!(!stale_file_2.exists());
    assert!(fresh_file.exists());
}

#[test]
fn clean_during_active_read_preserves_pinned_head_then_reclaims_after_release() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    let old_payload = b"old unpinned generation payload";
    let head_payload = b"active pinned head payload";
    let art_old = make_artifact(&store, &pkg, "src/old.fab", b"old", old_payload);
    let art_head = make_artifact(&store, &pkg, "src/head.fab", b"head", head_payload);

    let gen_old = make_manifest(&pkg, "src/old.fab", b"in-old", vec![art_old.clone()]);
    let gen_head = make_manifest(&pkg, "src/head.fab", b"in-head", vec![art_head.clone()]);

    store.commit_generation(&gen_old).expect("commit old");
    store.commit_generation(&gen_head).expect("commit head");

    let pin_acquired = Arc::new(Barrier::new(2));
    let clean_finished = Arc::new(Barrier::new(2));

    let reader_store = store.clone();
    let reader_art = art_head.clone();
    let reader_acquired = Arc::clone(&pin_acquired);
    let reader_after_clean = Arc::clone(&clean_finished);

    let reader = thread::spawn(move || {
        let pinned = reader_store
            .open_pinned_generation()
            .expect("open pinned")
            .expect("head present");
        reader_acquired.wait();
        reader_after_clean.wait();

        // Read must still succeed after concurrent clean_store.
        let read = pinned.read_artifact(&reader_art).expect("read pinned");
        assert_eq!(read, BlobReadOutcome::Hit(head_payload.to_vec()));
        drop(pinned);
    });

    pin_acquired.wait();
    let first_clean = clean_store(&store, Duration::from_secs(60)).expect("clean during read");
    assert!(!first_clean.head_removed);
    assert_eq!(first_clean.generations_removed, 1);
    assert_eq!(first_clean.blobs_removed, 1);
    assert_eq!(first_clean.pinned_generations_preserved, 1);
    assert!(store.head_path().is_file());
    assert!(store_root.join(COMMIT_LOCK_FILE_NAME).is_file());
    clean_finished.wait();
    reader.join().expect("reader thread");

    // Once the reader drops its pin, the next clean reclaims head + pinned generation + blobs.
    let second_clean = clean_store(&store, Duration::from_secs(60)).expect("clean after release");
    assert!(second_clean.head_removed);
    assert_eq!(second_clean.generations_removed, 1);
    assert_eq!(second_clean.blobs_removed, 1);
    assert_eq!(second_clean.pinned_generations_preserved, 0);
    assert!(!store.head_path().exists());
    assert!(store_root.join(COMMIT_LOCK_FILE_NAME).is_file());
    assert_eq!(
        measure_store_bytes_if_exists(&store_root).expect("measure final"),
        0
    );
}

#[test]
fn clean_preserves_older_pinned_generation_while_removing_unpinned_head() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    let shared_payload = b"shared blob across generations";
    let g1_only_payload = b"exclusive to pinned generation 1";
    let g2_only_payload = b"exclusive to unpinned head generation 2";

    let art_shared = make_artifact(&store, &pkg, "src/shared.fab", b"shared", shared_payload);
    let art_g1 = make_artifact(&store, &pkg, "src/g1.fab", b"g1", g1_only_payload);
    let art_g2 = make_artifact(&store, &pkg, "src/g2.fab", b"g2", g2_only_payload);

    let gen1 = make_manifest(
        &pkg,
        "src/g1.fab",
        b"in-g1",
        vec![art_g1.clone(), art_shared.clone()],
    );
    let gen2 = make_manifest(
        &pkg,
        "src/g2.fab",
        b"in-g2",
        vec![art_g2.clone(), art_shared.clone()],
    );

    store.commit_generation(&gen1).expect("commit gen1");
    let pinned_g1 = store
        .open_pinned_generation()
        .expect("open gen1")
        .expect("gen1 pinned");
    store.commit_generation(&gen2).expect("commit gen2");

    let first_clean = clean_store(&store, Duration::from_secs(60)).expect("clean with pinned g1");
    assert!(first_clean.head_removed);
    assert_eq!(first_clean.generations_removed, 1);
    assert_eq!(first_clean.blobs_removed, 1);
    assert_eq!(first_clean.pinned_generations_preserved, 1);
    assert!(!store.head_path().exists());
    assert!(
        store
            .generation_path(&gen1.generation_id)
            .expect("g1 path")
            .is_file()
    );
    assert!(
        !store
            .generation_path(&gen2.generation_id)
            .expect("g2 path")
            .exists()
    );
    assert_eq!(
        pinned_g1.read_artifact(&art_g1).expect("read g1"),
        BlobReadOutcome::Hit(g1_only_payload.to_vec())
    );
    assert_eq!(
        pinned_g1.read_artifact(&art_shared).expect("read shared"),
        BlobReadOutcome::Hit(shared_payload.to_vec())
    );
    assert!(
        !store
            .blobs()
            .blob_path(&art_g2.payload_digest.sha256)
            .expect("g2 blob")
            .exists()
    );

    drop(pinned_g1);
    let second_clean = clean_store(&store, Duration::from_secs(60)).expect("reclaim gen1");
    assert!(!second_clean.head_removed);
    assert_eq!(second_clean.generations_removed, 1);
    assert_eq!(second_clean.blobs_removed, 2);
    assert_eq!(
        measure_store_bytes_if_exists(&store_root).expect("measure empty"),
        0
    );
}

#[test]
fn maintenance_never_touches_sibling_build_outputs() {
    let (dir, _store_root, store) = make_workspace();
    let pkg = app_package();

    let hir_dir = dir.path().join("target/faber-hir/src");
    let debug_dir = dir.path().join("target/debug");
    let faber_sibling = dir.path().join("target/faber/sibling.txt");
    let src_dir = dir.path().join("src");
    fs::create_dir_all(&hir_dir).expect("hir dir");
    fs::create_dir_all(&debug_dir).expect("debug dir");
    fs::create_dir_all(faber_sibling.parent().expect("parent")).expect("faber dir");
    fs::create_dir_all(&src_dir).expect("src dir");

    let hir_manifest = dir.path().join("target/faber-hir/faber-hir.toml");
    let hir_file = hir_dir.join("main.fab");
    let debug_bin = debug_dir.join("app");
    let src_file = src_dir.join("main.fab");
    fs::write(&hir_manifest, b"schema = 1\n").expect("write hir manifest");
    fs::write(&hir_file, b"portable hir bytes").expect("write hir file");
    fs::write(&debug_bin, b"debug binary bytes").expect("write debug bin");
    fs::write(&faber_sibling, b"sibling cache file").expect("write sibling");
    fs::write(&src_file, b"incipit { }").expect("write src");

    let art = make_artifact(&store, &pkg, "src/main.fab", b"m", b"cached payload");
    let generation = make_manifest(&pkg, "src/main.fab", b"in", vec![art]);
    store.commit_generation(&generation).expect("commit");

    let _ = collect_garbage(&store, StorageBudget::new(0, Duration::ZERO)).expect("gc");
    let _ = clean_store(&store, Duration::ZERO).expect("clean");

    assert_eq!(
        fs::read(&hir_manifest).expect("hir manifest"),
        b"schema = 1\n"
    );
    assert_eq!(
        fs::read(&hir_file).expect("hir file"),
        b"portable hir bytes"
    );
    assert_eq!(
        fs::read(&debug_bin).expect("debug bin"),
        b"debug binary bytes"
    );
    assert_eq!(
        fs::read(&faber_sibling).expect("sibling"),
        b"sibling cache file"
    );
    assert_eq!(fs::read(&src_file).expect("src"), b"incipit { }");
}

#[test]
fn unreadable_pin_is_retained_and_counted() {
    let (_dir, store_root, store) = make_workspace();
    let pins_dir = store_root.join(PINS_DIR_NAME);
    fs::create_dir_all(&pins_dir).expect("create pins dir");
    let bad_pin = pins_dir.join("pin-corrupt.json");
    fs::write(&bad_pin, b"{ not valid json").expect("write corrupt pin");

    let gc = collect_garbage(&store, StorageBudget::default()).expect("gc");
    assert_eq!(gc.unreadable_pins, 1);
    assert!(bad_pin.is_file());

    let clean = clean_store(&store, Duration::from_secs(60)).expect("clean");
    assert_eq!(clean.unreadable_pins, 1);
    assert!(bad_pin.is_file());
}

#[cfg(unix)]
#[test]
fn symlinks_are_refused_and_external_targets_are_untouched() {
    use std::os::unix::fs::symlink;

    let (dir, store_root, store) = make_workspace();
    let external_file = dir.path().join("external-secret.txt");
    fs::write(&external_file, b"must never be touched").expect("write external");

    let tmp_dir = store_root.join(TMP_DIR_NAME);
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let tmp_link = tmp_dir.join("escape.tmp");
    symlink(&external_file, &tmp_link).expect("create tmp symlink");

    let gc = collect_garbage(&store, StorageBudget::new(0, Duration::ZERO)).expect("gc");
    assert_eq!(gc.tmp_files_removed, 0);
    assert_eq!(
        fs::read(&external_file).expect("external"),
        b"must never be touched"
    );
    assert!(
        fs::symlink_metadata(&tmp_link)
            .expect("meta")
            .file_type()
            .is_symlink()
    );

    // Symlinked container directory must fail closed with UnsafePath.
    let external_dir = dir.path().join("outside-gens");
    fs::create_dir_all(&external_dir).expect("outside dir");
    symlink(&external_dir, store_root.join("generations")).expect("dir symlink");

    let err = clean_store(&store, Duration::ZERO).expect_err("refuse symlinked container");
    assert!(matches!(err, MaintenanceError::UnsafePath { .. }));
    assert!(external_dir.is_dir());
}

#[test]
fn bypass_mode_parsing_and_no_read_no_write_behavior() {
    assert_eq!(
        CacheControlMode::from_env_value(None),
        CacheControlMode::Enabled
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("")),
        CacheControlMode::Enabled
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("0")),
        CacheControlMode::Enabled
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("false")),
        CacheControlMode::Enabled
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("no")),
        CacheControlMode::Enabled
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("off")),
        CacheControlMode::Enabled
    );

    assert_eq!(
        CacheControlMode::from_env_value(Some("1")),
        CacheControlMode::Bypass
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some(" TRUE ")),
        CacheControlMode::Bypass
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("Yes")),
        CacheControlMode::Bypass
    );
    assert_eq!(
        CacheControlMode::from_env_value(Some("on")),
        CacheControlMode::Bypass
    );

    // 1) Bypass on non-existent store never creates directories.
    let (_dir, store_root, store) = make_workspace();
    let bypassed = ManagedCache::new(
        store.clone(),
        CacheControlMode::Bypass,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    assert!(matches!(
        bypassed.open_pinned_generation().expect("bypass open"),
        CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed)
    ));
    assert_eq!(
        bypassed
            .publish_blob_bytes(b"payload", PayloadEncoding::Text)
            .expect("bypass publish"),
        CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed)
    );
    assert!(!store_root.exists());

    // 2) Bypass on populated store neither reads the valid head nor commits new manifests.
    let pkg = app_package();
    let art = make_artifact(&store, &pkg, "src/main.fab", b"k", b"stored");
    let generation = make_manifest(&pkg, "src/main.fab", b"in", vec![art]);
    store
        .commit_generation(&generation)
        .expect("commit valid gen");
    let head_before = fs::read(store.head_path()).expect("head before");

    assert!(matches!(
        bypassed.open_pinned_generation().expect("bypass read"),
        CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed)
    ));
    assert_eq!(
        bypassed
            .commit_generation(&generation)
            .expect("bypass commit"),
        CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed)
    );
    assert_eq!(
        bypassed
            .update_generation(&generation, MergeConflictPolicy::PreferIncoming)
            .expect("bypass update"),
        CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed)
    );
    assert_eq!(
        fs::read(store.head_path()).expect("head after"),
        head_before
    );
}

#[test]
fn simulated_storage_exhaustion_and_budget_limit_fail_open_without_corruption() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();
    let art = make_artifact(&store, &pkg, "src/main.fab", b"k", b"existing good payload");
    let generation = make_manifest(&pkg, "src/main.fab", b"in", vec![art.clone()]);
    store
        .commit_generation(&generation)
        .expect("commit baseline");
    let head_before = fs::read(store.head_path()).expect("head before");

    // Injected ENOSPC in FailOpen mode degrades cleanly.
    let full_fail_open = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    )
    .with_fault_injection(FaultInjection::StorageFull);
    assert!(matches!(
        full_fail_open
            .publish_blob_bytes(b"new data", PayloadEncoding::Text)
            .expect("fail open publish"),
        CacheOpOutcome::Degraded(CacheDegradationReason::StorageExhausted { .. })
    ));
    assert!(matches!(
        full_fail_open
            .commit_generation(&generation)
            .expect("fail open commit"),
        CacheOpOutcome::Degraded(CacheDegradationReason::StorageExhausted { .. })
    ));

    // Injected ENOSPC in Strict mode surfaces MaintenanceError::StorageExhausted.
    let full_strict = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    )
    .with_fault_injection(FaultInjection::StorageFull);
    assert!(matches!(
        full_strict.publish_blob_bytes(b"new data", PayloadEncoding::Text),
        Err(MaintenanceError::StorageExhausted { .. })
    ));

    // Injected EROFS behaves identically for both policies.
    let ro_fail_open = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    )
    .with_fault_injection(FaultInjection::ReadOnly);
    assert!(matches!(
        ro_fail_open
            .publish_blob_bytes(b"new data", PayloadEncoding::Text)
            .expect("ro fail open publish"),
        CacheOpOutcome::Degraded(CacheDegradationReason::ReadOnly { .. })
    ));
    let ro_strict = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    )
    .with_fault_injection(FaultInjection::ReadOnly);
    assert!(matches!(
        ro_strict.commit_generation(&generation),
        Err(MaintenanceError::ReadOnly { .. })
    ));

    // Byte budget exceeded fails open for new blobs, but idempotent re-publish still succeeds.
    let current = measure_store_bytes_if_exists(&store_root).expect("measure");
    let tight = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::new(current, Duration::from_secs(60)),
        StoreFaultPolicy::FailOpen,
    );
    assert!(matches!(
        tight
            .publish_blob_bytes(b"over budget new blob", PayloadEncoding::Text)
            .expect("budget fail open"),
        CacheOpOutcome::Degraded(CacheDegradationReason::BudgetExceeded { .. })
    ));
    assert!(matches!(
        tight
            .publish_blob_bytes(b"existing good payload", PayloadEncoding::Text)
            .expect("idempotent publish"),
        CacheOpOutcome::Completed(_)
    ));

    // Baseline store contents remain completely intact.
    assert_eq!(
        fs::read(store.head_path()).expect("head intact"),
        head_before
    );
    let pinned = store
        .open_pinned_generation()
        .expect("reopen")
        .expect("baseline present");
    assert_eq!(
        pinned.read_artifact(&art).expect("read baseline"),
        BlobReadOutcome::Hit(b"existing good payload".to_vec())
    );
}

#[cfg(unix)]
struct DirModeGuard {
    paths: Vec<(PathBuf, u32)>,
}

#[cfg(unix)]
impl Drop for DirModeGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        for (path, mode) in self.paths.iter().rev() {
            drop(fs::set_permissions(path, fs::Permissions::from_mode(*mode)));
        }
    }
}

#[cfg(unix)]
#[test]
fn read_only_cache_directory_fails_open_without_aborting_or_corrupting() {
    use std::os::unix::fs::PermissionsExt;

    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();
    let art = make_artifact(&store, &pkg, "src/main.fab", b"k", b"good cached payload");
    let generation = make_manifest(&pkg, "src/main.fab", b"in", vec![art.clone()]);
    store
        .commit_generation(&generation)
        .expect("commit baseline");
    let head_before = fs::read(store.head_path()).expect("head before");

    let pins_dir = store_root.join(PINS_DIR_NAME);
    let tmp_dir = store_root.join(TMP_DIR_NAME);
    let guard = DirModeGuard {
        paths: vec![
            (
                store_root.clone(),
                fs::metadata(&store_root)
                    .expect("root meta")
                    .permissions()
                    .mode(),
            ),
            (
                pins_dir.clone(),
                fs::metadata(&pins_dir)
                    .expect("pins meta")
                    .permissions()
                    .mode(),
            ),
            (
                tmp_dir.clone(),
                fs::metadata(&tmp_dir)
                    .expect("tmp meta")
                    .permissions()
                    .mode(),
            ),
        ],
    };
    fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(0o555)).expect("ro tmp");
    fs::set_permissions(&pins_dir, fs::Permissions::from_mode(0o555)).expect("ro pins");
    fs::set_permissions(&store_root, fs::Permissions::from_mode(0o555)).expect("ro root");

    let fail_open = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    let open_outcome = fail_open
        .open_pinned_generation()
        .expect("ro open fail open");
    assert!(matches!(
        open_outcome,
        CacheOpOutcome::Degraded(CacheDegradationReason::ReadOnly { .. })
    ));
    let pub_outcome = fail_open
        .publish_blob_bytes(b"cannot write this", PayloadEncoding::Text)
        .expect("ro publish fail open");
    assert!(matches!(
        pub_outcome,
        CacheOpOutcome::Degraded(CacheDegradationReason::ReadOnly { .. })
    ));

    let strict = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    );
    assert!(strict.open_pinned_generation().is_err());

    // Restore permissions and verify existing store contents remain completely intact.
    drop(guard);

    assert_eq!(
        fs::read(store.head_path()).expect("head after ro"),
        head_before
    );
    let pinned = store
        .open_pinned_generation()
        .expect("open after rw")
        .expect("head intact");
    assert_eq!(
        pinned.read_artifact(&art).expect("read after rw"),
        BlobReadOutcome::Hit(b"good cached payload".to_vec())
    );
}

#[test]
fn concurrent_commit_and_update_with_gc_and_clean_never_dangle_head() {
    // Part 1: Concurrent `commit_generation` + `update_generation` vs `collect_garbage_at` (budget 0).
    // `collect_garbage_at` never deletes `head.json`, so once both threads finish, head (if any)
    // must always open as a fully valid pinned generation — never MissingManifest or InvalidBlob.
    for round in 0..16 {
        let (_dir, _store_root, store) = make_workspace();
        let pkg = app_package();
        let inputs_seed = format!("gc-race-round-{round}");
        let main_art = make_artifact(
            &store,
            &pkg,
            "src/main.fab",
            format!("gc-main-{round}").as_bytes(),
            format!("(hir gc main {round})").as_bytes(),
        );
        let util_art = make_artifact(
            &store,
            &pkg,
            "src/util.fab",
            format!("gc-util-{round}").as_bytes(),
            format!("(hir gc util {round})").as_bytes(),
        );
        let m_main = make_manifest(&pkg, "src/main.fab", inputs_seed.as_bytes(), vec![main_art]);
        let m_util = make_manifest(&pkg, "src/main.fab", inputs_seed.as_bytes(), vec![util_art]);

        let barrier = Arc::new(Barrier::new(3));
        let commit_store = store.clone();
        let commit_barrier = Arc::clone(&barrier);
        let commit_handle = thread::spawn(move || {
            commit_barrier.wait();
            commit_store.commit_generation(&m_main)
        });

        let update_store = store.clone();
        let update_barrier = Arc::clone(&barrier);
        let update_handle = thread::spawn(move || {
            update_barrier.wait();
            update_store.update_generation(&m_util, MergeConflictPolicy::FailOnConflict)
        });

        let gc_store = store.clone();
        let gc_barrier = Arc::clone(&barrier);
        let gc_handle = thread::spawn(move || {
            gc_barrier.wait();
            for _ in 0..4 {
                let _ = collect_garbage_at(
                    &gc_store,
                    StorageBudget::new(0, Duration::from_secs(60)),
                    SystemTime::now(),
                )
                .expect("gc succeeds");
            }
        });

        let commit_res = commit_handle.join().expect("commit thread panicked");
        let update_res = update_handle.join().expect("update thread panicked");
        gc_handle.join().expect("gc thread panicked");

        for res in [commit_res, update_res] {
            if let Err(err) = res {
                assert!(
                    matches!(err, GenerationStoreError::MissingOrCorruptBlob { .. }),
                    "unexpected commit/update error under concurrent GC: {err:?}"
                );
            }
        }

        match store
            .open_pinned_generation_outcome()
            .expect("open after gc race")
        {
            GenerationOpenOutcome::Pinned(_)
            | GenerationOpenOutcome::Miss(GenerationMissReason::NoHead) => {}
            GenerationOpenOutcome::Miss(other) => {
                panic!("round {round}: head.json dangled after concurrent GC: {other:?}");
            }
        }
    }

    // Part 2: Concurrent `commit_generation` + `update_generation` vs `clean_store_at`.
    // After threads settle, head must either be fully valid (`Pinned`) or absent (`NoHead`).
    for round in 0..16 {
        let (_dir, _store_root, store) = make_workspace();
        let pkg = app_package();
        let inputs_seed = format!("clean-race-round-{round}");
        let main_art = make_artifact(
            &store,
            &pkg,
            "src/main.fab",
            format!("clean-main-{round}").as_bytes(),
            format!("(hir clean main {round})").as_bytes(),
        );
        let util_art = make_artifact(
            &store,
            &pkg,
            "src/util.fab",
            format!("clean-util-{round}").as_bytes(),
            format!("(hir clean util {round})").as_bytes(),
        );
        let m_main = make_manifest(&pkg, "src/main.fab", inputs_seed.as_bytes(), vec![main_art]);
        let m_util = make_manifest(&pkg, "src/main.fab", inputs_seed.as_bytes(), vec![util_art]);

        let barrier = Arc::new(Barrier::new(3));
        let commit_store = store.clone();
        let commit_barrier = Arc::clone(&barrier);
        let commit_handle = thread::spawn(move || {
            commit_barrier.wait();
            commit_store.commit_generation(&m_main)
        });

        let update_store = store.clone();
        let update_barrier = Arc::clone(&barrier);
        let update_handle = thread::spawn(move || {
            update_barrier.wait();
            update_store.update_generation(&m_util, MergeConflictPolicy::FailOnConflict)
        });

        let clean_store_handle = {
            let store = store.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                for _ in 0..4 {
                    let _ = clean_store_at(&store, Duration::from_secs(60), SystemTime::now())
                        .expect("clean succeeds");
                }
            })
        };

        let commit_res = commit_handle.join().expect("commit thread panicked");
        let update_res = update_handle.join().expect("update thread panicked");
        clean_store_handle.join().expect("clean thread panicked");

        for res in [commit_res, update_res] {
            if let Err(err) = res {
                assert!(
                    matches!(err, GenerationStoreError::MissingOrCorruptBlob { .. }),
                    "unexpected commit/update error under concurrent clean: {err:?}"
                );
            }
        }

        match store
            .open_pinned_generation_outcome()
            .expect("open after clean race")
        {
            GenerationOpenOutcome::Pinned(_)
            | GenerationOpenOutcome::Miss(GenerationMissReason::NoHead) => {}
            GenerationOpenOutcome::Miss(other) => {
                panic!("round {round}: head.json dangled after concurrent clean: {other:?}");
            }
        }
    }
}

#[test]
fn gc_high_water_bytes_computes_80_percent_without_overflow() {
    assert_eq!(
        StorageBudget::new(0, Duration::ZERO).gc_high_water_bytes(),
        0
    );
    assert_eq!(
        StorageBudget::new(1_000, Duration::ZERO).gc_high_water_bytes(),
        800
    );
    assert_eq!(
        StorageBudget::default().gc_high_water_bytes(),
        super::DEFAULT_MAX_BYTES - (super::DEFAULT_MAX_BYTES / 5)
    );
    let max_hw = StorageBudget::new(u64::MAX, Duration::ZERO).gc_high_water_bytes();
    assert!(max_hw < u64::MAX);
}

#[test]
fn maybe_collect_garbage_bounds_repeated_publishes_and_preserves_pins() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    // Below threshold: returns None without touching disk.
    assert!(maybe_collect_garbage(&store, StorageBudget::new(10_000, Duration::ZERO), 0).is_none());

    let art1 = make_artifact(&store, &pkg, "src/main.fab", b"g1", &vec![b'1'; 2048]);
    let gen1 = make_manifest(&pkg, "src/main.fab", b"i1", vec![art1.clone()]);
    store.commit_generation(&gen1).expect("commit gen1");

    let one_gen_bytes = measure_store_bytes_if_exists(&store_root).expect("measure gen1");
    let budget = StorageBudget::new(one_gen_bytes.saturating_mul(3), Duration::from_secs(60));
    assert!(one_gen_bytes < budget.gc_high_water_bytes());
    assert!(maybe_collect_garbage(&store, budget, 0).is_none());

    // Simulate repeated edits; opportunistic GC keeps store bounded without manual deletion.
    let mut active_pin = None;
    for i in 2u8..=8u8 {
        let seed = [i];
        let payload = vec![i; 2048];
        let art = make_artifact(&store, &pkg, "src/main.fab", &seed, &payload);
        let generation = make_manifest(&pkg, "src/main.fab", &seed, vec![art]);
        store.commit_generation(&generation).expect("commit gen");
        if i == 3 {
            // Hold a reader pin across subsequent GC passes.
            active_pin = store.open_pinned_generation().expect("open pin");
        }
        drop(maybe_collect_garbage(&store, budget, 0));
        let size = measure_store_bytes_if_exists(&store_root).expect("measure");
        assert!(
            size <= budget.max_bytes,
            "round {i}: store size {size} exceeded budget {}",
            budget.max_bytes
        );
    }

    // Active pin remained valid throughout repeated opportunistic GC passes.
    let pinned = active_pin.expect("active pin held");
    let pin_art = pinned.manifest().artifacts[0].clone();
    assert!(matches!(
        pinned.read_artifact(&pin_art).expect("read pinned"),
        BlobReadOutcome::Hit(_)
    ));
    drop(pinned);

    // Extra bytes from sibling cache subtrees (e.g. outputs/) also trigger opportunistic GC.
    let current = measure_store_bytes_if_exists(&store_root).expect("measure current");
    let extra = budget.gc_high_water_bytes();
    let triggered = maybe_collect_garbage(&store, budget, extra);
    assert!(
        triggered.is_some(),
        "expected extra bytes ({extra}) + current ({current}) to trigger opportunistic GC"
    );
}

#[test]
fn clean_store_with_hook_gates_on_pins_and_aggregates_bytes() {
    let (_dir, store_root, store) = make_workspace();
    let pkg = app_package();

    // Missing root skips hook entirely and creates nothing.
    let mut called = false;
    let missing = clean_store_with_hook(&store, Duration::ZERO, |_, _| {
        called = true;
        Ok(CleanHookReport::default())
    })
    .expect("clean missing");
    assert!(!called);
    assert!(!store_root.exists());
    assert_eq!(missing.bytes_before, 0);

    let art = make_artifact(&store, &pkg, "src/main.fab", b"k", b"payload bytes");
    let generation = make_manifest(&pkg, "src/main.fab", b"in", vec![art]);
    store.commit_generation(&generation).expect("commit");

    // While pinned: hook receives all_unpinned == false and remaining bytes are reflected.
    let pinned = store
        .open_pinned_generation()
        .expect("open pin")
        .expect("pinned");
    let mut seen_unpinned = None;
    let during = clean_store_with_hook(&store, Duration::ZERO, |_, unpinned| {
        seen_unpinned = Some(unpinned);
        Ok(CleanHookReport {
            bytes_removed: 0,
            bytes_remaining: 512,
        })
    })
    .expect("clean pinned");
    assert_eq!(seen_unpinned, Some(false));
    assert!(!during.head_removed);
    assert!(during.bytes_after >= 512);
    drop(pinned);

    // Unreadable pin also keeps all_unpinned == false.
    let pins_dir = store_root.join(PINS_DIR_NAME);
    fs::create_dir_all(&pins_dir).expect("pins dir");
    let corrupt_pin = pins_dir.join("corrupt.json");
    fs::write(&corrupt_pin, b"{").expect("write corrupt pin");
    let mut seen_with_corrupt = None;
    let with_corrupt = clean_store_with_hook(&store, Duration::ZERO, |_, unpinned| {
        seen_with_corrupt = Some(unpinned);
        Ok(CleanHookReport {
            bytes_removed: 0,
            bytes_remaining: 128,
        })
    })
    .expect("clean corrupt pin");
    assert_eq!(seen_with_corrupt, Some(false));
    assert_eq!(with_corrupt.unreadable_pins, 1);
    fs::remove_file(&corrupt_pin).expect("remove corrupt pin");

    // Once unpinned and no unreadable pins remain: hook receives all_unpinned == true.
    let mut seen_after = None;
    let after = clean_store_with_hook(&store, Duration::ZERO, |_, unpinned| {
        seen_after = Some(unpinned);
        Ok(CleanHookReport {
            bytes_removed: 256,
            bytes_remaining: 0,
        })
    })
    .expect("clean unpinned");
    assert_eq!(seen_after, Some(true));
    assert_eq!(after.bytes_before, 256);
    assert_eq!(after.bytes_after, 0);
}
