use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime};

use tempfile::TempDir;

use super::{
    BUDGET_STATE_FILE_NAME, HEADS_DIR_NAME, HeadPointerV2, LIFETIME_LOCK_FILE_NAME,
    OUTPUTS_DIR_NAME, STORE_V2_RELATIVE_ROOT, STORE_V2_SCHEMA_VERSION, V2CleanOutcome, V2GcOutcome,
    V2HeadRoute, V2LockContentionStatus, V2MissReason, V2OpenOutcome, V2SnapshotOutcome, V2Store,
    V2StoreError, WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME, classify_lock_error,
    clean_legacy_v1_store, inspect_legacy_v1_store,
};
use crate::ir_cache::{
    BlobDurability, BlobReadOutcome, BlobStore, BlobStoreError, COMMIT_LOCK_FILE_NAME,
    CommitOutcome, DerivationKey, EntryMetadata, GENERATIONS_DIR_NAME, GenerationManifest,
    GenerationStore, HeadPointer, HirInitMode, LogicalModuleId, MaintenanceError,
    MergeConflictPolicy, ModuleArtifactRecord, PINS_DIR_NAME, PackageInstanceId, PackageLinkRecord,
    PayloadDigest, PayloadEncoding, ProviderCarriageMode, STORE_RELATIVE_ROOT,
    STORE_SCHEMA_VERSION, Sha256Hex, StorageBudget, StoreContractError, TMP_DIR_NAME, TierPolicy,
    TierProfile, budget_overshoot_limit,
};

fn make_v2_store() -> (TempDir, V2Store) {
    let dir = TempDir::new().expect("create temp dir");
    let store = V2Store::for_package(dir.path());
    (dir, store)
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

fn mir_profile() -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Mir {
            device_kernels: false,
            infer_kernel_helpers: true,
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

fn make_artifact_v2(
    store: &V2Store,
    package: &PackageInstanceId,
    source_path: &str,
    profile: TierProfile,
    derivation_seed: &[u8],
    payload: &[u8],
) -> ModuleArtifactRecord {
    let module = LogicalModuleId::new(package.clone(), source_path).expect("module");
    let (payload_digest, _) = store
        .publish_blob_bytes(payload, PayloadEncoding::Text)
        .expect("publish v2 blob");
    let derivation_key = DerivationKey::parse(
        "derivation_key",
        Sha256Hex::of_bytes(derivation_seed).as_str(),
    )
    .expect("derivation key");
    ModuleArtifactRecord {
        module,
        display_name: Some(source_path.to_owned()),
        tier: profile.tier(),
        profile,
        derivation_key,
        payload_digest,
        metadata_digest: None,
    }
}

fn make_artifact_v1(
    store: &GenerationStore,
    package: &PackageInstanceId,
    source_path: &str,
    profile: TierProfile,
    derivation_seed: &[u8],
    payload: &[u8],
) -> ModuleArtifactRecord {
    let module = LogicalModuleId::new(package.clone(), source_path).expect("module");
    let (payload_digest, _) = store
        .publish_blob_bytes(payload, PayloadEncoding::Text)
        .expect("publish v1 blob");
    let derivation_key = DerivationKey::parse(
        "derivation_key",
        Sha256Hex::of_bytes(derivation_seed).as_str(),
    )
    .expect("derivation key");
    ModuleArtifactRecord {
        module,
        display_name: Some(source_path.to_owned()),
        tier: profile.tier(),
        profile,
        derivation_key,
        payload_digest,
        metadata_digest: None,
    }
}

fn build_manifest(
    package: &PackageInstanceId,
    inputs_seed: &[u8],
    artifacts: Vec<ModuleArtifactRecord>,
    links: Vec<PackageLinkRecord>,
) -> GenerationManifest {
    GenerationManifest::build(
        package.clone(),
        entry_for(package, "src/main.fab"),
        Sha256Hex::of_bytes(inputs_seed),
        artifacts,
        links,
    )
    .expect("build manifest")
}

#[derive(Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: SystemTime,
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, FileStamp> {
    let mut entries = BTreeMap::new();
    collect_tree(root, root, &mut entries);
    entries
}

fn collect_tree(base: &Path, current: &Path, out: &mut BTreeMap<PathBuf, FileStamp>) {
    let Ok(read_dir) = fs::read_dir(current) else {
        return;
    };
    for entry in read_dir {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).expect("metadata");
        let rel = path
            .strip_prefix(base)
            .expect("relative path")
            .to_path_buf();
        if meta.file_type().is_dir() {
            out.insert(
                rel,
                FileStamp {
                    len: 0,
                    modified: meta.modified().expect("dir mtime"),
                },
            );
            collect_tree(base, &path, out);
        } else {
            out.insert(
                rel,
                FileStamp {
                    len: meta.len(),
                    modified: meta.modified().expect("file mtime"),
                },
            );
        }
    }
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let perms = fs::Permissions::from_mode(mode);
    fs::set_permissions(path, perms).expect("set permissions");
}

#[cfg(unix)]
fn restore_tree_writable(root: &Path) {
    if !root.exists() {
        return;
    }
    set_mode(root, 0o755);
    if let Ok(read_dir) = fs::read_dir(root) {
        for entry in read_dir.flatten() {
            let path = entry.path();
            if let Ok(meta) = fs::symlink_metadata(&path) {
                if meta.file_type().is_dir() {
                    restore_tree_writable(&path);
                } else {
                    set_mode(&path, 0o644);
                }
            }
        }
    }
}

#[test]
fn namespace_constants_and_schema_version_isolation() {
    assert_eq!(STORE_V2_SCHEMA_VERSION, 2);
    assert_eq!(STORE_V2_RELATIVE_ROOT, "target/faber/ir/v2");
    assert_eq!(LIFETIME_LOCK_FILE_NAME, "lifetime.lock");
    assert_eq!(COMMIT_LOCK_FILE_NAME, "commit.lock");
    assert_ne!(STORE_V2_RELATIVE_ROOT, STORE_RELATIVE_ROOT);
    assert_ne!(STORE_V2_SCHEMA_VERSION, STORE_SCHEMA_VERSION);

    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let artifact = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-schema",
        b"(hir main)",
    );
    let manifest = build_manifest(&pkg, b"inputs-schema", vec![artifact], Vec::new());
    let head_v2 = HeadPointerV2 {
        schema_version: STORE_V2_SCHEMA_VERSION,
        sequence: 1,
        generation_id: manifest.generation_id.clone(),
        route: None,
    };
    let head_v2_json = head_v2.to_canonical_json().expect("encode v2 head");
    assert_eq!(
        HeadPointerV2::from_canonical_json(&head_v2_json).expect("decode v2 head"),
        head_v2
    );

    // v1 head decoder must reject a v2 head pointer, and vice versa.
    assert_eq!(
        HeadPointer::from_canonical_json(&head_v2_json),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: STORE_V2_SCHEMA_VERSION,
            expected: STORE_SCHEMA_VERSION,
        })
    );

    let head_v1 = HeadPointer {
        schema_version: STORE_SCHEMA_VERSION,
        sequence: 1,
        generation_id: manifest.generation_id,
    };
    let head_v1_json = head_v1.to_canonical_json().expect("encode v1 head");
    assert_eq!(
        HeadPointerV2::from_canonical_json(&head_v1_json),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: STORE_SCHEMA_VERSION,
            expected: STORE_V2_SCHEMA_VERSION,
        })
    );
}

#[test]
fn cold_read_and_probe_create_no_directories_or_files() {
    let (dir, store) = make_v2_store();
    assert!(!store.root().exists());

    let probe = store.probe_locks();
    assert_eq!(probe.lifetime, V2LockContentionStatus::Missing);
    assert_eq!(probe.commit, V2LockContentionStatus::Missing);

    let outcome = store.open_snapshot().expect("cold open");
    assert!(matches!(outcome, V2OpenOutcome::Miss(V2MissReason::NoHead)));
    assert!(!store.root().exists());
    assert!(!dir.path().join("target").exists());
}

#[test]
fn warm_reads_perform_zero_disk_writes_and_create_no_pins() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let artifact = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-warm",
        b"(hir warm payload)",
    );
    let manifest = build_manifest(&pkg, b"inputs-warm", vec![artifact.clone()], Vec::new());
    let committed = store
        .commit_generation(&manifest)
        .expect("commit generation");
    assert_eq!(committed.outcome, CommitOutcome::Committed);
    assert_eq!(committed.sequence, 1);

    // No pins directory is ever created under v2.
    assert!(!store.root().join(PINS_DIR_NAME).exists());
    assert!(store.lifetime_lock_path().is_file());
    assert!(store.commit_lock_path().is_file());

    let before = snapshot_tree(store.root());
    for _ in 0..5 {
        let snapshot = match store.open_snapshot().expect("warm open") {
            V2OpenOutcome::Hit(snapshot) => snapshot,
            V2OpenOutcome::Miss(reason) => panic!("expected warm hit, got miss: {reason}"),
        };
        assert_eq!(snapshot.generation_id(), &manifest.generation_id);
        assert_eq!(snapshot.sequence(), 1);
        assert_eq!(
            snapshot.read_artifact(&artifact).expect("read artifact"),
            BlobReadOutcome::Hit(b"(hir warm payload)".to_vec())
        );
    }
    let after = snapshot_tree(store.root());

    assert_eq!(before, after, "warm reads must not mutate v2 store tree");
    assert!(!store.root().join(PINS_DIR_NAME).exists());

    // On Unix, warm reads must also succeed when the entire v2 tree is read-only.
    #[cfg(unix)]
    {
        set_mode(store.root(), 0o555);
        set_mode(&store.lifetime_lock_path(), 0o444);
        set_mode(&store.head_path(), 0o444);
        let result = store.open_snapshot();
        let probe = store.probe_locks();
        restore_tree_writable(store.root());

        let snapshot = match result.expect("read-only open") {
            V2OpenOutcome::Hit(snapshot) => snapshot,
            V2OpenOutcome::Miss(reason) => panic!("expected read-only hit, got miss: {reason}"),
        };
        assert_eq!(
            snapshot.read_artifact(&artifact).expect("read artifact"),
            BlobReadOutcome::Hit(b"(hir warm payload)".to_vec())
        );
        // While the reader held lifetime.lock, the read-only probe reported contention.
        assert_eq!(probe.lifetime, V2LockContentionStatus::Contended);
        drop(snapshot);
    }
}

#[test]
fn simultaneous_readers_hold_shared_lifetime_lock_without_blocking() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let artifact = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-readers",
        b"(hir concurrent readers)",
    );
    let manifest = build_manifest(&pkg, b"inputs-readers", vec![artifact.clone()], Vec::new());
    store.commit_generation(&manifest).expect("commit");

    let reader_count = 6;
    let barrier = Arc::new(Barrier::new(reader_count + 1));
    let mut handles = Vec::new();

    for _ in 0..reader_count {
        let store_clone = store.clone();
        let artifact_clone = artifact.clone();
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let snapshot = match store_clone.open_snapshot().expect("reader open") {
                V2OpenOutcome::Hit(snapshot) => snapshot,
                V2OpenOutcome::Miss(reason) => panic!("expected hit, got {reason}"),
            };
            // Every reader reaches this barrier simultaneously while holding shared lifetime.lock.
            barrier_clone.wait();
            assert_eq!(
                snapshot
                    .read_artifact(&artifact_clone)
                    .expect("read artifact"),
                BlobReadOutcome::Hit(b"(hir concurrent readers)".to_vec())
            );
            // Wait until the main thread verifies contention before releasing our shared lease.
            barrier_clone.wait();
            drop(snapshot);
        }));
    }

    barrier.wait();
    // Contention probe reports Contended (not a fabricated reader count).
    let probe = store.probe_locks();
    assert_eq!(probe.lifetime, V2LockContentionStatus::Contended);
    assert_eq!(probe.commit, V2LockContentionStatus::Available);
    assert!(
        store
            .try_acquire_lifetime_exclusive()
            .expect("try exclusive")
            .is_none()
    );
    barrier.wait();

    for handle in handles {
        handle.join().expect("reader thread");
    }

    assert_eq!(
        store.probe_locks().lifetime,
        V2LockContentionStatus::Available
    );
}

#[test]
fn lookup_lazy_reload_publish_same_thread_no_self_deadlock() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();

    let hir_art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-hir",
        b"(hir initial)",
    );
    let initial = build_manifest(&pkg, b"inputs-same", vec![hir_art.clone()], Vec::new());
    store.commit_generation(&initial).expect("initial commit");

    // Single shared lifetime lease spanning lookup -> lazy reload -> publish (no lock upgrade).
    let lease = store
        .acquire_lifetime_shared()
        .expect("acquire shared")
        .expect("existing lease");

    let view = match store.open_snapshot_with_lease(&lease).expect("open view") {
        V2SnapshotOutcome::Hit(view) => view,
        V2SnapshotOutcome::Miss(reason) => panic!("expected hit, got {reason}"),
    };
    assert_eq!(
        view.read_artifact(&hir_art).expect("read cached hir"),
        BlobReadOutcome::Hit(b"(hir initial)".to_vec())
    );
    drop(view);

    // Lazy reload produces a new MIR artifact while keeping the same shared lifetime lease.
    let mir_art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        mir_profile(),
        b"seed-mir",
        b"(mir lazily reloaded)",
    );
    let incoming = build_manifest(&pkg, b"inputs-same", vec![mir_art.clone()], Vec::new());

    // Publish acquires commit.lock exclusively while lifetime.lock remains shared: zero deadlock.
    let merged = store
        .update_generation_with_lease(&lease, &incoming, MergeConflictPolicy::FailOnConflict)
        .expect("merge under same shared lease");
    assert_eq!(merged.outcome, CommitOutcome::Merged);
    assert_eq!(merged.sequence, 2);

    let reloaded = match store.open_snapshot_with_lease(&lease).expect("re-open") {
        V2SnapshotOutcome::Hit(view) => view,
        V2SnapshotOutcome::Miss(reason) => panic!("expected hit, got {reason}"),
    };
    assert_eq!(reloaded.manifest().artifacts.len(), 2);
    assert_eq!(
        reloaded.read_artifact(&hir_art).expect("read hir"),
        BlobReadOutcome::Hit(b"(hir initial)".to_vec())
    );
    assert_eq!(
        reloaded.read_artifact(&mir_art).expect("read mir"),
        BlobReadOutcome::Hit(b"(mir lazily reloaded)".to_vec())
    );
    drop(reloaded);

    // Also prove holding an owning V2Snapshot while calling commit_generation (separate shared
    // lifetime.lock handle + exclusive commit.lock) never self-deadlocks.
    let owning = match store.open_snapshot().expect("owning open") {
        V2OpenOutcome::Hit(snapshot) => snapshot,
        V2OpenOutcome::Miss(reason) => panic!("expected hit, got {reason}"),
    };
    let next_art = make_artifact_v2(
        &store,
        &pkg,
        "src/other.fab",
        hir_profile(),
        b"seed-other",
        b"(hir other)",
    );
    let next_manifest = build_manifest(&pkg, b"inputs-next", vec![next_art], Vec::new());
    let next_commit = store
        .commit_generation(&next_manifest)
        .expect("commit while owning snapshot alive");
    assert_eq!(next_commit.sequence, 3);
    // Original owning snapshot still reads its older generation safely.
    assert_eq!(
        owning.read_artifact(&hir_art).expect("read old hir"),
        BlobReadOutcome::Hit(b"(hir initial)".to_vec())
    );
    drop(owning);
    drop(lease);
}

#[test]
fn concurrent_publishers_race_head_cas_without_losing_generations() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let writer_count = 6usize;
    let barrier = Arc::new(Barrier::new(writer_count));

    // Pre-publish disjoint artifacts under one shared input digest.
    let mut manifests = Vec::new();
    for index in 0..writer_count {
        let source_path = format!("src/mod_{index}.fab");
        let seed = format!("seed-{index}");
        let payload = format!("(hir module {index})");
        let artifact = make_artifact_v2(
            &store,
            &pkg,
            &source_path,
            hir_profile(),
            seed.as_bytes(),
            payload.as_bytes(),
        );
        manifests.push(build_manifest(
            &pkg,
            b"shared-race-inputs",
            vec![artifact],
            Vec::new(),
        ));
    }

    let mut handles = Vec::new();
    for manifest in manifests {
        let store_clone = store.clone();
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier_clone.wait();
            store_clone
                .update_generation(&manifest, MergeConflictPolicy::FailOnConflict)
                .expect("concurrent update_generation")
        }));
    }

    for handle in handles {
        let result = handle.join().expect("publisher thread");
        assert!(result.sequence >= 1);
    }

    let final_snapshot = match store.open_snapshot().expect("final open") {
        V2OpenOutcome::Hit(snapshot) => snapshot,
        V2OpenOutcome::Miss(reason) => panic!("expected final hit, got {reason}"),
    };
    assert_eq!(final_snapshot.manifest().artifacts.len(), writer_count);
    for (index, record) in final_snapshot.manifest().artifacts.iter().enumerate() {
        let expected_payload = format!("(hir module {index})");
        assert_eq!(
            final_snapshot.read_artifact(record).expect("read artifact"),
            BlobReadOutcome::Hit(expected_payload.into_bytes())
        );
    }
    assert!(!store.root().join(PINS_DIR_NAME).exists());
}

#[test]
fn gc_defers_and_clean_reports_busy_under_active_reader_then_succeeds() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();

    let old_art = make_artifact_v2(
        &store,
        &pkg,
        "src/old.fab",
        hir_profile(),
        b"seed-old",
        b"old payload bytes that should become unreachable",
    );
    let old_manifest = build_manifest(&pkg, b"inputs-old", vec![old_art.clone()], Vec::new());
    store
        .commit_generation(&old_manifest)
        .expect("commit old generation");

    let live_art = make_artifact_v2(
        &store,
        &pkg,
        "src/live.fab",
        hir_profile(),
        b"seed-live",
        b"live payload",
    );
    let live_manifest = build_manifest(&pkg, b"inputs-live", vec![live_art.clone()], Vec::new());
    store
        .commit_generation(&live_manifest)
        .expect("commit live generation");

    let reader = match store.open_snapshot().expect("reader open") {
        V2OpenOutcome::Hit(snapshot) => snapshot,
        V2OpenOutcome::Miss(reason) => panic!("expected hit, got {reason}"),
    };

    // Automatic GC defers cleanly while reader holds lifetime.lock shared.
    let tiny_budget = StorageBudget::new(1, Duration::ZERO);
    assert_eq!(
        store.collect_garbage(tiny_budget).expect("gc while active"),
        V2GcOutcome::DeferredContended
    );
    // Explicit clean reports Busy and deletes nothing while reader is active.
    assert_eq!(
        store.clean(Duration::ZERO).expect("clean while active"),
        V2CleanOutcome::Busy
    );
    assert!(store.head_path().is_file());
    assert!(
        store
            .generation_path(&old_manifest.generation_id)
            .expect("old gen path")
            .is_file()
    );
    assert_eq!(
        reader.read_artifact(&live_art).expect("live still valid"),
        BlobReadOutcome::Hit(b"live payload".to_vec())
    );

    // Drop the reader; both GC and clean can now acquire exclusive lifetime.lock.
    drop(reader);

    let gc_report = match store.collect_garbage(tiny_budget).expect("gc when idle") {
        V2GcOutcome::Completed(report) => report,
        V2GcOutcome::DeferredContended => panic!("expected GC completion when idle"),
    };
    assert_eq!(gc_report.generations_removed, 1);
    assert_eq!(gc_report.blobs_removed, 1);
    assert!(gc_report.over_budget_due_to_head);
    assert!(store.head_path().is_file());
    assert!(store.lifetime_lock_path().is_file());
    assert!(store.commit_lock_path().is_file());

    let clean_report = match store.clean(Duration::ZERO).expect("clean when idle") {
        V2CleanOutcome::Completed(report) => report,
        V2CleanOutcome::Busy => panic!("expected clean completion when idle"),
    };
    assert!(clean_report.head_removed);
    assert_eq!(clean_report.generations_removed, 1);
    assert_eq!(clean_report.blobs_removed, 1);
    assert!(!store.head_path().exists());
    // Lockfiles are never unlinked by clean.
    assert!(store.lifetime_lock_path().is_file());
    assert!(store.commit_lock_path().is_file());
}

#[test]
fn alternating_v1_and_v2_stores_stay_physically_isolated() {
    let dir = TempDir::new().expect("create temp dir");
    let pkg_root = dir.path();
    let v1 = GenerationStore::new(pkg_root.join(STORE_RELATIVE_ROOT));
    let v2 = V2Store::for_package(pkg_root);
    let pkg = app_package();

    let v1_art = make_artifact_v1(
        &v1,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-v1",
        b"(hir v1 payload)",
    );
    let v1_manifest = build_manifest(&pkg, b"inputs-v1", vec![v1_art.clone()], Vec::new());
    v1.commit_generation(&v1_manifest).expect("commit v1");

    let v2_art = make_artifact_v2(
        &v2,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-v2",
        b"(hir v2 payload)",
    );
    let v2_manifest = build_manifest(&pkg, b"inputs-v2", vec![v2_art.clone()], Vec::new());
    v2.commit_generation(&v2_manifest).expect("commit v2");

    // Both physical namespaces exist side-by-side without interfering.
    assert!(v1.head_path().is_file());
    assert!(v2.head_path().is_file());
    assert!(v1.pins_dir().is_dir());
    assert!(!v2.root().join(PINS_DIR_NAME).exists());

    // Read alternating v1 -> v2 -> v1 -> v2.
    for _ in 0..2 {
        let pinned_v1 = v1
            .open_pinned_generation()
            .expect("open v1")
            .expect("v1 hit");
        assert_eq!(pinned_v1.generation_id(), &v1_manifest.generation_id);
        assert_eq!(
            pinned_v1.read_artifact(&v1_art).expect("read v1"),
            BlobReadOutcome::Hit(b"(hir v1 payload)".to_vec())
        );
        drop(pinned_v1);

        let snap_v2 = match v2.open_snapshot().expect("open v2") {
            V2OpenOutcome::Hit(snap) => snap,
            V2OpenOutcome::Miss(reason) => panic!("expected v2 hit, got {reason}"),
        };
        assert_eq!(snap_v2.generation_id(), &v2_manifest.generation_id);
        assert_eq!(
            snap_v2.read_artifact(&v2_art).expect("read v2"),
            BlobReadOutcome::Hit(b"(hir v2 payload)".to_vec())
        );
        drop(snap_v2);
    }

    // Cleaning v2 leaves v1 completely intact.
    assert!(matches!(
        v2.clean(Duration::ZERO).expect("clean v2"),
        V2CleanOutcome::Completed(_)
    ));
    assert!(!v2.head_path().exists());
    assert!(v1.head_path().is_file());

    // Legacy v1 inspection sees v1 accurately and respects v1 reader pins on cleanup.
    let inspection = inspect_legacy_v1_store(pkg_root).expect("inspect legacy v1");
    assert!(inspection.exists);
    assert!(inspection.bytes > 0);
    assert_eq!(inspection.path, pkg_root.join(STORE_RELATIVE_ROOT));

    let pinned_v1 = v1
        .open_pinned_generation()
        .expect("pin v1")
        .expect("v1 pinned");
    let busy_clean = clean_legacy_v1_store(pkg_root, Duration::ZERO).expect("clean pinned v1");
    assert!(!busy_clean.head_removed);
    assert_eq!(busy_clean.pinned_generations_preserved, 1);
    drop(pinned_v1);

    let full_clean = clean_legacy_v1_store(pkg_root, Duration::ZERO).expect("clean unpinned v1");
    assert!(full_clean.head_removed);
    assert_eq!(full_clean.pinned_generations_preserved, 0);
}

#[test]
fn unsupported_lock_error_fails_closed_as_lock_unavailable() {
    let lock_path = PathBuf::from("/example/target/faber/ir/v2/lifetime.lock");
    let error = io::Error::new(ErrorKind::Unsupported, "locking not supported");
    let classified = classify_lock_error(&lock_path, "shared lifetime lock", &error);
    assert!(matches!(
        classified,
        V2StoreError::LockUnavailable { ref path, .. } if path == &lock_path
    ));
}

#[cfg(unix)]
#[test]
fn symlinked_v2_root_and_lockfile_are_refused() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("create temp dir");
    let outside = dir.path().join("outside");
    fs::create_dir_all(&outside).expect("create outside dir");

    let target_dir = dir.path().join("target/faber/ir");
    fs::create_dir_all(&target_dir).expect("create target/faber/ir");
    symlink(&outside, target_dir.join("v2")).expect("symlink v2 root");

    let symlink_store = V2Store::for_package(dir.path());
    assert!(matches!(
        symlink_store.acquire_lifetime_shared_for_write(),
        Err(V2StoreError::UnsafePath { .. })
    ));
    assert!(matches!(
        symlink_store.open_snapshot(),
        Ok(V2OpenOutcome::Miss(V2MissReason::UnsafePath { .. }))
    ));

    // Symlinked lockfile inside a real v2 root is also refused.
    let dir2 = TempDir::new().expect("create temp dir 2");
    let v2 = V2Store::for_package(dir2.path());
    fs::create_dir_all(v2.root()).expect("create real v2 root");
    let outside_lock = dir2.path().join("outside.lock");
    fs::write(&outside_lock, b"").expect("create outside lock");
    symlink(&outside_lock, v2.lifetime_lock_path()).expect("symlink lifetime.lock");

    assert!(matches!(
        v2.open_snapshot(),
        Ok(V2OpenOutcome::Miss(V2MissReason::UnsafePath { .. }))
    ));
    assert!(matches!(
        v2.probe_locks().lifetime,
        V2LockContentionStatus::Unsafe { .. }
    ));
}

#[test]
fn named_heads_coexist_with_shared_blob_dedup_and_route_mismatch_rejected() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();

    // Validate slug constraints.
    assert!(V2HeadRoute::new("").is_err());
    assert!(V2HeadRoute::new("../escape").is_err());
    assert!(V2HeadRoute::new("Upper").is_err());
    assert!(V2HeadRoute::new("-leading").is_err());
    assert!(V2HeadRoute::new("trailing-").is_err());
    assert!(V2HeadRoute::new("has.dot").is_err());

    let routes = [
        V2HeadRoute::wasm_build(),
        V2HeadRoute::wasm_emit(),
        V2HeadRoute::check(),
        V2HeadRoute::test(),
        V2HeadRoute::run(),
        V2HeadRoute::clif_mir(),
        V2HeadRoute::air(),
        V2HeadRoute::lir(),
        V2HeadRoute::kir(),
    ];

    let shared_payload = b"(hir shared byte-identical module payload)";
    let shared_art = make_artifact_v2(
        &store,
        &pkg,
        "src/shared.fab",
        hir_profile(),
        b"seed-shared",
        shared_payload,
    );
    let mut manifests = Vec::new();
    for (idx, route) in routes.iter().enumerate() {
        let unique_payload = format!("(route-specific payload for {})", route.as_str());
        let unique_art = make_artifact_v2(
            &store,
            &pkg,
            "src/main.fab",
            hir_profile(),
            format!("seed-{idx}").as_bytes(),
            unique_payload.as_bytes(),
        );
        let manifest = build_manifest(
            &pkg,
            format!("inputs-{idx}").as_bytes(),
            vec![shared_art.clone(), unique_art],
            Vec::new(),
        );
        let res = store
            .commit_generation_for(route, &manifest)
            .expect("commit route");
        assert_eq!(res.sequence, 1);
        assert!(store.head_path_for(route).is_file());
        manifests.push(manifest);
    }

    // No nested v1-style check/ or test/ stores and no pins/ directory.
    assert!(!store.root().join("check").exists());
    assert!(!store.root().join("test").exists());
    assert!(!store.root().join(PINS_DIR_NAME).exists());
    assert!(store.root().join(HEADS_DIR_NAME).is_dir());

    // All 9 named heads are listed and readable independently with zero writes.
    let listed = store.list_heads().expect("list heads");
    assert_eq!(listed.len(), routes.len());
    let before = snapshot_tree(store.root());
    for (route, expected_manifest) in routes.iter().zip(&manifests) {
        let snap = match store.open_snapshot_for(route).expect("open route") {
            V2OpenOutcome::Hit(s) => s,
            V2OpenOutcome::Miss(r) => panic!("expected hit for `{route}`, got {r}"),
        };
        assert_eq!(snap.route(), route);
        assert_eq!(snap.generation_id(), &expected_manifest.generation_id);
        assert_eq!(
            snap.read_artifact(&shared_art).expect("read shared blob"),
            BlobReadOutcome::Hit(shared_payload.to_vec())
        );
    }
    assert_eq!(before, snapshot_tree(store.root()));

    // Verify shared blob is stored exactly once on disk.
    let blob_count = count_files_with_ext(&store.root().join("blobs"), "blob");
    assert_eq!(blob_count, 1 + routes.len());

    // Mismatched declared `route` inside head JSON must fail closed.
    let forged_head = HeadPointerV2 {
        schema_version: STORE_V2_SCHEMA_VERSION,
        sequence: 99,
        generation_id: manifests[0].generation_id.clone(),
        route: Some("wasm-build".to_owned()),
    };
    fs::write(
        store.head_path_for(&V2HeadRoute::check()),
        forged_head.to_canonical_json().expect("encode"),
    )
    .expect("overwrite check head");
    assert!(matches!(
        store.open_snapshot_for(&V2HeadRoute::check()),
        Ok(V2OpenOutcome::Miss(V2MissReason::InvalidHead { .. }))
    ));
}

#[test]
fn evictable_inactive_heads_preserve_active_head_and_shared_blobs_under_tight_budget() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();

    let shared_payload = vec![b'S'; 512];
    let shared_art = make_artifact_v2(
        &store,
        &pkg,
        "src/shared.fab",
        hir_profile(),
        b"seed-shared-gc",
        &shared_payload,
    );
    let active_art = make_artifact_v2(
        &store,
        &pkg,
        "src/active.fab",
        hir_profile(),
        b"seed-active-gc",
        &vec![b'A'; 256],
    );
    let inactive_old_art = make_artifact_v2(
        &store,
        &pkg,
        "src/old_inactive.fab",
        hir_profile(),
        b"seed-old-inactive-gc",
        &vec![b'O'; 2048],
    );
    let inactive_mid_art = make_artifact_v2(
        &store,
        &pkg,
        "src/mid_inactive.fab",
        hir_profile(),
        b"seed-mid-inactive-gc",
        &vec![b'M'; 1024],
    );

    let r_old = V2HeadRoute::test();
    let r_mid = V2HeadRoute::check();
    let r_active = V2HeadRoute::wasm_build();

    let m_old = build_manifest(
        &pkg,
        b"in-old",
        vec![shared_art.clone(), inactive_old_art.clone()],
        Vec::new(),
    );
    let m_mid = build_manifest(
        &pkg,
        b"in-mid",
        vec![shared_art.clone(), inactive_mid_art.clone()],
        Vec::new(),
    );
    let m_active = build_manifest(
        &pkg,
        b"in-active",
        vec![shared_art.clone(), active_art.clone()],
        Vec::new(),
    );

    store.commit_generation_for(&r_old, &m_old).expect("old");
    thread::sleep(Duration::from_millis(20));
    store.commit_generation_for(&r_mid, &m_mid).expect("mid");
    thread::sleep(Duration::from_millis(20));
    store
        .commit_generation_for(&r_active, &m_active)
        .expect("active");

    // Seed sibling outputs/ and wasm-fragments/ that unified GC must account for and evict.
    let frag_emitter = "a".repeat(64);
    let frag_dir = store
        .root()
        .join(WASM_FRAGMENTS_DIR_NAME)
        .join(&frag_emitter);
    fs::create_dir_all(&frag_dir).expect("frag dir");
    fs::write(
        frag_dir.join(format!("{}.fwlf", "b".repeat(64))),
        vec![b'F'; 1500],
    )
    .expect("write fragment");

    let out_index_dir = store.root().join(OUTPUTS_DIR_NAME).join("index");
    let out_blobs_dir = store.root().join(OUTPUTS_DIR_NAME).join("blobs").join("cc");
    fs::create_dir_all(&out_index_dir).expect("out index");
    fs::create_dir_all(&out_blobs_dir).expect("out blobs");
    let out_sha = format!("cc{}", "0".repeat(62));
    fs::write(
        out_blobs_dir.join(format!("{out_sha}.blob")),
        vec![b'X'; 1500],
    )
    .expect("write output blob");
    fs::write(
        out_index_dir.join(format!("{out_sha}.json")),
        format!(
            r#"{{"schema_version":1,"output_key_digest":"{out_sha}","record_blob_digest":{{"sha256":"{out_sha}","byte_len":1500,"encoding":"text"}}}}"#
        ),
    )
    .expect("write output index");

    let bytes_before = store.measure_bytes_if_exists().expect("measure before");
    // Choose a tight budget that fits the active head + shared blob but forces eviction of
    // fragments, outputs, and at least the oldest inactive head.
    let tight_budget = StorageBudget::new(2600, Duration::ZERO);
    assert!(bytes_before > tight_budget.max_bytes);

    let report = match store
        .collect_garbage_with_policy(tight_budget, &[r_active.clone()], SystemTime::now())
        .expect("unified gc")
    {
        V2GcOutcome::Completed(r) => r,
        V2GcOutcome::DeferredContended => panic!("expected GC completion"),
    };

    assert!(report.fragments_removed >= 1);
    assert!(report.outputs_removed >= 1);
    assert!(report.heads_evicted >= 1);
    assert!(
        report.bytes_after <= tight_budget.max_bytes,
        "report={report:?}"
    );
    assert!(!report.over_budget_due_to_head);

    // Evicted oldest head is gone; active head and shared blob remain fully readable.
    assert!(!store.head_path_for(&r_old).exists());
    assert!(matches!(
        store.open_snapshot_for(&r_old),
        Ok(V2OpenOutcome::Miss(V2MissReason::NoHead))
    ));
    let active_snap = match store.open_snapshot_for(&r_active).expect("active open") {
        V2OpenOutcome::Hit(s) => s,
        V2OpenOutcome::Miss(r) => panic!("active head must survive GC: {r}"),
    };
    assert_eq!(
        active_snap.read_artifact(&shared_art).expect("shared"),
        BlobReadOutcome::Hit(shared_payload)
    );
    assert_eq!(
        active_snap.read_artifact(&active_art).expect("active"),
        BlobReadOutcome::Hit(vec![b'A'; 256])
    );
}

#[test]
fn atomic_budget_admission_prevents_double_claim_and_skips_oversize() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();

    // Seed one small live generation so we confirm oversize requests never evict live entries.
    let art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-oversize",
        b"(hir keep)",
    );
    let manifest = build_manifest(&pkg, b"in-oversize", vec![art], Vec::new());
    store
        .commit_generation_for(&V2HeadRoute::wasm_build(), &manifest)
        .expect("commit");

    let budget = StorageBudget::new(2048, Duration::ZERO);
    // Oversize publication fails open immediately without evicting the live head.
    let oversize = store.reserve_budget(budget, 4096, &[V2HeadRoute::wasm_build()]);
    assert!(matches!(
        oversize,
        Err(V2StoreError::BudgetExceeded {
            incoming_bytes: 4096,
            max_bytes: 2048,
            ..
        })
    ));
    assert!(store.head_path_for(&V2HeadRoute::wasm_build()).is_file());

    // Concurrent writers racing for 700 bytes each inside a 1200-byte headroom budget:
    // keep admitted reservations alive until all racers have completed their attempt so we
    // assert true simultaneous admission rather than relying on a fixed sleep window.
    let base_bytes = store.measure_bytes_if_exists().expect("base bytes");
    let race_max = base_bytes + 1200;
    let race_budget = StorageBudget::new(race_max, Duration::ZERO);
    let writers = 6usize;
    let start_barrier = Arc::new(Barrier::new(writers));
    let done_barrier = Arc::new(Barrier::new(writers));
    let mut handles = Vec::new();
    for _ in 0..writers {
        let store_clone = store.clone();
        let start_clone = Arc::clone(&start_barrier);
        let done_clone = Arc::clone(&done_barrier);
        handles.push(thread::spawn(move || {
            start_clone.wait();
            let result = store_clone.reserve_budget(race_budget, 700, &[V2HeadRoute::wasm_build()]);
            // Hold any admitted reservation until all contenders have finished trying to reserve
            // so `total_admitted` strictly measures peak concurrent reservations (no sequential reuse).
            done_clone.wait();
            match result {
                Ok(res) => {
                    let reserved = res.reserved_bytes();
                    res.release();
                    Some(reserved)
                }
                Err(V2StoreError::BudgetExceeded { .. }) => None,
                Err(other) => panic!("unexpected error: {other}"),
            }
        }));
    }

    let admitted: Vec<u64> = handles
        .into_iter()
        .filter_map(|h| h.join().expect("thread"))
        .collect();
    assert!(!admitted.is_empty(), "at least one writer must be admitted");
    let total_admitted: u64 = admitted.iter().sum();
    assert!(
        total_admitted <= 1200 + budget_overshoot_limit(race_max),
        "double-claim exceeded overshoot bound: admitted={admitted:?} total={total_admitted}"
    );
    // All reservations must be released cleanly.
    let state = store
        .read_budget_state()
        .expect("read budget state")
        .expect("budget state exists");
    assert_eq!(state.pending_reserved_bytes(), 0);
}

#[test]
fn missing_and_invalid_head_merge_behavior_and_typed_errors() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let route = V2HeadRoute::check();

    let art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-merge-recovery",
        b"(hir recovered)",
    );
    let manifest = build_manifest(&pkg, b"inputs-recovery", vec![art.clone()], Vec::new());

    // 1. Missing head: commits fresh generation as Committed.
    let first = store
        .update_generation_for(&route, &manifest, MergeConflictPolicy::FailOnConflict)
        .expect("merge on missing head");
    assert_eq!(first.outcome, CommitOutcome::Committed);
    assert_eq!(first.sequence, 1);

    // 2. Corrupt head JSON: replaced cleanly as Committed with sequence reset to 1.
    fs::write(store.head_path_for(&route), b"{not valid json").expect("corrupt head");
    let second = store
        .update_generation_for(&route, &manifest, MergeConflictPolicy::FailOnConflict)
        .expect("merge on invalid head");
    assert_eq!(second.outcome, CommitOutcome::Committed);
    assert_eq!(second.sequence, 1);

    // 3. Valid head referencing a missing manifest: replaced cleanly as Committed.
    let missing_id = build_manifest(&pkg, b"missing-gen-seed", vec![art], Vec::new()).generation_id;
    let dangling_head = HeadPointerV2 {
        schema_version: STORE_V2_SCHEMA_VERSION,
        sequence: 7,
        generation_id: missing_id,
        route: Some(route.as_str().to_owned()),
    };
    fs::write(
        store.head_path_for(&route),
        dangling_head.to_canonical_json().expect("encode dangling"),
    )
    .expect("write dangling head");
    let third = store
        .update_generation_for(&route, &manifest, MergeConflictPolicy::FailOnConflict)
        .expect("merge on missing manifest");
    assert_eq!(third.outcome, CommitOutcome::Committed);
    assert_eq!(third.sequence, 8);

    // Typed error conversions preserve variants instead of folding into Io.
    assert!(matches!(
        V2StoreError::from_maintenance_error(MaintenanceError::BudgetExceeded {
            current_bytes: 10,
            incoming_bytes: 5,
            max_bytes: 12,
        }),
        V2StoreError::BudgetExceeded {
            current_bytes: 10,
            incoming_bytes: 5,
            max_bytes: 12,
        }
    ));
    assert!(matches!(
        V2StoreError::from_maintenance_error(MaintenanceError::ReadOnly {
            operation: "write",
            detail: "EROFS".to_owned(),
        }),
        V2StoreError::ReadOnly {
            operation: "write",
            ..
        }
    ));
    assert!(matches!(
        V2StoreError::from_maintenance_error(MaintenanceError::StorageExhausted {
            operation: "write",
            detail: "ENOSPC".to_owned(),
        }),
        V2StoreError::StorageExhausted {
            operation: "write",
            ..
        }
    ));
    assert!(!store.root().join(BUDGET_STATE_FILE_NAME).exists());
}

#[test]
fn gc_and_clean_reap_orphaned_wasm_fragment_stage_dirs_safely() {
    let (_dir, store) = make_v2_store();
    let _lease = store
        .acquire_lifetime_shared_for_write()
        .expect("acquire shared lease");
    let tmp_dir = store.root().join("tmp");
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    let stage_populated = tmp_dir.join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}111-1"));
    let stage_empty = tmp_dir.join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}222-2"));
    let stage_nested = stage_populated.join("nested");
    fs::create_dir_all(&stage_nested).expect("create nested stage dir");
    fs::create_dir_all(&stage_empty).expect("create empty stage dir");
    let frag_bytes = vec![0x42u8; 200];
    let tmp_bytes = vec![0x24u8; 100];
    fs::write(
        stage_populated.join(format!("{}.fwlf", "a".repeat(64))),
        &frag_bytes,
    )
    .expect("write staged fwlf");
    fs::write(
        stage_nested.join(format!("{}.fwlf.tmp-111", "b".repeat(64))),
        &tmp_bytes,
    )
    .expect("write nested tmp");

    let outside_dir = _dir.path().join("outside-target");
    fs::create_dir_all(&outside_dir).expect("create outside dir");
    let outside_file = outside_dir.join("keep.txt");
    fs::write(&outside_file, b"keep-me").expect("write outside file");

    #[cfg(unix)]
    let (symlink_stage_dir, symlink_inside_file) = {
        let s_dir = tmp_dir.join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}symlink-3"));
        std::os::unix::fs::symlink(&outside_dir, &s_dir).expect("symlink stage dir");
        let s_file = stage_populated.join("escape.fwlf");
        std::os::unix::fs::symlink(&outside_file, &s_file).expect("symlink inside stage dir");
        (s_dir, s_file)
    };

    // Measurement includes regular files inside stage dirs, never following symlinks.
    let measured = store.measure_bytes_if_exists().expect("measure bytes");
    assert_eq!(measured, 300);

    // While the parent holds a shared lifetime lease, GC and clean must defer/refuse.
    assert_eq!(
        store
            .collect_garbage(StorageBudget::default())
            .expect("gc while leased"),
        V2GcOutcome::DeferredContended
    );
    assert_eq!(
        store
            .clean(Duration::from_secs(3600))
            .expect("clean while leased"),
        V2CleanOutcome::Busy
    );
    assert!(stage_populated.exists());
    assert!(stage_empty.exists());

    // Simulate parent killed mid-emission: OS releases shared lifetime.lock.
    drop(_lease);

    // GC reaps orphaned stage dirs even with a long stale_tmp_age (1 hour).
    let gc = store
        .collect_garbage(StorageBudget::default())
        .expect("gc after parent exit");
    let V2GcOutcome::Completed(report) = gc else {
        panic!("expected GC completed, got {gc:?}");
    };
    assert_eq!(report.bytes_before, 300);
    assert_eq!(report.bytes_after, 0);
    assert!(report.tmp_files_removed >= 3);
    assert!(!stage_empty.exists());
    assert!(!stage_nested.exists());
    assert!(outside_file.is_file());
    assert_eq!(fs::read(&outside_file).expect("read outside"), b"keep-me");
    #[cfg(unix)]
    {
        // Symlinked stage dir and symlink inside stage dir are never followed or unlinked.
        assert!(symlink_stage_dir.symlink_metadata().is_ok());
        assert!(symlink_inside_file.symlink_metadata().is_ok());
        assert!(stage_populated.exists());
    }
    #[cfg(not(unix))]
    {
        assert!(!stage_populated.exists());
    }

    // Seed another orphan stage dir and verify explicit clean reaps it immediately too.
    let stage_for_clean = tmp_dir.join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}333-4"));
    fs::create_dir_all(&stage_for_clean).expect("create clean stage dir");
    fs::write(
        stage_for_clean.join(format!("{}.fwlf", "c".repeat(64))),
        vec![9u8; 64],
    )
    .expect("write clean stage file");
    let clean = store
        .clean(Duration::from_secs(3600))
        .expect("clean after parent exit");
    let V2CleanOutcome::Completed(clean_report) = clean else {
        panic!("expected clean completed, got {clean:?}");
    };
    assert_eq!(clean_report.bytes_before, 64);
    assert_eq!(clean_report.bytes_after, 0);
    assert_eq!(clean_report.tmp_files_removed, 1);
    assert!(!stage_for_clean.exists());
    assert!(outside_file.is_file());
}

fn strip_line_comments(source: &str) -> String {
    source
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                ""
            } else {
                line.split("//").next().unwrap_or(line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn v2_disposable_paths_have_zero_sync_calls_while_exports_retain_sync_all() {
    let (_dir, store) = make_v2_store();
    assert_eq!(store.blobs().durability(), BlobDurability::DisposableCache);

    let legacy_blobs = BlobStore::new(store.root().join("legacy-check"));
    assert_eq!(legacy_blobs.durability(), BlobDurability::Durable);
    let v2_blobs = BlobStore::new_v2(store.root().join("v2-check"));
    assert_eq!(v2_blobs.durability(), BlobDurability::DisposableCache);

    let ir_cache_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../radix-ir-cache/src/ir_cache");
    let store_v2_raw =
        fs::read_to_string(ir_cache_src.join("store_v2.rs")).expect("read store_v2.rs");
    let store_v2_budget_raw = fs::read_to_string(ir_cache_src.join("store_v2_budget.rs"))
        .expect("read store_v2_budget.rs");
    let store_v2_code = strip_line_comments(&store_v2_raw);
    let store_v2_budget_code = strip_line_comments(&store_v2_budget_raw);
    for (name, code) in [
        ("store_v2.rs", &store_v2_code),
        ("store_v2_budget.rs", &store_v2_budget_code),
    ] {
        assert!(
            !code.contains("sync_all("),
            "{name} must not call sync_all() on disposable v2 cache writes"
        );
        assert!(
            !code.contains("sync_data("),
            "{name} must not call sync_data() on disposable v2 cache writes"
        );
        assert!(
            !code.contains("sync_dir_best_effort("),
            "{name} must not call sync_dir_best_effort() on disposable v2 cache writes"
        );
    }

    let blob_store_raw =
        fs::read_to_string(ir_cache_src.join("blob_store.rs")).expect("read blob_store.rs");
    let blob_store_code = strip_line_comments(&blob_store_raw);
    assert!(
        blob_store_code.contains("BlobDurability::Durable"),
        "blob_store.rs must gate sync calls behind BlobDurability::Durable"
    );

    let dual_export_code = strip_line_comments(include_str!("dual_export.rs"));
    let standalone_export_code = strip_line_comments(include_str!("standalone_export.rs"));
    assert!(
        dual_export_code.contains("sync_all("),
        "dual_export.rs must retain sync_all() for user-facing exports"
    );
    assert!(
        standalone_export_code.contains("sync_all("),
        "standalone_export.rs must retain sync_all() for user-facing exports"
    );
}

#[test]
fn v2_crash_states_and_reordered_persistence_fail_closed_to_miss() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let route = V2HeadRoute::wasm_build();
    let art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"q4-crash-deriv",
        b"q4-crash-payload-bytes",
    );
    let manifest = build_manifest(&pkg, b"q4-crash-inputs", vec![art.clone()], vec![]);
    let commit = store
        .commit_generation_for(&route, &manifest)
        .expect("commit baseline generation");

    let head_path = store.heads_dir().join(route.file_name());
    let manifest_path = store
        .generations_dir()
        .join(format!("{}.json", commit.generation_id.as_str()));
    let blob_path = store
        .blobs()
        .blob_path(&art.payload_digest.sha256)
        .expect("blob path");

    let orig_head = fs::read(&head_path).expect("read head");
    let orig_manifest = fs::read(&manifest_path).expect("read manifest");
    let orig_blob = fs::read(&blob_path).expect("read blob");

    // Baseline warm read succeeds.
    assert!(matches!(
        store.open_snapshot_for(&route).expect("baseline open"),
        V2OpenOutcome::Hit(_)
    ));

    // 1. Zero-byte and truncated head pointer.
    for broken in [&b""[..], &orig_head[..orig_head.len() / 2]] {
        fs::write(&head_path, broken).expect("corrupt head");
        assert!(matches!(
            store.open_snapshot_for(&route).expect("open broken head"),
            V2OpenOutcome::Miss(V2MissReason::InvalidHead { .. })
        ));
    }
    fs::write(&head_path, &orig_head).expect("restore head");

    // 2. Reordered persistence: head present, manifest missing / zero-byte / truncated.
    fs::remove_file(&manifest_path).expect("remove manifest");
    assert!(matches!(
        store
            .open_snapshot_for(&route)
            .expect("open missing manifest"),
        V2OpenOutcome::Miss(V2MissReason::MissingManifest { .. })
    ));
    for broken in [&b""[..], &orig_manifest[..orig_manifest.len() / 2]] {
        fs::write(&manifest_path, broken).expect("corrupt manifest");
        assert!(matches!(
            store
                .open_snapshot_for(&route)
                .expect("open broken manifest"),
            V2OpenOutcome::Miss(V2MissReason::InvalidManifest { .. })
        ));
    }
    fs::write(&manifest_path, &orig_manifest).expect("restore manifest");

    // 3. Reordered persistence: head + manifest present, blob missing / zero-byte / truncated / bit-flipped.
    fs::remove_file(&blob_path).expect("remove blob");
    assert!(matches!(
        store.open_snapshot_for(&route).expect("open missing blob"),
        V2OpenOutcome::Miss(V2MissReason::InvalidBlob { .. })
    ));
    let mut flipped = orig_blob.clone();
    flipped[0] ^= 0xff;
    for broken in [&b""[..], &orig_blob[..orig_blob.len() / 2], &flipped[..]] {
        fs::write(&blob_path, broken).expect("corrupt blob");
        assert!(matches!(
            store.open_snapshot_for(&route).expect("open broken blob"),
            V2OpenOutcome::Miss(V2MissReason::InvalidBlob { .. })
        ));
    }
    fs::write(&blob_path, &orig_blob).expect("restore blob");

    // Clean restoration returns a hit again.
    assert!(matches!(
        store.open_snapshot_for(&route).expect("restored open"),
        V2OpenOutcome::Hit(_)
    ));
}

#[test]
fn v2_disposable_blob_publish_rejects_short_or_corrupt_bytes_without_partial_target() {
    let (_dir, store) = make_v2_store();
    let good = b"good-v2-blob-payload";
    let expected = PayloadDigest::compute(good, PayloadEncoding::Text);
    let truncated = &good[..good.len() / 2];

    let err = store
        .publish_blob(&expected, truncated)
        .expect_err("truncated payload must be rejected");
    assert!(matches!(
        err,
        V2StoreError::BlobStore(BlobStoreError::LengthMismatch { .. })
    ));
    let blob_path = store
        .blobs()
        .blob_path(&expected.sha256)
        .expect("blob path");
    assert!(!blob_path.exists());
    assert_eq!(count_files_with_ext(&store.blobs().tmp_dir(), "tmp"), 0);
}

#[cfg(unix)]
#[test]
fn v2_staging_failure_leaves_existing_head_intact_and_no_partial_target() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let route = V2HeadRoute::wasm_build();
    let art1 = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"q4-ro-v1",
        b"q4-ro-payload-v1",
    );
    let manifest1 = build_manifest(&pkg, b"q4-ro-inputs-v1", vec![art1], vec![]);
    let commit1 = store
        .commit_generation_for(&route, &manifest1)
        .expect("commit v1");
    let head_path = store.heads_dir().join(route.file_name());
    let orig_head = fs::read(&head_path).expect("read original head");

    // Publish art2's blob while tmp/ is writable so commit_generation_for genuinely hits the
    // read-only manifest staging boundary instead of failing early on MissingOrCorruptBlob.
    let art2 = make_artifact_v2(
        &store,
        &pkg,
        "src/second.fab",
        hir_profile(),
        b"q4-ro-v2",
        b"q4-ro-payload-v2",
    );
    let manifest2 = build_manifest(&pkg, b"q4-ro-inputs-v2", vec![art2], vec![]);

    // Simulate staging failure deterministically by placing a regular file where tmp/ lives
    // (works even when running as root) and read-only generations/ as a second guard.
    let tmp_dir = store.root().join(TMP_DIR_NAME);
    let tmp_backup = store.root().join("tmp-backup-q4");
    let gens_dir = store.root().join(GENERATIONS_DIR_NAME);
    fs::rename(&tmp_dir, &tmp_backup).expect("move tmp dir aside");
    fs::write(&tmp_dir, b"not-a-directory").expect("block tmp dir with regular file");
    set_mode(&gens_dir, 0o555);

    let blob_result = store.publish_blob_bytes(b"q4-ro-payload-v3", PayloadEncoding::Text);
    let commit2 = store.commit_generation_for(&route, &manifest2);

    restore_tree_writable(store.root());
    fs::remove_file(&tmp_dir).expect("remove blocking tmp file");
    fs::rename(&tmp_backup, &tmp_dir).expect("restore tmp dir");

    assert!(
        blob_result.is_err(),
        "blob publish must fail when tmp/ cannot stage"
    );
    assert!(
        commit2.is_err(),
        "manifest commit must fail when tmp/ cannot stage"
    );
    assert_eq!(fs::read(&head_path).expect("head after failure"), orig_head);
    assert_eq!(count_files_with_ext(&tmp_dir, "tmp"), 0);
    let reopened = store.open_snapshot_for(&route).expect("reopen v1");
    assert!(matches!(
        reopened,
        V2OpenOutcome::Hit(snap) if snap.manifest().generation_id == commit1.generation_id
    ));
}

fn count_files_with_ext(root: &Path, ext: &str) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn v2_status_is_read_only_and_clean_all_sweeps_unexpected_entries_preserving_locks_and_symlinks() {
    let dir = TempDir::new().expect("create temp dir");
    let store = V2Store::for_package(dir.path());

    // Absent store status must not create directories or lockfiles.
    let absent = store.status().expect("absent status");
    assert!(!absent.exists);
    assert_eq!(absent.total_bytes, 0);
    assert_eq!(absent.locks.lifetime, V2LockContentionStatus::Missing);
    assert_eq!(absent.locks.commit, V2LockContentionStatus::Missing);
    assert!(!store.root().exists());

    // Populate a generation, fresh tmp file, and unexpected regular file + nested dir + symlink.
    let pkg = app_package();
    let art = make_artifact_v2(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"seed-s1",
        b"(hir s1 status payload)",
    );
    let manifest = build_manifest(&pkg, b"inputs-s1", vec![art], Vec::new());
    store
        .commit_generation_for(&V2HeadRoute::wasm_build(), &manifest)
        .expect("commit generation");
    let fresh_tmp = store.root().join(TMP_DIR_NAME).join("fresh.tmp");
    fs::create_dir_all(fresh_tmp.parent().expect("tmp parent")).expect("create tmp dir");
    fs::write(&fresh_tmp, b"fresh-temp-bytes").expect("write fresh tmp");
    let unexpected = store.root().join("unexpected-dir").join("junk.bin");
    fs::create_dir_all(unexpected.parent().expect("unexpected parent")).expect("create junk dir");
    fs::write(&unexpected, vec![42u8; 77]).expect("write junk");

    let outside = dir.path().join("outside-keep.txt");
    fs::write(&outside, b"keep-outside").expect("write outside");
    #[cfg(unix)]
    let symlink_path = {
        let link = store.root().join("unexpected-dir").join("link.txt");
        std::os::unix::fs::symlink(&outside, &link).expect("create symlink");
        link
    };

    let status = store.status().expect("populated status");
    assert!(status.exists);
    assert_eq!(status.heads_count, 1);
    assert_eq!(status.heads, vec![V2HeadRoute::wasm_build()]);
    assert_eq!(status.generations_count, 1);
    assert_eq!(status.blobs_count, 1);
    assert_eq!(status.tmp_files_count, 1);
    assert_eq!(status.other_bytes, 77);
    assert_eq!(status.other_entries_count, 1);
    assert_eq!(status.locks.lifetime, V2LockContentionStatus::Available);
    assert_eq!(status.locks.commit, V2LockContentionStatus::Available);
    assert_eq!(
        status.total_bytes,
        status.heads_bytes
            + status.generations_bytes
            + status.blobs_bytes
            + status.outputs_bytes
            + status.wasm_fragments_bytes
            + status.llvm_fragments_bytes
            + status.llvm_thinlto_cache_bytes
            + status.tmp_bytes
            + status.budget_state_bytes
            + status.lock_files_bytes
            + status.other_bytes
    );

    let report = match store.clean_all().expect("clean_all") {
        V2CleanOutcome::Completed(report) => report,
        V2CleanOutcome::Busy => panic!("expected clean_all completion"),
    };
    assert_eq!(report.bytes_after, 0);
    assert!(report.bytes_before >= 77);
    assert_eq!(report.other_removed, 1);
    assert!(!fresh_tmp.exists());
    assert!(!unexpected.exists());
    assert!(store.lifetime_lock_path().is_file());
    assert!(store.commit_lock_path().is_file());
    assert_eq!(fs::read(&outside).expect("read outside"), b"keep-outside");
    #[cfg(unix)]
    assert!(
        fs::symlink_metadata(&symlink_path)
            .expect("lstat symlink")
            .file_type()
            .is_symlink()
    );

    let after = store.status().expect("post-clean status");
    assert_eq!(after.total_bytes, 0);
    assert_eq!(after.heads_count, 0);
    assert_eq!(after.other_entries_count, 0);
}

#[test]
fn reserve_budget_evicts_unreferenced_generation_to_admit_incoming_headroom() {
    let (_dir, store) = make_v2_store();
    let pkg = app_package();
    let route = V2HeadRoute::wasm_build();

    let payload_old = vec![b'a'; 800];
    let art_old = make_artifact_v2(
        &store,
        &pkg,
        "src/old.fab",
        hir_profile(),
        b"old-gen",
        &payload_old,
    );
    let manifest_old = build_manifest(&pkg, b"in-old", vec![art_old], Vec::new());
    let old_gen_id = store
        .commit_generation_for(&route, &manifest_old)
        .expect("commit old")
        .generation_id;

    let art_new = make_artifact_v2(
        &store,
        &pkg,
        "src/new.fab",
        hir_profile(),
        b"new-gen",
        b"tiny",
    );
    let manifest_new = build_manifest(&pkg, b"in-new", vec![art_new], Vec::new());
    store
        .commit_generation_for(&route, &manifest_new)
        .expect("commit new");

    let current_bytes = store.measure_bytes_if_exists().expect("measure");
    let incoming_bytes = 600u64;
    // Budget fits current_bytes on its own, but requires evicting the unreferenced old generation
    // to admit `incoming_bytes`.
    let budget = StorageBudget::new(current_bytes + 200, Duration::ZERO);
    assert!(current_bytes <= budget.max_bytes);
    assert!(current_bytes + incoming_bytes > budget.max_bytes);

    let reservation = store
        .reserve_budget(budget, incoming_bytes, &[route])
        .expect("reserve_budget must evict unreferenced entries to fit incoming_bytes");
    assert_eq!(reservation.reserved_bytes(), incoming_bytes);
    reservation.release();

    assert!(
        !store
            .generation_path(&old_gen_id)
            .expect("gen path")
            .exists(),
        "unreferenced generation manifest should have been evicted to make headroom"
    );
}
