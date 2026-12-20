use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime};

use tempfile::TempDir;

use super::{
    HeadPointerV2, LIFETIME_LOCK_FILE_NAME, STORE_V2_RELATIVE_ROOT, STORE_V2_SCHEMA_VERSION,
    V2CleanOutcome, V2GcOutcome, V2LockContentionStatus, V2MissReason, V2OpenOutcome,
    V2SnapshotOutcome, V2Store, V2StoreError, classify_lock_error, clean_legacy_v1_store,
    inspect_legacy_v1_store,
};
use crate::ir_cache::{
    BlobReadOutcome, COMMIT_LOCK_FILE_NAME, CommitOutcome, DerivationKey, EntryMetadata,
    GenerationManifest, GenerationStore, HeadPointer, HirInitMode, LogicalModuleId,
    MergeConflictPolicy, ModuleArtifactRecord, PINS_DIR_NAME, PackageInstanceId, PackageLinkRecord,
    PayloadEncoding, ProviderCarriageMode, STORE_RELATIVE_ROOT, STORE_SCHEMA_VERSION, Sha256Hex,
    StorageBudget, StoreContractError, TierPolicy, TierProfile,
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
            range_guard_i64_edges: false,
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
