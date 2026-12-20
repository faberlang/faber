use std::collections::BTreeSet;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use tempfile::TempDir;

use super::{
    COMMIT_LOCK_FILE_NAME, CommitOutcome, GENERATIONS_DIR_NAME, GenerationMissReason,
    GenerationOpenOutcome, GenerationStore, GenerationStoreError, HEAD_FILE_NAME, HeadPointer,
    MergeConflictPolicy, PINS_DIR_NAME, ReaderPin,
};
use crate::ir_cache::{
    ArtifactTier, BlobReadOutcome, DerivationKey, EntryMetadata, GenerationId, GenerationManifest,
    HirInitMode, LogicalModuleId, ModuleArtifactRecord, PackageInstanceId, PackageLinkKind,
    PackageLinkRecord, PayloadDigest, PayloadEncoding, ProviderCarriageMode, STORE_SCHEMA_VERSION,
    Sha256Hex, StoreContractError, TMP_DIR_NAME, TierPolicy, TierProfile,
};

fn make_store() -> (TempDir, GenerationStore) {
    let dir = TempDir::new().expect("create temp dir");
    let store = GenerationStore::new(dir.path().join("target/faber/ir/v1"));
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

fn air_profile() -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Air {
            transform_profile: "canonical".to_owned(),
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
    profile: TierProfile,
    derivation_seed: &[u8],
    payload: &[u8],
    encoding: PayloadEncoding,
) -> ModuleArtifactRecord {
    let module = LogicalModuleId::new(package.clone(), source_path).expect("module");
    let (payload_digest, _) = store
        .publish_blob_bytes(payload, encoding)
        .expect("publish artifact blob");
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

fn dir_entry_names(dir: &std::path::Path) -> Vec<String> {
    if !dir.exists() {
        return Vec::new();
    }
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn empty_store_reports_clean_miss_without_creating_directories() {
    let (_dir, store) = make_store();

    assert!(!store.root().exists());
    assert_eq!(store.read_head().expect("read empty head"), None);
    let outcome = store
        .open_pinned_generation_outcome()
        .expect("open empty store");
    assert!(matches!(
        outcome,
        GenerationOpenOutcome::Miss(GenerationMissReason::NoHead)
    ));
    assert!(
        store
            .open_pinned_generation()
            .expect("open empty option")
            .is_none()
    );
    assert!(!store.root().exists());
}

#[test]
fn commit_pin_read_and_idempotency_round_trip() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    let hir_bytes = b"(hir (module main v1))";
    let mir_bytes = b"(mir (module main v1))";
    let hir = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"main-hir-v1",
        hir_bytes,
        PayloadEncoding::Text,
    );
    let mir = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        mir_profile(),
        b"main-mir-v1",
        mir_bytes,
        PayloadEncoding::CompactText,
    );
    let manifest = build_manifest(
        &pkg,
        b"pkg-inputs-v1",
        vec![hir.clone(), mir.clone()],
        Vec::new(),
    );

    let first = store
        .commit_generation(&manifest)
        .expect("commit generation");
    assert_eq!(first.sequence, 1);
    assert_eq!(first.generation_id, manifest.generation_id);
    assert_eq!(first.outcome, CommitOutcome::Committed);
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
    assert!(dir_entry_names(&store.root().join(TMP_DIR_NAME)).is_empty());

    // Committing the exact same generation again is an idempotent no-op.
    let second = store
        .commit_generation(&manifest)
        .expect("recommit same generation");
    assert_eq!(second.sequence, 1);
    assert_eq!(second.generation_id, manifest.generation_id);
    assert_eq!(second.outcome, CommitOutcome::Unchanged);

    // Open a pinned snapshot and verify pin file contents match the contract.
    let pinned = store
        .open_pinned_generation()
        .expect("open pinned")
        .expect("expected generation");
    assert_eq!(pinned.sequence(), 1);
    assert_eq!(pinned.generation_id(), &manifest.generation_id);
    assert_eq!(pinned.manifest(), &manifest);
    assert!(pinned.pin_path().is_file());

    let pin_json = fs::read_to_string(pinned.pin_path()).expect("read pin file");
    let pin = ReaderPin::from_canonical_json(&pin_json).expect("decode pin file");
    assert_eq!(pin.schema_version, STORE_SCHEMA_VERSION);
    assert_eq!(pin.pin_id, pinned.pin_id());
    assert_eq!(pin.generation_id, manifest.generation_id);
    assert_eq!(pin.pid, std::process::id());
    let expected_digests: BTreeSet<Sha256Hex> = [
        hir.payload_digest.sha256.clone(),
        mir.payload_digest.sha256.clone(),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        pin.blob_digests.into_iter().collect::<BTreeSet<_>>(),
        expected_digests
    );

    assert_eq!(
        pinned.read_artifact(&hir).expect("read hir"),
        BlobReadOutcome::Hit(hir_bytes.to_vec())
    );
    assert_eq!(
        pinned.read_artifact(&mir).expect("read mir"),
        BlobReadOutcome::Hit(mir_bytes.to_vec())
    );

    // Foreign artifact records are rejected by `read_artifact`.
    let foreign = make_artifact(
        &store,
        &pkg,
        "src/other.fab",
        hir_profile(),
        b"foreign",
        b"(hir foreign)",
        PayloadEncoding::Text,
    );
    assert!(matches!(
        pinned.read_artifact(&foreign),
        Err(GenerationStoreError::ArtifactNotInGeneration { .. })
    ));

    let pin_path = pinned.pin_path().to_path_buf();
    drop(pinned);
    assert!(!pin_path.exists(), "pin file must be removed on drop");
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
}

#[test]
fn concurrent_disjoint_tier_updates_preserve_both_products() {
    for round in 0..8 {
        let (_dir, store) = make_store();
        let pkg = app_package();
        let inputs_seed = format!("disjoint-inputs-round-{round}");

        let hir = make_artifact(
            &store,
            &pkg,
            "src/main.fab",
            hir_profile(),
            format!("hir-round-{round}").as_bytes(),
            format!("(hir round {round})").as_bytes(),
            PayloadEncoding::Text,
        );
        let mir = make_artifact(
            &store,
            &pkg,
            "src/main.fab",
            mir_profile(),
            format!("mir-round-{round}").as_bytes(),
            format!("(mir round {round})").as_bytes(),
            PayloadEncoding::CompactText,
        );
        let air = make_artifact(
            &store,
            &pkg,
            "src/util.fab",
            air_profile(),
            format!("air-round-{round}").as_bytes(),
            format!("(air round {round})").as_bytes(),
            PayloadEncoding::Bfab,
        );

        let util_mod = LogicalModuleId::new(pkg.clone(), "src/util.fab").expect("util");
        let main_mod = LogicalModuleId::new(pkg.clone(), "src/main.fab").expect("main");
        let link = PackageLinkRecord {
            from_module: main_mod,
            binding: "util".to_owned(),
            target_module: util_mod,
            kind: PackageLinkKind::Local,
        };

        let m_hir = build_manifest(&pkg, inputs_seed.as_bytes(), vec![hir.clone()], Vec::new());
        let m_mir = build_manifest(&pkg, inputs_seed.as_bytes(), vec![mir.clone()], Vec::new());
        let m_air = build_manifest(
            &pkg,
            inputs_seed.as_bytes(),
            vec![air.clone()],
            vec![link.clone()],
        );

        let barrier = Arc::new(Barrier::new(3));
        let writers = [(m_hir, "hir"), (m_mir, "mir"), (m_air, "air")];
        let handles: Vec<_> = writers
            .into_iter()
            .map(|(manifest, _label)| {
                let store = store.clone();
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    store.update_generation(&manifest, MergeConflictPolicy::FailOnConflict)
                })
            })
            .collect();

        for handle in handles {
            handle
                .join()
                .expect("writer thread panicked")
                .expect("disjoint update succeeds");
        }

        let pinned = store
            .open_pinned_generation()
            .expect("open final merged generation")
            .expect("final generation present");
        assert_eq!(pinned.manifest().artifacts.len(), 3);
        assert!(pinned.manifest().artifacts.contains(&hir));
        assert!(pinned.manifest().artifacts.contains(&mir));
        assert!(pinned.manifest().artifacts.contains(&air));
        assert_eq!(pinned.manifest().links, vec![link]);
        assert_eq!(
            pinned.read_artifact(&hir).expect("read merged hir"),
            BlobReadOutcome::Hit(format!("(hir round {round})").into_bytes())
        );
        assert_eq!(
            pinned.read_artifact(&mir).expect("read merged mir"),
            BlobReadOutcome::Hit(format!("(mir round {round})").into_bytes())
        );
        assert_eq!(
            pinned.read_artifact(&air).expect("read merged air"),
            BlobReadOutcome::Hit(format!("(air round {round})").into_bytes())
        );
        drop(pinned);
        assert!(dir_entry_names(&store.pins_dir()).is_empty());
        assert!(dir_entry_names(&store.root().join(TMP_DIR_NAME)).is_empty());
    }
}

#[test]
fn conflicting_concurrent_revisions_never_expose_mixed_generations() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    let a_main = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"rev-a-main",
        b"REV-A-MAIN",
        PayloadEncoding::Text,
    );
    let a_util = make_artifact(
        &store,
        &pkg,
        "src/util.fab",
        hir_profile(),
        b"rev-a-util",
        b"REV-A-UTIL",
        PayloadEncoding::Text,
    );
    let b_main = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"rev-b-main",
        b"REV-B-MAIN",
        PayloadEncoding::Text,
    );
    let b_util = make_artifact(
        &store,
        &pkg,
        "src/util.fab",
        hir_profile(),
        b"rev-b-util",
        b"REV-B-UTIL",
        PayloadEncoding::Text,
    );

    let gen_a = build_manifest(&pkg, b"inputs-rev-a", vec![a_main, a_util], Vec::new());
    let gen_b = build_manifest(&pkg, b"inputs-rev-b", vec![b_main, b_util], Vec::new());

    let done = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(4));

    let writer_a = {
        let store = store.clone();
        let gen_a = gen_a.clone();
        let barrier = Arc::clone(&barrier);
        thread::spawn(move || {
            barrier.wait();
            for _ in 0..40 {
                store.commit_generation(&gen_a).expect("commit gen A");
            }
        })
    };
    let writer_b = {
        let store = store.clone();
        let gen_b = gen_b.clone();
        let barrier = Arc::clone(&barrier);
        thread::spawn(move || {
            barrier.wait();
            for _ in 0..40 {
                store.commit_generation(&gen_b).expect("commit gen B");
            }
        })
    };

    let readers: Vec<_> = (0..2)
        .map(|_| {
            let store = store.clone();
            let gen_a = gen_a.clone();
            let gen_b = gen_b.clone();
            let done = Arc::clone(&done);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                let mut seen_a = 0_u64;
                let mut seen_b = 0_u64;
                while !done.load(Ordering::Acquire) {
                    if let Some(pinned) = store.open_pinned_generation().expect("open during race")
                    {
                        let id = pinned.generation_id().clone();
                        let expected_tag: &[u8] = if id == gen_a.generation_id {
                            seen_a += 1;
                            b"REV-A-"
                        } else if id == gen_b.generation_id {
                            seen_b += 1;
                            b"REV-B-"
                        } else {
                            panic!("reader observed unexpected generation id: {id}");
                        };
                        for artifact in &pinned.manifest().artifacts {
                            let bytes = pinned
                                .read_artifact(artifact)
                                .expect("read artifact")
                                .into_option()
                                .expect("blob must be present and verified");
                            assert!(
                                bytes.starts_with(expected_tag),
                                "reader observed mixed generation bytes"
                            );
                        }
                    }
                }
                (seen_a, seen_b)
            })
        })
        .collect();

    writer_a.join().expect("writer A panicked");
    writer_b.join().expect("writer B panicked");
    done.store(true, Ordering::Release);

    let mut total_reads = 0_u64;
    for reader in readers {
        let (a, b) = reader.join().expect("reader panicked");
        total_reads += a + b;
    }
    assert!(total_reads > 0, "readers must have observed snapshots");

    let final_pinned = store
        .open_pinned_generation()
        .expect("open final head")
        .expect("final head exists");
    assert!(
        final_pinned.generation_id() == &gen_a.generation_id
            || final_pinned.generation_id() == &gen_b.generation_id
    );
    drop(final_pinned);
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
}

#[test]
fn writer_interrupted_before_head_update_never_exposes_partial_state() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    // Case 1: No prior head; writer publishes blobs + partial temp manifest/head + unreferenced
    // manifest file, then crashes before updating `head.json`.
    let orphan_artifact = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"orphan-v1",
        b"(hir orphan)",
        PayloadEncoding::Text,
    );
    let orphan_manifest = build_manifest(&pkg, b"orphan-inputs", vec![orphan_artifact], Vec::new());

    let tmp_dir = store.root().join(TMP_DIR_NAME);
    fs::create_dir_all(&tmp_dir).expect("create tmp");
    fs::write(tmp_dir.join("gen-stage-999-0.tmp"), b"{truncated").expect("write stray gen tmp");
    fs::write(tmp_dir.join("head-stage-999-0.tmp"), b"{truncated").expect("write stray head tmp");

    let generations_dir = store.generations_dir();
    fs::create_dir_all(&generations_dir).expect("create generations");
    fs::write(
        store
            .generation_path(&orphan_manifest.generation_id)
            .expect("orphan path"),
        orphan_manifest
            .to_canonical_json()
            .expect("orphan json")
            .as_bytes(),
    )
    .expect("write unreferenced manifest");

    assert!(
        store
            .open_pinned_generation()
            .expect("open with only orphan")
            .is_none()
    );

    // Case 2: Valid Gen 1 is live; writer publishes Gen 2 blobs + manifest but dies before
    // updating `head.json`. Readers still observe complete Gen 1.
    let g1_art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"g1",
        b"(hir gen-1)",
        PayloadEncoding::Text,
    );
    let gen_1 = build_manifest(&pkg, b"inputs-g1", vec![g1_art.clone()], Vec::new());
    let c1 = store.commit_generation(&gen_1).expect("commit gen 1");
    assert_eq!(c1.sequence, 1);

    let g2_art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"g2",
        b"(hir gen-2)",
        PayloadEncoding::Text,
    );
    let gen_2 = build_manifest(&pkg, b"inputs-g2", vec![g2_art], Vec::new());
    fs::write(
        store
            .generation_path(&gen_2.generation_id)
            .expect("gen 2 path"),
        gen_2.to_canonical_json().expect("gen 2 json").as_bytes(),
    )
    .expect("write unreferenced gen 2 manifest");

    let pinned = store
        .open_pinned_generation()
        .expect("open after interrupted gen 2")
        .expect("gen 1 must remain readable");
    assert_eq!(pinned.generation_id(), &gen_1.generation_id);
    assert_eq!(pinned.sequence(), 1);
    assert_eq!(
        pinned.read_artifact(&g1_art).expect("read gen 1 blob"),
        BlobReadOutcome::Hit(b"(hir gen-1)".to_vec())
    );
}

#[test]
fn pinned_reader_survives_newer_commit_and_cleans_pin_on_drop_and_unwind() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    let g1_art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"g1",
        b"(hir generation-one)",
        PayloadEncoding::Text,
    );
    let gen_1 = build_manifest(&pkg, b"inputs-g1", vec![g1_art.clone()], Vec::new());
    let c1 = store.commit_generation(&gen_1).expect("commit gen 1");
    assert_eq!(c1.sequence, 1);

    // Reader 1 pins Gen 1.
    let reader_1 = store
        .open_pinned_generation()
        .expect("open reader 1")
        .expect("gen 1 pinned");
    let pin_1_path = reader_1.pin_path().to_path_buf();
    assert!(pin_1_path.is_file());

    // Writer commits Gen 2 while Reader 1 holds its pin on Gen 1.
    let g2_art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"g2",
        b"(hir generation-two)",
        PayloadEncoding::Text,
    );
    let gen_2 = build_manifest(&pkg, b"inputs-g2", vec![g2_art.clone()], Vec::new());
    let c2 = store.commit_generation(&gen_2).expect("commit gen 2");
    assert_eq!(c2.sequence, 2);
    assert_eq!(c2.outcome, CommitOutcome::Committed);

    // Reader 1 still sees Gen 1 completely undisturbed.
    assert_eq!(reader_1.generation_id(), &gen_1.generation_id);
    assert_eq!(reader_1.sequence(), 1);
    assert_eq!(
        reader_1.read_artifact(&g1_art).expect("read gen 1"),
        BlobReadOutcome::Hit(b"(hir generation-one)".to_vec())
    );
    assert!(pin_1_path.is_file());

    // Reader 2 opened after commit sees complete Gen 2 alongside Reader 1's pin.
    let reader_2 = store
        .open_pinned_generation()
        .expect("open reader 2")
        .expect("gen 2 pinned");
    let pin_2_path = reader_2.pin_path().to_path_buf();
    assert_ne!(pin_1_path, pin_2_path);
    assert_eq!(reader_2.generation_id(), &gen_2.generation_id);
    assert_eq!(reader_2.sequence(), 2);
    assert_eq!(
        reader_2.read_artifact(&g2_art).expect("read gen 2"),
        BlobReadOutcome::Hit(b"(hir generation-two)".to_vec())
    );
    assert_eq!(dir_entry_names(&store.pins_dir()).len(), 2);

    // Normal drop removes Reader 1's pin without affecting Reader 2.
    drop(reader_1);
    assert!(!pin_1_path.exists());
    assert!(pin_2_path.is_file());

    // Unwind drop also removes Reader 2's pin cleanly.
    let unwind = catch_unwind(AssertUnwindSafe(move || {
        let _held = reader_2;
        panic!("simulated reader failure");
    }));
    assert!(unwind.is_err());
    assert!(!pin_2_path.exists());
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
}

#[test]
fn commit_rejects_missing_corrupt_blobs_and_tampered_generation_id() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    let missing_digest = PayloadDigest::compute(b"never-published", PayloadEncoding::Text);
    let missing_art = ModuleArtifactRecord {
        module: LogicalModuleId::new(pkg.clone(), "src/main.fab").expect("main"),
        display_name: None,
        tier: ArtifactTier::Hir,
        profile: hir_profile(),
        derivation_key: DerivationKey::parse("k", "a".repeat(64)).expect("key"),
        payload_digest: missing_digest.clone(),
        metadata_digest: None,
    };
    let manifest = build_manifest(&pkg, b"inputs", vec![missing_art], Vec::new());
    assert!(matches!(
        store.commit_generation(&manifest),
        Err(GenerationStoreError::MissingOrCorruptBlob { digest, .. }) if digest == missing_digest
    ));
    assert!(!store.head_path().exists());

    // Tampered generation_id is rejected before touching disk.
    let valid_art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"ok",
        b"(hir ok)",
        PayloadEncoding::Text,
    );
    let mut tampered = build_manifest(&pkg, b"inputs", vec![valid_art], Vec::new());
    tampered.generation_id = GenerationId::parse("generation_id", "0".repeat(64)).expect("fake id");
    assert!(matches!(
        store.commit_generation(&tampered),
        Err(GenerationStoreError::InvalidContract(
            StoreContractError::InvalidManifest { .. }
        ))
    ));
    assert!(!store.head_path().exists());
}

#[test]
fn corrupt_manifest_head_or_blob_returns_safe_miss_and_releases_pin() {
    let (_dir, store) = make_store();
    let pkg = app_package();
    let art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"v1",
        b"(hir intact payload)",
        PayloadEncoding::Text,
    );
    let manifest = build_manifest(&pkg, b"inputs", vec![art.clone()], Vec::new());
    store.commit_generation(&manifest).expect("commit");

    // 1. Corrupt blob referenced by manifest -> miss + no leftover pin file.
    let blob_path = store
        .blobs()
        .blob_path(&art.payload_digest.sha256)
        .expect("blob path");
    let original_blob = fs::read(&blob_path).expect("read blob");
    fs::write(&blob_path, b"corrupt").expect("corrupt blob");
    let outcome = store
        .open_pinned_generation_outcome()
        .expect("open corrupt blob");
    assert!(matches!(
        outcome,
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidBlob { .. })
    ));
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
    fs::write(&blob_path, original_blob).expect("restore blob");

    // 2. Corrupt generation manifest JSON -> miss + no leftover pin file.
    let manifest_path = store
        .generation_path(&manifest.generation_id)
        .expect("manifest path");
    let original_manifest = fs::read(&manifest_path).expect("read manifest");
    fs::write(&manifest_path, b"{\"schema_version\":2}").expect("unsupported manifest");
    let outcome = store
        .open_pinned_generation_outcome()
        .expect("open unsupported manifest");
    assert!(matches!(
        outcome,
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidManifest { .. })
    ));
    assert!(dir_entry_names(&store.pins_dir()).is_empty());
    fs::write(&manifest_path, original_manifest).expect("restore manifest");

    // 3. Corrupt head.json -> miss + `read_head` reports error.
    let original_head = fs::read(store.head_path()).expect("read head");
    fs::write(store.head_path(), b"{\"schema_version\":99}").expect("unsupported head");
    let outcome = store
        .open_pinned_generation_outcome()
        .expect("open unsupported head");
    assert!(matches!(
        outcome,
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidHead { .. })
    ));
    assert!(matches!(
        store.read_head(),
        Err(GenerationStoreError::InvalidContract(_))
    ));
    fs::write(store.head_path(), original_head).expect("restore head");

    // 4. Restored store opens cleanly again.
    let restored = store
        .open_pinned_generation()
        .expect("open restored")
        .expect("restored present");
    assert_eq!(restored.generation_id(), &manifest.generation_id);
}

#[test]
fn update_generation_respects_conflict_policies_and_heals_corrupt_head() {
    let (_dir, store) = make_store();
    let pkg = app_package();

    let v1 = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"v1",
        b"(hir v1)",
        PayloadEncoding::Text,
    );
    let v2 = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"v2",
        b"(hir v2)",
        PayloadEncoding::Text,
    );
    let mir = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        mir_profile(),
        b"mir",
        b"(mir v1)",
        PayloadEncoding::CompactText,
    );

    let m_v1 = build_manifest(&pkg, b"shared-inputs", vec![v1.clone()], Vec::new());
    let m_v2_and_mir = build_manifest(
        &pkg,
        b"shared-inputs",
        vec![v2.clone(), mir.clone()],
        Vec::new(),
    );

    store.commit_generation(&m_v1).expect("commit v1");

    // FailOnConflict rejects disagreeing slot.
    assert!(matches!(
        store.update_generation(&m_v2_and_mir, MergeConflictPolicy::FailOnConflict),
        Err(GenerationStoreError::MergeConflict { .. })
    ));

    // KeepExisting preserves v1 while adding disjoint mir.
    let kept = store
        .update_generation(&m_v2_and_mir, MergeConflictPolicy::KeepExisting)
        .expect("keep existing");
    assert_eq!(kept.outcome, CommitOutcome::Merged);
    assert_eq!(kept.sequence, 2);
    let pinned_kept = store
        .open_pinned_generation()
        .expect("open kept")
        .expect("kept present");
    assert!(pinned_kept.manifest().artifacts.contains(&v1));
    assert!(pinned_kept.manifest().artifacts.contains(&mir));
    assert!(!pinned_kept.manifest().artifacts.contains(&v2));
    drop(pinned_kept);

    // PreferIncoming replaces v1 with v2 while keeping mir.
    let replaced = store
        .update_generation(&m_v2_and_mir, MergeConflictPolicy::PreferIncoming)
        .expect("prefer incoming");
    assert_eq!(replaced.sequence, 3);
    assert_eq!(replaced.generation_id, m_v2_and_mir.generation_id);

    // Corrupt head.json heals cleanly on update_generation.
    fs::write(store.head_path(), b"{broken").expect("corrupt head");
    let healed = store
        .update_generation(&m_v1, MergeConflictPolicy::FailOnConflict)
        .expect("heal corrupt head");
    assert_eq!(healed.sequence, 1);
    assert_eq!(healed.generation_id, m_v1.generation_id);
    assert_eq!(
        store
            .read_head()
            .expect("read healed head")
            .expect("healed head present"),
        HeadPointer {
            schema_version: STORE_SCHEMA_VERSION,
            sequence: 1,
            generation_id: m_v1.generation_id,
        }
    );
}

#[cfg(unix)]
#[test]
fn symlinks_on_store_directories_head_and_lockfile_are_refused() {
    use std::os::unix::fs::symlink;

    let (temp, store) = make_store();
    let pkg = app_package();
    let art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"s",
        b"(hir s)",
        PayloadEncoding::Text,
    );
    let manifest = build_manifest(&pkg, b"inputs", vec![art], Vec::new());

    let outside_dir = temp.path().join("outside_dir");
    fs::create_dir_all(&outside_dir).expect("outside dir");
    let outside_file = temp.path().join("outside_file");
    fs::write(&outside_file, b"{}").expect("outside file");

    // 1. Symlink at `generations/`.
    symlink(&outside_dir, store.generations_dir()).expect("symlink generations");
    assert!(matches!(
        store.commit_generation(&manifest),
        Err(GenerationStoreError::UnsafePath { .. })
    ));
    fs::remove_file(store.generations_dir()).expect("remove generations symlink");

    // 2. Symlink at `pins/`.
    symlink(&outside_dir, store.pins_dir()).expect("symlink pins");
    assert!(matches!(
        store.commit_generation(&manifest),
        Err(GenerationStoreError::UnsafePath { .. })
    ));
    fs::remove_file(store.pins_dir()).expect("remove pins symlink");

    // 3. Symlink at `head.json`.
    let head_path = store.root().join(HEAD_FILE_NAME);
    symlink(&outside_file, &head_path).expect("symlink head");
    assert!(matches!(
        store.commit_generation(&manifest),
        Err(GenerationStoreError::UnsafePath { .. })
    ));
    assert!(matches!(
        store.open_pinned_generation_outcome(),
        Ok(GenerationOpenOutcome::Miss(
            GenerationMissReason::UnsafePath { .. }
        ))
    ));
    fs::remove_file(&head_path).expect("remove head symlink");

    // 4. Symlink at `commit.lock` (on a fresh store where `commit.lock` does not exist yet).
    let (_temp_lock, lock_store) = make_store();
    let lock_art = make_artifact(
        &lock_store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"s",
        b"(hir s)",
        PayloadEncoding::Text,
    );
    let lock_manifest = build_manifest(&pkg, b"inputs", vec![lock_art], Vec::new());
    let lock_path = lock_store.root().join(COMMIT_LOCK_FILE_NAME);
    symlink(&outside_file, &lock_path).expect("symlink lockfile");
    assert!(matches!(
        lock_store.commit_generation(&lock_manifest),
        Err(GenerationStoreError::UnsafePath { .. })
    ));
    fs::remove_file(&lock_path).expect("remove lockfile symlink");

    // 5. Symlink at `generations/<id>.json`.
    let (_temp_gen, gen_store) = make_store();
    let gen_art = make_artifact(
        &gen_store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"s",
        b"(hir s)",
        PayloadEncoding::Text,
    );
    let gen_manifest = build_manifest(&pkg, b"inputs", vec![gen_art], Vec::new());
    fs::create_dir_all(gen_store.generations_dir()).expect("create generations dir");
    let gen_path = gen_store
        .generation_path(&gen_manifest.generation_id)
        .expect("gen path");
    symlink(&outside_file, &gen_path).expect("symlink generation manifest");
    assert!(matches!(
        gen_store.commit_generation(&gen_manifest),
        Err(GenerationStoreError::UnsafePath { .. })
    ));
    fs::remove_file(&gen_path).expect("remove generation symlink");

    // 6. After removing symlinks, commit and read succeed cleanly.
    store.commit_generation(&manifest).expect("clean commit");
    assert!(
        store
            .generations_dir()
            .join(format!("{}.json", manifest.generation_id))
            .is_file()
    );
    assert!(dir_entry_names(&store.root().join(GENERATIONS_DIR_NAME)).len() == 1);
    assert!(dir_entry_names(&store.root().join(PINS_DIR_NAME)).is_empty());
}

#[test]
fn open_pinned_generation_metadata_defers_blob_verification_until_read() {
    let (_dir, store) = make_store();
    let pkg = app_package();
    let art = make_artifact(
        &store,
        &pkg,
        "src/main.fab",
        hir_profile(),
        b"deferred",
        b"(hir deferred verification payload)",
        PayloadEncoding::Text,
    );
    let manifest = build_manifest(&pkg, b"inputs", vec![art.clone()], Vec::new());
    store.commit_generation(&manifest).expect("commit");

    // Corrupt the blob on disk.
    let blob_path = store
        .blobs()
        .blob_path(&art.payload_digest.sha256)
        .expect("blob path");
    fs::write(&blob_path, b"corrupted").expect("corrupt blob");

    // Full open still fails closed immediately.
    assert!(matches!(
        store.open_pinned_generation_outcome().expect("full open"),
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidBlob { .. })
    ));

    // Metadata open succeeds and holds a pin, while `read_artifact` still fails closed.
    let pinned = store
        .open_pinned_generation_metadata()
        .expect("metadata open")
        .expect("pinned metadata");
    assert!(pinned.pin_path().is_file());
    assert!(matches!(
        pinned.read_artifact(&art).expect("read corrupt"),
        BlobReadOutcome::Miss(_)
    ));
    let pin_path = pinned.pin_path().to_path_buf();
    drop(pinned);
    assert!(!pin_path.exists());
}
