use std::collections::BTreeSet;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use radix::program::ir_cache::{
    ArtifactTier, BlobMissReason, BlobReadOutcome, DerivationKey, EntryMetadata,
    GenerationManifest, GenerationStore, HirInitMode, LogicalModuleId, ModuleArtifactRecord,
    PackageInstanceId, PackageLinkKind, PackageLinkRecord, PayloadDigest, PayloadEncoding,
    PinnedGeneration, ProviderCarriageMode, ReaderPin, Sha256Hex, TierPolicy, TierProfile,
};
use radix_hir_fhir::emitter_package::EmitterPackage;

use super::ir_cache_transport::{
    PACKAGE_MANIFEST_FILE_NAME, PACKAGE_TRANSPORT_VERSION, StagedDeviceSpec, StagedModuleSpec,
    TransportImportSpec, TransportPackageSpec, TransportProviderSpec, TransportStageError,
    stage_pinned_transport_view,
};

const MAIN_DOC: &[u8] = b"+++ sexp hir\n(artifact (header 168) (module \"src/main.fab\"))\n";
const MATH_DOC: &[u8] = b"+++ sexp hir\n(artifact (header 168) (module \"src/util/math.fab\"))\n";
const DEVICE_DOC: &[u8] = b"+++ sexp kir\n(kir (module \"device\"))\n";
const SAMPLE_MANIFEST_TOML: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n";

struct Fixture {
    _root: tempfile::TempDir,
    store: GenerationStore,
    package: PackageInstanceId,
    main_record: ModuleArtifactRecord,
    math_record: ModuleArtifactRecord,
    device_record: ModuleArtifactRecord,
}

fn hir_profile() -> TierProfile {
    TierProfile {
        schema_version: 168,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    }
}

fn kir_profile() -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Kir {
            kir_profile: "logical".to_owned(),
        },
    }
}

fn derivation_for(label: &str) -> DerivationKey {
    let hex = Sha256Hex::of_bytes(label.as_bytes());
    DerivationKey::parse("test.derivation_key", hex.as_str()).unwrap()
}

fn publish_record(
    store: &GenerationStore,
    package: &PackageInstanceId,
    source_path: &str,
    tier: ArtifactTier,
    profile: TierProfile,
    bytes: &[u8],
    derivation_label: &str,
) -> ModuleArtifactRecord {
    let (payload_digest, _) = store
        .publish_blob_bytes(bytes, PayloadEncoding::CompactText)
        .unwrap();
    ModuleArtifactRecord {
        module: LogicalModuleId::new(package.clone(), source_path).unwrap(),
        display_name: None,
        tier,
        profile,
        derivation_key: derivation_for(derivation_label),
        payload_digest,
        metadata_digest: None,
    }
}

fn build_fixture(include_device: bool) -> Fixture {
    let root = tempfile::tempdir().unwrap();
    let store = GenerationStore::new(root.path().join("cache"));
    let package = PackageInstanceId::new("demo", "0.1.0", "root").unwrap();
    let main_record = publish_record(
        &store,
        &package,
        "src/main.fab",
        ArtifactTier::Hir,
        hir_profile(),
        MAIN_DOC,
        "main-v1",
    );
    let math_record = publish_record(
        &store,
        &package,
        "src/util/math.fab",
        ArtifactTier::Hir,
        hir_profile(),
        MATH_DOC,
        "math-v1",
    );
    let device_record = publish_record(
        &store,
        &package,
        "src/main.fab",
        ArtifactTier::Kir,
        kir_profile(),
        DEVICE_DOC,
        "device-v1",
    );

    let mut artifacts = vec![main_record.clone(), math_record.clone()];
    if include_device {
        artifacts.push(device_record.clone());
    }
    let links = vec![PackageLinkRecord {
        from_module: main_record.module.clone(),
        binding: "math".to_owned(),
        target_module: math_record.module.clone(),
        kind: PackageLinkKind::Local,
    }];
    let manifest = GenerationManifest::build(
        package.clone(),
        EntryMetadata {
            entry_module: Some(main_record.module.clone()),
            edition: "2026".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        Sha256Hex::of_bytes(b"inputs-v1"),
        artifacts,
        links,
    )
    .unwrap();
    store.commit_generation(&manifest).unwrap();

    Fixture {
        _root: root,
        store,
        package,
        main_record,
        math_record,
        device_record,
    }
}

fn default_spec(fixture: &Fixture, include_device: bool) -> TransportPackageSpec {
    TransportPackageSpec {
        manifest: Some(SAMPLE_MANIFEST_TOML.to_owned()),
        entry: Some("src/main.fab".to_owned()),
        modules: vec![
            StagedModuleSpec {
                source: "src/main.fab".to_owned(),
                segments: vec!["main".to_owned()],
                document: "module-0.fab".to_owned(),
                artifact: fixture.main_record.clone(),
                imports: vec![TransportImportSpec {
                    binding: "math".to_owned(),
                    source: "src/util/math.fab".to_owned(),
                }],
                providers: vec![TransportProviderSpec {
                    binding: "fs".to_owned(),
                    selective: false,
                    provider: "norma".to_owned(),
                    module: vec!["fs".to_owned()],
                    visibility: "private".to_owned(),
                }],
                module_digest: None,
            },
            StagedModuleSpec {
                source: "src/util/math.fab".to_owned(),
                segments: vec!["util".to_owned(), "math".to_owned()],
                document: "module-1.fab".to_owned(),
                artifact: fixture.math_record.clone(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: None,
            },
        ],
        device: include_device.then(|| StagedDeviceSpec {
            document: "device.fab".to_owned(),
            artifact: fixture.device_record.clone(),
        }),
    }
}

fn open_pinned(store: &GenerationStore) -> PinnedGeneration {
    store
        .open_pinned_generation()
        .unwrap()
        .expect("expected committed generation")
}

fn list_pin_files(store: &GenerationStore) -> Vec<std::path::PathBuf> {
    let pins_dir = store.pins_dir();
    if !pins_dir.exists() {
        return Vec::new();
    }
    fs::read_dir(pins_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect()
}

fn active_pinned_generations(store: &GenerationStore) -> BTreeSet<String> {
    list_pin_files(store)
        .into_iter()
        .map(|path| {
            let text = fs::read_to_string(path).unwrap();
            let pin = ReaderPin::from_canonical_json(&text).unwrap();
            pin.generation_id.as_str().to_owned()
        })
        .collect()
}

fn list_dir_entries(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

#[test]
fn stages_flat_package_view_preserving_manifest_entry_links_and_device() {
    let fixture = build_fixture(true);
    let pinned = open_pinned(&fixture.store);
    let expected_gen = pinned.generation_id().clone();
    let expected_pin = pinned.pin_id().to_owned();
    let spec = default_spec(&fixture, true);

    let view = stage_pinned_transport_view(pinned, &spec).unwrap();
    assert_eq!(view.generation_id(), &expected_gen);
    assert_eq!(view.pin_id(), expected_pin);
    assert_eq!(
        view.manifest_path(),
        view.dir().join(PACKAGE_MANIFEST_FILE_NAME)
    );
    assert_eq!(
        view.bytes_staged(),
        (MAIN_DOC.len() + MATH_DOC.len() + DEVICE_DOC.len()) as u64
    );
    assert_eq!(view.staged_files().len(), 3);

    // Only flat document files and package.json exist inside the private staging directory.
    let expected_entries: BTreeSet<String> = [
        "device.fab".to_owned(),
        "module-0.fab".to_owned(),
        "module-1.fab".to_owned(),
        "package.json".to_owned(),
    ]
    .into_iter()
    .collect();
    assert_eq!(list_dir_entries(view.dir()), expected_entries);

    // Exact verified bytes are written to each flat destination.
    assert_eq!(fs::read(view.dir().join("module-0.fab")).unwrap(), MAIN_DOC);
    assert_eq!(fs::read(view.dir().join("module-1.fab")).unwrap(), MATH_DOC);
    assert_eq!(fs::read(view.dir().join("device.fab")).unwrap(), DEVICE_DOC);

    // package.json preserves version, manifest text, entry, modules, links, providers, and device.
    let manifest_text = fs::read_to_string(view.manifest_path()).unwrap();
    let envelope: EmitterPackage = serde_json::from_str(&manifest_text).unwrap();
    envelope.validate().unwrap();
    assert_eq!(envelope.version, PACKAGE_TRANSPORT_VERSION);
    assert_eq!(envelope.manifest.as_deref(), Some(SAMPLE_MANIFEST_TOML));
    assert_eq!(envelope.entry.as_deref(), Some("src/main.fab"));
    assert_eq!(envelope.device.as_deref(), Some("device.fab"));
    assert_eq!(envelope.modules.len(), 2);
    assert_eq!(envelope.modules[0].source, "src/main.fab");
    assert_eq!(envelope.modules[0].segments, vec!["main"]);
    assert_eq!(envelope.modules[0].document, "module-0.fab");
    assert_eq!(envelope.modules[0].imports.len(), 1);
    assert_eq!(envelope.modules[0].imports[0].binding, "math");
    assert_eq!(envelope.modules[0].imports[0].source, "src/util/math.fab");
    assert_eq!(envelope.modules[0].providers.len(), 1);
    assert_eq!(envelope.modules[0].providers[0].provider, "norma");
    assert_eq!(envelope.modules[1].source, "src/util/math.fab");
    assert_eq!(envelope.modules[1].segments, vec!["util", "math"]);
    assert_eq!(envelope.modules[1].document, "module-1.fab");
    assert!(envelope.modules[1].imports.is_empty());
}

#[test]
fn stages_entryless_library_package_without_device() {
    let root = tempfile::tempdir().unwrap();
    let store = GenerationStore::new(root.path().join("cache"));
    let package = PackageInstanceId::new("libdemo", "0.2.0", "root").unwrap();
    let lib_record = publish_record(
        &store,
        &package,
        "src/lib.fab",
        ArtifactTier::Hir,
        hir_profile(),
        MATH_DOC,
        "lib-v1",
    );
    let manifest = GenerationManifest::build(
        package,
        EntryMetadata {
            entry_module: None,
            edition: "2026".to_owned(),
            package_kind: Some("lib".to_owned()),
        },
        Sha256Hex::of_bytes(b"lib-inputs"),
        vec![lib_record.clone()],
        Vec::new(),
    )
    .unwrap();
    store.commit_generation(&manifest).unwrap();

    let spec = TransportPackageSpec {
        manifest: Some("[package]\nname = \"libdemo\"\n[build]\nkind = \"lib\"\n".to_owned()),
        entry: None,
        modules: vec![StagedModuleSpec {
            source: "src/lib.fab".to_owned(),
            segments: vec!["lib".to_owned()],
            document: "module-0.fab".to_owned(),
            artifact: lib_record,
            imports: Vec::new(),
            providers: Vec::new(),
            module_digest: None,
        }],
        device: None,
    };

    let view = stage_pinned_transport_view(open_pinned(&store), &spec).unwrap();
    let manifest_text = fs::read_to_string(view.manifest_path()).unwrap();
    let envelope: EmitterPackage = serde_json::from_str(&manifest_text).unwrap();
    envelope.validate().unwrap();
    assert!(envelope.entry.is_none());
    assert!(envelope.device.is_none());
    assert_eq!(envelope.modules.len(), 1);
    assert_eq!(view.staged_files().len(), 1);
}

#[test]
fn mutating_staged_inputs_cannot_alter_shared_blobs_or_concurrent_reader() {
    let fixture = build_fixture(false);
    let spec = default_spec(&fixture, false);

    let view_a = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();
    let view_b = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();

    assert_ne!(view_a.dir(), view_b.dir());
    assert_ne!(view_a.pin_id(), view_b.pin_id());

    // Confirm staged documents are independent regular files, never symlinks or hard links.
    let main_blob_path = fixture
        .store
        .blobs()
        .blob_path(&fixture.main_record.payload_digest.sha256)
        .unwrap();
    let staged_main_a = view_a.dir().join("module-0.fab");
    let staged_main_b = view_b.dir().join("module-0.fab");
    let meta_a = fs::symlink_metadata(&staged_main_a).unwrap();
    let meta_b = fs::symlink_metadata(&staged_main_b).unwrap();
    assert!(meta_a.file_type().is_file() && !meta_a.file_type().is_symlink());
    assert!(meta_b.file_type().is_file() && !meta_b.file_type().is_symlink());

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let blob_meta = fs::symlink_metadata(&main_blob_path).unwrap();
        assert_ne!(meta_a.ino(), blob_meta.ino());
        assert_ne!(meta_b.ino(), blob_meta.ino());
        assert_ne!(meta_a.ino(), meta_b.ino());
        assert_eq!(meta_a.nlink(), 1);
        assert_eq!(meta_b.nlink(), 1);
    }

    // Rogue plugin truncates module-0.fab, overwrites module-1.fab, and corrupts package.json.
    let original_manifest_b = fs::read_to_string(view_b.manifest_path()).unwrap();
    fs::write(&staged_main_a, b"").unwrap();
    fs::write(view_a.dir().join("module-1.fab"), b"CORRUPTED").unwrap();
    fs::write(view_a.manifest_path(), b"{not-json").unwrap();

    // Shared cache blobs retain exact verified bytes and SHA-256 digests.
    assert_eq!(
        fixture
            .store
            .blobs()
            .read_verified(&fixture.main_record.payload_digest)
            .unwrap(),
        BlobReadOutcome::Hit(MAIN_DOC.to_vec())
    );
    assert_eq!(
        fixture
            .store
            .blobs()
            .read_verified(&fixture.math_record.payload_digest)
            .unwrap(),
        BlobReadOutcome::Hit(MATH_DOC.to_vec())
    );
    assert_eq!(fs::read(&main_blob_path).unwrap(), MAIN_DOC);

    // Simultaneous second reader is completely unaffected.
    assert_eq!(fs::read(&staged_main_b).unwrap(), MAIN_DOC);
    assert_eq!(
        fs::read(view_b.dir().join("module-1.fab")).unwrap(),
        MATH_DOC
    );
    assert_eq!(
        fs::read_to_string(view_b.manifest_path()).unwrap(),
        original_manifest_b
    );

    // A third reader opened after tampering still sees verified original payloads.
    drop(view_a);
    let view_c = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();
    assert_eq!(
        fs::read(view_c.dir().join("module-0.fab")).unwrap(),
        MAIN_DOC
    );
    assert_eq!(
        fs::read(view_c.dir().join("module-1.fab")).unwrap(),
        MATH_DOC
    );
}

#[test]
fn generation_remains_pinned_until_view_drops_on_exit_error_or_unwind() {
    let fixture = build_fixture(false);
    let spec = default_spec(&fixture, false);

    // Normal plugin lifecycle.
    let view = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();
    let dir = view.dir().to_path_buf();
    let pin_path = view.pin_path().to_path_buf();
    let gen_id = view.generation_id().as_str().to_owned();

    assert!(dir.exists());
    assert!(pin_path.exists());
    assert!(active_pinned_generations(&fixture.store).contains(&gen_id));

    let pin_record =
        ReaderPin::from_canonical_json(&fs::read_to_string(&pin_path).unwrap()).unwrap();
    assert_eq!(pin_record.generation_id.as_str(), gen_id);
    assert!(
        pin_record
            .blob_digests
            .contains(&fixture.main_record.payload_digest.sha256)
    );
    assert!(
        pin_record
            .blob_digests
            .contains(&fixture.math_record.payload_digest.sha256)
    );

    drop(view);
    assert!(!dir.exists());
    assert!(!pin_path.exists());
    assert!(active_pinned_generations(&fixture.store).is_empty());

    // Early error return simulating plugin failure.
    let mut err_paths = None;
    let plugin_result: Result<(), &str> = (|| {
        let failing_view = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();
        err_paths = Some((
            failing_view.dir().to_path_buf(),
            failing_view.pin_path().to_path_buf(),
        ));
        assert!(failing_view.pin_path().exists());
        Err("simulated plugin exit 1")
    })();
    assert_eq!(plugin_result, Err("simulated plugin exit 1"));
    let (err_dir, err_pin) = err_paths.unwrap();
    assert!(!err_dir.exists());
    assert!(!err_pin.exists());
    assert!(list_pin_files(&fixture.store).is_empty());

    // Unwinding panic inside plugin execution scope.
    let mut unwind_dir = None;
    let mut unwind_pin = None;
    let unwind_result = catch_unwind(AssertUnwindSafe(|| {
        let panic_view = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap();
        unwind_dir = Some(panic_view.dir().to_path_buf());
        unwind_pin = Some(panic_view.pin_path().to_path_buf());
        assert!(panic_view.pin_path().exists());
        panic!("simulated unwind");
    }));
    assert!(unwind_result.is_err());
    assert!(!unwind_dir.unwrap().exists());
    assert!(!unwind_pin.unwrap().exists());
    assert!(list_pin_files(&fixture.store).is_empty());
}

#[test]
fn rejects_escaping_nested_reserved_and_unsafe_document_names() {
    let fixture = build_fixture(false);
    let bad_names = [
        "",
        ".",
        "..",
        "../module-0.fab",
        "a/../b.fab",
        "a..b.fab",
        "/module-0.fab",
        "/tmp/module-0.fab",
        "sub/module-0.fab",
        "sub\\module-0.fab",
        "C:module-0.fab",
        "module:0.fab",
        "module-0\0.fab",
        "module\n0.fab",
    ];

    for bad_name in bad_names {
        let mut spec = default_spec(&fixture, false);
        spec.modules[0].document = bad_name.to_owned();
        let err = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap_err();
        assert!(
            matches!(err, TransportStageError::InvalidDocumentName { .. }),
            "expected InvalidDocumentName for `{bad_name:?}`, got {err:?}"
        );
        assert!(list_pin_files(&fixture.store).is_empty());
    }

    for reserved in ["package.json", "PACKAGE.JSON", "Package.Json"] {
        let mut spec = default_spec(&fixture, false);
        spec.modules[0].document = reserved.to_owned();
        let err = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap_err();
        assert!(
            matches!(err, TransportStageError::ReservedDocumentName { .. }),
            "expected ReservedDocumentName for `{reserved}`, got {err:?}"
        );
        assert!(list_pin_files(&fixture.store).is_empty());
    }
}

#[test]
fn rejects_invalid_source_paths_and_duplicates_and_releases_pin() {
    let fixture = build_fixture(true);

    // Invalid source path.
    for bad_source in [
        "",
        "../escape.fab",
        "/abs/main.fab",
        "src\\main.fab",
        "src//main.fab",
        "src/./main.fab",
        "src/main.fab/",
        "src/a\0b.fab",
        "src:main.fab",
    ] {
        let mut spec = default_spec(&fixture, false);
        spec.modules[0].source = bad_source.to_owned();
        spec.entry = Some(bad_source.to_owned());
        let err = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap_err();
        assert!(
            matches!(
                err,
                TransportStageError::InvalidSourcePath { .. }
                    | TransportStageError::EntryMismatch { .. }
            ),
            "unexpected error for bad source `{bad_source:?}`: {err:?}"
        );
        assert!(list_pin_files(&fixture.store).is_empty());
    }

    // Exact duplicate destination document name.
    let mut dup_doc = default_spec(&fixture, false);
    dup_doc.modules[1].document = "module-0.fab".to_owned();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_doc).unwrap_err(),
        TransportStageError::DuplicateDocument { .. }
    ));

    // ASCII case-insensitive duplicate destination document name.
    let mut dup_doc_case = default_spec(&fixture, false);
    dup_doc_case.modules[1].document = "Module-0.FAB".to_owned();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_doc_case).unwrap_err(),
        TransportStageError::DuplicateDocument { .. }
    ));

    // Device document colliding with module document.
    let mut dup_device = default_spec(&fixture, true);
    dup_device.device.as_mut().unwrap().document = "module-1.fab".to_owned();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_device).unwrap_err(),
        TransportStageError::DuplicateDocument { .. }
    ));

    // Duplicate source identity.
    let mut dup_source = default_spec(&fixture, false);
    dup_source.modules[1].source = "src/main.fab".to_owned();
    dup_source.modules[1].artifact = fixture.main_record.clone();
    dup_source.modules[1].segments = vec!["other".to_owned()];
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_source).unwrap_err(),
        TransportStageError::DuplicateSource { .. }
    ));

    // Duplicate module segments.
    let mut dup_segments = default_spec(&fixture, false);
    dup_segments.modules[1].segments = vec!["main".to_owned()];
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_segments).unwrap_err(),
        TransportStageError::DuplicateModuleSegments { .. }
    ));

    // Duplicate local import binding.
    let mut dup_binding = default_spec(&fixture, false);
    dup_binding.modules[0].imports.push(TransportImportSpec {
        binding: "math".to_owned(),
        source: "src/util/math.fab".to_owned(),
    });
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dup_binding).unwrap_err(),
        TransportStageError::DuplicateImportBinding { .. }
    ));

    // Unknown local import target.
    let mut unknown_target = default_spec(&fixture, false);
    unknown_target.modules[0].imports[0].source = "src/missing.fab".to_owned();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &unknown_target).unwrap_err(),
        TransportStageError::UnknownImportTarget { .. }
    ));

    // Entry mismatch against pinned manifest.
    let mut wrong_entry = default_spec(&fixture, false);
    wrong_entry.entry = Some("src/util/math.fab".to_owned());
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &wrong_entry).unwrap_err(),
        TransportStageError::EntryMismatch { .. }
    ));

    // Missing local link relative to pinned manifest.
    let mut dropped_link = default_spec(&fixture, false);
    dropped_link.modules[0].imports.clear();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &dropped_link).unwrap_err(),
        TransportStageError::LinkMismatch { .. }
    ));

    // Source/artifact mismatch.
    let mut source_artifact_mismatch = default_spec(&fixture, false);
    source_artifact_mismatch.modules[0].artifact = fixture.math_record.clone();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &source_artifact_mismatch)
            .unwrap_err(),
        TransportStageError::SourceArtifactMismatch { .. }
    ));

    // Foreign artifact not present in pinned generation manifest.
    let mut foreign_artifact = default_spec(&fixture, false);
    foreign_artifact.modules[1].artifact.payload_digest =
        PayloadDigest::compute(b"other", PayloadEncoding::CompactText);
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &foreign_artifact).unwrap_err(),
        TransportStageError::ArtifactNotInGeneration { .. }
    ));

    // Invalid provider visibility.
    let mut bad_provider = default_spec(&fixture, false);
    bad_provider.modules[0].providers[0].visibility = "internal".to_owned();
    assert!(matches!(
        stage_pinned_transport_view(open_pinned(&fixture.store), &bad_provider).unwrap_err(),
        TransportStageError::InvalidProviderRecord { .. }
    ));

    assert!(list_pin_files(&fixture.store).is_empty());
}

#[test]
fn detects_corrupt_truncated_and_missing_blobs_and_releases_pin() {
    // Digest mismatch (same length, flipped byte).
    let fixture = build_fixture(false);
    let spec = default_spec(&fixture, false);
    let math_blob = fixture
        .store
        .blobs()
        .blob_path(&fixture.math_record.payload_digest.sha256)
        .unwrap();
    let pinned = open_pinned(&fixture.store);
    let pin_path = pinned.pin_path().to_path_buf();
    let mut corrupted = MATH_DOC.to_vec();
    corrupted[0] ^= 0xFF;
    fs::write(&math_blob, &corrupted).unwrap();
    let err = stage_pinned_transport_view(pinned, &spec).unwrap_err();
    assert!(matches!(
        err,
        TransportStageError::MissingOrCorruptBlob {
            reason: BlobMissReason::DigestMismatch { .. },
            ..
        }
    ));
    assert!(!pin_path.exists());
    assert!(list_pin_files(&fixture.store).is_empty());

    // Length mismatch (truncated blob).
    let pinned = {
        fs::write(&math_blob, MATH_DOC).unwrap();
        open_pinned(&fixture.store)
    };
    let pin_path = pinned.pin_path().to_path_buf();
    fs::write(&math_blob, &MATH_DOC[..4]).unwrap();
    let err = stage_pinned_transport_view(pinned, &spec).unwrap_err();
    assert!(matches!(
        err,
        TransportStageError::MissingOrCorruptBlob {
            reason: BlobMissReason::LengthMismatch { .. },
            ..
        }
    ));
    assert!(!pin_path.exists());
    assert!(list_pin_files(&fixture.store).is_empty());

    // Missing blob (renamed away instead of removed).
    let pinned = {
        fs::write(&math_blob, MATH_DOC).unwrap();
        open_pinned(&fixture.store)
    };
    let pin_path = pinned.pin_path().to_path_buf();
    let moved = math_blob.with_extension("blob.moved");
    fs::rename(&math_blob, &moved).unwrap();
    let err = stage_pinned_transport_view(pinned, &spec).unwrap_err();
    assert!(matches!(
        err,
        TransportStageError::MissingOrCorruptBlob {
            reason: BlobMissReason::Missing,
            ..
        }
    ));
    assert!(!pin_path.exists());
    assert!(list_pin_files(&fixture.store).is_empty());
}

#[test]
fn concurrent_views_pin_distinct_generations_across_head_advance() {
    let fixture = build_fixture(false);
    let spec_v1 = default_spec(&fixture, false);
    let view_v1 = stage_pinned_transport_view(open_pinned(&fixture.store), &spec_v1).unwrap();
    let gen_v1 = view_v1.generation_id().as_str().to_owned();

    // Commit generation 2 with updated main module bytes.
    let main_doc_v2 = b"+++ sexp hir\n(artifact (header 168) (module \"src/main.fab\") (rev 2))\n";
    let main_v2 = publish_record(
        &fixture.store,
        &fixture.package,
        "src/main.fab",
        ArtifactTier::Hir,
        hir_profile(),
        main_doc_v2,
        "main-v2",
    );
    let manifest_v2 = GenerationManifest::build(
        fixture.package.clone(),
        EntryMetadata {
            entry_module: Some(main_v2.module.clone()),
            edition: "2026".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        Sha256Hex::of_bytes(b"inputs-v2"),
        vec![main_v2.clone(), fixture.math_record.clone()],
        vec![PackageLinkRecord {
            from_module: main_v2.module.clone(),
            binding: "math".to_owned(),
            target_module: fixture.math_record.module.clone(),
            kind: PackageLinkKind::Local,
        }],
    )
    .unwrap();
    fixture.store.commit_generation(&manifest_v2).unwrap();

    let mut spec_v2 = default_spec(&fixture, false);
    spec_v2.modules[0].artifact = main_v2;
    let view_v2 = stage_pinned_transport_view(open_pinned(&fixture.store), &spec_v2).unwrap();
    let gen_v2 = view_v2.generation_id().as_str().to_owned();

    assert_ne!(gen_v1, gen_v2);
    assert_eq!(
        fs::read(view_v1.dir().join("module-0.fab")).unwrap(),
        MAIN_DOC
    );
    assert_eq!(
        fs::read(view_v2.dir().join("module-0.fab")).unwrap(),
        main_doc_v2
    );

    let pinned_set = active_pinned_generations(&fixture.store);
    assert!(pinned_set.contains(&gen_v1));
    assert!(pinned_set.contains(&gen_v2));

    drop(view_v1);
    let pinned_after_v1_drop = active_pinned_generations(&fixture.store);
    assert!(!pinned_after_v1_drop.contains(&gen_v1));
    assert!(pinned_after_v1_drop.contains(&gen_v2));

    drop(view_v2);
    assert!(active_pinned_generations(&fixture.store).is_empty());
}

#[test]
fn stage_rejects_module_payload_with_wasm_binary_magic() {
    let fixture = build_fixture(false);
    let wasm_bytes = b"\0asm\x01\x00\x00\x00";
    let main_record = publish_record(
        &fixture.store,
        &fixture.package,
        "src/main.fab",
        ArtifactTier::Hir,
        hir_profile(),
        wasm_bytes,
        "wasm-magic",
    );
    let manifest = GenerationManifest::build(
        fixture.package.clone(),
        EntryMetadata {
            entry_module: Some(main_record.module.clone()),
            edition: "2026".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        Sha256Hex::of_bytes(b"inputs"),
        vec![main_record.clone()],
        Vec::new(),
    )
    .unwrap();
    fixture.store.commit_generation(&manifest).unwrap();

    let spec = TransportPackageSpec {
        manifest: None,
        entry: Some("src/main.fab".to_owned()),
        modules: vec![StagedModuleSpec {
            source: "src/main.fab".to_owned(),
            segments: vec!["main".to_owned()],
            document: "module-0.fab".to_owned(),
            artifact: main_record,
            imports: Vec::new(),
            providers: Vec::new(),
            module_digest: None,
        }],
        device: None,
    };

    let err = stage_pinned_transport_view(open_pinned(&fixture.store), &spec).unwrap_err();
    assert!(
        matches!(err, TransportStageError::ForbiddenPayload { .. }),
        "expected ForbiddenPayload, got: {err:?}"
    );
    assert!(active_pinned_generations(&fixture.store).is_empty());
}

#[test]
fn module_digest_is_omitted_when_none_emitted_when_valid_and_rejected_when_invalid() {
    let fixture = build_fixture(false);

    let spec_legacy = default_spec(&fixture, false);
    let view_legacy =
        stage_pinned_transport_view(open_pinned(&fixture.store), &spec_legacy).unwrap();
    let legacy_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(view_legacy.manifest_path()).unwrap()).unwrap();
    for module in legacy_json["modules"].as_array().unwrap() {
        assert!(
            module.get("module_digest").is_none(),
            "legacy envelope must omit module_digest key"
        );
    }

    let valid_digest = Sha256Hex::of_bytes(b"module-0-reuse-key")
        .as_str()
        .to_owned();
    let mut spec_with_digest = default_spec(&fixture, false);
    spec_with_digest.modules[0].module_digest = Some(valid_digest.clone());
    let view_with_digest =
        stage_pinned_transport_view(open_pinned(&fixture.store), &spec_with_digest).unwrap();
    let manifest_text = fs::read_to_string(view_with_digest.manifest_path()).unwrap();
    let envelope: EmitterPackage = serde_json::from_str(&manifest_text).unwrap();
    envelope.validate().unwrap();
    assert_eq!(
        envelope.modules[0].module_digest.as_deref(),
        Some(valid_digest.as_str())
    );
    assert_eq!(envelope.modules[1].module_digest, None);
    let raw_json: serde_json::Value = serde_json::from_str(&manifest_text).unwrap();
    assert_eq!(
        raw_json["modules"][0]["module_digest"].as_str(),
        Some(valid_digest.as_str())
    );
    assert!(raw_json["modules"][1].get("module_digest").is_none());

    for bad in [
        "",
        "not-hex",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    ] {
        let mut spec_bad = default_spec(&fixture, false);
        spec_bad.modules[0].module_digest = Some(bad.to_owned());
        let err = stage_pinned_transport_view(open_pinned(&fixture.store), &spec_bad).unwrap_err();
        assert!(
            matches!(err, TransportStageError::InvalidManifestEnvelope { .. }),
            "expected InvalidManifestEnvelope for `{bad}`, got {err:?}"
        );
    }
}
