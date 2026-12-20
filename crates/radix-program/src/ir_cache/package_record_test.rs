use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use radix_hir_fhir::emitter_package::EmitterPackage;
use tempfile::TempDir;

use super::{
    ADMISSION_RECORD_DISPLAY_NAME, ADMISSION_RECORD_SOURCE_PATH, LoadedPackageRecord,
    PACKAGE_JSON_VERSION, PACKAGE_RECORD_SCHEMA_VERSION, PackageManifestMetadata,
    PackageRecordMissReason, PersistedPackageAdmissionRecord, PersistedProviderBinding,
    PreflightAdmissionFacts, PublishPackageError, ValidatedModuleDocument,
    ValidatedPackagePublishInput, load_diagnostic_replay_record, load_validated_package,
    load_validated_package_metadata, publish_validated_package,
    publish_validated_package_with_diagnostic_replay,
};
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::{
    ArtifactTier, BlobPublishOutcome, CommandMode, CommitOutcome, DerivationKey,
    DiagnosticCapPolicy, DiagnosticPolicyScopeMode, DiagnosticReplayPolicy, DiagnosticReplayRecord,
    DiagnosticStage, EffectivePolicyFingerprint, EntryMetadata, GenerationManifest,
    GenerationMissReason, GenerationOpenOutcome, GenerationStore, HirInitMode, ImportBindingKind,
    InputCaptureContext, LogicalModuleId, ModeAndLintPolicy, ModuleDiagnosticState,
    NegotiatedCapabilities, NormaIdentity, ObservedImport, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PackageInputFingerprint, PackageInstanceId, PackageLinkKind, PackageLinkRecord,
    PackageRouteKind, PayloadDigest, PayloadEncoding, ProducerIdentity, ProviderCarriageMode,
    ProviderFailureState, ReaderPackFingerprint, ReaderPin, RecordedDeprecationState,
    ReplayedDiagnosticFact, Sha256Hex, SourcePolicyInputs, StoreContractError, TargetPolicyInputs,
    TierLoweringPolicy, TierPolicy, TierProfile, TierSchemaSpec, WASM_TARGET_NAME,
    WholePackageBuildOutcome, WholePackageMissReason, WholePackageReuseRequest,
};
use crate::library::LibraryResolver;

const MAIN_DOC: &[u8] = b"+++ sexp hir\n(hir-unit (name main))\n";
const UTIL_DOC: &[u8] = b"+++ sexp hir\n(hir-unit (name util))\n";
const UTIL_DOC_V2: &[u8] = b"+++ sexp hir\n(hir-unit (name util-v2))\n";

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("wasm_app", "0.1.0", "root").expect("valid package id")
}

fn norma_lib_package() -> PackageInstanceId {
    PackageInstanceId::new("std_math", "1.0.0", "builtin").expect("valid library package id")
}

fn default_norma() -> NormaIdentity {
    NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("valid norma identity")
}

fn write_file(path: &Path, contents: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn make_package_dir() -> (TempDir, PathBuf, PathBuf) {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    let cache_root = dir.path().join("cache");
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"wasm_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write_file(
        &root.join("src/main.fab"),
        b"importa ex \"./util\" util\nmain {}\n",
    );
    write_file(
        &root.join("src/util.fab"),
        b"functio alpha() -> numerus { redde 1 }\n",
    );
    (dir, root, cache_root)
}

fn baseline_request(supports_rational: bool) -> WholePackageReuseRequest {
    WholePackageReuseRequest {
        cache_enabled: true,
        target: WASM_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        package_mode: true,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        capabilities: NegotiatedCapabilities {
            protocol_version: 1,
            target: WASM_TARGET_NAME.to_owned(),
            requested_tiers: vec![TierSchemaSpec::new(ArtifactTier::Hir, 161)],
            compact_encoding: true,
            reduced_providers: true,
            package_files_v1: true,
            supports_rational,
            host_float_widen: false,
            plugin_compatibility: Some("faber-emit-wasm@0.4.0".to_owned()),
            extra_facts: BTreeMap::new(),
        },
    }
}

fn baseline_policy() -> EffectivePolicyFingerprint {
    EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "1.34.0".to_owned(),
            build_identity: Some("git:0123456789abcdef".to_owned()),
            features: BTreeSet::from(["hir-fhir".to_owned()]),
        },
        reader: ReaderPackFingerprint {
            locale_name: "en".to_owned(),
            rows_digest: Sha256Hex::of_bytes(b"en-rows-v1"),
            explicit_selection: false,
            identity_library_member_surfaces: false,
        },
        source: SourcePolicyInputs {
            edition: "balbus".to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
        },
        mode: ModeAndLintPolicy {
            command_mode: CommandMode::Build,
            is_test_section: false,
            self_test_import: None,
            deny_warnings: false,
            deny_deprecated: false,
            rules: Vec::new(),
            cap: DiagnosticCapPolicy::None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            lint_annotation_bindings: BTreeMap::new(),
        },
        embedded_inputs: BTreeMap::new(),
        tier_lowering: TierLoweringPolicy {
            profile: TierProfile {
                schema_version: 161,
                provider_carriage: ProviderCarriageMode::OmitCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"hir-wire-161"),
            omit_mir_edge_guard: false,
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            no_fuse: false,
            preserve_imported_param_access_markers: false,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "default".to_owned(),
            device_mode: "explicit".to_owned(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: WASM_TARGET_NAME.to_owned(),
            target_explicit: true,
            plugin_compatibility: Some("faber-emit-wasm@0.4.0".to_owned()),
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    }
}

fn capture_ctx<'a>(
    pkg: &'a PackageInstanceId,
    spec: &'a PackageSpec,
    resolver: &'a LibraryResolver,
    imports: &'a [ObservedImport],
) -> InputCaptureContext<'a> {
    InputCaptureContext {
        package: pkg,
        spec,
        library_resolver: resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: imports,
    }
}

struct Fixture {
    _dir: TempDir,
    root: PathBuf,
    store: GenerationStore,
    spec: PackageSpec,
    pkg: PackageInstanceId,
    resolver: LibraryResolver,
    imports: Vec<ObservedImport>,
    request: WholePackageReuseRequest,
    policy: EffectivePolicyFingerprint,
    initial_input: PackageInputFingerprint,
}

impl Fixture {
    fn new(supports_rational: bool) -> Self {
        let (dir, root, cache_root) = make_package_dir();
        let store = GenerationStore::new(cache_root);
        let spec = discover_package(&root).expect("discover package");
        let pkg = app_package();
        let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
        let imports = vec![ObservedImport {
            from_file: spec.entry.clone(),
            specifier: "./util".to_owned(),
            alias: "util".to_owned(),
            import_kind: ImportBindingKind::Named,
        }];
        let request = baseline_request(supports_rational);
        let policy = baseline_policy();
        let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
        let initial_input = PackageInputFingerprint::capture(&ctx).expect("capture input");
        Self {
            _dir: dir,
            root,
            store,
            spec,
            pkg,
            resolver,
            imports,
            request,
            policy,
            initial_input,
        }
    }

    fn ctx(&self) -> InputCaptureContext<'_> {
        capture_ctx(&self.pkg, &self.spec, &self.resolver, &self.imports)
    }

    fn publish_input(
        &self,
        main_bytes: &[u8],
        util_bytes: &[u8],
        rational_checked: bool,
    ) -> ValidatedPackagePublishInput {
        let profile = self.policy.tier_lowering.profile.clone();
        let main_digest = PayloadDigest::compute(main_bytes, PayloadEncoding::CompactText);
        let util_digest = PayloadDigest::compute(util_bytes, PayloadEncoding::CompactText);
        let mut emitted_module_digests = BTreeMap::new();
        emitted_module_digests.insert("src/main.fab".to_owned(), main_digest);
        emitted_module_digests.insert("src/util.fab".to_owned(), util_digest);

        let main_id = LogicalModuleId::new(self.pkg.clone(), "src/main.fab").expect("main id");
        let util_id = LogicalModuleId::new(self.pkg.clone(), "src/util.fab").expect("util id");
        let lib_id =
            LogicalModuleId::new(norma_lib_package(), "src/trig.fab").expect("library module id");

        let manifest_toml =
            fs::read_to_string(self.root.join("faber.toml")).expect("read faber.toml");

        ValidatedPackagePublishInput {
            package_name: "wasm_app".to_owned(),
            package_kind: Some("bin".to_owned()),
            manifest_toml: Some(manifest_toml),
            entry: Some("src/main.fab".to_owned()),
            modules: vec![
                ValidatedModuleDocument {
                    source_path: "src/util.fab".to_owned(),
                    segments: vec!["util".to_owned()],
                    document_name: "module-1.fab".to_owned(),
                    bytes: util_bytes.to_vec(),
                    encoding: PayloadEncoding::CompactText,
                    profile: profile.clone(),
                    providers: Vec::new(),
                    transport_reuse: None,
                    frontend_skip: None,
                    comptime_reads: None,
                },
                ValidatedModuleDocument {
                    source_path: "src/main.fab".to_owned(),
                    segments: vec!["main".to_owned()],
                    document_name: "module-0.fab".to_owned(),
                    bytes: main_bytes.to_vec(),
                    encoding: PayloadEncoding::CompactText,
                    profile,
                    providers: vec![PersistedProviderBinding {
                        binding: "trig".to_owned(),
                        selective: false,
                        provider: "std_math".to_owned(),
                        module: vec!["trig".to_owned()],
                        visibility: "private".to_owned(),
                    }],
                    transport_reuse: None,
                    frontend_skip: None,
                    comptime_reads: None,
                },
            ],
            links: vec![
                PackageLinkRecord {
                    from_module: main_id.clone(),
                    binding: "trig".to_owned(),
                    target_module: lib_id,
                    kind: PackageLinkKind::Library,
                },
                PackageLinkRecord {
                    from_module: main_id,
                    binding: "util".to_owned(),
                    target_module: util_id,
                    kind: PackageLinkKind::Local,
                },
            ],
            admission: PreflightAdmissionFacts {
                warning_free: true,
                error_count: 0,
                warning_count: 0,
                hir_validated: true,
                rational_checked,
                rational_supported: self.request.capabilities.supports_rational,
                target_admission_passed: true,
                output_collision_checked: true,
                emitted_module_digests,
            },
            frontend_skip_library_facts: None,
        }
    }

    fn load_current(&self) -> LoadedPackageRecord {
        let pinned = self
            .store
            .open_pinned_generation()
            .expect("open pinned")
            .expect("generation present");
        load_validated_package(&pinned).expect("load validated package")
    }
}

fn commit_custom_admission_record(
    store: &GenerationStore,
    base_record: &PersistedPackageAdmissionRecord,
    raw_bytes: &[u8],
    override_metadata_digest: Option<Sha256Hex>,
) -> crate::ir_cache::GenerationId {
    let admission_blob_digest = PayloadDigest::compute(raw_bytes, PayloadEncoding::CompactText);
    store
        .publish_blob(&admission_blob_digest, raw_bytes)
        .expect("publish tampered admission blob");
    let derivation_key = DerivationKey::parse(
        "derivation_key",
        base_record.exact_key.derivation_digest.as_str(),
    )
    .expect("derivation key");
    let meta_digest = override_metadata_digest.unwrap_or_else(|| base_record.record_digest.clone());
    let mut artifacts: Vec<_> = base_record
        .manifest_metadata
        .modules
        .iter()
        .map(|entry| {
            let mut artifact = entry.artifact.clone();
            artifact.metadata_digest = Some(meta_digest.clone());
            artifact
        })
        .collect();
    let meta_pkg = PackageInstanceId::new(
        base_record.exact_key.package.name.clone(),
        base_record.exact_key.package.version.clone(),
        format!(
            "faber-ir-cache-meta:admission-record:{}",
            base_record.exact_key.package.source_id
        ),
    )
    .expect("meta package id");
    artifacts.push(crate::ir_cache::ModuleArtifactRecord {
        module: LogicalModuleId::new(meta_pkg, ADMISSION_RECORD_SOURCE_PATH)
            .expect("admission module id"),
        display_name: Some(ADMISSION_RECORD_DISPLAY_NAME.to_owned()),
        tier: ArtifactTier::Iface,
        profile: TierProfile {
            schema_version: PACKAGE_RECORD_SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::NotApplicable,
            policy: TierPolicy::Iface {
                include_locale_metadata: false,
            },
        },
        derivation_key,
        payload_digest: admission_blob_digest,
        metadata_digest: Some(meta_digest),
    });
    let entry_module = base_record
        .manifest_metadata
        .entry
        .as_deref()
        .map(|source| {
            LogicalModuleId::new(base_record.exact_key.package.clone(), source).expect("entry id")
        });
    let manifest = GenerationManifest::build(
        base_record.exact_key.package.clone(),
        EntryMetadata {
            entry_module,
            edition: base_record.policy.edition.clone(),
            package_kind: base_record.manifest_metadata.package_kind.clone(),
        },
        base_record.exact_key.derivation_digest.clone(),
        artifacts,
        base_record.manifest_metadata.links.clone(),
    )
    .expect("build manifest");
    store
        .commit_generation(&manifest)
        .expect("commit generation")
        .generation_id
}

#[test]
fn publish_and_load_round_trips_exact_documents_metadata_and_admission_facts() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    let published = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("publish validated package");

    assert_eq!(published.commit.sequence, 1);
    assert_eq!(published.commit.outcome, CommitOutcome::Committed);
    assert_eq!(published.module_blob_stats.published, 2);
    assert_eq!(published.module_blob_stats.already_present, 0);
    assert_eq!(published.module_blob_stats.replaced_corrupt, 0);
    assert!(matches!(
        published.admission_blob_outcome,
        BlobPublishOutcome::Published { .. }
    ));

    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open pinned")
        .expect("pinned generation");

    // ReaderPin must protect both module blobs AND the admission record blob.
    let pin_text = fs::read_to_string(pinned.pin_path()).expect("read reader pin");
    let pin = ReaderPin::from_canonical_json(&pin_text).expect("parse reader pin");
    assert!(
        pin.blob_digests
            .contains(&published.admission_blob_digest.sha256)
    );
    assert_eq!(pin.blob_digests.len(), 3);

    let loaded = load_validated_package(&pinned).expect("load validated package");
    assert_eq!(loaded.generation_id, published.commit.generation_id);
    assert_eq!(loaded.sequence, 1);
    assert_eq!(
        loaded.admission_record.record_digest,
        published.record_digest
    );
    assert_eq!(
        loaded.admission_record_digest,
        published.admission_blob_digest
    );
    assert_eq!(loaded.module_bytes("src/main.fab"), Some(MAIN_DOC));
    assert_eq!(loaded.module_bytes("src/util.fab"), Some(UTIL_DOC));
    assert_eq!(loaded.document_bytes("module-0.fab"), Some(MAIN_DOC));
    assert_eq!(loaded.document_bytes("module-1.fab"), Some(UTIL_DOC));
    assert_eq!(
        loaded.admission_record.input_fingerprint,
        fixture.initial_input
    );
    assert_eq!(
        loaded.admission_record.policy.digest,
        loaded.admission_record.exact_key.policy_digest
    );
    assert!(loaded.admission_record.admission.warning_free);
    assert!(loaded.admission_record.admission.hir_validated);
    assert!(loaded.admission_record.admission.rational_checked);
    assert!(!loaded.admission_record.admission.rational_supported);
    assert!(loaded.admission_record.admission.target_admission_passed);
    assert!(loaded.admission_record.admission.output_collision_checked);
    assert_eq!(loaded.admission_record.manifest_metadata.links.len(), 2);

    // Reconstructed package.json validates cleanly against EmitterPackage contract.
    let package_json = loaded.render_package_json().expect("render package.json");
    let envelope: EmitterPackage =
        serde_json::from_str(&package_json).expect("decode EmitterPackage");
    envelope.validate().expect("valid EmitterPackage");
    assert_eq!(envelope.version, PACKAGE_JSON_VERSION);
    assert_eq!(envelope.entry.as_deref(), Some("src/main.fab"));
    assert_eq!(envelope.modules.len(), 2);
    assert!(envelope.device.is_none());
}

#[test]
fn repeated_cold_writes_deduplicate_identical_blobs() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    let first = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("first publish");
    assert_eq!(first.module_blob_stats.published, 2);
    assert_eq!(first.module_blob_stats.already_present, 0);
    assert!(matches!(
        first.admission_blob_outcome,
        BlobPublishOutcome::Published { .. }
    ));

    let second = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("second identical publish");
    assert_eq!(second.module_blob_stats.published, 0);
    assert_eq!(second.module_blob_stats.already_present, 2);
    assert_eq!(second.module_blob_stats.replaced_corrupt, 0);
    assert!(matches!(
        second.admission_blob_outcome,
        BlobPublishOutcome::AlreadyPresent { .. }
    ));
    assert_eq!(second.commit.outcome, CommitOutcome::Unchanged);
    assert_eq!(second.commit.sequence, 1);
    assert_eq!(second.commit.generation_id, first.commit.generation_id);

    // Partial update: only util.fab bytes change -> 1 Published, 1 AlreadyPresent.
    let updated_input = fixture.publish_input(MAIN_DOC, UTIL_DOC_V2, true);
    let third = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &updated_input,
    )
    .expect("partial update publish");
    assert_eq!(third.module_blob_stats.published, 1);
    assert_eq!(third.module_blob_stats.already_present, 1);
    assert!(matches!(
        third.admission_blob_outcome,
        BlobPublishOutcome::Published { .. }
    ));
    assert_eq!(third.commit.outcome, CommitOutcome::Committed);
    assert_eq!(third.commit.sequence, 2);
}

#[test]
fn input_drift_before_commit_refuses_publish_and_preserves_prior_generation() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    let first = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("initial good publish");

    // Mutate source file on disk after initial_input capture.
    write_file(
        &fixture.root.join("src/util.fab"),
        b"functio alpha() -> numerus { redde 2 }\n",
    );

    let err = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &fixture.publish_input(MAIN_DOC, UTIL_DOC_V2, true),
    )
    .expect_err("drift must refuse publish");

    match err {
        PublishPackageError::EligibilityRefused(reasons) => {
            assert!(
                reasons.iter().any(|reason| matches!(
                    reason,
                    WholePackageMissReason::InputDriftDuringPreparation(_)
                )),
                "expected InputDriftDuringPreparation, got {reasons:?}"
            );
        }
        other => panic!("expected EligibilityRefused, got {other:?}"),
    }

    let preserved = fixture.load_current();
    assert_eq!(preserved.generation_id, first.commit.generation_id);
    assert_eq!(preserved.sequence, 1);
    assert_eq!(preserved.module_bytes("src/util.fab"), Some(UTIL_DOC));
}

#[test]
fn warnings_errors_untracked_reads_and_policy_drift_preserve_prior_generation() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();

    let first = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &WholePackageBuildOutcome::clean(),
        &input,
    )
    .expect("initial good publish");

    let warning_outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 1,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &warning_outcome,
            &input,
        ),
        Err(PublishPackageError::EligibilityRefused(_))
    ));

    let error_outcome = WholePackageBuildOutcome {
        error_count: 1,
        warning_count: 0,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &error_outcome,
            &input,
        ),
        Err(PublishPackageError::EligibilityRefused(_))
    ));

    let untracked_outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 0,
        untracked_reads_observed: true,
        untracked_reads_detail: Some("read outside tracked package roots".to_owned()),
    };
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &untracked_outcome,
            &input,
        ),
        Err(PublishPackageError::EligibilityRefused(_))
    ));

    let mut drifted_policy = fixture.policy.clone();
    drifted_policy.producer.build_identity = Some("git:fedcba9876543210".to_owned());
    let err = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &drifted_policy,
        &WholePackageBuildOutcome::clean(),
        &input,
    )
    .expect_err("policy drift must refuse publish");
    assert!(matches!(
        err,
        PublishPackageError::EligibilityRefused(ref reasons)
            if reasons.iter().any(|r| matches!(r, WholePackageMissReason::PolicyDriftDuringPreparation { .. }))
    ));

    let preserved = fixture.load_current();
    assert_eq!(preserved.generation_id, first.commit.generation_id);
    assert_eq!(preserved.sequence, 1);
}

#[test]
fn incomplete_admission_facts_refuse_publish_and_preserve_prior_generation() {
    let fixture = Fixture::new(false);
    let good_input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    let first = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &good_input,
    )
    .expect("initial good publish");

    let mut cases: Vec<(&str, ValidatedPackagePublishInput)> = Vec::new();
    let mut no_hir = good_input.clone();
    no_hir.admission.hir_validated = false;
    cases.push(("hir_validated=false", no_hir));

    let mut no_target = good_input.clone();
    no_target.admission.target_admission_passed = false;
    cases.push(("target_admission_passed=false", no_target));

    let mut no_collision = good_input.clone();
    no_collision.admission.output_collision_checked = false;
    cases.push(("output_collision_checked=false", no_collision));

    let mut no_rational_check = good_input.clone();
    no_rational_check.admission.rational_checked = false;
    cases.push(("rational_checked=false when unsupported", no_rational_check));

    let mut not_warning_free = good_input.clone();
    not_warning_free.admission.warning_free = false;
    cases.push(("warning_free=false", not_warning_free));

    let mut missing_module_digest = good_input.clone();
    missing_module_digest
        .admission
        .emitted_module_digests
        .remove("src/util.fab");
    cases.push(("missing module digest", missing_module_digest));

    for (label, case_input) in cases {
        let err = publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &case_input,
        )
        .expect_err(&format!("{label} must refuse publish"));
        assert!(
            matches!(err, PublishPackageError::IncompleteAdmission { .. }),
            "expected IncompleteAdmission for {label}, got {err:?}"
        );
    }

    let mut wrong_digest = good_input;
    wrong_digest.admission.emitted_module_digests.insert(
        "src/util.fab".to_owned(),
        PayloadDigest::compute(b"different-bytes", PayloadEncoding::CompactText),
    );
    let err = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &wrong_digest,
    )
    .expect_err("wrong module digest must refuse publish");
    assert!(matches!(
        err,
        PublishPackageError::ModuleDigestMismatch { .. }
    ));

    let preserved = fixture.load_current();
    assert_eq!(preserved.generation_id, first.commit.generation_id);
    assert_eq!(preserved.sequence, 1);

    // When rational_supported=true, rational_checked=false is permitted.
    let rational_fixture = Fixture::new(true);
    let rational_input = rational_fixture.publish_input(MAIN_DOC, UTIL_DOC, false);
    publish_validated_package(
        &rational_fixture.store,
        &rational_fixture.request,
        &rational_fixture.initial_input,
        &rational_fixture.ctx(),
        &rational_fixture.policy,
        &rational_fixture.policy,
        &outcome,
        &rational_input,
    )
    .expect("rational_supported=true allows rational_checked=false");
}

#[test]
fn forbidden_final_outputs_and_credentials_are_refused() {
    let fixture = Fixture::new(false);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    // Refuse .wasm transport document filename.
    let mut wasm_name = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    wasm_name.modules[0].document_name = "module-1.wasm".to_owned();
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &wasm_name,
        ),
        Err(PublishPackageError::Contract(_))
    ));

    // Refuse path traversal in document name.
    let mut traversal = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    traversal.modules[0].document_name = "../escape.fab".to_owned();
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &traversal,
        ),
        Err(PublishPackageError::Contract(_))
    ));

    // Refuse WebAssembly binary magic bytes disguised in a .fab filename.
    let fake_wasm = b"\0asm\x01\x00\x00\x00";
    let wasm_bytes_input = fixture.publish_input(MAIN_DOC, fake_wasm, true);
    assert!(matches!(
        publish_validated_package(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &ctx,
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &wasm_bytes_input,
        ),
        Err(PublishPackageError::ForbiddenPayload { .. })
    ));

    // Valid persisted record contains zero credential or final output fields and rejects them.
    let good = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &good,
    )
    .expect("good publish");
    let loaded = fixture.load_current();
    let json = loaded
        .admission_record
        .to_canonical_json()
        .expect("serialize record");
    for forbidden in ["credentials", "api_key", "secret", "wasm_bytes", "token"] {
        assert!(
            !json.contains(forbidden),
            "persisted record unexpectedly contained `{forbidden}`"
        );
    }

    let mut value: serde_json::Value = serde_json::from_str(&json).expect("parse json value");
    value["credentials"] = serde_json::json!({"token": "should-be-rejected"});
    let injected = serde_json::to_string(&value).expect("encode injected");
    assert!(matches!(
        PersistedPackageAdmissionRecord::from_canonical_json(&injected),
        Err(StoreContractError::InvalidEncoding { .. })
    ));
}

#[test]
fn tampered_or_missing_admission_record_and_blobs_fail_closed_on_load() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();
    publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("publish baseline");
    let baseline = fixture.load_current().admission_record;

    // 1. Tampered record_digest.
    let mut bad_digest = baseline.clone();
    bad_digest.record_digest = Sha256Hex::of_bytes(b"tampered-record-digest");
    let bad_json = bad_digest.to_canonical_json().expect("serialize");
    commit_custom_admission_record(
        &fixture.store,
        &baseline,
        bad_json.as_bytes(),
        Some(bad_digest.record_digest.clone()),
    );
    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    assert!(matches!(
        load_validated_package(&pinned),
        Err(PackageRecordMissReason::RecordDigestMismatch { .. })
    ));
    drop(pinned);

    // 2. Recomputed record_digest with incomplete admission fact (hir_validated = false).
    let mut bad_admission = baseline.clone();
    bad_admission.admission.hir_validated = false;
    bad_admission.record_digest = bad_admission.compute_record_digest();
    let bad_admission_json = bad_admission.to_canonical_json().expect("serialize");
    commit_custom_admission_record(
        &fixture.store,
        &baseline,
        bad_admission_json.as_bytes(),
        Some(bad_admission.record_digest.clone()),
    );
    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    assert!(matches!(
        load_validated_package(&pinned),
        Err(PackageRecordMissReason::IncompleteAdmissionFacts { .. })
    ));
    drop(pinned);

    // 3. Unsupported schema version.
    let future_json = serde_json::json!({
        "schema_version": PACKAGE_RECORD_SCHEMA_VERSION + 10,
        "future_field": true,
    })
    .to_string();
    assert!(matches!(
        PersistedPackageAdmissionRecord::from_canonical_json(&future_json),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 11,
            expected: 1
        })
    ));
    commit_custom_admission_record(&fixture.store, &baseline, future_json.as_bytes(), None);
    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    assert!(matches!(
        load_validated_package(&pinned),
        Err(PackageRecordMissReason::UnsupportedSchemaVersion {
            expected: 1,
            found: 11,
        })
    ));
    drop(pinned);

    // 4. Generation manifest missing the dedicated admission record artifact.
    let no_meta_manifest = GenerationManifest::build(
        baseline.exact_key.package.clone(),
        EntryMetadata {
            entry_module: Some(
                LogicalModuleId::new(baseline.exact_key.package.clone(), "src/main.fab")
                    .expect("entry"),
            ),
            edition: baseline.policy.edition.clone(),
            package_kind: baseline.manifest_metadata.package_kind.clone(),
        },
        baseline.exact_key.derivation_digest.clone(),
        baseline
            .manifest_metadata
            .modules
            .iter()
            .map(|entry| entry.artifact.clone())
            .collect(),
        baseline.manifest_metadata.links.clone(),
    )
    .expect("manifest without admission artifact");
    fixture
        .store
        .commit_generation(&no_meta_manifest)
        .expect("commit manifest without admission artifact");
    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    assert!(matches!(
        load_validated_package(&pinned),
        Err(PackageRecordMissReason::MissingAdmissionArtifact)
    ));
    drop(pinned);

    // 5. Re-commit valid generation, then corrupt a module blob on disk -> InvalidBlob miss.
    let restored = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("restore valid generation");
    let main_blob_digest = baseline.manifest_metadata.modules[0]
        .payload_digest
        .sha256
        .clone();
    let blob_path = fixture
        .store
        .blobs()
        .blob_path(&main_blob_digest)
        .expect("blob path");
    fs::write(&blob_path, b"corrupted").expect("corrupt module blob");
    match fixture
        .store
        .open_pinned_generation_outcome()
        .expect("open outcome")
    {
        GenerationOpenOutcome::Miss(GenerationMissReason::InvalidBlob {
            generation_id, ..
        }) => assert_eq!(generation_id, restored.commit.generation_id),
        other => panic!("expected InvalidBlob miss, got {other:?}"),
    }
}

#[test]
fn interrupted_write_before_head_swap_preserves_prior_good_generation() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let ctx = fixture.ctx();
    let outcome = WholePackageBuildOutcome::clean();

    let first = publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &ctx,
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
    )
    .expect("initial good publish");

    // Simulate an interrupted writer that staged blobs and a partial temp file without swapping head.json.
    fixture
        .store
        .publish_blob_bytes(UTIL_DOC_V2, PayloadEncoding::CompactText)
        .expect("orphan blob");
    write_file(
        &fixture.store.root().join("tmp/interrupted-writer.tmp"),
        b"partial-uncommitted-manifest",
    );

    let preserved = fixture.load_current();
    assert_eq!(preserved.generation_id, first.commit.generation_id);
    assert_eq!(preserved.sequence, 1);
    assert_eq!(preserved.module_bytes("src/main.fab"), Some(MAIN_DOC));
    assert_eq!(preserved.module_bytes("src/util.fab"), Some(UTIL_DOC));
}

#[test]
fn entryless_library_and_user_file_named_like_admission_record_do_not_collide() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("libpkg");
    let cache_root = dir.path().join("cache");
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"meta_collision_lib\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"meta_collision_lib\"\n\n[paths]\nsource = \".\"\n",
    );
    write_file(
        &root.join("helper.fab"),
        b"functio helper() -> numerus { redde 42 }\n",
    );
    write_file(&root.join(ADMISSION_RECORD_SOURCE_PATH), b"{}");

    let spec = discover_package(&root).expect("discover lib package");
    let pkg = PackageInstanceId::new("meta_collision_lib", "0.1.0", "root").expect("pkg id");
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let ctx = capture_ctx(&pkg, &spec, &resolver, &[]);
    let initial_input = PackageInputFingerprint::capture(&ctx).expect("capture input");
    let request = baseline_request(false);
    let policy = baseline_policy();
    let store = GenerationStore::new(cache_root);

    let doc_bytes = b"+++ sexp hir\n(hir-unit (name user-admission-named-file))\n";
    let digest = PayloadDigest::compute(doc_bytes, PayloadEncoding::CompactText);
    let mut emitted_module_digests = BTreeMap::new();
    emitted_module_digests.insert(ADMISSION_RECORD_SOURCE_PATH.to_owned(), digest);

    let input = ValidatedPackagePublishInput {
        package_name: "meta_collision_lib".to_owned(),
        package_kind: Some("lib".to_owned()),
        manifest_toml: None,
        entry: None,
        modules: vec![ValidatedModuleDocument {
            source_path: ADMISSION_RECORD_SOURCE_PATH.to_owned(),
            segments: vec!["package_admission_record".to_owned()],
            document_name: "module-0.fab".to_owned(),
            bytes: doc_bytes.to_vec(),
            encoding: PayloadEncoding::CompactText,
            profile: policy.tier_lowering.profile.clone(),
            providers: Vec::new(),
            transport_reuse: None,
            frontend_skip: None,
            comptime_reads: None,
        }],
        links: Vec::new(),
        admission: PreflightAdmissionFacts {
            warning_free: true,
            error_count: 0,
            warning_count: 0,
            hir_validated: true,
            rational_checked: true,
            rational_supported: false,
            target_admission_passed: true,
            output_collision_checked: true,
            emitted_module_digests,
        },
        frontend_skip_library_facts: None,
    };

    publish_validated_package(
        &store,
        &request,
        &initial_input,
        &ctx,
        &policy,
        &policy,
        &WholePackageBuildOutcome::clean(),
        &input,
    )
    .expect("publish entryless lib");

    let pinned = store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    let loaded = load_validated_package(&pinned).expect("load validated package");
    assert_eq!(
        loaded.module_bytes(ADMISSION_RECORD_SOURCE_PATH),
        Some(doc_bytes.as_slice())
    );
    assert!(loaded.admission_record.manifest_metadata.entry.is_none());
    let package_json = loaded.render_package_json().expect("render package.json");
    let envelope: EmitterPackage =
        serde_json::from_str(&package_json).expect("decode EmitterPackage");
    envelope.validate().expect("valid EmitterPackage");
    assert!(envelope.entry.is_none());
}

#[test]
fn canonical_json_validation_rejects_bad_versions_and_metadata_cycles() {
    let fixture = Fixture::new(false);
    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    publish_validated_package(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &fixture.ctx(),
        &fixture.policy,
        &fixture.policy,
        &WholePackageBuildOutcome::clean(),
        &input,
    )
    .expect("publish");
    let record = fixture.load_current().admission_record;

    let json = record.to_canonical_json().expect("encode");
    let decoded = PersistedPackageAdmissionRecord::from_canonical_json(&json).expect("decode");
    assert_eq!(decoded, record);

    assert!(matches!(
        PersistedPackageAdmissionRecord::from_canonical_json("{}"),
        Err(StoreContractError::MissingSchemaVersion)
    ));
    assert!(matches!(
        PersistedPackageAdmissionRecord::from_canonical_json(r#"{"schema_version":"1"}"#),
        Err(StoreContractError::InvalidSchemaVersion { .. })
    ));

    // Reject unsorted modules.
    let mut unsorted = record.clone();
    unsorted.manifest_metadata.modules.reverse();
    assert!(matches!(
        unsorted.validate(),
        Err(StoreContractError::UnsortedArtifacts)
    ));

    // Reject metadata_digest inside persisted entry artifact (cycle prevention).
    let mut cyclic = record.clone();
    cyclic.manifest_metadata.modules[0].artifact.metadata_digest =
        Some(Sha256Hex::of_bytes(b"cycle"));
    assert!(matches!(
        cyclic.validate(),
        Err(StoreContractError::InvalidManifest { .. })
    ));

    // Validate PackageManifestMetadata standalone helper rejection on empty modules.
    let empty_meta = PackageManifestMetadata {
        package_json_version: PACKAGE_JSON_VERSION,
        package_name: "empty".to_owned(),
        package_kind: None,
        manifest_toml: None,
        entry: None,
        target: WASM_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        modules: Vec::new(),
        links: Vec::new(),
    };
    assert!(empty_meta.validate(&record.exact_key.package).is_err());
}

fn sample_warning_replay(
    fixture: &Fixture,
    suppressed_facts_complete: bool,
    provider_failures: ProviderFailureState,
    severity: radix_module::diagnostics::Severity,
) -> DiagnosticReplayRecord {
    use radix_module::diagnostics::{Diagnostic, DiagnosticId};
    let policy = DiagnosticReplayPolicy {
        edition: "balbus".to_owned(),
        deny_warnings: false,
        deny_deprecated: false,
        rules: Vec::new(),
        cap: DiagnosticCapPolicy::None,
        complexity_budget: Some(0),
        kernel_complexity_budget: None,
        header_comment_budget: None,
    };
    let main_text = fs::read_to_string(fixture.root.join("src/main.fab")).expect("read main");
    let util_text = fs::read_to_string(fixture.root.join("src/util.fab")).expect("read util");
    let mut modules = BTreeMap::new();
    for (rel, text) in [("src/main.fab", &main_text), ("src/util.fab", &util_text)] {
        modules.insert(
            rel.to_owned(),
            ModuleDiagnosticState {
                source_path: rel.to_owned(),
                source_sha256: Sha256Hex::of_bytes(text.as_bytes()),
                scoped_policies: Vec::new(),
                deprecation: RecordedDeprecationState::build("balbus", Vec::new(), false),
            },
        );
    }
    let diag = Diagnostic::from_id_bridged(DiagnosticId::ComplexityBudgetExceeded)
        .with_arg("function", "main")
        .with_arg("score", "2")
        .with_arg("budget", "0")
        .with_arg("top", "branches 2")
        .with_file(fixture.root.join("src/main.fab").display().to_string());
    let mut diag = diag;
    diag.severity = severity;
    let fact = ReplayedDiagnosticFact::from_diagnostic(
        0,
        DiagnosticStage::Analysis,
        &diag,
        severity,
        Some("src/main.fab".to_owned()),
        Some(&main_text),
    );
    DiagnosticReplayRecord::build(
        policy,
        DiagnosticPolicyScopeMode::DeprecatedOnlyWithScopes,
        suppressed_facts_complete,
        u64::from(!suppressed_facts_complete),
        modules,
        provider_failures,
        vec![fact],
    )
    .expect("build replay record")
}

#[test]
fn warning_bearing_generation_publishes_with_replay_and_fails_closed_on_corruption() {
    use radix_module::diagnostics::Severity;

    let fixture = Fixture::new(false);
    let mut input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    input.admission.warning_free = false;
    input.admission.warning_count = 1;
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 1,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };

    // Without replay record, warning-bearing publish is strictly refused.
    assert!(matches!(
        publish_validated_package_with_diagnostic_replay(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
        ),
        Err(PublishPackageError::EligibilityRefused(_))
    ));

    // Incomplete suppressed facts, provider failures, untracked deps, and error facts fail closed.
    let incomplete = sample_warning_replay(
        &fixture,
        false,
        ProviderFailureState::clean(),
        Severity::Warning,
    );
    assert!(matches!(
        publish_validated_package_with_diagnostic_replay(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            Some(&incomplete),
        ),
        Err(PublishPackageError::IncompleteAdmission { .. })
    ));

    let error_replay = sample_warning_replay(
        &fixture,
        true,
        ProviderFailureState::clean(),
        Severity::Error,
    );
    assert!(matches!(
        publish_validated_package_with_diagnostic_replay(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            Some(&error_replay),
        ),
        Err(PublishPackageError::IncompleteAdmission { .. })
    ));

    let mut failed_providers = ProviderFailureState::clean();
    failed_providers
        .failed_provider_paths
        .insert("src/util.fab".to_owned());
    let failed_replay = sample_warning_replay(&fixture, true, failed_providers, Severity::Warning);
    assert!(matches!(
        publish_validated_package_with_diagnostic_replay(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            Some(&failed_replay),
        ),
        Err(PublishPackageError::IncompleteAdmission { .. })
    ));

    // Valid warning-bearing replay publishes and round-trips cleanly.
    let replay = sample_warning_replay(
        &fixture,
        true,
        ProviderFailureState::clean(),
        Severity::Warning,
    );
    publish_validated_package_with_diagnostic_replay(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &fixture.ctx(),
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
        Some(&replay),
    )
    .expect("publish warning-bearing generation with verified replay");

    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    let loaded = load_validated_package(&pinned).expect("load warning-bearing package");
    assert!(!loaded.admission_record.admission.warning_free);
    assert_eq!(loaded.admission_record.admission.warning_count, 1);
    let replay_digest = loaded
        .admission_record
        .diagnostic_replay_digest
        .clone()
        .expect("replay digest bound");
    let loaded_replay = load_diagnostic_replay_record(&pinned, &loaded.admission_record)
        .expect("load replay")
        .expect("replay present");
    assert_eq!(loaded_replay, replay);
    drop(pinned);

    // Corrupting the diagnostic replay blob forces load_validated_package_metadata to fail closed.
    let shard = &replay_digest.sha256.as_str()[..2];
    let blob_path = fixture
        .store
        .root()
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", replay_digest.sha256));
    fs::write(&blob_path, b"corrupt-replay").expect("corrupt replay blob");
    let reopened = fixture.store.open_pinned_generation().expect("open");
    if let Some(pinned_corrupt) = reopened {
        assert!(load_validated_package_metadata(&pinned_corrupt).is_err());
        assert!(load_validated_package(&pinned_corrupt).is_err());
    }
}

#[test]
fn publish_and_load_persisted_template_deps_round_trip_and_fail_closed_on_corrupt_or_mismatch() {
    use super::super::template_deps::{
        ConcreteArgWitness, ModuleTemplateDeps, PackageTemplateDeps, TemplateDepKind,
        TemplateDepRecord, TemplateInstantiationKey,
    };
    use super::{load_template_deps_record, publish_validated_package_with_metadata};

    let fixture = Fixture::new(false);
    let policy_digest = fixture.policy.compute_digest().expect("policy digest");
    let consumer = LogicalModuleId::new(fixture.initial_input.package.clone(), "src/main.fab")
        .expect("consumer");
    let provider = LogicalModuleId::new(fixture.initial_input.package.clone(), "src/util.fab")
        .expect("provider");
    let key = TemplateInstantiationKey::build(
        provider,
        "apply_template".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Type("int".to_owned())],
        Some(policy_digest.clone()),
    )
    .expect("key");
    let rec = TemplateDepRecord::build(key, Sha256Hex::of_bytes(b"body-v1"), BTreeMap::new())
        .expect("rec");
    let mod_deps =
        ModuleTemplateDeps::build(consumer.clone(), BTreeSet::new(), vec![rec], Vec::new())
            .expect("mod_deps");
    let mut modules = BTreeMap::new();
    modules.insert(consumer, mod_deps);
    let template_deps =
        PackageTemplateDeps::build(Some(policy_digest), modules.clone(), BTreeMap::new())
            .expect("template_deps");

    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 0,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };

    // Mismatched policy_digest on template_deps is refused on publish.
    let bad_policy_deps = PackageTemplateDeps::build(
        Some(Sha256Hex::of_bytes(b"other-policy")),
        modules,
        BTreeMap::new(),
    )
    .expect("bad_policy_deps");
    assert!(matches!(
        publish_validated_package_with_metadata(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
            Some(&bad_policy_deps),
        ),
        Err(PublishPackageError::InvalidPackageMetadata { .. })
    ));

    // Valid template_deps publishes and round-trips identically.
    publish_validated_package_with_metadata(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &fixture.ctx(),
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
        None,
        Some(&template_deps),
    )
    .expect("publish with template deps");

    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    let loaded = load_validated_package(&pinned).expect("load package");
    let deps_digest = loaded
        .admission_record
        .template_deps_digest
        .clone()
        .expect("template_deps_digest bound");
    let loaded_deps = load_template_deps_record(&pinned, &loaded.admission_record)
        .expect("load template deps")
        .expect("template deps present");
    assert_eq!(loaded_deps, template_deps);
    drop(pinned);

    // Corrupting the template deps blob forces metadata validation to fail closed.
    let shard = &deps_digest.sha256.as_str()[..2];
    let blob_path = fixture
        .store
        .root()
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", deps_digest.sha256));
    fs::write(&blob_path, b"corrupt-template-deps").expect("corrupt template deps blob");
    if let Some(pinned_corrupt) = fixture.store.open_pinned_generation().expect("open") {
        assert!(load_validated_package_metadata(&pinned_corrupt).is_err());
        assert!(load_validated_package(&pinned_corrupt).is_err());
    }
}

#[test]
fn publish_and_load_persisted_device_demand_round_trip_and_fail_closed() {
    use super::super::device_demand::{
        DEVICE_DEMAND_SCHEMA_VERSION, DemandEvidenceState, DemandFallbackReason,
        DeviceDemandPolicyProfile, DeviceDemandSnapshot, ModuleDeviceDemandSummary,
    };
    use super::{load_device_demand_record, publish_validated_package_with_all_metadata};

    let fixture = Fixture::new(false);
    let main_id = LogicalModuleId::new(fixture.initial_input.package.clone(), "src/main.fab")
        .expect("main module id");
    let mut module_summaries = BTreeMap::new();
    module_summaries.insert(
        main_id.clone(),
        ModuleDeviceDemandSummary {
            module: main_id,
            has_local_entry_or_test: true,
            local_device_roots: BTreeSet::new(),
            kernel_functions: BTreeSet::new(),
            own_device_demands: BTreeSet::new(),
            own_host_demands: BTreeSet::new(),
            device_forwarding: BTreeMap::new(),
            host_forwarding: BTreeMap::new(),
            unresolved_import_calls: BTreeSet::new(),
        },
    );
    let policy = DeviceDemandPolicyProfile {
        safe: fixture.policy.tier_lowering.deny_kernel_tiers,
        deterministic: fixture.policy.tier_lowering.deterministic_kernels,
        helper_inference: true,
        device_mode: "eligible".to_owned(),
        target_name: "hir-fhir".to_owned(),
        keeps_authored_form: false,
        keep_authored_constants: false,
    };
    let make_snapshot = |package: PackageInstanceId,
                         policy: DeviceDemandPolicyProfile,
                         evidence_state: DemandEvidenceState| {
        let mut snap = DeviceDemandSnapshot {
            schema_version: DEVICE_DEMAND_SCHEMA_VERSION,
            package,
            policy,
            has_package_entry: true,
            evidence_state,
            module_summaries: module_summaries.clone(),
            device_demand_edges: BTreeSet::new(),
            host_demand_edges: BTreeSet::new(),
            provider_device_demanders: BTreeMap::new(),
            provider_host_demanders: BTreeMap::new(),
            external_device_helpers: BTreeMap::new(),
            external_host_helpers: BTreeMap::new(),
            module_clones: BTreeMap::new(),
            call_rewrites: BTreeMap::new(),
            force_clone_seeds: BTreeMap::new(),
            refusals: Vec::new(),
            snapshot_digest: Sha256Hex::of_bytes(b""),
        };
        snap.snapshot_digest = snap.compute_snapshot_digest();
        snap
    };

    let input = fixture.publish_input(MAIN_DOC, UTIL_DOC, true);
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 0,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };

    // Wrong package instance is refused on publish.
    let other_pkg = PackageInstanceId::new("other", "1.0.0", "root").expect("other pkg");
    let bad_pkg_snap = make_snapshot(other_pkg, policy.clone(), DemandEvidenceState::Complete);
    assert!(matches!(
        publish_validated_package_with_all_metadata(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
            None,
            Some(&bad_pkg_snap),
        ),
        Err(PublishPackageError::InvalidPackageMetadata { .. })
    ));

    // Incomplete snapshot is refused on publish.
    let incomplete_snap = make_snapshot(
        fixture.initial_input.package.clone(),
        policy.clone(),
        DemandEvidenceState::Incomplete {
            reasons: vec![DemandFallbackReason::PackageHasNoEntryOrTest],
        },
    );
    assert!(matches!(
        publish_validated_package_with_all_metadata(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
            None,
            Some(&incomplete_snap),
        ),
        Err(PublishPackageError::InvalidPackageMetadata { .. })
    ));

    // Policy mismatch (`safe`) is refused on publish.
    let mut bad_policy = policy.clone();
    bad_policy.safe = !bad_policy.safe;
    let bad_policy_snap = make_snapshot(
        fixture.initial_input.package.clone(),
        bad_policy,
        DemandEvidenceState::Complete,
    );
    assert!(matches!(
        publish_validated_package_with_all_metadata(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
            None,
            Some(&bad_policy_snap),
        ),
        Err(PublishPackageError::InvalidPackageMetadata { .. })
    ));

    // Tampered snapshot digest is refused on publish.
    let mut tampered = make_snapshot(
        fixture.initial_input.package.clone(),
        policy.clone(),
        DemandEvidenceState::Complete,
    );
    tampered.has_package_entry = false;
    assert!(matches!(
        publish_validated_package_with_all_metadata(
            &fixture.store,
            &fixture.request,
            &fixture.initial_input,
            &fixture.ctx(),
            &fixture.policy,
            &fixture.policy,
            &outcome,
            &input,
            None,
            None,
            Some(&tampered),
        ),
        Err(PublishPackageError::InvalidPackageMetadata { .. })
    ));

    // Valid snapshot publishes and round-trips identically.
    let valid = make_snapshot(
        fixture.initial_input.package.clone(),
        policy,
        DemandEvidenceState::Complete,
    );
    publish_validated_package_with_all_metadata(
        &fixture.store,
        &fixture.request,
        &fixture.initial_input,
        &fixture.ctx(),
        &fixture.policy,
        &fixture.policy,
        &outcome,
        &input,
        None,
        None,
        Some(&valid),
    )
    .expect("publish with device demand");

    let pinned = fixture
        .store
        .open_pinned_generation()
        .expect("open")
        .expect("pinned");
    let loaded = load_validated_package(&pinned).expect("load package");
    let demand_digest = loaded
        .admission_record
        .device_demand_digest
        .clone()
        .expect("device_demand_digest bound");
    let loaded_snap = load_device_demand_record(&pinned, &loaded.admission_record)
        .expect("load device demand")
        .expect("device demand present");
    assert_eq!(loaded_snap, valid);
    drop(pinned);

    // Corrupting the device demand blob forces metadata validation to fail closed.
    let shard = &demand_digest.sha256.as_str()[..2];
    let blob_path = fixture
        .store
        .root()
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", demand_digest.sha256));
    fs::write(&blob_path, b"corrupt-device-demand").expect("corrupt device demand blob");
    if let Some(pinned_corrupt) = fixture.store.open_pinned_generation().expect("open") {
        assert!(load_validated_package_metadata(&pinned_corrupt).is_err());
        assert!(load_validated_package(&pinned_corrupt).is_err());
    }
}
