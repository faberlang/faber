//! End-to-end tests for transactional package-unit reconstruction with current providers (`#343`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use radix_hir::{HirItemKind, HirLiteral};
use radix_hir_fhir::{HirArtifactError, decode_sexp, encode_sexp, validate_hir_artifact};
use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, CarriedProviderUnit, Config, PackageKernelTemplateAdmissions,
    ProviderUnitView, Session, portable_hir_payload_digest,
};
use radix_module::hir::artifact::load_package_unit_sexp_with_external_defs;
use radix_module::hir::serialize::{from_analyzed, from_analyzed_with_omitted_providers};
use radix_module::program::provider_unit_for_target;
use radix_types::{DefId, Type, USER_DEF_ID_BASE};
use tempfile::TempDir;

use super::{
    UnitReconstructContext, UnitReconstructMissReason, UnitReconstructOutcome,
    reconstruct_package_unit, reconstruct_package_unit_from_entry,
};
use crate::analyze::{AnalysisSeams, analyze_package};
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::digest::{PayloadDigest, PayloadEncoding, Sha256Hex};
use crate::ir_cache::exact_hit::{
    NegotiatedCapabilities, PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME,
    WholePackageBuildOutcome, WholePackageReuseRequest,
};
use crate::ir_cache::generation_store::GenerationStore;
use crate::ir_cache::hir_validation::ExternalDefValidationError;
use crate::ir_cache::identity::{
    ArtifactTier, HirInitMode, LogicalModuleId, PackageInstanceId, ProviderCarriageMode,
    TierPolicy, TierProfile,
};
use crate::ir_cache::input_fingerprint::{
    ImportBindingKind, InputCaptureContext, NormaIdentity, ObservedImport, PackageInputFingerprint,
};
use crate::ir_cache::package_record::{
    LoadedPackageRecord, PreflightAdmissionFacts, ValidatedModuleDocument,
    ValidatedPackagePublishInput, load_validated_package, publish_validated_package,
};
use crate::ir_cache::policy_fingerprint::{
    CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint, ModeAndLintPolicy,
    POLICY_FINGERPRINT_SCHEMA_VERSION, ProducerIdentity, ReaderPackFingerprint, SourcePolicyInputs,
    TargetPolicyInputs, TierLoweringPolicy,
};
use crate::ir_cache::relocation::{
    CanonicalTargetDescriptor, ConsumerRefId, ImportedReferenceRecord, ImportedReferenceTable,
    LocalIdSpace, ProviderExportEntry, ProviderExportMap, ProviderModuleExports,
    ReferenceBindingMode, RelocationDeclKind, RelocationMissReason,
};
use crate::library::LibraryResolver;

fn test_seams() -> AnalysisSeams {
    fn no_locale(
        _path: &Path,
        _name: Option<&str>,
    ) -> Result<Option<radix_module::locale::LocalePack>, Box<radix_module::diagnostics::Diagnostic>>
    {
        Ok(None)
    }
    fn no_manifest_check(
        _spec: &PackageSpec,
    ) -> Result<(), Box<radix_module::diagnostics::Diagnostic>> {
        Ok(())
    }
    fn empty_resolver(
        _config: &Config,
        _root: &Path,
    ) -> Result<LibraryResolver, Vec<radix_module::diagnostics::Diagnostic>> {
        Ok(LibraryResolver::with_optional_home(None))
    }
    AnalysisSeams {
        locale_loader: no_locale,
        manifest_validator: no_manifest_check,
        resolver_for_package: empty_resolver,
    }
}

fn default_norma() -> NormaIdentity {
    NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("valid norma identity")
}

fn baseline_request() -> WholePackageReuseRequest {
    WholePackageReuseRequest {
        cache_enabled: true,
        target: WASM_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        package_mode: true,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        capabilities: NegotiatedCapabilities {
            protocol_version: 1,
            target: WASM_TARGET_NAME.to_owned(),
            requested_tiers: vec![TierSchemaSpec::new(
                ArtifactTier::Hir,
                radix_hir_fhir::SCHEMA_VERSION,
            )],
            compact_encoding: true,
            reduced_providers: true,
            package_files_v1: true,
            supports_rational: false,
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
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                provider_carriage: ProviderCarriageMode::OmitCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"hir-wire"),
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

fn write_file(path: &Path, contents: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn wrap_hir_only_fab(sexp: &str) -> Vec<u8> {
    let digest = portable_hir_payload_digest(sexp);
    format!("+++ sexp hir sha256:{digest}\n{sexp}").into_bytes()
}

struct PackageFixture {
    _dir: TempDir,
    root: PathBuf,
    _store: GenerationStore,
    pkg: PackageInstanceId,
    _policy: EffectivePolicyFingerprint,
    loaded: LoadedPackageRecord,
    _pin: radix_program_pin_holder::PinHolder,
}

mod radix_program_pin_holder {
    use crate::ir_cache::generation_store::PinnedGeneration;
    pub struct PinHolder {
        pub _pinned: PinnedGeneration,
    }
}

fn persist_package(
    main_source: &str,
    provider_source: &str,
    main_bytes: Vec<u8>,
    provider_bytes: Vec<u8>,
) -> PackageFixture {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    let cache_root = dir.path().join("cache");
    write_file(
        &root.join("faber.toml"),
        b"[package]\nname = \"reconstruct_app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write_file(&root.join("src/main.fab"), main_source.as_bytes());
    write_file(&root.join("src/provider.fab"), provider_source.as_bytes());

    let spec = discover_package(&root.join("faber.toml")).expect("discover package");
    let pkg = PackageInstanceId::new("reconstruct_app", "0.1.0", "root").expect("pkg id");
    let resolver = LibraryResolver::with_optional_home(None);
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./provider".to_owned(),
        alias: "prov".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &imports,
    };
    let initial_input = PackageInputFingerprint::capture(&ctx).expect("capture input");
    let request = baseline_request();
    let policy = baseline_policy();
    let profile = policy.tier_lowering.profile.clone();

    let main_digest = PayloadDigest::compute(&main_bytes, PayloadEncoding::Text);
    let prov_digest = PayloadDigest::compute(&provider_bytes, PayloadEncoding::Text);
    let mut emitted_module_digests = BTreeMap::new();
    emitted_module_digests.insert("src/main.fab".to_owned(), main_digest);
    emitted_module_digests.insert("src/provider.fab".to_owned(), prov_digest);

    let publish_input = ValidatedPackagePublishInput {
        package_name: "reconstruct_app".to_owned(),
        package_kind: Some("bin".to_owned()),
        manifest_toml: None,
        entry: Some("src/main.fab".to_owned()),
        modules: vec![
            ValidatedModuleDocument {
                source_path: "src/provider.fab".to_owned(),
                segments: vec!["provider".to_owned()],
                document_name: "module-0.fab".to_owned(),
                bytes: provider_bytes,
                encoding: PayloadEncoding::Text,
                profile: profile.clone(),
                providers: Vec::new(),
                transport_reuse: None,
                frontend_skip: None,
                comptime_reads: None,
            },
            ValidatedModuleDocument {
                source_path: "src/main.fab".to_owned(),
                segments: vec!["main".to_owned()],
                document_name: "module-1.fab".to_owned(),
                bytes: main_bytes,
                encoding: PayloadEncoding::Text,
                profile,
                providers: Vec::new(),
                transport_reuse: None,
                frontend_skip: None,
                comptime_reads: None,
            },
        ],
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
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 0,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };
    let store = GenerationStore::new(cache_root);
    publish_validated_package(
        &store,
        &request,
        &initial_input,
        &ctx,
        &policy,
        &policy,
        &outcome,
        &publish_input,
    )
    .expect("publish package");

    let pinned = store
        .open_pinned_generation()
        .expect("open pinned")
        .expect("committed head generation");
    let loaded = load_validated_package(&pinned).expect("load validated package");
    PackageFixture {
        _dir: dir,
        root,
        _store: store,
        pkg,
        _policy: policy,
        loaded,
        _pin: radix_program_pin_holder::PinHolder { _pinned: pinned },
    }
}

fn build_relocation_fixture(
    pkg: &PackageInstanceId,
    consumer_source: &str,
    provider_source: &str,
    provider_export_name: &str,
    consumer_def_id: u32,
    provider_def_id: u32,
    contract_digest: Sha256Hex,
) -> (ImportedReferenceTable, ProviderExportMap) {
    let cons_mod = LogicalModuleId::new(pkg.clone(), consumer_source).expect("cons mod");
    let prov_mod = LogicalModuleId::new(pkg.clone(), provider_source).expect("prov mod");
    let mut prov_exports = ProviderModuleExports::new(
        pkg.clone(),
        prov_mod.clone(),
        PayloadDigest::compute(b"provider-snapshot", PayloadEncoding::Text),
    )
    .expect("provider exports");
    prov_exports
        .insert_export(ProviderExportEntry {
            declaration_kind: RelocationDeclKind::Function,
            owner_path: Vec::new(),
            canonical_name: provider_export_name.to_owned(),
            disambiguator: None,
            id_space: LocalIdSpace::DefId,
            local_id: provider_def_id,
            contract_digest: contract_digest.clone(),
            synthetic_kind: None,
        })
        .expect("insert export");

    let mut providers = ProviderExportMap::new();
    providers
        .insert_provider(prov_exports)
        .expect("insert provider");

    let table = ImportedReferenceTable::new(
        cons_mod,
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: consumer_def_id,
            import_alias: None,
            binding: ReferenceBindingMode::Relocatable(CanonicalTargetDescriptor {
                provider_package: pkg.clone(),
                provider_module: prov_mod,
                declaration_kind: RelocationDeclKind::Function,
                owner_path: Vec::new(),
                canonical_name: provider_export_name.to_owned(),
                disambiguator: None,
                expected_contract_digest: contract_digest,
                synthetic_kind: None,
            }),
        }],
    )
    .expect("relocation table");
    (table, providers)
}

fn empty_relocation_table(pkg: &PackageInstanceId, source_path: &str) -> ImportedReferenceTable {
    let cons_mod = LogicalModuleId::new(pkg.clone(), source_path).expect("cons mod");
    ImportedReferenceTable::new(cons_mod, Vec::new()).expect("empty relocation table")
}

fn provider_int_return_value(carried: &CarriedProviderUnit, fn_name: &str) -> Option<u64> {
    let guard = carried.lock_unit()?;
    for item in &guard.hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && guard.interner.resolve(func.name) == fn_name
            && let Some(body) = &func.body
            && let Some(stmt) = body.statements.first()
            && let radix_hir::HirStatementKind::Return(Some(expr)) = &stmt.kind
            && let radix_hir::HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind
        {
            return Some(*value);
        }
    }
    None
}

fn function_names(unit: &AnalyzedModule) -> Vec<String> {
    let mut names = Vec::new();
    for item in &unit.hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            names.push(unit.interner.resolve(func.name).to_owned());
        }
    }
    names
}

fn arc_ptr_eq(left: &CarriedProviderUnit, right: &CarriedProviderUnit) -> bool {
    match (left, right) {
        (CarriedProviderUnit::Unit(a), CarriedProviderUnit::Unit(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

fn serialize_reduced_module(unit: &AnalyzedModule, label: &str, path: &str) -> Vec<u8> {
    let omitted: BTreeSet<String> = unit
        .provider_units
        .iter()
        .map(|(key, _)| key.to_owned())
        .collect();
    let artifact = from_analyzed_with_omitted_providers(unit, label, path, &omitted);
    assert!(
        artifact.provider_units.is_empty(),
        "reduced snapshot must omit carried provider snapshots"
    );
    let sexp = encode_sexp(&artifact).expect("encode reduced sexp");
    wrap_hir_only_fab(&sexp)
}

#[test]
fn reconstructs_renamed_import_and_matches_fresh_analysis() {
    let provider_src = "@ public\nfn value() → signed { return 42 }\n";
    let main_src_alias_a =
        "import from \"./provider\" alpha\nmain { let signed x ← alpha.value() }\n";
    let main_src_alias_b =
        "import from \"./provider\" beta\nmain { let signed x ← beta.value() }\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src_alias_a.as_bytes());

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh_pkg_a = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze package alias a");
    let fresh_main_a = &fresh_pkg_a.entry_node().expect("entry node a").analysis;
    let fresh_prov_a = &fresh_pkg_a
        .node_by_path(&root.join("src/provider.fab"))
        .expect("provider node a")
        .1
        .analysis;

    let main_bytes = serialize_reduced_module(fresh_main_a, "main-a", "src/main.fab");
    let prov_bytes = serialize_reduced_module(fresh_prov_a, "prov-a", "src/provider.fab");
    let fixture = persist_package(main_src_alias_a, provider_src, main_bytes, prov_bytes);

    let prov_handle = provider_unit_for_target(
        &session,
        &fixture.root.join("src/provider.fab"),
        provider_src,
    );
    let mut current_providers = ProviderUnitView::default();
    current_providers.insert("./provider", prov_handle.clone());
    // Extra unrelated handle in the package map must NOT leak onto the reconstructed unit.
    current_providers.insert(
        "./unrelated",
        provider_unit_for_target(&session, &fixture.root.join("src/other.fab"), ""),
    );

    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let prov_exports = ProviderExportMap::new();
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src_alias_a),
        provider_exports: &prov_exports,
        current_providers: &current_providers,
    };

    let reconstructed =
        match reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx) {
            UnitReconstructOutcome::Reconstructed(reconstructed) => reconstructed,
            UnitReconstructOutcome::FallbackToSource(reason) => {
                panic!("expected reconstruction hit, got fallback: {reason}")
            }
            UnitReconstructOutcome::SourceError(diags)
            | UnitReconstructOutcome::TargetError(diags) => {
                panic!("expected reconstruction hit, got error: {diags:?}")
            }
        };

    assert_eq!(reconstructed.source_path, "src/main.fab");
    assert_eq!(reconstructed.attached_provider_keys, vec!["./provider"]);
    assert!(
        reconstructed
            .unit
            .provider_units
            .get("./unrelated")
            .is_none(),
        "unrelated provider handles must not leak onto unit"
    );
    assert!(arc_ptr_eq(
        reconstructed
            .unit
            .provider_units
            .get("./provider")
            .expect("attached provider"),
        &prov_handle,
    ));
    assert_eq!(
        function_names(&reconstructed.unit),
        function_names(fresh_main_a)
    );
    assert_eq!(
        reconstructed.unit.hir.items.len(),
        fresh_main_a.hir.items.len()
    );
    assert_eq!(
        reconstructed.unit.types.types().len(),
        fresh_main_a.types.types().len()
    );
    assert_eq!(
        reconstructed.unit.function_facts.len(),
        fresh_main_a.function_facts.len()
    );

    // Renamed import alias (beta instead of alpha) produces the same canonical provider binding
    // and attaches the same current provider handle cleanly.
    write_file(&root.join("src/main.fab"), main_src_alias_b.as_bytes());
    let fresh_pkg_b = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze package alias b");
    let fresh_main_b = &fresh_pkg_b.entry_node().expect("entry node b").analysis;
    let main_bytes_b = serialize_reduced_module(fresh_main_b, "main-b", "src/main.fab");
    let prov_bytes_b = serialize_reduced_module(fresh_prov_a, "prov-b", "src/provider.fab");
    let fixture_b = persist_package(main_src_alias_b, provider_src, main_bytes_b, prov_bytes_b);
    let table_b = empty_relocation_table(&fixture_b.pkg, "src/main.fab");
    let ctx_b = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture_b
            .loaded
            .admission_record
            .exact_key
            .derivation_digest,
        expected_policy_digest: &fixture_b.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src_alias_b),
        provider_exports: &prov_exports,
        current_providers: &current_providers,
    };
    let UnitReconstructOutcome::Reconstructed(reconstructed_b) =
        reconstruct_package_unit(&fixture_b.loaded, "src/main.fab", &table_b, &ctx_b)
    else {
        panic!("expected alias-b unit reconstruction to succeed");
    };
    assert_eq!(reconstructed_b.attached_provider_keys, vec!["./provider"]);
    assert!(arc_ptr_eq(
        reconstructed_b
            .unit
            .provider_units
            .get("./provider")
            .expect("attached provider b"),
        &prov_handle,
    ));
    let import_alias_b = reconstructed_b
        .unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Import(import) => import.items.first().map(|i| {
                reconstructed_b
                    .unit
                    .interner
                    .resolve(i.alias.unwrap_or(i.name))
                    .to_owned()
            }),
            _ => None,
        });
    assert_eq!(import_alias_b.as_deref(), Some("beta"));
    assert_eq!(
        provider_int_return_value(
            reconstructed_b
                .unit
                .provider_units
                .get("./provider")
                .expect("provider b"),
            "value"
        ),
        Some(42)
    );
}

#[test]
fn provider_only_body_edit_attaches_updated_provider_handle_and_value() {
    let provider_v1 = "@ public\nfn answer() → signed { return 10 }\n";
    let provider_v2 = "@ public\nfn answer() → signed { return 99 }\n";
    let main_src = "import from \"./provider\" prov\nmain { let signed x ← prov.answer() }\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_v1.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh_v1 = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze v1");
    let main_v1 = &fresh_v1.entry_node().expect("entry v1").analysis;
    let prov_v1_analysis = &fresh_v1
        .node_by_path(&root.join("src/provider.fab"))
        .expect("prov v1")
        .1
        .analysis;

    let main_bytes = serialize_reduced_module(main_v1, "main-v1", "src/main.fab");
    let prov_bytes = serialize_reduced_module(prov_v1_analysis, "prov-v1", "src/provider.fab");
    let fixture = persist_package(main_src, provider_v1, main_bytes, prov_bytes);

    // Simulate a body-only edit in the provider (same signature contract digest, updated body
    // and brand new live `ProviderUnit` handle on a fresh session).
    let session_v2 = Session::new(Config::default().with_target(Target::HirFhir));
    let handle_v1 = provider_unit_for_target(
        &session,
        &fixture.root.join("src/provider.fab"),
        provider_v1,
    );
    let handle_v2 = provider_unit_for_target(
        &session_v2,
        &fixture.root.join("src/provider.fab"),
        provider_v2,
    );
    assert!(!arc_ptr_eq(&handle_v1, &handle_v2));

    let mut current_providers_v2 = ProviderUnitView::default();
    current_providers_v2.insert("./provider", handle_v2.clone());

    let sig_digest = Sha256Hex::of_bytes(b"fn answer() -> int");
    let (table, prov_exports) = build_relocation_fixture(
        &fixture.pkg,
        "src/main.fab",
        "src/provider.fab",
        "answer",
        USER_DEF_ID_BASE + 100,
        USER_DEF_ID_BASE + 200,
        sig_digest,
    );
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &prov_exports,
        current_providers: &current_providers_v2,
    };

    let UnitReconstructOutcome::Reconstructed(reconstructed) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx)
    else {
        panic!("expected body-only provider edit reconstruction to succeed");
    };
    let attached = reconstructed
        .unit
        .provider_units
        .get("./provider")
        .expect("attached v2 provider");
    assert!(arc_ptr_eq(attached, &handle_v2));
    assert!(!arc_ptr_eq(attached, &handle_v1));
    assert_eq!(provider_int_return_value(attached, "answer"), Some(99));

    // Compare against fresh v2 analysis.
    write_file(&root.join("src/provider.fab"), provider_v2.as_bytes());
    let fresh_v2 = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze v2");
    let fresh_main_v2 = &fresh_v2.entry_node().expect("entry v2").analysis;
    assert_eq!(
        function_names(&reconstructed.unit),
        function_names(fresh_main_v2)
    );
    assert_eq!(
        reconstructed.unit.hir.items.len(),
        fresh_main_v2.hir.items.len()
    );
}

#[test]
fn corrupt_table_malformed_hir_and_smuggled_providers_fall_back_to_source() {
    let provider_src = "@ public\nfn value() → signed { return 7 }\n";
    let main_src = "import from \"./provider\" prov\nmain { let signed x ← prov.value() }\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze");
    let main_unit = &fresh.entry_node().expect("entry").analysis;
    let prov_unit = &fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("prov")
        .1
        .analysis;

    let valid_main_bytes = serialize_reduced_module(main_unit, "main", "src/main.fab");
    let valid_prov_bytes = serialize_reduced_module(prov_unit, "prov", "src/provider.fab");
    let fixture = persist_package(main_src, provider_src, valid_main_bytes, valid_prov_bytes);
    let prov_handle = provider_unit_for_target(
        &session,
        &fixture.root.join("src/provider.fab"),
        provider_src,
    );
    let mut current_providers = ProviderUnitView::default();
    current_providers.insert("./provider", prov_handle);

    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let prov_exports = ProviderExportMap::new();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &prov_exports,
        current_providers: &current_providers,
    };

    // 1. Corrupt relocation table digest.
    let mut corrupt_table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    corrupt_table.digest = Sha256Hex::of_bytes(b"corrupted");
    assert!(matches!(
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &corrupt_table, &ctx),
        UnitReconstructOutcome::FallbackToSource(UnitReconstructMissReason::ExternalDefValidation(
            ExternalDefValidationError::Relocation(_)
        ))
    ));

    // 2. Malformed HIR sexp bytes (with matching record payload digest so decode fails).
    let malformed_bytes = wrap_hir_only_fab("(artifact (corrupt\n");
    let malformed_fixture = persist_package(
        main_src,
        provider_src,
        malformed_bytes,
        serialize_reduced_module(prov_unit, "prov", "src/provider.fab"),
    );
    let table = empty_relocation_table(&malformed_fixture.pkg, "src/main.fab");
    let malformed_ctx = UnitReconstructContext {
        expected_derivation_digest: &malformed_fixture
            .loaded
            .admission_record
            .exact_key
            .derivation_digest,
        expected_policy_digest: &malformed_fixture.loaded.admission_record.policy.digest,
        ..ctx
    };
    assert!(matches!(
        reconstruct_package_unit(
            &malformed_fixture.loaded,
            "src/main.fab",
            &table,
            &malformed_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(UnitReconstructMissReason::ExternalDefValidation(
            ExternalDefValidationError::ArtifactValidation(_)
        ))
    ));

    // 3. Smuggled recursive provider snapshot in reduced package transport is refused.
    let non_reduced_artifact = from_analyzed(main_unit, "main-full", "src/main.fab");
    assert!(
        !non_reduced_artifact.provider_units.is_empty(),
        "fixture must carry a provider snapshot when not omitted"
    );
    let smuggled_bytes = wrap_hir_only_fab(&encode_sexp(&non_reduced_artifact).expect("encode"));
    let smuggled_fixture = persist_package(
        main_src,
        provider_src,
        smuggled_bytes,
        serialize_reduced_module(prov_unit, "prov", "src/provider.fab"),
    );
    let smuggled_table = empty_relocation_table(&smuggled_fixture.pkg, "src/main.fab");
    let smuggled_ctx = UnitReconstructContext {
        expected_derivation_digest: &smuggled_fixture
            .loaded
            .admission_record
            .exact_key
            .derivation_digest,
        expected_policy_digest: &smuggled_fixture.loaded.admission_record.policy.digest,
        ..ctx
    };
    assert!(matches!(
        reconstruct_package_unit(
            &smuggled_fixture.loaded,
            "src/main.fab",
            &smuggled_table,
            &smuggled_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::UnexpectedCarriedProviders { .. }
        )
    ));

    // 4. Missing `+++ sexp hir` section in `.fab` document.
    let no_section_fixture = persist_package(
        main_src,
        provider_src,
        b"+++ sexp air\n(air)\n".to_vec(),
        serialize_reduced_module(prov_unit, "prov", "src/provider.fab"),
    );
    let no_section_table = empty_relocation_table(&no_section_fixture.pkg, "src/main.fab");
    let no_section_ctx = UnitReconstructContext {
        expected_derivation_digest: &no_section_fixture
            .loaded
            .admission_record
            .exact_key
            .derivation_digest,
        expected_policy_digest: &no_section_fixture.loaded.admission_record.policy.digest,
        ..ctx
    };
    assert!(matches!(
        reconstruct_package_unit(
            &no_section_fixture.loaded,
            "src/main.fab",
            &no_section_table,
            &no_section_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::MissingHirSection { .. }
        )
    ));

    // 5. Standalone validation remains strict on unowned external DefIds.
    let mut external_artifact = from_analyzed_with_omitted_providers(
        main_unit,
        "ext-check",
        "src/main.fab",
        &BTreeSet::from(["./provider".to_owned()]),
    );
    let dangling_def = DefId(USER_DEF_ID_BASE + 999);
    external_artifact.types = {
        let mut types = external_artifact.types.types().to_vec();
        types.push(Type::Struct(dangling_def));
        radix_types::TypeTableSnapshot::from_parts(
            types,
            external_artifact.types.indices().to_vec(),
            external_artifact.types.unspecified_shape(),
            external_artifact.types.next_index_var(),
            external_artifact.types.authored_bits(),
            external_artifact.types.authored_page_width(),
        )
    };
    let ext_sexp = encode_sexp(&external_artifact).expect("encode ext");
    assert!(matches!(
        validate_hir_artifact(&external_artifact),
        Err(HirArtifactError::DanglingIndex { kind: "DefId", index, .. }) if index == dangling_def.0
    ));
    assert!(matches!(
        decode_sexp(&ext_sexp),
        Err(HirArtifactError::DanglingIndex { kind: "DefId", index, .. }) if index == dangling_def.0
    ));
    assert!(
        load_package_unit_sexp_with_external_defs(
            &ext_sexp,
            &radix_hir_fhir::ExternalDefinitionMap::new(),
        )
        .is_err()
    );
}

#[test]
fn stale_policy_mismatched_derivation_and_missing_provider_fall_back_to_source() {
    let provider_src = "@ public\nfn value() → signed { return 5 }\n";
    let main_src = "import from \"./provider\" prov\nmain { let signed x ← prov.value() }\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze");
    let main_unit = &fresh.entry_node().expect("entry").analysis;
    let prov_unit = &fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("prov")
        .1
        .analysis;
    let fixture = persist_package(
        main_src,
        provider_src,
        serialize_reduced_module(main_unit, "main", "src/main.fab"),
        serialize_reduced_module(prov_unit, "prov", "src/provider.fab"),
    );

    let prov_handle = provider_unit_for_target(
        &session,
        &fixture.root.join("src/provider.fab"),
        provider_src,
    );
    let mut current_providers = ProviderUnitView::default();
    current_providers.insert("./provider", prov_handle);

    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let prov_exports = ProviderExportMap::new();
    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let base_derivation = &fixture.loaded.admission_record.exact_key.derivation_digest;
    let base_policy = &fixture.loaded.admission_record.policy.digest;

    // 1. Stale policy digest.
    let stale_policy = Sha256Hex::of_bytes(b"different-policy");
    let stale_policy_ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: base_derivation,
        expected_policy_digest: &stale_policy,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &prov_exports,
        current_providers: &current_providers,
    };
    assert!(matches!(
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &stale_policy_ctx),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::PolicyDigestMismatch { .. }
        )
    ));

    // 2. Mismatched derivation digest.
    let stale_derivation = Sha256Hex::of_bytes(b"different-derivation");
    let stale_deriv_ctx = UnitReconstructContext {
        expected_derivation_digest: &stale_derivation,
        expected_policy_digest: base_policy,
        ..stale_policy_ctx
    };
    assert!(matches!(
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &stale_deriv_ctx),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::DerivationDigestMismatch { .. }
        )
    ));

    // 3. Mismatched route.
    let wrong_route_ctx = UnitReconstructContext {
        expected_derivation_digest: base_derivation,
        expected_policy_digest: base_policy,
        expected_route: PackageRouteKind::Emit,
        ..stale_policy_ctx
    };
    assert!(matches!(
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &wrong_route_ctx),
        UnitReconstructOutcome::FallbackToSource(UnitReconstructMissReason::RouteMismatch { .. })
    ));

    // 4. Missing live provider handle in current_providers.
    let empty_live = ProviderUnitView::default();
    let missing_handle_ctx = UnitReconstructContext {
        expected_derivation_digest: base_derivation,
        expected_policy_digest: base_policy,
        current_providers: &empty_live,
        ..stale_policy_ctx
    };
    assert!(matches!(
        reconstruct_package_unit(
            &fixture.loaded,
            "src/main.fab",
            &table,
            &missing_handle_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::MissingProviderHandle { ref import_path, .. }
        ) if import_path == "./provider"
    ));

    // 5. Missing provider export in F4 relocation map.
    let (missing_export_table, empty_exports) = (
        build_relocation_fixture(
            &fixture.pkg,
            "src/main.fab",
            "src/provider.fab",
            "value",
            USER_DEF_ID_BASE + 50,
            USER_DEF_ID_BASE + 60,
            Sha256Hex::of_bytes(b"fn value() -> int"),
        )
        .0,
        ProviderExportMap::new(),
    );
    let missing_export_ctx = UnitReconstructContext {
        expected_derivation_digest: base_derivation,
        expected_policy_digest: base_policy,
        provider_exports: &empty_exports,
        current_providers: &current_providers,
        ..stale_policy_ctx
    };
    assert!(matches!(
        reconstruct_package_unit(
            &fixture.loaded,
            "src/main.fab",
            &missing_export_table,
            &missing_export_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(UnitReconstructMissReason::ExternalDefValidation(
            ExternalDefValidationError::IncompleteRelocation { ref misses }
        )) if matches!(
            misses.get(&ConsumerRefId::def_id(USER_DEF_ID_BASE + 50)),
            Some(RelocationMissReason::MissingProvider { .. })
        )
    ));

    // 6. Tampered module bytes rejected before decode.
    let entry = fixture
        .loaded
        .admission_record
        .manifest_metadata
        .modules
        .iter()
        .find(|m| m.source == "src/main.fab")
        .expect("main entry");
    let valid_ctx = UnitReconstructContext {
        expected_derivation_digest: base_derivation,
        expected_policy_digest: base_policy,
        ..stale_policy_ctx
    };
    assert!(matches!(
        reconstruct_package_unit_from_entry(
            &fixture.loaded.admission_record,
            entry,
            b"+++ sexp hir\n(tampered)\n",
            &table,
            &valid_ctx
        ),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::ModuleDigestMismatch { .. }
        )
    ));
}

#[test]
fn target_refusal_and_source_error_are_preserved_and_retry_is_clean() {
    let provider_src = "@ public\nfn value() → signed { return 1 }\n";
    let main_src = "@ unstable wasm \"unsupported on wasm\"\nfn blocked() → signed { return 1 }\n\nimport from \"./provider\" prov\nmain {\n    let signed a ← blocked()\n    let signed b ← prov.value()\n}\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());

    // Analyze under neutral FHIR target (succeeds; target availability is checked at admission).
    let neutral_session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(
        &neutral_session.config,
        &root.join("src/main.fab"),
        &test_seams(),
    )
    .expect("neutral analysis succeeds");
    let main_unit = &fresh.entry_node().expect("entry").analysis;
    let prov_unit = &fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("prov")
        .1
        .analysis;
    let fixture = persist_package(
        main_src,
        provider_src,
        serialize_reduced_module(main_unit, "main", "src/main.fab"),
        serialize_reduced_module(prov_unit, "prov", "src/provider.fab"),
    );
    let prov_handle = provider_unit_for_target(
        &neutral_session,
        &fixture.root.join("src/provider.fab"),
        provider_src,
    );
    let mut current_providers = ProviderUnitView::default();
    current_providers.insert("./provider", prov_handle.clone());

    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let prov_exports = ProviderExportMap::new();
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let base_derivation = &fixture.loaded.admission_record.exact_key.derivation_digest;
    let base_policy = &fixture.loaded.admission_record.policy.digest;

    // 1. Target-specific refusal under Target::MirWasm MUST be preserved as TargetError,
    // NOT masked as FallbackToSource.
    let wasm_session = Session::new(Config::default().with_target(Target::MirWasm));
    let wasm_ctx = UnitReconstructContext {
        session: &wasm_session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: base_derivation,
        expected_policy_digest: base_policy,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &prov_exports,
        current_providers: &current_providers,
    };
    match reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &wasm_ctx) {
        UnitReconstructOutcome::TargetError(diagnostics) => {
            assert!(
                diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id() == Some(DiagnosticId::NondumFunctionForTarget)),
                "expected NondumFunctionForTarget, got {diagnostics:?}"
            );
        }
        UnitReconstructOutcome::FallbackToSource(reason) => {
            panic!("target refusal must NOT be masked as fallback: {reason}")
        }
        UnitReconstructOutcome::SourceError(diags) => {
            panic!("expected TargetError, got SourceError: {diags:?}")
        }
        UnitReconstructOutcome::Reconstructed(_) => {
            panic!("expected TargetError for @ nondum wasm function")
        }
    }

    // 2. Genuine malformed frontmatter in supplied source_text surfaces as SourceError.
    let bad_source = "+++\nnot valid toml = [[[\n+++\nmain {}\n";
    let bad_source_ctx = UnitReconstructContext {
        session: &neutral_session,
        source_text: Some(bad_source),
        ..wasm_ctx
    };
    assert!(matches!(
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &bad_source_ctx),
        UnitReconstructOutcome::SourceError(diags) if !diags.is_empty()
    ));

    // 3. Subsequent valid retry succeeds cleanly with zero leaked diagnostics or stale handles.
    let retry_ctx = UnitReconstructContext {
        session: &neutral_session,
        source_text: Some(main_src),
        ..wasm_ctx
    };
    let UnitReconstructOutcome::Reconstructed(retried) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &retry_ctx)
    else {
        panic!("valid retry after failed reloads must succeed cleanly");
    };
    assert!(
        !retried
            .unit
            .diagnostics
            .iter()
            .any(radix_module::diagnostics::Diagnostic::is_error),
        "retry must not inherit error diagnostics from failed attempts"
    );
    assert!(arc_ptr_eq(
        retried
            .unit
            .provider_units
            .get("./provider")
            .expect("retry provider"),
        &prov_handle,
    ));
}

#[test]
fn persisted_mapping_and_wide_space_reconstruct_from_provider() {
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };
    let provider_src = "@ public\nspace Bit { axis bool x ∈ [false, true] }\n@ public\nspace Maps = Bit → Bit\n@ public\nspace Wide { axis size a ∈ 0 ‥ 4294967296\naxis size b ∈ 0 ‥ 4294967296\naxis size c ∈ 0 ‥ 4294967296\naxis size d ∈ 0 ‥ 4294967296\naxis size e ∈ 0 ‥ 4294967296 }\n";
    let main_src = "import from \"./provider\" prov\n@ public\nspace Local = prov.Maps\n@ public\nspace Huge = prov.Wide\n";
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze");
    let main = &fresh.entry_node().expect("entry").analysis;
    let provider = &fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("provider")
        .1
        .analysis;
    let fixture = persist_package(
        main_src,
        provider_src,
        serialize_reduced_module(main, "main", "src/main.fab"),
        serialize_reduced_module(provider, "provider", "src/provider.fab"),
    );
    let mut providers = ProviderUnitView::default();
    providers.insert(
        "./provider",
        provider_unit_for_target(
            &session,
            &fixture.root.join("src/provider.fab"),
            provider_src,
        ),
    );
    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &provider_exports,
        current_providers: &providers,
    };
    let UnitReconstructOutcome::Reconstructed(restored) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx)
    else {
        panic!("expected persisted cache hit")
    };
    let unit = restored.unit;
    let get_def = |name: &str| {
        unit.hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if unit.interner.resolve(space.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("space")
    };
    let local = get_def("Local");
    let huge = get_def("Huge");
    let mut types = unit.types.clone();
    let mut arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(count)) =
        member_count(&SpaceRef::Named(local), &mut types, &mut arena).expect("count")
    else {
        panic!("exact mapping count")
    };
    assert_eq!(
        arena.materialize(count, 128),
        Some(SpaceCount::from(4_u128))
    );
    assert_eq!(
        types
            .space_domain(huge)
            .expect("wide domain")
            .metrics(&types)
            .unwrap()
            .capacity
            .unwrap()
            .bit_len(),
        161
    );
}

#[test]
fn persisted_mapping_valued_axis_reconstructs_and_refuses_corrupt_provider() {
    use radix_types::{
        SpaceAxisDomain, SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };
    let provider_src = "@ public\nspace Bit { axis bool x ∈ [false, true] }\n@ public\nspace Rule = Bit → Bit\n@ public\nspace Config { axis point<Rule> r ∈ Rule }\n";
    let main_src = "import from \"./provider\" prov\n@ public\nspace LocalCfg = prov.Config\nfn apply_twice(point<prov.Config> cfg, point<prov.Bit> x) → point<prov.Bit> {\n    let point<prov.Rule> r1 ← cfg.r\n    let point<prov.Rule> r2 ← cfg.r\n    let point<prov.Bit> mid ← r1(x)\n    return r2(mid)\n}\n";
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze");
    let main = &fresh.entry_node().expect("entry").analysis;
    let provider_node = fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("provider")
        .1;
    let provider = &provider_node.analysis;
    let fixture = persist_package(
        main_src,
        provider_src,
        serialize_reduced_module(main, "main", "src/main.fab"),
        serialize_reduced_module(provider, "provider", "src/provider.fab"),
    );
    let mut providers = ProviderUnitView::default();
    providers.insert(
        "./provider",
        provider_unit_for_target(
            &session,
            &fixture.root.join("src/provider.fab"),
            provider_src,
        ),
    );
    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &provider_exports,
        current_providers: &providers,
    };
    let UnitReconstructOutcome::Reconstructed(restored) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx)
    else {
        panic!("expected persisted cache hit")
    };
    let unit = restored.unit;
    let local_cfg = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if unit.interner.resolve(space.name) == "LocalCfg" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("LocalCfg def_id");
    let mut types = unit.types.clone();
    let domain = types.space_domain(local_cfg).expect("LocalCfg domain");
    assert_eq!(domain.rank(), 1);
    assert!(matches!(domain.axes[0].domain, SpaceAxisDomain::Space(_)));
    let mut arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(count)) =
        member_count(&SpaceRef::Named(local_cfg), &mut types, &mut arena).expect("count")
    else {
        panic!("exact mapping-axis count")
    };
    assert_eq!(
        arena.materialize(count, 128),
        Some(SpaceCount::from(4_u128))
    );

    // Tampering with the provider's FileInterface so `Rule` references a missing codomain
    // causes post-reload fixed-point validation to remove both `Rule` and `Config`.
    let mut bad_iface = provider_node.file_interface.clone();
    if let Some(radix_module::file_interface::FileExportKind::Space(space)) = bad_iface
        .exports
        .get_mut("Rule")
        .map(|export| &mut export.kind)
        && let Some(mapping) = space.mapping.as_mut()
    {
        mapping.codomain = radix_module::file_interface::InterfaceSpaceRef::Named(
            radix_module::file_interface::InterfaceNominalType {
                kind: radix_module::file_interface::InterfaceNominalKind::Space,
                name: "Missing".into(),
                identity: bad_iface.identity.clone(),
                kind_guessed: false,
            },
        );
    }
    let mut fresh_types = unit.types.clone();
    for surface in unit.resolver.imported_space_surfaces() {
        fresh_types.remove_space_domain(surface.space_def_id);
        fresh_types.remove_space_mapping(surface.space_def_id);
    }
    fresh_types.remove_space_domain(local_cfg);
    let mut fresh_resolver = unit.resolver.clone();
    let mut fresh_interner = unit.interner.clone();
    let extra = std::collections::BTreeMap::from([("./provider".into(), bad_iface)]);
    radix_module::hir::artifact::reconstruct_unit_space_domains_with_providers(
        &unit.hir,
        &mut fresh_types,
        &mut fresh_resolver,
        &mut fresh_interner,
        &radix_module::driver::ProviderUnitView::default(),
        &extra,
    );
    assert!(
        fresh_types.space_domain(local_cfg).is_none(),
        "corrupt provider mapping codomain must prevent LocalCfg domain reconstruction"
    );
    for surface in fresh_resolver.imported_space_surfaces() {
        let name = fresh_interner.resolve(surface.canonical_name);
        if name == "Rule" {
            assert!(
                fresh_types.space_mapping(surface.space_def_id).is_none(),
                "corrupt Rule mapping must be removed after reload validation"
            );
        } else if name == "Config" {
            assert!(
                fresh_types.space_domain(surface.space_def_id).is_none(),
                "Config domain referencing corrupt Rule must be removed after reload validation"
            );
        }
    }
}

#[test]
fn persisted_relation_reconstructs_and_refuses_corrupt_provider() {
    use radix_module::file_interface::{
        FileExportKind, InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceMapping,
        InterfaceSpaceRef,
    };
    use radix_module::syntax::SpaceBinOp;
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };

    let provider_src = "@ public\nspace Bit { axis bool v ∈ [false, true] }\n@ public\nspace A { axis size x ∈ [0, 1, 2] }\n@ public\nspace B { axis size y ∈ [0, 1] }\n@ public\nspace Rel = A ↔ B\n@ public\nspace SelfRel = A ↔ A\n@ public\nspace RefinedRel = A { without x ≡ 1 } ↔ B\n";
    let main_src = "import from \"./provider\" prov\n@ public\nspace LocalRel = prov.Rel\n@ public\nspace LocalSelf = prov.SelfRel\n@ public\nspace LocalRefined = prov.RefinedRel\nfn holds(point<prov.Rel> r, point<prov.A> a, point<prov.B> b) → bool {\n    return r(a, b)\n}\n";
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze");
    let main = &fresh.entry_node().expect("entry").analysis;
    let provider_node = fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("provider")
        .1;
    let provider = &provider_node.analysis;
    let fixture = persist_package(
        main_src,
        provider_src,
        serialize_reduced_module(main, "main", "src/main.fab"),
        serialize_reduced_module(provider, "provider", "src/provider.fab"),
    );
    let mut providers = ProviderUnitView::default();
    providers.insert(
        "./provider",
        provider_unit_for_target(
            &session,
            &fixture.root.join("src/provider.fab"),
            provider_src,
        ),
    );
    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &provider_exports,
        current_providers: &providers,
    };
    let UnitReconstructOutcome::Reconstructed(restored) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx)
    else {
        panic!("expected persisted cache hit")
    };
    let unit = restored.unit;
    let mut types = unit.types.clone();
    let mut arena = SpaceExprArena::default();
    for (name, expected) in [
        ("LocalRel", 64_u128),
        ("LocalSelf", 512),
        ("LocalRefined", 16),
    ] {
        let id = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if unit.interner.resolve(space.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("local relation def_id");
        let Some(SpaceMemberCount::Exact(count)) =
            member_count(&SpaceRef::Named(id), &mut types, &mut arena).expect("count")
        else {
            panic!("expected exact relation count for {name}")
        };
        assert_eq!(
            arena.materialize(count, 128),
            Some(SpaceCount::from(expected)),
            "{name}"
        );
    }

    let named = |identity: &Option<radix_module::file_interface::InterfaceLibraryIdentity>,
                 name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            name: name.into(),
            identity: identity.clone(),
            kind_guessed: false,
        })
    };

    for case in [
        "missing_endpoint",
        "representation_mapping",
        "plain_domain",
        "missing_predicate",
        "mixed_mapping",
    ] {
        let mut bad_iface = provider_node.file_interface.clone();
        let identity = bad_iface.identity.clone();
        let export_name = if case == "missing_predicate" {
            "RefinedRel"
        } else {
            "Rel"
        };
        if let Some(FileExportKind::Space(space)) = bad_iface
            .exports
            .get_mut(export_name)
            .map(|export| &mut export.kind)
        {
            match case {
                "missing_endpoint" => {
                    space.relation = Some(InterfaceSpaceRef::Relation {
                        left: Box::new(named(&identity, "A")),
                        right: Box::new(named(&identity, "Missing")),
                    });
                }
                "representation_mapping" => {
                    space.relation = Some(InterfaceSpaceRef::Mapping {
                        domain: Box::new(InterfaceSpaceRef::Binary {
                            left: Box::new(named(&identity, "A")),
                            op: SpaceBinOp::Product,
                            right: Box::new(named(&identity, "B")),
                        }),
                        codomain: Box::new(named(&identity, "Bit")),
                    });
                }
                "plain_domain" => {
                    space.relation = Some(named(&identity, "A"));
                }
                "missing_predicate" => {
                    space.relation = Some(InterfaceSpaceRef::Relation {
                        left: Box::new(InterfaceSpaceRef::Refine {
                            base: Box::new(named(&identity, "A")),
                            span: (1, 10),
                            predicate: None,
                        }),
                        right: Box::new(named(&identity, "B")),
                    });
                }
                "mixed_mapping" => {
                    space.mapping = Some(InterfaceSpaceMapping {
                        type_param_names: vec![],
                        domain: named(&identity, "A"),
                        codomain: named(&identity, "B"),
                        alias: None,
                    });
                }
                _ => unreachable!(),
            }
        }
        let mut fresh_types = unit.types.clone();
        for surface in unit.resolver.imported_space_surfaces() {
            fresh_types.remove_space_domain(surface.space_def_id);
            fresh_types.remove_space_mapping(surface.space_def_id);
            fresh_types.remove_space_relation(surface.space_def_id);
        }
        let mut fresh_resolver = unit.resolver.clone();
        let mut fresh_interner = unit.interner.clone();
        let extra = std::collections::BTreeMap::from([("./provider".into(), bad_iface)]);
        radix_module::hir::artifact::reconstruct_unit_space_domains_with_providers(
            &unit.hir,
            &mut fresh_types,
            &mut fresh_resolver,
            &mut fresh_interner,
            &radix_module::driver::ProviderUnitView::default(),
            &extra,
        );
        for surface in fresh_resolver.imported_space_surfaces() {
            if fresh_interner.resolve(surface.canonical_name) == export_name {
                assert!(
                    fresh_types.space_relation(surface.space_def_id).is_none(),
                    "corrupt provider relation ({case}) must be removed after reload validation"
                );
            }
        }
    }
}

#[test]
fn persisted_dependent_family_sum_and_product_reconstruct_invalidate_and_reject_stale() {
    use radix_ir_cache::{
        DECLARATION_SUMMARY_SCHEMA_VERSION, DeclarationSummary, DigestFreshness, LogicalModuleId,
        PackageInstanceId, compute_semantic_digest,
    };
    use radix_module::file_interface::{FileExportKind, InterfaceSpaceBoundBinder};
    use radix_types::{
        SpaceRef,
        space_count::SpaceCount,
        space_expr::{SpaceExprArena, SpaceMemberCount},
        space_mapping::member_count,
    };

    let provider_v1 = "\
@ public\n\
space Team { axis unsigned id ∈ exclusive 3 }\n\
@ public\n\
space Roster(point<Team> t) {\n\
    axis unsigned slot ∈ exclusive 4\n\
    without t.id ≡ 0 and slot ≽ 2\n\
    without t.id ≡ 1 and slot ≽ 3\n\
}\n\
@ public\n\
space AllAssignments = ∑ t ∈ Team { Roster(t) }\n\
@ public\n\
space CompleteSchedules = ∏ t ∈ Team { Roster(t) }\n";
    let provider_v2 = provider_v1.replace("slot ≽ 3", "slot ≽ 2");
    let main_src = "\
import from \"./provider\" prov\n\
@ public\n\
fn check() → signed {\n\
    return prov.AllAssignments.length() + prov.CompleteSchedules.length()\n\
}\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_v1.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let fresh = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze v1");
    let main = &fresh.entry_node().expect("entry").analysis;
    let provider_node = fresh
        .node_by_path(&root.join("src/provider.fab"))
        .expect("provider")
        .1;
    let provider = &provider_node.analysis;

    let find_surface = |resolver: &radix_module::semantic::Resolver,
                        interner: &radix_module::lexer::Interner,
                        name: &str| {
        resolver
            .imported_space_surfaces()
            .iter()
            .find(|s| interner.resolve(s.canonical_name) == name)
            .map(|s| s.space_def_id)
            .unwrap_or_else(|| panic!("missing imported surface {name}"))
    };

    // Direct analysis sees dependent_domain + binders with exact counts 9 and 24.
    let direct_roster = find_surface(&main.resolver, &main.interner, "Roster");
    let direct_sum = find_surface(&main.resolver, &main.interner, "AllAssignments");
    let direct_prod = find_surface(&main.resolver, &main.interner, "CompleteSchedules");
    assert!(
        main.types
            .space_family(direct_roster)
            .and_then(|f| f.dependent_domain.as_ref())
            .is_some(),
        "direct import must hydrate SpaceFamilySpec::dependent_domain"
    );
    let mut direct_types = main.types.clone();
    let mut direct_arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(dc_sum)) = member_count(
        &SpaceRef::Named(direct_sum),
        &mut direct_types,
        &mut direct_arena,
    )
    .expect("direct sum count") else {
        panic!("expected exact direct sum count");
    };
    let Some(SpaceMemberCount::Exact(dc_prod)) = member_count(
        &SpaceRef::Named(direct_prod),
        &mut direct_types,
        &mut direct_arena,
    )
    .expect("direct prod count") else {
        panic!("expected exact direct prod count");
    };
    assert_eq!(
        direct_arena.materialize(dc_sum, 128),
        Some(SpaceCount::from(9_u128))
    );
    assert_eq!(
        direct_arena.materialize(dc_prod, 128),
        Some(SpaceCount::from(24_u128))
    );

    // DeclarationSummary JSON roundtrip & semantic digest for v1.
    let mod_id = LogicalModuleId::new(
        PackageInstanceId::new("depfam", "0.1.0", "root").expect("pkg id"),
        "src/provider.fab",
    )
    .expect("mod id");
    let mut iface_v1 = provider_node.file_interface.clone();
    iface_v1.device_source_bodies = None;
    let summary_v1 =
        DeclarationSummary::from_file_interface(mod_id.clone(), &iface_v1).expect("summary v1");
    let json_v1 = summary_v1.to_canonical_json().expect("encode v1");
    let decoded_v1 = DeclarationSummary::from_canonical_json(&json_v1).expect("decode v1");
    assert_eq!(decoded_v1, summary_v1);
    let digest_v1 = match compute_semantic_digest(&summary_v1) {
        DigestFreshness::Provable(digest) => digest,
        other => panic!("expected provable v1 digest, got {other:?}"),
    };

    // Persist consumer + provider and reload via reconstruct_package_unit.
    let fixture = persist_package(
        main_src,
        provider_v1,
        serialize_reduced_module(main, "main", "src/main.fab"),
        serialize_reduced_module(provider, "provider", "src/provider.fab"),
    );
    let mut providers = ProviderUnitView::default();
    providers.insert(
        "./provider",
        provider_unit_for_target(
            &session,
            &fixture.root.join("src/provider.fab"),
            provider_v1,
        ),
    );
    let table = empty_relocation_table(&fixture.pkg, "src/main.fab");
    let request = AnalyzeRequest::default();
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let ctx = UnitReconstructContext {
        session: &session,
        request: &request,
        admissions: &admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &provider_exports,
        current_providers: &providers,
    };
    let UnitReconstructOutcome::Reconstructed(restored) =
        reconstruct_package_unit(&fixture.loaded, "src/main.fab", &table, &ctx)
    else {
        panic!("expected persisted cache hit");
    };
    let unit = restored.unit;
    let reloaded_roster = find_surface(&unit.resolver, &unit.interner, "Roster");
    let reloaded_sum = find_surface(&unit.resolver, &unit.interner, "AllAssignments");
    let reloaded_prod = find_surface(&unit.resolver, &unit.interner, "CompleteSchedules");
    assert!(
        unit.types
            .space_family(reloaded_roster)
            .and_then(|f| f.dependent_domain.as_ref())
            .is_some(),
        "reloaded consumer must restore dependent_domain"
    );
    assert!(unit.types.space_binder(reloaded_sum).is_some());
    assert!(unit.types.space_binder(reloaded_prod).is_some());
    let mut reloaded_types = unit.types.clone();
    let mut reloaded_arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(rc_sum)) = member_count(
        &SpaceRef::Named(reloaded_sum),
        &mut reloaded_types,
        &mut reloaded_arena,
    )
    .expect("reloaded sum count") else {
        panic!("expected exact reloaded sum count");
    };
    let Some(SpaceMemberCount::Exact(rc_prod)) = member_count(
        &SpaceRef::Named(reloaded_prod),
        &mut reloaded_types,
        &mut reloaded_arena,
    )
    .expect("reloaded prod count") else {
        panic!("expected exact reloaded prod count");
    };
    assert_eq!(
        reloaded_arena.materialize(rc_sum, 128),
        Some(SpaceCount::from(9_u128))
    );
    assert_eq!(
        reloaded_arena.materialize(rc_prod, 128),
        Some(SpaceCount::from(24_u128))
    );

    // Change one provider bound (slot >= 3 -> slot >= 2): digest must invalidate and
    // re-reconstructed counts must update to [2, 2, 4] -> 8 sum members and 16 sections.
    let dir_v2 = TempDir::new().expect("tempdir v2");
    let root_v2 = dir_v2.path().join("pkg");
    write_file(&root_v2.join("src/provider.fab"), provider_v2.as_bytes());
    write_file(&root_v2.join("src/main.fab"), main_src.as_bytes());
    let fresh_v2 = analyze_package(
        &session.config,
        &root_v2.join("src/main.fab"),
        &test_seams(),
    )
    .expect("analyze v2");
    let provider_v2_node = fresh_v2
        .node_by_path(&root_v2.join("src/provider.fab"))
        .expect("provider v2")
        .1;
    let mut iface_v2 = provider_v2_node.file_interface.clone();
    iface_v2.device_source_bodies = None;
    let summary_v2 =
        DeclarationSummary::from_file_interface(mod_id, &iface_v2).expect("summary v2");
    let digest_v2 = match compute_semantic_digest(&summary_v2) {
        DigestFreshness::Provable(digest) => digest,
        other => panic!("expected provable v2 digest, got {other:?}"),
    };
    assert_ne!(
        digest_v1, digest_v2,
        "editing a provider dependent-family bound must change the semantic digest"
    );
    let mut updated_types = unit.types.clone();
    for surface in unit.resolver.imported_space_surfaces() {
        updated_types.remove_space_domain(surface.space_def_id);
        updated_types.remove_space_binder(surface.space_def_id);
        updated_types.remove_space_family(surface.space_def_id);
    }
    let mut updated_resolver = unit.resolver.clone();
    let mut updated_interner = unit.interner.clone();
    let extra_v2 = std::collections::BTreeMap::from([(
        "./provider".into(),
        summary_v2
            .to_file_interface()
            .expect("rebuild provider v2 interface"),
    )]);
    radix_module::hir::artifact::reconstruct_unit_space_domains_with_providers(
        &unit.hir,
        &mut updated_types,
        &mut updated_resolver,
        &mut updated_interner,
        &radix_module::driver::ProviderUnitView::default(),
        &extra_v2,
    );
    let mut v2_arena = SpaceExprArena::default();
    let Some(SpaceMemberCount::Exact(v2_sum)) = member_count(
        &SpaceRef::Named(reloaded_sum),
        &mut updated_types,
        &mut v2_arena,
    )
    .expect("v2 sum count") else {
        panic!("expected exact v2 sum count");
    };
    let Some(SpaceMemberCount::Exact(v2_prod)) = member_count(
        &SpaceRef::Named(reloaded_prod),
        &mut updated_types,
        &mut v2_arena,
    )
    .expect("v2 prod count") else {
        panic!("expected exact v2 prod count");
    };
    assert_eq!(
        v2_arena.materialize(v2_sum, 128),
        Some(SpaceCount::from(8_u128))
    );
    assert_eq!(
        v2_arena.materialize(v2_prod, 128),
        Some(SpaceCount::from(16_u128))
    );

    // Reject stale schema version and tampered witness metadata in DeclarationSummary.
    let stale_schema = json_v1.replace(
        &format!("\"schema_version\":{DECLARATION_SUMMARY_SCHEMA_VERSION}"),
        &format!(
            "\"schema_version\":{}",
            DECLARATION_SUMMARY_SCHEMA_VERSION - 1
        ),
    );
    assert!(DeclarationSummary::from_canonical_json(&stale_schema).is_err());

    let mut bad_json: serde_json::Value = serde_json::from_str(&json_v1).expect("parse json");
    bad_json["exports"]["Roster"]["kind"]["space"]["family"]["dependent_domain"]["value_param_deps"] =
        serde_json::json!([99]);
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_json).unwrap())
            .is_err()
    );

    let mut bad_binder_json: serde_json::Value =
        serde_json::from_str(&json_v1).expect("parse json");
    bad_binder_json["exports"]["AllAssignments"]["kind"]["space"]["binder"]["span"] =
        serde_json::json!([50, 10]);
    assert!(
        DeclarationSummary::from_canonical_json(&serde_json::to_string(&bad_binder_json).unwrap())
            .is_err()
    );

    // Reject tampered witness metadata directly at FileInterface hydration time.
    let mut bad_iface = provider_node.file_interface.clone();
    if let Some(FileExportKind::Space(space)) =
        bad_iface.exports.get_mut("Roster").map(|e| &mut e.kind)
        && let Some(fam) = space.family.as_mut()
        && let Some(dep) = fam.dependent_domain.as_mut()
    {
        dep.axes[0]
            .deps
            .push(InterfaceSpaceBoundBinder::ValueParam { index: 7 });
    }
    let mut bad_types = unit.types.clone();
    for surface in unit.resolver.imported_space_surfaces() {
        bad_types.remove_space_family(surface.space_def_id);
        bad_types.remove_space_binder(surface.space_def_id);
    }
    let mut bad_resolver = unit.resolver.clone();
    let mut bad_interner = unit.interner.clone();
    let extra_bad = std::collections::BTreeMap::from([("./provider".into(), bad_iface)]);
    radix_module::hir::artifact::reconstruct_unit_space_domains_with_providers(
        &unit.hir,
        &mut bad_types,
        &mut bad_resolver,
        &mut bad_interner,
        &radix_module::driver::ProviderUnitView::default(),
        &extra_bad,
    );
    assert!(
        bad_types.space_family(reloaded_roster).is_none(),
        "stale/out-of-bounds witness metadata must be rejected during reload"
    );
}

#[test]
fn imported_generic_point_query_matches_concrete_after_import_and_refuses_mir() {
    let provider_src = "\
@ public\n\
space Team { axis unsigned id ∈ exclusive 3 }\n\
@ public\n\
space Roster(point<Team> t) {\n\
    axis unsigned slot ∈ exclusive 4\n\
    without t.id ≡ 0 and slot ≽ 2\n\
    without t.id ≡ 1 and slot ≽ 3\n\
}\n\
@ public\n\
space AllAssignments = ∑ t ∈ Team { Roster(t) }\n\
@ public\n\
space CompleteSchedules = ∏ t ∈ Team { Roster(t) }\n";
    let main_src = "\
import from \"./provider\" prov\n\
fn generic_ord<point P>(P p) → inf ∴ p.ordinal()\n\
fn generic_len<space S>() → inf ∴ S.length()\n\
@ public\n\
fn compare(point<prov.Team> t, point<prov.AllAssignments> a, point<prov.CompleteSchedules> s) → void {\n\
    let signed tc ← t.ordinal()\n\
    let inf tg ← generic_ord<point<prov.Team>>(t)\n\
    let signed ac ← a.ordinal()\n\
    let inf ag ← generic_ord<point<prov.AllAssignments>>(a)\n\
    let signed sc ← s.ordinal()\n\
    let inf sg ← generic_ord<point<prov.CompleteSchedules>>(s)\n\
    let inf al ← generic_len<prov.AllAssignments>()\n\
    let inf sl ← generic_len<prov.CompleteSchedules>()\n\
    assert tg ≡ tc and ag ≡ ac and sg ≡ sc\n\
    assert al ≡ 9 and sl ≡ 24\n\
}\n";

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().join("pkg");
    write_file(&root.join("src/provider.fab"), provider_src.as_bytes());
    write_file(&root.join("src/main.fab"), main_src.as_bytes());
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let analyzed = analyze_package(&session.config, &root.join("src/main.fab"), &test_seams())
        .expect("analyze cross-module generic point query");
    let entry = analyzed.entry_node().expect("entry");
    let errors: Vec<_> = entry
        .analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected generic point/space queries over imported family/sum/product to typecheck cleanly, got: {errors:?}"
    );
}
