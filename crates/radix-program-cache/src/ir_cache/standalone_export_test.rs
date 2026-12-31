//! End-to-end tests for explicit standalone HIR export from package cache state (`#364`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use radix_hir::{HirItemKind, HirLiteral};
use radix_hir_fhir::{decode_sexp, encode_sexp, validate_hir_artifact};
use radix_module::codegen::Target;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, CarriedProviderUnit, Config, PackageKernelTemplateAdmissions,
    ProviderUnitView, Session, load_portable_hir_document, portable_hir_payload_digest,
};
use radix_module::hir::serialize::{from_analyzed, from_analyzed_with_omitted_providers};
use tempfile::TempDir;

use super::{
    StandaloneExportError, StandaloneExportRequest, StandaloneExportRoute,
    StandaloneExportedDocument, StandaloneModuleSpec, StandaloneProviderTarget,
    export_standalone_hir_document, export_standalone_hir_to_path, standalone_export_support,
};
use crate::analyze::analyze_package;
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::digest::{PayloadDigest, PayloadEncoding, Sha256Hex};
use crate::ir_cache::exact_hit::{
    NegotiatedCapabilities, PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME,
    WholePackageBuildOutcome, WholePackageReuseRequest,
};
use crate::ir_cache::generation_store::{GenerationStore, PinnedGeneration};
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
use crate::ir_cache::projection::{
    DualExportBoundary, PayloadDigestCheck, SignatureTrailerCheck, inspect_integrity_surfaces,
};
use crate::ir_cache::relocation::{ImportedReferenceTable, ProviderExportMap};
use crate::library::LibraryResolver;

fn test_seams() -> crate::analyze::AnalysisSeams {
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
    crate::analyze::AnalysisSeams {
        locale_loader: crate::test_support::test_locale_pack,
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

fn serialize_reduced_module(unit: &AnalyzedModule, label: &str, path: &str) -> Vec<u8> {
    let omitted: BTreeSet<String> = unit
        .provider_units
        .iter()
        .map(|(key, _)| key.to_owned())
        .collect();
    let artifact = from_analyzed_with_omitted_providers(unit, label, path, &omitted);
    assert!(
        artifact.provider_units.is_empty(),
        "reduced package snapshot must omit carried providers for `{path}`"
    );
    let sexp = encode_sexp(&artifact).expect("encode reduced sexp");
    wrap_hir_only_fab(&sexp)
}

fn empty_relocation_table(pkg: &PackageInstanceId, source_path: &str) -> ImportedReferenceTable {
    let module = LogicalModuleId::new(pkg.clone(), source_path).expect("logical module");
    ImportedReferenceTable::new(module, Vec::new()).expect("empty relocation table")
}

fn collect_store_snapshot(root: &Path) -> BTreeMap<PathBuf, u64> {
    let mut entries = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        for item in read_dir {
            let item = item.expect("dir entry");
            let path = item.path();
            let meta = fs::symlink_metadata(&path).expect("metadata");
            if meta.is_dir() {
                stack.push(path);
            } else {
                let rel = path.strip_prefix(root).expect("strip prefix").to_path_buf();
                entries.insert(rel, meta.len());
            }
        }
    }
    entries
}

fn return_int_literal(
    hir: &radix_hir::HirModule,
    interner: &radix_module::lexer::Interner,
    name: &str,
) -> Option<u64> {
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && interner.resolve(func.name) == name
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

struct CachedPackageFixture {
    _cache_dir: TempDir,
    cache_root: PathBuf,
    loaded: LoadedPackageRecord,
    _pinned: PinnedGeneration,
    tables: BTreeMap<String, ImportedReferenceTable>,
}

fn build_and_cache_package(
    files: &[(&str, &str, Vec<String>)],
    imports: &[(&str, &str, &str)],
    entry: &str,
) -> (TempDir, CachedPackageFixture) {
    let src_dir = TempDir::new().expect("source tempdir");
    let cache_dir = TempDir::new().expect("cache tempdir");
    let pkg_root = src_dir.path().join("pkg");
    let cache_root = cache_dir.path().join("cache");

    let entry_rel_to_src = entry.strip_prefix("src/").unwrap_or(entry);
    write_file(
        &pkg_root.join("faber.toml"),
        format!(
            "[package]\nname = \"standalone_demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"{entry_rel_to_src}\"\n"
        )
        .as_bytes(),
    );
    for (source_path, content, _segments) in files {
        write_file(&pkg_root.join(source_path), content.as_bytes());
    }

    let config = Config::default().with_target(Target::HirFhir);
    let analyzed =
        analyze_package(&config, &pkg_root.join(entry), &test_seams()).expect("analyze package");

    let spec = discover_package(&pkg_root.join("faber.toml")).expect("discover package");
    let pkg = PackageInstanceId::new("standalone_demo", "0.1.0", "root").expect("pkg id");
    let resolver = LibraryResolver::with_optional_home(None);
    let observed_imports: Vec<ObservedImport> = imports
        .iter()
        .map(|(from_rel, specifier, alias)| ObservedImport {
            from_file: pkg_root.join(from_rel),
            specifier: (*specifier).to_owned(),
            alias: (*alias).to_owned(),
            import_kind: ImportBindingKind::Named,
        })
        .collect();
    let ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let initial_input = PackageInputFingerprint::capture(&ctx).expect("capture input");
    let request = baseline_request();
    let policy = baseline_policy();
    let profile = policy.tier_lowering.profile.clone();

    let mut emitted_module_digests = BTreeMap::new();
    let mut modules = Vec::new();
    let mut tables = BTreeMap::new();

    for (idx, (source_path, _content, segments)) in files.iter().enumerate() {
        let node = &analyzed
            .node_by_path(&pkg_root.join(source_path))
            .expect("analyzed node")
            .1
            .analysis;
        let bytes = serialize_reduced_module(node, source_path, source_path);
        let digest = PayloadDigest::compute(&bytes, PayloadEncoding::Text);
        emitted_module_digests.insert((*source_path).to_owned(), digest);
        modules.push(ValidatedModuleDocument {
            source_path: (*source_path).to_owned(),
            segments: segments.clone(),
            document_name: format!("module-{idx}.fab"),
            bytes,
            encoding: PayloadEncoding::Text,
            profile: profile.clone(),
            providers: Vec::new(),
            transport_reuse: None,
            frontend_skip: None,
            comptime_reads: None,
        });
        tables.insert(
            (*source_path).to_owned(),
            empty_relocation_table(&pkg, source_path),
        );
    }

    let publish_input = ValidatedPackagePublishInput {
        package_name: "standalone_demo".to_owned(),
        package_kind: Some("bin".to_owned()),
        manifest_toml: None,
        entry: Some(entry.to_owned()),
        modules,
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
    let store = GenerationStore::new(&cache_root);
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
    .expect("publish validated package");

    let pinned = store
        .open_pinned_generation()
        .expect("open pinned")
        .expect("committed generation");
    let loaded = load_validated_package(&pinned).expect("load validated package");
    (
        src_dir,
        CachedPackageFixture {
            _cache_dir: cache_dir,
            cache_root,
            loaded,
            _pinned: pinned,
            tables,
        },
    )
}

fn nested_same_spelling_fixture() -> (TempDir, CachedPackageFixture) {
    let main_src = concat!(
        "import from \"./a/branch\" branch_a\n",
        "import from \"./b/branch\" branch_b\n",
        "main { let signed total ← branch_a.compute() + branch_b.compute() }\n",
    );
    let branch_a_src = concat!(
        "import from \"./util\" util\n",
        "@ public\n",
        "fn compute() → signed { return util.val() }\n",
    );
    let util_a_src = "@ public\nfn val() → signed { return 10 }\n";
    let branch_b_src = concat!(
        "import from \"./util\" util\n",
        "@ public\n",
        "fn compute() → signed { return util.val() }\n",
    );
    let util_b_src = "@ public\nfn val() → signed { return 32 }\n";

    let files = vec![
        ("src/main.fab", main_src, vec!["main".to_owned()]),
        (
            "src/a/branch.fab",
            branch_a_src,
            vec!["a".to_owned(), "branch".to_owned()],
        ),
        (
            "src/a/util.fab",
            util_a_src,
            vec!["a".to_owned(), "util".to_owned()],
        ),
        (
            "src/b/branch.fab",
            branch_b_src,
            vec!["b".to_owned(), "branch".to_owned()],
        ),
        (
            "src/b/util.fab",
            util_b_src,
            vec!["b".to_owned(), "util".to_owned()],
        ),
    ];
    let imports = vec![
        ("src/main.fab", "./a/branch", "branch_a"),
        ("src/main.fab", "./b/branch", "branch_b"),
        ("src/a/branch.fab", "./util", "util"),
        ("src/b/branch.fab", "./util", "util"),
    ];
    build_and_cache_package(&files, &imports, "src/main.fab")
}

fn nested_module_specs<'a>(
    tables: &'a BTreeMap<String, ImportedReferenceTable>,
    analyze_req: &'a AnalyzeRequest,
) -> BTreeMap<String, StandaloneModuleSpec<'a>> {
    let mut specs = BTreeMap::new();
    specs.insert(
        "src/main.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &tables["src/main.fab"],
            request: analyze_req,
            source_text: None,
            import_bindings: BTreeMap::from([
                (
                    "./a/branch".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/a/branch.fab".to_owned(),
                    },
                ),
                (
                    "./b/branch".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/b/branch.fab".to_owned(),
                    },
                ),
            ]),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    specs.insert(
        "src/a/branch.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &tables["src/a/branch.fab"],
            request: analyze_req,
            source_text: None,
            import_bindings: BTreeMap::from([(
                "./util".to_owned(),
                StandaloneProviderTarget::Local {
                    source_path: "src/a/util.fab".to_owned(),
                },
            )]),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    specs.insert(
        "src/b/branch.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &tables["src/b/branch.fab"],
            request: analyze_req,
            source_text: None,
            import_bindings: BTreeMap::from([(
                "./util".to_owned(),
                StandaloneProviderTarget::Local {
                    source_path: "src/b/util.fab".to_owned(),
                },
            )]),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    specs.insert(
        "src/a/util.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &tables["src/a/util.fab"],
            request: analyze_req,
            source_text: None,
            import_bindings: BTreeMap::new(),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    specs.insert(
        "src/b/util.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &tables["src/b/util.fab"],
            request: analyze_req,
            source_text: None,
            import_bindings: BTreeMap::new(),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    specs
}

fn export_request<'a>(
    fixture: &'a CachedPackageFixture,
    session: &'a Session,
    admissions: &'a PackageKernelTemplateAdmissions,
    provider_exports: &'a ProviderExportMap,
    external_providers: &'a ProviderUnitView,
    modules: BTreeMap<String, StandaloneModuleSpec<'a>>,
) -> StandaloneExportRequest<'a> {
    StandaloneExportRequest {
        route: StandaloneExportRoute::PackageCacheHir,
        tier: ArtifactTier::Hir,
        root_source_path: "src/main.fab",
        session,
        admissions,
        expected_derivation_digest: &fixture.loaded.admission_record.exact_key.derivation_digest,
        expected_policy_digest: &fixture.loaded.admission_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        edition: Some("balbus"),
        provider_exports,
        external_providers,
        modules,
    }
}

fn assert_no_temp_files(dir: &Path) {
    let entries: Vec<String> = fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(
        entries.iter().all(|name| !name.ends_with(".tmp")),
        "unexpected leftover temporary files in {}: {entries:?}",
        dir.display()
    );
}

#[test]
fn exports_standalone_with_nested_same_spelling_imports_without_mutating_cache() {
    let (src_dir, fixture) = nested_same_spelling_fixture();
    let cache_before = collect_store_snapshot(&fixture.cache_root);

    // Confirm the raw reduced package document CANNOT stand alone outside the package.
    let reduced_main_bytes = fixture
        .loaded
        .module_bytes("src/main.fab")
        .expect("reduced main blob");
    let reduced_main_text = std::str::from_utf8(reduced_main_bytes).expect("utf8");
    let reduced_err = load_portable_hir_document(
        &Config::default().with_target(Target::HirFhir),
        "main.fab",
        reduced_main_text,
    )
    .err()
    .expect("reduced package document must fail strict standalone loading");
    assert!(
        reduced_err.iter().any(|diag| {
            diag.args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == "missing_carried_provider")
        }),
        "unexpected reduced load diagnostics: {reduced_err:?}"
    );

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        nested_module_specs(&fixture.tables, &analyze_req),
    );

    let out_dir = TempDir::new().expect("isolated export tempdir");
    let out_path = out_dir.path().join("standalone.fab");
    let exported = export_standalone_hir_to_path(&fixture.loaded, &req, &out_path)
        .expect("export standalone HIR document");

    // Repeated export must be byte-identical (zero live analysis_stamp drift).
    let second: StandaloneExportedDocument =
        export_standalone_hir_document(&fixture.loaded, &req).expect("second export");
    assert_eq!(exported.document_bytes, second.document_bytes);
    assert_eq!(exported.payload_sha256, second.payload_sha256);

    // Reduced package cache blob sizes and counts MUST be identical before and after export.
    let cache_after = collect_store_snapshot(&fixture.cache_root);
    assert_eq!(cache_before, cache_after);
    assert_eq!(
        exported.rehydrated_local_providers,
        vec![
            "src/a/branch.fab".to_owned(),
            "src/a/util.fab".to_owned(),
            "src/b/branch.fab".to_owned(),
            "src/b/util.fab".to_owned(),
        ]
    );
    assert!(exported.attached_external_providers.is_empty());

    // J1 integrity report verifies IR-only boundary, matching payload digest, unsigned.
    assert_eq!(
        exported.integrity_report.boundary,
        DualExportBoundary::IrOnlyDocument
    );
    assert_eq!(
        exported
            .integrity_report
            .ir_payload_checks
            .get(&ArtifactTier::Hir),
        Some(&PayloadDigestCheck::Matches {
            digest: exported.payload_sha256.clone(),
        })
    );
    assert_eq!(
        exported.integrity_report.signature_check,
        SignatureTrailerCheck::Unsigned
    );
    assert_no_temp_files(out_dir.path());

    // Delete the entire original package & source providers directory completely!
    let deleted_src_path = src_dir.path().join("pkg/src/a/util.fab");
    drop(src_dir);
    assert!(!deleted_src_path.exists());

    // Move exported artifact into a second isolated temp dir and verify standalone loading.
    let isolated_dir = TempDir::new().expect("second isolated dir");
    let moved_path = isolated_dir.path().join("moved-standalone.fab");
    fs::rename(&out_path, &moved_path).expect("move standalone artifact");
    let moved_bytes = fs::read(&moved_path).expect("read moved artifact");
    let moved_text = std::str::from_utf8(&moved_bytes).expect("utf8");

    // Verify J1 integrity surfaces on the moved bytes.
    let report =
        inspect_integrity_surfaces(&moved_bytes, &BTreeMap::new()).expect("inspect surfaces");
    assert_eq!(report.boundary, DualExportBoundary::IrOnlyDocument);
    assert_eq!(
        report.ir_payload_checks.get(&ArtifactTier::Hir),
        Some(&PayloadDigestCheck::Matches {
            digest: exported.payload_sha256.clone(),
        })
    );
    assert_eq!(report.signature_check, SignatureTrailerCheck::Unsigned);

    // Strict standalone decode_sexp + validate_hir_artifact (zero external defs).
    let decoded = decode_sexp(&exported.sexp_payload).expect("strict decode_sexp");
    validate_hir_artifact(&decoded).expect("strict validate_hir_artifact");

    // Load via portable_hir with source providers deleted/unavailable.
    let loaded_unit = load_portable_hir_document(
        &Config::default().with_target(Target::HirFhir),
        &moved_path.display().to_string(),
        moved_text,
    )
    .expect("load standalone portable HIR outside package");

    // Verify nested same-spelling `./util` imports remained strictly distinct (10 vs 32).
    let branch_a = loaded_unit
        .provider_units
        .get("./a/branch")
        .and_then(CarriedProviderUnit::lock_unit)
        .expect("branch_a provider");
    let util_a = branch_a
        .nested
        .get("./util")
        .and_then(CarriedProviderUnit::lock_unit)
        .expect("branch_a nested ./util");
    let branch_b = loaded_unit
        .provider_units
        .get("./b/branch")
        .and_then(CarriedProviderUnit::lock_unit)
        .expect("branch_b provider");
    let util_b = branch_b
        .nested
        .get("./util")
        .and_then(CarriedProviderUnit::lock_unit)
        .expect("branch_b nested ./util");
    assert_eq!(
        return_int_literal(&util_a.hir, &util_a.interner, "val"),
        Some(10)
    );
    assert_eq!(
        return_int_literal(&util_b.hir, &util_b.interner, "val"),
        Some(32)
    );

    // Also verify package-level loading & MIR lowering with zero source providers on disk.
    #[cfg(feature = "mir-clif")]
    {
        let package = analyze_package(
            &Config::default().with_target(Target::MirClif),
            &moved_path,
            &test_seams(),
        )
        .expect("analyze standalone artifact via package loader");
        let unit = &package.entry_node().expect("entry node").analysis;
        radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        )
        .expect("lower standalone artifact to MIR");
    }
}

#[test]
fn rejects_missing_provider_and_leaves_no_partial_file() {
    let (_src_dir, fixture) = nested_same_spelling_fixture();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();
    let out_dir = TempDir::new().expect("output dir");
    let out_path = out_dir.path().join("standalone.fab");

    // 1. Missing local module spec.
    let mut specs = nested_module_specs(&fixture.tables, &analyze_req);
    specs.remove("src/b/util.fab");
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        specs,
    );
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &out_path),
        Err(StandaloneExportError::MissingModuleSpec { source_path }) if source_path == "src/b/util.fab"
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());

    // 2. Missing local provider blob in loaded package.
    let mut missing_blob_loaded = fixture.loaded.clone();
    missing_blob_loaded.module_blobs.remove("src/a/util.fab");
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        nested_module_specs(&fixture.tables, &analyze_req),
    );
    assert!(matches!(
        export_standalone_hir_to_path(&missing_blob_loaded, &req, &out_path),
        Err(StandaloneExportError::ModuleBlobMissing { source_path }) if source_path == "src/a/util.fab"
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());

    // 3. Missing external provider handle.
    let mut specs = nested_module_specs(&fixture.tables, &analyze_req);
    specs
        .get_mut("src/a/branch.fab")
        .expect("branch_a spec")
        .import_bindings
        .insert(
            "./util".to_owned(),
            StandaloneProviderTarget::External {
                key: "missing:util".to_owned(),
            },
        );
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        specs,
    );
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &out_path),
        Err(StandaloneExportError::MissingExternalProvider { external_key, .. }) if external_key == "missing:util"
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());
}

#[test]
fn rejects_mismatched_provider_digest_and_tampered_blobs() {
    let (_src_dir, fixture) = nested_same_spelling_fixture();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();
    let out_dir = TempDir::new().expect("output dir");
    let out_path = out_dir.path().join("standalone.fab");

    // 1. Pinned digest mismatch on a nested local provider edge.
    let mut specs = nested_module_specs(&fixture.tables, &analyze_req);
    let wrong_digest = PayloadDigest::compute(b"wrong-provider", PayloadEncoding::Text);
    specs
        .get_mut("src/a/branch.fab")
        .expect("branch_a spec")
        .expected_provider_digests
        .insert("./util".to_owned(), wrong_digest);
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        specs,
    );
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &out_path),
        Err(StandaloneExportError::ProviderDigestMismatch { provider_source_path, .. })
            if provider_source_path == "src/a/util.fab"
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());

    // 2. Tampered provider blob bytes inside loaded package.
    let mut tampered = fixture.loaded.clone();
    if let Some(bytes) = tampered.module_blobs.get_mut("src/b/util.fab") {
        bytes.push(b' ');
    }
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        nested_module_specs(&fixture.tables, &analyze_req),
    );
    assert!(matches!(
        export_standalone_hir_to_path(&tampered, &req, &out_path),
        Err(StandaloneExportError::ModuleDigestMismatch { source_path, .. })
            if source_path == "src/b/util.fab"
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());

    // 3. Tampered admission record digest.
    let mut bad_record = fixture.loaded.clone();
    bad_record.admission_record.record_digest = Sha256Hex::of_bytes(b"tampered-record");
    assert!(matches!(
        export_standalone_hir_to_path(&bad_record, &req, &out_path),
        Err(StandaloneExportError::RecordDigestMismatch { .. })
    ));
    assert!(!out_path.exists());
    assert_no_temp_files(out_dir.path());
}

#[test]
fn rejects_failed_carriage_cycles_and_incomplete_admission() {
    let (_src_dir, fixture) = nested_same_spelling_fixture();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let analyze_req = AnalyzeRequest::default();

    // 1. Failed external provider carriage marker.
    let mut external_failed = ProviderUnitView::default();
    external_failed.insert(
        "ext:broken",
        CarriedProviderUnit::Failed {
            message: "provider analysis failed".to_owned(),
        },
    );
    let mut specs = nested_module_specs(&fixture.tables, &analyze_req);
    specs
        .get_mut("src/a/branch.fab")
        .expect("branch_a spec")
        .import_bindings
        .insert(
            "./util".to_owned(),
            StandaloneProviderTarget::External {
                key: "ext:broken".to_owned(),
            },
        );
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_failed,
        specs,
    );
    assert!(matches!(
        export_standalone_hir_document(&fixture.loaded, &req),
        Err(StandaloneExportError::FailedProviderCarriage { import_path, .. }) if import_path == "./util"
    ));

    // 2. Local provider cycle (`src/a/branch.fab` -> `src/a/util.fab` -> `src/a/branch.fab`).
    let external_empty = ProviderUnitView::default();
    let mut cyclic_specs = nested_module_specs(&fixture.tables, &analyze_req);
    cyclic_specs
        .get_mut("src/a/util.fab")
        .expect("util_a spec")
        .import_bindings
        .insert(
            "./branch".to_owned(),
            StandaloneProviderTarget::Local {
                source_path: "src/a/branch.fab".to_owned(),
            },
        );
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_empty,
        cyclic_specs,
    );
    assert!(matches!(
        export_standalone_hir_document(&fixture.loaded, &req),
        Err(StandaloneExportError::CyclicProviderDependency { cycle })
            if cycle.first().map(String::as_str) == Some("src/a/branch.fab")
                && cycle.last().map(String::as_str) == Some("src/a/branch.fab")
    ));

    // 3. Incomplete admission record (recomputed digest so incomplete gate fires).
    let mut incomplete = fixture.loaded.clone();
    incomplete.admission_record.admission.hir_validated = false;
    incomplete.admission_record.record_digest = incomplete.admission_record.compute_record_digest();
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_empty,
        nested_module_specs(&fixture.tables, &analyze_req),
    );
    assert!(matches!(
        export_standalone_hir_document(&incomplete, &req),
        Err(StandaloneExportError::AdmissionIncomplete { .. })
    ));
}

#[test]
fn detects_tampered_exported_payload_and_marker_digest() {
    let (_src_dir, fixture) = nested_same_spelling_fixture();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        nested_module_specs(&fixture.tables, &analyze_req),
    );
    let exported = export_standalone_hir_document(&fixture.loaded, &req).expect("export");
    let text = String::from_utf8(exported.document_bytes).expect("utf8");

    // Tamper the marker digest.
    let bad_digest = "0".repeat(64);
    let tampered_marker = text.replace(exported.payload_sha256.as_str(), &bad_digest);
    let report =
        inspect_integrity_surfaces(tampered_marker.as_bytes(), &BTreeMap::new()).expect("inspect");
    assert!(matches!(
        report.ir_payload_checks.get(&ArtifactTier::Hir),
        Some(PayloadDigestCheck::Mismatch { .. })
    ));
    assert!(
        load_portable_hir_document(
            &Config::default().with_target(Target::HirFhir),
            "tampered.fab",
            &tampered_marker
        )
        .is_err()
    );

    // Tamper the S-expression payload bytes (keeping the old digest header).
    let tampered_payload = format!("{text}\n");
    let report =
        inspect_integrity_surfaces(tampered_payload.as_bytes(), &BTreeMap::new()).expect("inspect");
    assert!(matches!(
        report.ir_payload_checks.get(&ArtifactTier::Hir),
        Some(PayloadDigestCheck::Mismatch { .. })
    ));
    assert!(
        load_portable_hir_document(
            &Config::default().with_target(Target::HirFhir),
            "tampered.fab",
            &tampered_payload
        )
        .is_err()
    );
}

#[test]
fn reports_support_precisely_and_protects_signed_destinations() {
    assert!(standalone_export_support(StandaloneExportRoute::PackageCacheHir).supported);
    for route in [
        StandaloneExportRoute::PackageCacheMir,
        StandaloneExportRoute::PackageCacheAir,
        StandaloneExportRoute::PackageCacheLir,
        StandaloneExportRoute::PackageCacheKir,
        StandaloneExportRoute::PackageCacheIface,
        StandaloneExportRoute::ReducedPackageRename,
    ] {
        let support = standalone_export_support(route);
        assert!(
            !support.supported,
            "{route:?} must be explicitly unsupported"
        );
        assert!(!support.detail.is_empty());
    }

    let (_src_dir, fixture) = nested_same_spelling_fixture();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();

    for route in [
        StandaloneExportRoute::PackageCacheMir,
        StandaloneExportRoute::PackageCacheAir,
        StandaloneExportRoute::PackageCacheLir,
        StandaloneExportRoute::PackageCacheKir,
        StandaloneExportRoute::PackageCacheIface,
        StandaloneExportRoute::ReducedPackageRename,
    ] {
        let mut req = export_request(
            &fixture,
            &session,
            &admissions,
            &provider_exports,
            &external_providers,
            nested_module_specs(&fixture.tables, &analyze_req),
        );
        req.route = route;
        assert!(matches!(
            export_standalone_hir_document(&fixture.loaded, &req),
            Err(StandaloneExportError::UnsupportedRoute { route: rejected, .. }) if rejected == route
        ));
    }

    for tier in [
        ArtifactTier::Mir,
        ArtifactTier::Air,
        ArtifactTier::Lir,
        ArtifactTier::Kir,
        ArtifactTier::Iface,
    ] {
        let mut req = export_request(
            &fixture,
            &session,
            &admissions,
            &provider_exports,
            &external_providers,
            nested_module_specs(&fixture.tables, &analyze_req),
        );
        req.tier = tier;
        assert!(matches!(
            export_standalone_hir_document(&fixture.loaded, &req),
            Err(StandaloneExportError::UnsupportedTier { tier: rejected, .. }) if rejected == tier
        ));
    }

    // Refuse overwriting an existing signed `.fab` file.
    let out_dir = TempDir::new().expect("signed target dir");
    let signed_path = out_dir.path().join("signed.fab");
    let unsigned = "+++ faber\nmain {}\n";
    let digest = Sha256Hex::of_bytes(unsigned.as_bytes());
    let signed_content = format!("{unsigned}\n+++ signature ed25519 sha256:{digest}\nAAAA\n");
    fs::write(&signed_path, &signed_content).expect("write signed file");

    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        nested_module_specs(&fixture.tables, &analyze_req),
    );
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &signed_path),
        Err(StandaloneExportError::SignedTargetRefused {
            signature_count: 1,
            ..
        })
    ));
    assert_eq!(
        fs::read_to_string(&signed_path).expect("read signed file"),
        signed_content
    );
    // Refuse overwriting an existing non-UTF-8 file (including corrupted signed targets).
    let non_utf8_path = out_dir.path().join("corrupt_signed.fab");
    let mut non_utf8_bytes = b"\xff\xfe+++ faber\nmain {}\n".to_vec();
    non_utf8_bytes
        .extend_from_slice(format!("\n+++ signature ed25519 sha256:{digest}\nAAAA\n").as_bytes());
    fs::write(&non_utf8_path, &non_utf8_bytes).expect("write non-utf8 file");
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &non_utf8_path),
        Err(StandaloneExportError::IntegrityVerificationFailed(
            crate::ir_cache::projection::ProjectionRefusalReason::InvalidUtf8 { valid_up_to: 0 }
        ))
    ));
    assert_eq!(
        fs::read(&non_utf8_path).expect("read non-utf8 file"),
        non_utf8_bytes
    );

    let binary_path = out_dir.path().join("binary.fab");
    let binary_bytes = vec![0x80, 0x81, 0x82, 0x83];
    fs::write(&binary_path, &binary_bytes).expect("write binary file");
    assert!(matches!(
        export_standalone_hir_to_path(&fixture.loaded, &req, &binary_path),
        Err(StandaloneExportError::IntegrityVerificationFailed(
            crate::ir_cache::projection::ProjectionRefusalReason::InvalidUtf8 { valid_up_to: 0 }
        ))
    ));
    assert_eq!(
        fs::read(&binary_path).expect("read binary file"),
        binary_bytes
    );
    assert_no_temp_files(out_dir.path());
}

#[test]
fn handles_diamond_dependency_graph_cleanly() {
    let main_src = concat!(
        "import from \"./left\" left\n",
        "import from \"./right\" right\n",
        "main { let signed total ← left.left_val() + right.right_val() }\n",
    );
    let left_src = concat!(
        "import from \"./shared\" shared\n",
        "@ public\n",
        "fn left_val() → signed { return shared.base() + 1 }\n",
    );
    let right_src = concat!(
        "import from \"./shared\" shared\n",
        "@ public\n",
        "fn right_val() → signed { return shared.base() + 2 }\n",
    );
    let shared_src = "@ public\nfn base() → signed { return 20 }\n";

    let files = vec![
        ("src/main.fab", main_src, vec!["main".to_owned()]),
        ("src/left.fab", left_src, vec!["left".to_owned()]),
        ("src/right.fab", right_src, vec!["right".to_owned()]),
        ("src/shared.fab", shared_src, vec!["shared".to_owned()]),
    ];
    let imports = vec![
        ("src/main.fab", "./left", "left"),
        ("src/main.fab", "./right", "right"),
        ("src/left.fab", "./shared", "shared"),
        ("src/right.fab", "./shared", "shared"),
    ];
    let (src_dir, fixture) = build_and_cache_package(&files, &imports, "src/main.fab");
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();

    let mut specs = BTreeMap::new();
    specs.insert(
        "src/main.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &fixture.tables["src/main.fab"],
            request: &analyze_req,
            source_text: None,
            import_bindings: BTreeMap::from([
                (
                    "./left".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/left.fab".to_owned(),
                    },
                ),
                (
                    "./right".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/right.fab".to_owned(),
                    },
                ),
            ]),
            expected_provider_digests: BTreeMap::new(),
        },
    );
    for path in ["src/left.fab", "src/right.fab"] {
        specs.insert(
            path.to_owned(),
            StandaloneModuleSpec {
                relocation_table: &fixture.tables[path],
                request: &analyze_req,
                source_text: None,
                import_bindings: BTreeMap::from([(
                    "./shared".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/shared.fab".to_owned(),
                    },
                )]),
                expected_provider_digests: BTreeMap::new(),
            },
        );
    }
    specs.insert(
        "src/shared.fab".to_owned(),
        StandaloneModuleSpec {
            relocation_table: &fixture.tables["src/shared.fab"],
            request: &analyze_req,
            source_text: None,
            import_bindings: BTreeMap::new(),
            expected_provider_digests: BTreeMap::new(),
        },
    );

    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        specs,
    );
    let exported = export_standalone_hir_document(&fixture.loaded, &req).expect("diamond export");
    drop(src_dir);

    assert_eq!(
        exported.rehydrated_local_providers,
        vec![
            "src/left.fab".to_owned(),
            "src/right.fab".to_owned(),
            "src/shared.fab".to_owned(),
        ]
    );
    let doc_text = std::str::from_utf8(&exported.document_bytes).expect("utf8");
    let loaded = load_portable_hir_document(
        &Config::default().with_target(Target::HirFhir),
        "diamond.fab",
        doc_text,
    )
    .expect("load diamond standalone artifact");
    assert!(loaded.provider_units.get("./left").is_some());
    assert!(loaded.provider_units.get("./right").is_some());
}

#[test]
fn rejects_smuggled_carried_providers_in_reduced_input() {
    let main_src = "import from \"./helper\" helper\nmain { let signed x ← helper.val() }\n";
    let helper_src = "@ public\nfn val() → signed { return 7 }\n";
    let src_dir = TempDir::new().expect("src");
    let pkg_root = src_dir.path().join("pkg");
    write_file(&pkg_root.join("src/main.fab"), main_src.as_bytes());
    write_file(&pkg_root.join("src/helper.fab"), helper_src.as_bytes());

    let files = vec![
        ("src/main.fab", main_src, vec!["main".to_owned()]),
        ("src/helper.fab", helper_src, vec!["helper".to_owned()]),
    ];
    let imports = vec![("src/main.fab", "./helper", "helper")];
    let (_fixture_src, fixture) = build_and_cache_package(&files, &imports, "src/main.fab");

    // Create a non-reduced main blob carrying ./helper directly inside provider_units.
    let analyzed = analyze_package(
        &Config::default().with_target(Target::HirFhir),
        &pkg_root.join("src/main.fab"),
        &test_seams(),
    )
    .expect("analyze");
    let main_unit = &analyzed.entry_node().expect("entry").analysis;
    let non_reduced_artifact = from_analyzed(main_unit, "main", "src/main.fab");
    assert!(!non_reduced_artifact.provider_units.is_empty());
    let non_reduced_sexp = encode_sexp(&non_reduced_artifact).expect("encode");
    let non_reduced_bytes = wrap_hir_only_fab(&non_reduced_sexp);
    let non_reduced_digest = PayloadDigest::compute(&non_reduced_bytes, PayloadEncoding::Text);

    // Replace the blob and update record digests so the smuggled-provider check fires specifically.
    let mut smuggled = fixture.loaded.clone();
    smuggled
        .module_blobs
        .insert("src/main.fab".to_owned(), non_reduced_bytes);
    for entry in &mut smuggled.admission_record.manifest_metadata.modules {
        if entry.source == "src/main.fab" {
            entry.payload_digest = non_reduced_digest.clone();
            entry.artifact.payload_digest = non_reduced_digest.clone();
        }
    }
    smuggled
        .admission_record
        .admission
        .emitted_module_digests
        .insert("src/main.fab".to_owned(), non_reduced_digest);
    smuggled.admission_record.record_digest = smuggled.admission_record.compute_record_digest();

    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let admissions = PackageKernelTemplateAdmissions::default();
    let provider_exports = ProviderExportMap::new();
    let external_providers = ProviderUnitView::default();
    let analyze_req = AnalyzeRequest::default();
    let specs = BTreeMap::from([
        (
            "src/main.fab".to_owned(),
            StandaloneModuleSpec {
                relocation_table: &fixture.tables["src/main.fab"],
                request: &analyze_req,
                source_text: None,
                import_bindings: BTreeMap::from([(
                    "./helper".to_owned(),
                    StandaloneProviderTarget::Local {
                        source_path: "src/helper.fab".to_owned(),
                    },
                )]),
                expected_provider_digests: BTreeMap::new(),
            },
        ),
        (
            "src/helper.fab".to_owned(),
            StandaloneModuleSpec {
                relocation_table: &fixture.tables["src/helper.fab"],
                request: &analyze_req,
                source_text: None,
                import_bindings: BTreeMap::new(),
                expected_provider_digests: BTreeMap::new(),
            },
        ),
    ]);
    let req = export_request(
        &fixture,
        &session,
        &admissions,
        &provider_exports,
        &external_providers,
        specs,
    );
    assert!(matches!(
        export_standalone_hir_document(&smuggled, &req),
        Err(StandaloneExportError::ReconstructionFailed {
            reason: crate::ir_cache::UnitReconstructMissReason::UnexpectedCarriedProviders { .. },
            ..
        })
    ));
}
