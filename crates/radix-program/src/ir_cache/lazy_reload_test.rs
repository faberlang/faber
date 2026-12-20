//! Unit tests for mixed-build scheduling and lazy body reload helpers (F6, #344).

use std::collections::{BTreeMap, BTreeSet};

use super::{NodeExecutionPlan, plan_mixed_build_nodes};

fn edges(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(binding, target)| ((*binding).to_owned(), (*target).to_owned()))
        .collect()
}

fn diamond_graph() -> (Vec<String>, BTreeMap<String, BTreeMap<String, String>>) {
    let ordered = vec![
        "src/core/leaf.fab".to_owned(),
        "src/core/util.fab".to_owned(),
        "src/alt/util.fab".to_owned(),
        "src/mid/branch_0/helper.fab".to_owned(),
        "src/mid/branch_0/node.fab".to_owned(),
        "src/mid/branch_1/helper.fab".to_owned(),
        "src/mid/branch_1/node.fab".to_owned(),
        "src/main.fab".to_owned(),
    ];
    let mut graph = BTreeMap::new();
    graph.insert("src/core/leaf.fab".to_owned(), edges(&[]));
    graph.insert(
        "src/core/util.fab".to_owned(),
        edges(&[("core_leaf", "src/core/leaf.fab")]),
    );
    graph.insert(
        "src/alt/util.fab".to_owned(),
        edges(&[("alt_leaf", "src/core/leaf.fab")]),
    );
    graph.insert(
        "src/mid/branch_0/helper.fab".to_owned(),
        edges(&[("helper_leaf", "src/core/leaf.fab")]),
    );
    graph.insert(
        "src/mid/branch_0/node.fab".to_owned(),
        edges(&[
            ("core_leaf", "src/core/leaf.fab"),
            ("core_util", "src/core/util.fab"),
            ("alt_util", "src/alt/util.fab"),
            ("local_helper", "src/mid/branch_0/helper.fab"),
        ]),
    );
    graph.insert(
        "src/mid/branch_1/helper.fab".to_owned(),
        edges(&[("helper_leaf", "src/core/leaf.fab")]),
    );
    graph.insert(
        "src/mid/branch_1/node.fab".to_owned(),
        edges(&[
            ("core_leaf", "src/core/leaf.fab"),
            ("core_util", "src/core/util.fab"),
            ("alt_util", "src/alt/util.fab"),
            ("local_helper", "src/mid/branch_1/helper.fab"),
            ("prev_0", "src/mid/branch_0/node.fab"),
        ]),
    );
    graph.insert(
        "src/main.fab".to_owned(),
        edges(&[
            ("tpl_leaf", "src/core/leaf.fab"),
            ("core_util", "src/core/util.fab"),
            ("alt_util", "src/alt/util.fab"),
            ("branch_0", "src/mid/branch_0/node.fab"),
            ("branch_1", "src/mid/branch_1/node.fab"),
        ]),
    );
    (ordered, graph)
}

#[test]
fn leaf_edit_schedules_zero_lazy_reloads_and_skips_all_callers() {
    let (ordered, graph) = diamond_graph();
    let must_analyze = BTreeSet::from(["src/core/leaf.fab".to_owned()]);
    let plan = plan_mixed_build_nodes(&ordered, &graph, &must_analyze);

    assert_eq!(plan["src/core/leaf.fab"], NodeExecutionPlan::FreshAnalyze);
    let skipped = plan
        .values()
        .filter(|state| **state == NodeExecutionPlan::SummarySkip)
        .count();
    let reloaded = plan
        .values()
        .filter(|state| **state == NodeExecutionPlan::LazyReload)
        .count();
    assert_eq!(skipped, 7);
    assert_eq!(reloaded, 0);
}

#[test]
fn mid_tier_edit_reloads_only_demanded_provider_and_skips_siblings() {
    let (ordered, graph) = diamond_graph();
    let must_analyze = BTreeSet::from(["src/mid/branch_0/helper.fab".to_owned()]);
    let plan = plan_mixed_build_nodes(&ordered, &graph, &must_analyze);

    assert_eq!(
        plan["src/mid/branch_0/helper.fab"],
        NodeExecutionPlan::FreshAnalyze
    );
    assert_eq!(plan["src/core/leaf.fab"], NodeExecutionPlan::LazyReload);
    for untouched in [
        "src/core/util.fab",
        "src/alt/util.fab",
        "src/mid/branch_0/node.fab",
        "src/mid/branch_1/helper.fab",
        "src/mid/branch_1/node.fab",
        "src/main.fab",
    ] {
        assert_eq!(
            plan[untouched],
            NodeExecutionPlan::SummarySkip,
            "expected untouched `{untouched}` to stay summary-skipped"
        );
    }
}

#[test]
fn root_edit_reloads_transitive_local_providers_without_reanalyzing_them() {
    let (ordered, graph) = diamond_graph();
    let must_analyze = BTreeSet::from(["src/main.fab".to_owned()]);
    let plan = plan_mixed_build_nodes(&ordered, &graph, &must_analyze);

    assert_eq!(plan["src/main.fab"], NodeExecutionPlan::FreshAnalyze);
    let reloaded = plan
        .values()
        .filter(|state| **state == NodeExecutionPlan::LazyReload)
        .count();
    let skipped = plan
        .values()
        .filter(|state| **state == NodeExecutionPlan::SummarySkip)
        .count();
    assert_eq!(reloaded, 7);
    assert_eq!(skipped, 0);
}

#[test]
fn mid_branch_node_edit_reloads_dependencies_and_skips_unrelated_branch_and_root() {
    let (ordered, graph) = diamond_graph();
    let must_analyze = BTreeSet::from(["src/mid/branch_0/node.fab".to_owned()]);
    let plan = plan_mixed_build_nodes(&ordered, &graph, &must_analyze);

    assert_eq!(
        plan["src/mid/branch_0/node.fab"],
        NodeExecutionPlan::FreshAnalyze
    );
    for demanded in [
        "src/core/leaf.fab",
        "src/core/util.fab",
        "src/alt/util.fab",
        "src/mid/branch_0/helper.fab",
    ] {
        assert_eq!(plan[demanded], NodeExecutionPlan::LazyReload, "{demanded}");
    }
    for untouched in [
        "src/mid/branch_1/helper.fab",
        "src/mid/branch_1/node.fab",
        "src/main.fab",
    ] {
        assert_eq!(
            plan[untouched],
            NodeExecutionPlan::SummarySkip,
            "{untouched}"
        );
    }
}

#[test]
fn reload_cached_provider_corrupt_blob_after_pin_falls_back_cleanly() {
    use std::fs;
    use std::path::Path;

    use radix_hir_fhir::encode_sexp;
    use radix_module::codegen::Target;
    use radix_module::driver::{
        AnalyzeRequest, Config, PackageKernelTemplateAdmissions, ProviderUnitView, Session,
        portable_hir_payload_digest,
    };
    use radix_module::hir::serialize::{from_analyzed, from_analyzed_with_omitted_providers};

    use crate::analyze::{AnalysisSeams, analyze_package};
    use crate::discovery::{PackageSpec, discover_package};
    use crate::ir_cache::digest::{PayloadDigest, PayloadEncoding, Sha256Hex};
    use crate::ir_cache::exact_hit::{
        NegotiatedCapabilities, PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME,
        WholePackageBuildOutcome, WholePackageReuseRequest,
    };
    use crate::ir_cache::generation_store::GenerationStore;
    use crate::ir_cache::identity::{
        ArtifactTier, HirInitMode, PackageInstanceId, ProviderCarriageMode, TierPolicy, TierProfile,
    };
    use crate::ir_cache::input_fingerprint::{
        InputCaptureContext, NormaIdentity, PackageInputFingerprint,
    };
    use crate::ir_cache::package_record::{
        PreflightAdmissionFacts, ValidatedModuleDocument, ValidatedPackagePublishInput,
        load_validated_package_metadata, publish_validated_package,
    };
    use crate::ir_cache::policy_fingerprint::{
        CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint, ModeAndLintPolicy,
        POLICY_FINGERPRINT_SCHEMA_VERSION, ProducerIdentity, ReaderPackFingerprint,
        SourcePolicyInputs, TargetPolicyInputs, TierLoweringPolicy,
    };
    use crate::ir_cache::relocation::{ImportedReferenceTable, ProviderExportMap};
    use crate::ir_cache::unit_reconstruct::{
        UnitReconstructContext, UnitReconstructMissReason, UnitReconstructOutcome,
        reconstruct_package_unit_from_entry_with_external_providers,
    };
    use crate::library::LibraryResolver;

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

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).expect("create src");
    let prov_src = "@ public\nfn value() → int {\n    return 13\n}\n";
    let main_src = "import from \"./provider\" let prov\n\n@ public\nfn run() → int {\n    return prov.value()\n}\n";
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"lazy_corrupt\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(src_dir.join("provider.fab"), prov_src).expect("write provider");
    fs::write(src_dir.join("main.fab"), main_src).expect("write main");

    let seams = AnalysisSeams {
        locale_loader: no_locale,
        manifest_validator: no_manifest_check,
        resolver_for_package: empty_resolver,
    };
    let config = Config::default().with_target(Target::HirFhir);
    let program = analyze_package(&config, &root, &seams).expect("analyze package");
    let prov_node = program
        .nodes
        .values()
        .find(|n| n.path.ends_with("provider.fab"))
        .expect("provider node");
    let main_node = program
        .nodes
        .values()
        .find(|n| n.path.ends_with("main.fab"))
        .expect("main node");

    let wrap_fab = |sexp: &str| -> Vec<u8> {
        let digest = portable_hir_payload_digest(sexp);
        format!("+++ sexp hir sha256:{digest}\n{sexp}").into_bytes()
    };
    let prov_bytes = wrap_fab(
        &encode_sexp(&from_analyzed_with_omitted_providers(
            &prov_node.analysis,
            "prov",
            "provider.fab",
            &BTreeSet::new(),
        ))
        .expect("encode prov"),
    );
    let main_bytes = wrap_fab(
        &encode_sexp(&from_analyzed_with_omitted_providers(
            &main_node.analysis,
            "main",
            "main.fab",
            &BTreeSet::from(["./provider".to_owned()]),
        ))
        .expect("encode main"),
    );
    // Also prepare a non-reduced main blob carrying `./provider` to test the local-provider guard.
    let smuggled_main_bytes = wrap_fab(
        &encode_sexp(&from_analyzed(&main_node.analysis, "main-full", "main.fab"))
            .expect("encode smuggled main"),
    );

    let spec = discover_package(&root).expect("discover");
    let resolver = LibraryResolver::with_optional_home(None);
    let pkg = PackageInstanceId::new("lazy_corrupt", "0.1.0", "root").expect("pkg id");
    let norma =
        NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma")).expect("norma");
    let ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: norma,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let initial_input = PackageInputFingerprint::capture(&ctx).expect("capture input");
    let request = WholePackageReuseRequest {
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
            compact_encoding: false,
            reduced_providers: true,
            package_files_v1: true,
            supports_rational: false,
            host_float_widen: false,
            plugin_compatibility: Some("faber-emit-wasm@p1".to_owned()),
            extra_facts: BTreeMap::new(),
        },
    };
    let profile = TierProfile {
        schema_version: radix_hir_fhir::SCHEMA_VERSION,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    let policy = EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "0.1.0".to_owned(),
            build_identity: Some("test".to_owned()),
            features: BTreeSet::new(),
        },
        reader: ReaderPackFingerprint {
            locale_name: "default".to_owned(),
            rows_digest: Sha256Hex::of_bytes(b"pack"),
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
            profile: profile.clone(),
            wire_shape_digest: Sha256Hex::of_bytes(b"wire"),
            omit_mir_edge_guard: false,
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            no_fuse: false,
            preserve_imported_param_access_markers: false,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "None".to_owned(),
            device_mode: "None".to_owned(),
            kernel_lowering: "Default".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: WASM_TARGET_NAME.to_owned(),
            target_explicit: true,
            plugin_compatibility: Some("faber-emit-wasm@p1".to_owned()),
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    };

    let mut emitted_module_digests = BTreeMap::new();
    emitted_module_digests.insert(
        "src/provider.fab".to_owned(),
        PayloadDigest::compute(&prov_bytes, PayloadEncoding::Text),
    );
    emitted_module_digests.insert(
        "src/main.fab".to_owned(),
        PayloadDigest::compute(&main_bytes, PayloadEncoding::Text),
    );
    let publish_input = ValidatedPackagePublishInput {
        package_name: "lazy_corrupt".to_owned(),
        package_kind: Some("bin".to_owned()),
        manifest_toml: None,
        entry: Some("src/main.fab".to_owned()),
        modules: vec![
            ValidatedModuleDocument {
                source_path: "src/provider.fab".to_owned(),
                segments: vec!["provider".to_owned()],
                document_name: "module-0.fab".to_owned(),
                bytes: prov_bytes.clone(),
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
                profile: profile.clone(),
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

    let store_root = root.join("target/faber/ir/v1");
    let store = GenerationStore::new(store_root.clone());
    publish_validated_package(
        &store,
        &request,
        &initial_input,
        &ctx,
        &policy,
        &policy,
        &WholePackageBuildOutcome::clean(),
        &publish_input,
    )
    .expect("publish");
    let pinned = store
        .open_pinned_generation()
        .expect("open pinned")
        .expect("head generation");
    let metadata = load_validated_package_metadata(&pinned).expect("load metadata");
    let record = &metadata.admission_record;

    // Corrupt provider blob on disk AFTER pinning so reload_cached_provider itself hits corruption.
    let prov_sha = record
        .manifest_metadata
        .modules
        .iter()
        .find(|m| m.source == "src/provider.fab")
        .expect("prov entry")
        .payload_digest
        .sha256
        .as_str();
    let blob_path = store_root
        .join("blobs")
        .join(&prov_sha[..2])
        .join(format!("{prov_sha}.blob"));
    fs::write(&blob_path, b"tampered-after-pin").expect("corrupt blob");

    let session = Session::new(config);
    let req = AnalyzeRequest {
        cli_program: None,
        contract: Default::default(),
    };
    let admissions = PackageKernelTemplateAdmissions::default();
    let current_providers = ProviderUnitView::default();
    let allowed_external = BTreeSet::new();
    let lazy_ctx = super::LazyReloadContext {
        pinned: &pinned,
        admission_record: record,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
    };
    let reload_req = super::LazyProviderReloadRequest {
        session: &session,
        request: &req,
        admissions: &admissions,
        source_text: prov_src,
        current_providers: &current_providers,
        allowed_external_providers: &allowed_external,
        relocation_table: None,
        provider_exports: None,
    };

    let (result, counts) = crate::analyze::phase_counts::measure(|| {
        super::reload_cached_provider(&lazy_ctx, "src/provider.fab", &reload_req)
    });
    match result {
        Err(super::LazyReloadFailure::Fallback { source, .. }) => {
            assert_eq!(source, "src/provider.fab");
        }
        Ok(_) => panic!("expected Fallback on corrupt blob"),
        Err(other) => panic!("unexpected failure variant: {other:?}"),
    }
    assert_eq!(
        counts.hir_document_decodes, 0,
        "corrupt blob must be rejected before HIR S-expression decode"
    );

    // Also verify a smuggled local provider snapshot is rejected when only external keys are allowed.
    let mut smuggled_digests = BTreeMap::new();
    smuggled_digests.insert(
        "src/provider.fab".to_owned(),
        PayloadDigest::compute(&prov_bytes, PayloadEncoding::Text),
    );
    smuggled_digests.insert(
        "src/main.fab".to_owned(),
        PayloadDigest::compute(&smuggled_main_bytes, PayloadEncoding::Text),
    );
    let mut smuggled_record = record.clone();
    let smuggled_digest = PayloadDigest::compute(&smuggled_main_bytes, PayloadEncoding::Text);
    let mut smuggled_entry = record
        .manifest_metadata
        .modules
        .iter()
        .find(|m| m.source == "src/main.fab")
        .expect("main entry")
        .clone();
    smuggled_entry.payload_digest = smuggled_digest.clone();
    smuggled_entry.artifact.payload_digest = smuggled_digest.clone();
    smuggled_record
        .admission
        .emitted_module_digests
        .insert("src/main.fab".to_owned(), smuggled_digest);
    if let Some(slot) = smuggled_record
        .manifest_metadata
        .modules
        .iter_mut()
        .find(|m| m.source == "src/main.fab")
    {
        *slot = smuggled_entry.clone();
    }
    smuggled_record.record_digest = smuggled_record.compute_record_digest();
    let table = ImportedReferenceTable::new(smuggled_entry.artifact.module.clone(), Vec::new())
        .expect("empty table");
    let exports = ProviderExportMap::new();
    let recon_ctx = UnitReconstructContext {
        session: &session,
        request: &req,
        admissions: &admissions,
        expected_derivation_digest: &smuggled_record.exact_key.derivation_digest,
        expected_policy_digest: &smuggled_record.policy.digest,
        expected_target: WASM_TARGET_NAME,
        expected_route: PackageRouteKind::Build,
        source_text: Some(main_src),
        provider_exports: &exports,
        current_providers: &current_providers,
    };
    let only_external = BTreeSet::from(["extlib:badge".to_owned()]);
    assert!(matches!(
        reconstruct_package_unit_from_entry_with_external_providers(
            &smuggled_record,
            &smuggled_entry,
            &smuggled_main_bytes,
            &table,
            &only_external,
            &recon_ctx,
        ),
        UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::UnexpectedCarriedProviders { .. }
        )
    ));
}
