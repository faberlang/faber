use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use tempfile::TempDir;

use super::{
    EXACT_HIT_SCHEMA_VERSION, ExactHitVerdict, ExactPackageKey, NegotiatedCapabilities,
    PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME, WholePackageBuildOutcome,
    WholePackageEligibility, WholePackageMissReason, WholePackagePublishEligibility,
    WholePackageReuseRequest, compute_exact_package_key, evaluate_exact_hit,
    evaluate_publish_eligibility, evaluate_request_eligibility,
};
use crate::discovery::{PackageSpec, discover_package};
use crate::ir_cache::{
    ArtifactTier, CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint, GenerationId,
    HirInitMode, ImportBindingKind, ImportTargetIdentity, InputCaptureContext, InputMismatchReason,
    LogicalModuleId, ModeAndLintPolicy, NormaIdentity, ObservedImport,
    POLICY_FINGERPRINT_SCHEMA_VERSION, PackageInputFingerprint, PackageInstanceId,
    PolicyDisableReason, ProducerIdentity, ProviderCarriageMode, ReaderPackFingerprint, Sha256Hex,
    SourcePolicyInputs, TargetPolicyInputs, TierLoweringPolicy, TierPolicy, TierProfile,
};
use crate::library::{LibraryHomeKind, LibraryResolver};

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("wasm_app", "0.1.0", "root").expect("valid package id")
}

fn default_norma() -> NormaIdentity {
    NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("valid norma identity")
}

fn sample_generation_id() -> GenerationId {
    GenerationId::parse(
        "generation_id",
        Sha256Hex::of_bytes(b"sample-generation-v1").as_str(),
    )
    .expect("valid generation id")
}

fn write_file(path: &Path, contents: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn make_package_dir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().to_path_buf();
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
    (dir, root)
}

fn make_library_provider(home: &Path, name: &str, module: &str, body: &[u8]) {
    let pkg_dir = home.join(name);
    write_file(
        &pkg_dir.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"{name}\"\n"
        )
        .as_bytes(),
    );
    write_file(&pkg_dir.join("src").join(format!("{module}.fab")), body);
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
            requested_tiers: vec![TierSchemaSpec::new(ArtifactTier::Hir, 161)],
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
    let mut embedded_inputs = BTreeMap::new();
    embedded_inputs.insert(
        "assets/logo.bin".to_owned(),
        Sha256Hex::of_bytes(b"logo-v1"),
    );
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
        embedded_inputs,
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

fn prepare_baseline(
    root: &Path,
) -> (
    PackageSpec,
    PackageInstanceId,
    LibraryResolver,
    Vec<ObservedImport>,
    WholePackageReuseRequest,
    EffectivePolicyFingerprint,
    PackageInputFingerprint,
    ExactPackageKey,
) {
    let spec = discover_package(root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::with_optional_home(None).without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "./util".to_owned(),
        alias: "util".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let request = baseline_request();
    let policy = baseline_policy();
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let input = PackageInputFingerprint::capture(&ctx).expect("capture baseline input");
    let key = compute_exact_package_key(&request, &input, &policy).expect("compute exact key");
    (spec, pkg, resolver, imports, request, policy, input, key)
}

#[test]
fn exact_repeat_is_eligible_for_payload_verification() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let gen_id = sample_generation_id();

    let verdict = evaluate_exact_hit(&request, &ctx, &policy, &key, &input, &gen_id);
    assert_eq!(
        verdict,
        ExactHitVerdict::EligibleForPayloadVerification {
            key: key.clone(),
            expected_generation_id: gen_id,
        }
    );

    // Emit route is also eligible when matched exactly.
    let mut emit_request = request;
    emit_request.route = PackageRouteKind::Emit;
    let emit_key =
        compute_exact_package_key(&emit_request, &input, &policy).expect("compute emit key");
    let emit_gen_id = GenerationId::parse(
        "generation_id",
        Sha256Hex::of_bytes(b"sample-emit-gen-v1").as_str(),
    )
    .expect("valid emit gen id");
    let emit_verdict = evaluate_exact_hit(
        &emit_request,
        &ctx,
        &policy,
        &emit_key,
        &input,
        &emit_gen_id,
    );
    assert_eq!(
        emit_verdict,
        ExactHitVerdict::EligibleForPayloadVerification {
            key: emit_key,
            expected_generation_id: emit_gen_id,
        }
    );
}

#[test]
fn exact_package_key_canonical_json_round_trips_and_detects_tampering() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);
    let json = key.to_canonical_json().expect("encode key");
    let decoded = ExactPackageKey::from_canonical_json(&json).expect("decode key");
    assert_eq!(decoded, key);
    decoded.verify_integrity().expect("integrity verifies");

    // Tampered derivation digest fails closed.
    let mut tampered = key.clone();
    tampered.derivation_digest = Sha256Hex::of_bytes(b"tampered-key-digest");
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let gen_id = sample_generation_id();
    let verdict = evaluate_exact_hit(&request, &ctx, &policy, &tampered, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, WholePackageMissReason::ExactKeyMismatch { .. })),
                "expected ExactKeyMismatch, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }

    // Tampered schema version fails closed.
    let mut wrong_schema = key;
    wrong_schema.schema_version = EXACT_HIT_SCHEMA_VERSION + 1;
    let verdict = evaluate_exact_hit(&request, &ctx, &policy, &wrong_schema, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    WholePackageMissReason::SchemaVersionMismatch {
                        expected: 1,
                        found: 2
                    }
                )),
                "expected SchemaVersionMismatch, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn cache_disabled_misses_immediately() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, mut request, policy, input, key) = prepare_baseline(&root);
    request.cache_enabled = false;
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let gen_id = sample_generation_id();

    let verdict = evaluate_exact_hit(&request, &ctx, &policy, &key, &input, &gen_id);
    assert_eq!(
        verdict,
        ExactHitVerdict::Miss(vec![WholePackageMissReason::CacheDisabled])
    );

    let elig = evaluate_request_eligibility(&request, &policy, &input);
    assert!(!elig.is_eligible());
    assert_eq!(
        elig.miss_reasons(),
        &[WholePackageMissReason::CacheDisabled]
    );
}

#[test]
fn added_shadowing_provider_causes_miss() {
    let (_pkg_dir, root) = make_package_dir();
    let lib_primary_dir = TempDir::new().expect("primary lib tempdir");
    let lib_fallback_dir = TempDir::new().expect("fallback lib tempdir");
    let lib_primary = lib_primary_dir.path();
    let lib_fallback = lib_fallback_dir.path();

    // Initially only fallback supplies `norma:io`.
    make_library_provider(
        lib_fallback,
        "norma",
        "io",
        b"functio read() -> textus { redde \"fallback\" }\n",
    );

    let spec = discover_package(&root).expect("discover package");
    let pkg = app_package();
    let resolver = LibraryResolver::new(lib_primary.to_path_buf())
        .with_home_kind(LibraryHomeKind::Explicit)
        .with_norma_fallback_home(Some(lib_fallback.to_path_buf()))
        .without_in_tree_home();
    let imports = vec![ObservedImport {
        from_file: spec.entry.clone(),
        specifier: "norma:io".to_owned(),
        alias: "io".to_owned(),
        import_kind: ImportBindingKind::Named,
    }];
    let request = baseline_request();
    let policy = baseline_policy();
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let cached_input = PackageInputFingerprint::capture(&ctx).expect("capture initial");
    let cached_key =
        compute_exact_package_key(&request, &cached_input, &policy).expect("compute key");
    let gen_id = sample_generation_id();

    // Add higher-priority provider in `lib_primary` shadowing the fallback.
    make_library_provider(
        lib_primary,
        "norma",
        "io",
        b"functio read() -> textus { redde \"shadow\" }\n",
    );

    let verdict = evaluate_exact_hit(&request, &ctx, &policy, &cached_key, &cached_input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    WholePackageMissReason::InputInventoryMismatch(diffs)
                        if diffs.iter().any(|d| matches!(d, InputMismatchReason::ShadowingProviderAdded { .. }))
                )),
                "expected ShadowingProviderAdded miss, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn same_size_same_mtime_source_edit_causes_miss() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);
    let util_path = root.join("src/util.fab");
    let original_mtime = fs::metadata(&util_path)
        .expect("metadata")
        .modified()
        .expect("mtime");

    // Replace `1` with `2`: identical byte length.
    write_file(&util_path, b"functio alpha() -> numerus { redde 2 }\n");
    let file = File::options()
        .write(true)
        .open(&util_path)
        .expect("open util");
    file.set_modified(original_mtime).expect("restore mtime");
    drop(file);
    assert_eq!(
        fs::metadata(&util_path)
            .expect("metadata")
            .modified()
            .expect("mtime"),
        original_mtime
    );

    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let verdict = evaluate_exact_hit(
        &request,
        &ctx,
        &policy,
        &key,
        &input,
        &sample_generation_id(),
    );
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    WholePackageMissReason::InputInventoryMismatch(diffs)
                        if diffs.iter().any(|d| matches!(d, InputMismatchReason::ModifiedSourceContent { path, .. } if path == "src/util.fab"))
                )),
                "expected ModifiedSourceContent miss, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn changed_locale_pack_rows_under_same_name_causes_miss() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, mut policy, input, _unused_key) =
        prepare_baseline(&root);

    let en_pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en locale pack");
    let mut modified_en = en_pack.clone();
    let (_k, binding) = modified_en
        .keywords
        .iter_mut()
        .next()
        .expect("en pack has keyword row");
    binding.aliases.push(format!("{}_mut", binding.canonical));

    policy.reader =
        ReaderPackFingerprint::from_pack("en", &en_pack, false, false).expect("en reader fp");
    let cached_key =
        compute_exact_package_key(&request, &input, &policy).expect("compute cached key");

    let mut live_policy = policy.clone();
    live_policy.reader = ReaderPackFingerprint::from_pack("en", &modified_en, false, false)
        .expect("modified en reader fp");
    assert_eq!(policy.reader.locale_name, live_policy.reader.locale_name);
    assert_ne!(policy.reader.rows_digest, live_policy.reader.rows_digest);

    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let verdict = evaluate_exact_hit(
        &request,
        &ctx,
        &live_policy,
        &cached_key,
        &input,
        &sample_generation_id(),
    );
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, WholePackageMissReason::PolicyDigestMismatch { .. })),
                "expected PolicyDigestMismatch, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn embed_edit_causes_miss() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);

    let mut live_policy = policy.clone();
    live_policy
        .insert_embedded_bytes("assets/logo.bin", b"logo-v2")
        .expect("update embedded asset bytes");

    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let verdict = evaluate_exact_hit(
        &request,
        &ctx,
        &live_policy,
        &key,
        &input,
        &sample_generation_id(),
    );
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, WholePackageMissReason::PolicyDigestMismatch { .. })),
                "expected PolicyDigestMismatch on embed edit, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn policy_change_causes_miss() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);

    let mut live_policy = policy.clone();
    live_policy.mode.deny_warnings = true;

    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let verdict = evaluate_exact_hit(
        &request,
        &ctx,
        &live_policy,
        &key,
        &input,
        &sample_generation_id(),
    );
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, WholePackageMissReason::PolicyDigestMismatch { .. })),
                "expected PolicyDigestMismatch on deny_warnings change, got {reasons:?}"
            );
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn capability_and_route_mismatches_cause_miss() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, input, key) = prepare_baseline(&root);
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);
    let gen_id = sample_generation_id();

    // 1. Compact encoding toggled.
    let mut non_compact = request.clone();
    non_compact.capabilities.compact_encoding = false;
    let verdict = evaluate_exact_hit(&non_compact, &ctx, &policy, &key, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => assert!(
            reasons.iter().any(|r| matches!(
                r,
                WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("compact_encoding")
            )),
            "expected compact_encoding mismatch, got {reasons:?}"
        ),
        other => panic!("expected miss, got {other:?}"),
    }

    // 2. HIR schema version changed.
    let mut schema_changed = request.clone();
    schema_changed.capabilities.requested_tiers = vec![TierSchemaSpec::new(ArtifactTier::Hir, 162)];
    let verdict = evaluate_exact_hit(&schema_changed, &ctx, &policy, &key, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => assert!(
            reasons.iter().any(|r| matches!(
                r,
                WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("requested_tiers")
            )),
            "expected requested_tiers mismatch, got {reasons:?}"
        ),
        other => panic!("expected miss, got {other:?}"),
    }

    // 3. Route changed from Build to Emit.
    let mut emit_route = request.clone();
    emit_route.route = PackageRouteKind::Emit;
    let verdict = evaluate_exact_hit(&emit_route, &ctx, &policy, &key, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => assert!(
            reasons.iter().any(|r| matches!(
                r,
                WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("route mismatch")
            )),
            "expected route mismatch, got {reasons:?}"
        ),
        other => panic!("expected miss, got {other:?}"),
    }

    // 4. Plugin compatibility and extra capability facts changed.
    let mut extra_changed = request;
    extra_changed.capabilities.plugin_compatibility = Some("faber-emit-wasm@0.5.0".to_owned());
    extra_changed
        .capabilities
        .extra_facts
        .insert("simd".to_owned(), "enabled".to_owned());
    let verdict = evaluate_exact_hit(&extra_changed, &ctx, &policy, &key, &input, &gen_id);
    match verdict {
        ExactHitVerdict::Miss(reasons) => {
            assert!(reasons.iter().any(|r| matches!(
                r,
                WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("plugin_compatibility")
            )));
            assert!(reasons.iter().any(|r| matches!(
                r,
                WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("extra_facts[simd]")
            )));
        }
        other => panic!("expected miss, got {other:?}"),
    }
}

#[test]
fn publish_accepts_clean_build_and_refuses_drift_warnings_errors_and_untracked_reads() {
    let (_dir, root) = make_package_dir();
    let (spec, pkg, resolver, imports, request, policy, initial_input, initial_key) =
        prepare_baseline(&root);
    let ctx = capture_ctx(&pkg, &spec, &resolver, &imports);

    // Clean, drift-free build publishes cleanly with the exact same key.
    let clean = evaluate_publish_eligibility(
        &request,
        &WholePackageBuildOutcome::clean(),
        &initial_input,
        &policy,
        &ctx,
        &policy,
    );
    assert_eq!(
        clean,
        WholePackagePublishEligibility::Eligible { key: initial_key }
    );

    // Warning-bearing build refused.
    let warning_outcome = WholePackageBuildOutcome {
        warning_count: 2,
        ..WholePackageBuildOutcome::clean()
    };
    let warning_verdict = evaluate_publish_eligibility(
        &request,
        &warning_outcome,
        &initial_input,
        &policy,
        &ctx,
        &policy,
    );
    assert_eq!(
        warning_verdict.refusal_reasons(),
        &[WholePackageMissReason::WarningBearingBuildNotEligible { warning_count: 2 }]
    );

    // Failing build refused.
    let error_outcome = WholePackageBuildOutcome {
        error_count: 1,
        ..WholePackageBuildOutcome::clean()
    };
    let error_verdict = evaluate_publish_eligibility(
        &request,
        &error_outcome,
        &initial_input,
        &policy,
        &ctx,
        &policy,
    );
    assert_eq!(
        error_verdict.refusal_reasons(),
        &[WholePackageMissReason::BuildFailed { error_count: 1 }]
    );

    // Untracked read refused.
    let untracked_outcome = WholePackageBuildOutcome {
        untracked_reads_observed: true,
        untracked_reads_detail: Some("env:FABER_CUSTOM".to_owned()),
        ..WholePackageBuildOutcome::clean()
    };
    let untracked_verdict = evaluate_publish_eligibility(
        &request,
        &untracked_outcome,
        &initial_input,
        &policy,
        &ctx,
        &policy,
    );
    assert_eq!(
        untracked_verdict.refusal_reasons(),
        &[WholePackageMissReason::UntrackedDependenciesObserved {
            detail: "env:FABER_CUSTOM".to_owned()
        }]
    );

    // Policy drift during preparation refused.
    let mut drifted_policy = policy.clone();
    drifted_policy.mode.deny_deprecated = true;
    let policy_drift_verdict = evaluate_publish_eligibility(
        &request,
        &WholePackageBuildOutcome::clean(),
        &initial_input,
        &policy,
        &ctx,
        &drifted_policy,
    );
    assert!(policy_drift_verdict.refusal_reasons().iter().any(|r| {
        matches!(
            r,
            WholePackageMissReason::PolicyDriftDuringPreparation { .. }
        )
    }));

    // Input file drift during preparation refused with InputDriftDuringPreparation.
    write_file(
        &root.join("src/util.fab"),
        b"functio alpha() -> numerus { redde 99 }\n",
    );
    let drift_verdict = evaluate_publish_eligibility(
        &request,
        &WholePackageBuildOutcome::clean(),
        &initial_input,
        &policy,
        &ctx,
        &policy,
    );
    match drift_verdict {
        WholePackagePublishEligibility::Refused { reasons } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    WholePackageMissReason::InputDriftDuringPreparation(diffs)
                        if diffs.iter().any(|d| matches!(d, InputMismatchReason::ModifiedSourceContent { path, .. } if path == "src/util.fab"))
                )),
                "expected InputDriftDuringPreparation, got {reasons:?}"
            );
        }
        other => panic!("expected refusal, got {other:?}"),
    }
}

#[test]
fn full_carriage_non_wasm_and_unsupported_tiers_are_rejected() {
    let (_dir, root) = make_package_dir();
    let (_spec, _pkg, _resolver, _imports, request, policy, input, _key) = prepare_baseline(&root);

    // 1. Full carriage on request.
    let mut full_req = request.clone();
    full_req.provider_carriage = ProviderCarriageMode::IncludeCarried;
    let elig = evaluate_request_eligibility(&full_req, &policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::FullCarriageNotEligible {
            carriage: ProviderCarriageMode::IncludeCarried
        }
    )));

    // 2. Full carriage on policy profile.
    let mut full_policy = policy.clone();
    full_policy.tier_lowering.profile.provider_carriage = ProviderCarriageMode::IncludeCarried;
    let elig = evaluate_request_eligibility(&request, &full_policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::FullCarriageNotEligible {
            carriage: ProviderCarriageMode::IncludeCarried
        }
    )));

    // 3. Non-Wasm target.
    let mut rust_req = request.clone();
    rust_req.target = "rust".to_owned();
    rust_req.capabilities.target = "rust".to_owned();
    let elig = evaluate_request_eligibility(&rust_req, &policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::UnsupportedTargetOrRoute { target, .. } if target == "rust"
    )));

    // 4. Non-package mode & non-build/emit route.
    let mut single_req = request.clone();
    single_req.package_mode = false;
    single_req.route = PackageRouteKind::Other;
    let elig = evaluate_request_eligibility(&single_req, &policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::UnsupportedTargetOrRoute {
            route: PackageRouteKind::Other,
            package_mode: false,
            ..
        }
    )));

    // 5. Unsupported / mixed tiers (MIR, AIR, LIR, KIR, HIR+MIR, empty).
    for tiers in [
        vec![TierSchemaSpec::new(ArtifactTier::Mir, 4)],
        vec![TierSchemaSpec::new(ArtifactTier::Air, 1)],
        vec![TierSchemaSpec::new(ArtifactTier::Lir, 1)],
        vec![TierSchemaSpec::new(ArtifactTier::Kir, 1)],
        vec![
            TierSchemaSpec::new(ArtifactTier::Hir, 161),
            TierSchemaSpec::new(ArtifactTier::Mir, 4),
        ],
        Vec::new(),
    ] {
        let mut tier_req = request.clone();
        tier_req.capabilities.requested_tiers = tiers.clone();
        let elig = evaluate_request_eligibility(&tier_req, &policy, &input);
        assert!(
            elig.miss_reasons()
                .iter()
                .any(|r| matches!(r, WholePackageMissReason::UnsupportedTier { .. })),
            "expected UnsupportedTier for {tiers:?}, got {:?}",
            elig.miss_reasons()
        );
    }

    // 6. Unknown producer build identity & untracked reads in policy.
    let mut unknown_build_policy = policy.clone();
    unknown_build_policy.producer.build_identity = Some("unknown".to_owned());
    let elig = evaluate_request_eligibility(&request, &unknown_build_policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::PolicyReuseDisabled(
            PolicyDisableReason::UnknownProducerBuildIdentity
        )
    )));

    let mut untracked_policy = policy;
    untracked_policy.untracked_inputs_observed = true;
    untracked_policy.untracked_inputs_detail = Some("read outside package".to_owned());
    let elig = evaluate_request_eligibility(&request, &untracked_policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::PolicyReuseDisabled(
            PolicyDisableReason::UntrackedInputsObserved { .. }
        )
    )));
}

#[test]
fn incomplete_input_inventory_is_rejected_and_display_messages_are_clear() {
    let (_dir, root) = make_package_dir();
    let (_spec, pkg, _resolver, _imports, request, policy, input, _key) = prepare_baseline(&root);

    // Unresolved import invalidates inventory completeness.
    let mut unresolved_input = input.clone();
    unresolved_input
        .resolved_imports
        .push(crate::ir_cache::ResolvedImportRecord {
            from_module: LogicalModuleId::new(pkg.clone(), "src/main.fab").expect("valid module"),
            specifier: "missing:mod".to_owned(),
            alias: "missing".to_owned(),
            import_kind: ImportBindingKind::Named,
            target: ImportTargetIdentity::Unresolved {
                reason: "provider not found".to_owned(),
            },
            target_content_digest: None,
        });
    unresolved_input.digest = unresolved_input.compute_digest();

    let elig = evaluate_request_eligibility(&request, &policy, &unresolved_input);
    assert_eq!(
        elig,
        WholePackageEligibility::Ineligible {
            reasons: vec![WholePackageMissReason::IncompleteInputInventory {
                detail: format!(
                    "unresolved import `missing:mod` from `{}:src/main.fab`: provider not found",
                    pkg.canonical_label()
                ),
            }]
        }
    );

    // Library import pointing to a missing selected library snapshot is also incomplete.
    let mut missing_lib_input = input.clone();
    missing_lib_input
        .resolved_imports
        .push(crate::ir_cache::ResolvedImportRecord {
            from_module: LogicalModuleId::new(pkg.clone(), "src/main.fab").expect("valid module"),
            specifier: "ghost:core".to_owned(),
            alias: "core".to_owned(),
            import_kind: ImportBindingKind::Named,
            target: ImportTargetIdentity::Library {
                package: PackageInstanceId::new("ghost", "1.0.0", "lib").expect("pkg"),
                provider: "ghost".to_owned(),
                module_path: vec!["core".to_owned()],
                interface_rel_path: "src/core.fab".to_owned(),
            },
            target_content_digest: None,
        });
    missing_lib_input.digest = missing_lib_input.compute_digest();
    let elig = evaluate_request_eligibility(&request, &policy, &missing_lib_input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::IncompleteInputInventory { detail } if detail.contains("missing selected library snapshot `ghost`")
    )));

    // Tampered input fingerprint digest is rejected.
    let mut bad_digest_input = input;
    bad_digest_input.digest = Sha256Hex::of_bytes(b"corrupt-input-digest");
    let elig = evaluate_request_eligibility(&request, &policy, &bad_digest_input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::IncompleteInputInventory { detail } if detail.contains("mismatch")
    )));

    // Display output stays readable for representative variants.
    assert!(
        WholePackageMissReason::CacheDisabled
            .to_string()
            .contains("disabled")
    );
    assert!(
        WholePackageMissReason::WarningBearingBuildNotEligible { warning_count: 3 }
            .to_string()
            .contains("3 warning")
    );
    assert!(
        WholePackageMissReason::BuildFailed { error_count: 2 }
            .to_string()
            .contains("2 error")
    );
}

#[test]
fn policy_and_request_coherence_checks_host_float_widen_and_schema_version() {
    let (_dir, root) = make_package_dir();
    let (_spec, _pkg, _resolver, _imports, request, mut policy, input, _key) =
        prepare_baseline(&root);

    policy.tier_lowering.profile.policy = TierPolicy::Hir {
        host_float_widen: true,
        init_mode: HirInitMode::Eager,
    };
    let elig = evaluate_request_eligibility(&request, &policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("host_float_widen")
    )));

    policy.tier_lowering.profile.policy = TierPolicy::Hir {
        host_float_widen: false,
        init_mode: HirInitMode::Eager,
    };
    policy.tier_lowering.profile.schema_version = 160;
    let elig = evaluate_request_eligibility(&request, &policy, &input);
    assert!(elig.miss_reasons().iter().any(|r| matches!(
        r,
        WholePackageMissReason::CapabilityMismatch { detail } if detail.contains("schema version")
    )));
}

#[test]
fn negotiated_capabilities_digest_is_tier_order_independent() {
    let mut a = baseline_request().capabilities;
    let mut b = a.clone();
    a.requested_tiers = vec![
        TierSchemaSpec::new(ArtifactTier::Hir, 161),
        TierSchemaSpec::new(ArtifactTier::Mir, 4),
    ];
    b.requested_tiers = vec![
        TierSchemaSpec::new(ArtifactTier::Mir, 4),
        TierSchemaSpec::new(ArtifactTier::Hir, 161),
    ];
    assert_eq!(a.digest(), b.digest());
    assert!(a.diff_reasons(&b).is_empty());
}
