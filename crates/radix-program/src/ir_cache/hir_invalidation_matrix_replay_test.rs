//! Replay, reader/policy, ABI/target-only reuse, golden-only, and stale/corrupt
//! cases for the HIR invalidation matrix (`#2997`).

use super::super::{
    CombinedDecision, CombinedInputs, DiagnosticReplayEligibility, ExactHitVerdict,
    HOST_LIR_CACHE_SCHEMA_VERSION, HOST_MIR_CACHE_SCHEMA_VERSION, WholePackagePublishEligibility,
    compute_exact_package_key,
};
use super::*;

#[test]
fn matrix_reader_changes_and_diagnostic_policy_parity() {
    // 5a: Reader row mutation under the same locale name ("en") changes fingerprint digest.
    let en = en_pack();
    let la = la_pack();
    let mut modified_en = en.clone();
    let (_, binding) = modified_en
        .keywords
        .iter_mut()
        .next()
        .expect("en keyword row");
    binding
        .aliases
        .push(format!("{}_matrix_alt", binding.canonical));

    let mut fp_en = baseline_policy("hir-fhir", "en");
    fp_en.reader = ReaderPackFingerprint::from_pack("en", &en, false, false).expect("en fp");
    let mut fp_en_mod = fp_en.clone();
    fp_en_mod.reader =
        ReaderPackFingerprint::from_pack("en", &modified_en, false, false).expect("mod en fp");
    let mut fp_la = fp_en.clone();
    fp_la.reader = ReaderPackFingerprint::from_pack("la", &la, false, false).expect("la fp");

    assert_ne!(
        reader_pack_rows_digest(&en).expect("en digest"),
        reader_pack_rows_digest(&modified_en).expect("mod en digest")
    );
    assert_ne!(
        fp_en.compute_digest().expect("en"),
        fp_en_mod.compute_digest().expect("mod en")
    );
    assert_ne!(
        fp_en.compute_digest().expect("en"),
        fp_la.compute_digest().expect("la")
    );

    // 5b + 6: Real warning-bearing fixture under default, --deny-warnings, --allow, and en<->la render.
    let tmp = test_temp_dir("matrix-diag-policy");
    let dir = tmp.path();
    write_file(
        dir,
        "main.fab",
        "main {\n    let signed unused_local ← 42\n}\n",
    );
    let cfg_default = clif_cfg(dir, en.clone());
    let (record, sources) = capture_diagnostic_record(&cfg_default, dir, &["main.fab"], true);
    assert!(record.is_warning_bearing());

    let clean_failures = ProviderFailureState::clean();

    // Render parity under Latin pack.
    let policy_default = DiagnosticReplayPolicy::from_config(&cfg_default);
    let req_default = DiagnosticReplayRequest {
        live_policy: &policy_default,
        live_sources: &sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let DiagnosticReplayOutcome::Hit(la_hit) =
        replay_diagnostics_for_hit(&record, &req_default, Some(&la))
    else {
        panic!("expected replay hit under la render");
    };
    let mut fresh_diags = analyze_package_forced_source(&cfg_default, dir, &test_analysis_seams())
        .expect("fresh default")
        .diagnostics;
    apply_remaining_diagnostic_policy(&mut fresh_diags, &cfg_default.diagnostic_policy);
    assert_eq!(la_hit.diagnostics.len(), fresh_diags.len());
    for (replayed, fresh) in la_hit.rendered.iter().zip(fresh_diags.iter()) {
        assert_eq!(
            replayed.plain,
            render_plain_with_pack(fresh, &la).expect("fresh la plain")
        );
        assert_eq!(
            replayed.expanded,
            render_expanded_with_pack(fresh, &la).expect("fresh la expanded")
        );
    }

    // --deny-warnings promotes warning to error and matches fresh error count.
    let mut cfg_deny = cfg_default.clone();
    cfg_deny.diagnostic_policy = DiagnosticPolicy::default().with_deny_warnings();
    let policy_deny = DiagnosticReplayPolicy::from_config(&cfg_deny);
    let req_deny = DiagnosticReplayRequest {
        live_policy: &policy_deny,
        live_sources: &sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let DiagnosticReplayOutcome::Hit(deny_hit) =
        replay_diagnostics_for_hit(&record, &req_deny, Some(&en))
    else {
        panic!("expected replay hit under --deny-warnings");
    };
    let mut fresh_deny_diags =
        analyze_package_forced_source(&cfg_deny, dir, &test_analysis_seams())
            .expect("fresh deny")
            .diagnostics;
    apply_remaining_diagnostic_policy(&mut fresh_deny_diags, &cfg_deny.diagnostic_policy);
    let fresh_deny_errors = fresh_deny_diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    assert!(fresh_deny_errors > 0);
    assert_eq!(deny_hit.error_count, fresh_deny_errors);

    // --allow rule suppresses the warning consistently with fresh compilation.
    let selector =
        DiagnosticSelector::from_raw(record.diagnostics[0].code.as_deref().expect("warning code"));
    let mut allow_policy = DiagnosticPolicy::default();
    allow_policy
        .rules
        .push(DiagnosticRule::new(selector, DiagnosticLevel::Allow));
    let mut cfg_allow = cfg_default.clone();
    cfg_allow.diagnostic_policy = allow_policy;
    let policy_allow = DiagnosticReplayPolicy::from_config(&cfg_allow);
    let req_allow = DiagnosticReplayRequest {
        live_policy: &policy_allow,
        live_sources: &sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: false,
    };
    let DiagnosticReplayOutcome::Hit(allow_hit) =
        replay_diagnostics_for_hit(&record, &req_allow, Some(&en))
    else {
        panic!("expected replay hit under --allow");
    };
    let mut fresh_allow_diags =
        analyze_package_forced_source(&cfg_allow, dir, &test_analysis_seams())
            .expect("fresh allow")
            .diagnostics;
    apply_remaining_diagnostic_policy(&mut fresh_allow_diags, &cfg_allow.diagnostic_policy);
    assert_eq!(
        allow_hit.error_count,
        fresh_allow_diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    );
    assert_eq!(
        allow_hit.warning_count,
        fresh_allow_diags
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    );

    // EffectivePolicyFingerprint changes on deny_warnings and rules.
    let mut fp_deny = fp_en.clone();
    fp_deny.mode.deny_warnings = true;
    assert_ne!(
        fp_en.compute_digest().expect("base"),
        fp_deny.compute_digest().expect("deny")
    );

    // Warning-bearing hit without verified replay is refused fail-closed.
    let no_replay = evaluate_combined_eligibility(&CombinedInputs {
        warning_bearing: true,
        ..CombinedInputs::default()
    });
    assert!(matches!(
        no_replay,
        CombinedDecision::ConservativeMiss { ref reasons }
        if reasons.contains(&CombinedMissReason::WarningBearingWithoutReplay)
    ));
    let mode_changed = evaluate_combined_eligibility(&CombinedInputs {
        mode_changed: true,
        warning_bearing: true,
        diagnostic_replay: Some(&evaluate_warning_bearing_hit_eligibility(
            &record,
            &req_default,
        )),
        ..CombinedInputs::default()
    });
    assert!(matches!(
        mode_changed,
        CombinedDecision::ConservativeMiss { ref reasons }
        if reasons.contains(&CombinedMissReason::CommandOrModeChanged)
    ));
    assert_eq!(
        evaluate_combined_eligibility(&CombinedInputs {
            comptime: Some(&ComptimeReuseVerdict::MustReevaluate {
                reasons: vec![ComptimeReevaluateReason::OwnSourceChanged],
            }),
            ..CombinedInputs::default()
        }),
        CombinedDecision::Invalidate {
            reasons: vec![CombinedInvalidationReason::ComptimeMustReevaluate {
                reasons: vec![ComptimeReevaluateReason::OwnSourceChanged],
            }],
        }
    );
}

#[test]
fn matrix_abi_and_profile_changes_and_target_boundary() {
    // 7a: TransportReuseKey invalidates on every ABI / lowering profile axis.
    let base_key = sample_transport_key("src/main.fab", "own-v1", "closure-v1");
    let entry = sample_transport_entry(&base_key, b"+++ sexp hir\n(ok)\n");

    let key_cases: Vec<(
        &str,
        Box<dyn FnOnce(&mut TransportReuseKey)>,
        TransportReuseMissReason,
    )> = vec![
        (
            "host_float_widen",
            Box::new(|k| k.host_float_widen = true),
            TransportReuseMissReason::WideningMismatch {
                cached: false,
                live: true,
            },
        ),
        (
            "init_mode",
            Box::new(|k| k.init_mode = HirInitMode::KeepAuthoredConstants),
            TransportReuseMissReason::InitModeMismatch {
                cached: HirInitMode::Eager,
                live: HirInitMode::KeepAuthoredConstants,
            },
        ),
        (
            "supports_rational",
            Box::new(|k| k.supports_rational = true),
            TransportReuseMissReason::RationalCapabilityMismatch {
                cached: false,
                live: true,
            },
        ),
        (
            "carriage_mode",
            Box::new(|k| {
                k.carriage_mode = ProviderCarriageMode::IncludeCarried;
                k.omitted_providers.clear();
            }),
            TransportReuseMissReason::CarriageModeMismatch {
                cached: ProviderCarriageMode::OmitCarried,
                live: ProviderCarriageMode::IncludeCarried,
            },
        ),
    ];
    for (label, mutate, expected) in key_cases {
        let mut live = base_key.clone();
        mutate(&mut live);
        match evaluate_module_transport_reuse(true, Some(&entry), &live) {
            TransportReuseVerdict::Miss { reasons } => {
                assert!(
                    reasons.contains(&expected),
                    "axis `{label}`: expected {expected:?}, got {reasons:?}"
                );
            }
            TransportReuseVerdict::Hit { .. } => panic!("axis `{label}` must miss"),
        }
    }

    // 7b: HostLirCacheKey changes independently across ABI/layout fields.
    let pkg = app_pkg_id();
    let module = mod_id(&pkg, "src/main.fab");
    let lir_base = HostLirCacheKeyInputs {
        cache_schema_version: HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: HostLirWireFamily::Canonical,
        lir_schema_version: 1,
        module: module.clone(),
        input_ir_digest: Sha256Hex::of_bytes(b"mir-v1"),
        imported_interface_digests: BTreeMap::new(),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: Some("git:0123456789abcdef".to_owned()),
        edition: "balbus".to_owned(),
        target_id: "clif-host".to_owned(),
        abi: HostLirAbiProfile::clif_host(),
        lowering: HostLirLoweringSettings::default(),
        package_transport: false,
    };
    let lir_base_key = HostLirCacheKey::derive(&lir_base).expect("lir base");
    let mut lir_endian = lir_base.clone();
    lir_endian.abi.endian = HostLirEndian::Big;
    let mut lir_ptr = lir_base.clone();
    lir_ptr.abi.ptr_bytes = 4;
    let mut lir_layout = lir_base.clone();
    lir_layout.abi.layout_version = 2;
    let mut lir_simd = lir_base;
    lir_simd.abi.simd_bytes = 32;
    for (label, mutated) in [
        ("endian", lir_endian),
        ("ptr_bytes", lir_ptr),
        ("layout_version", lir_layout),
        ("simd_bytes", lir_simd),
    ] {
        assert_ne!(
            HostLirCacheKey::derive(&mutated).expect(label).digest(),
            lir_base_key.digest(),
            "HostLirCacheKey must change on `{label}`"
        );
    }

    // 7c: HostMirCacheKey changes independently across lowering profile fields.
    let mir_base = HostMirCacheKeyInputs {
        cache_schema_version: HOST_MIR_CACHE_SCHEMA_VERSION,
        module,
        source_digest: Sha256Hex::of_bytes(b"src-v1"),
        validated_hir_digest: Sha256Hex::of_bytes(b"hir-v1"),
        imported_nominal_layouts_digest: Sha256Hex::of_bytes(b"layouts-v1"),
        imported_function_params_digest: Sha256Hex::of_bytes(b"params-v1"),
        imported_interface_digests: BTreeMap::new(),
        resolved_imports: BTreeMap::new(),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: Some("git:0123456789abcdef".to_owned()),
        edition: "balbus".to_owned(),
        policy: HostMirLoweringPolicy::plain_host(true),
    };
    let mir_base_key = HostMirCacheKey::derive(&mir_base).expect("mir base");
    let mut mir_alt = mir_base.clone();
    mir_alt.policy.profile_id = "plain-host-alt".to_owned();
    let mut mir_air = mir_base;
    mir_air.policy.air_lanes_as_host = true;
    assert_ne!(
        HostMirCacheKey::derive(&mir_alt).expect("alt").digest(),
        mir_base_key.digest()
    );
    assert_ne!(
        HostMirCacheKey::derive(&mir_air).expect("air").digest(),
        mir_base_key.digest()
    );

    // 7d: Exact-hit target, carriage, tier, and warning gates stay intact.
    let tmp = test_temp_dir("matrix-exact-gates");
    let (libhome, app_root, _) =
        write_matrix_package(tmp.path(), HELPER_EN_V1, MAIN_TWO_LOCAL_V1, false);
    let spec = discover_package(&app_root).expect("discover package");
    let cfg = fhir_cfg(&libhome);
    let prog = analyze_package_forced_source(&cfg, &app_root, &test_analysis_seams())
        .expect("analyze for exact hit");
    let ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &prog.library_resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let input_fp = PackageInputFingerprint::capture(&ctx).expect("capture input fp");
    let policy_wasm = baseline_policy(WASM_TARGET_NAME, "en");
    let req_wasm = wasm_request(ProviderCarriageMode::OmitCarried);
    let exact_key =
        compute_exact_package_key(&req_wasm, &input_fp, &policy_wasm).expect("exact key");
    let gen_id =
        GenerationId::parse("test.gen", Sha256Hex::of_bytes(b"gen-1").as_str()).expect("gen id");

    assert!(matches!(
        evaluate_exact_hit(
            &req_wasm,
            &ctx,
            &policy_wasm,
            &exact_key,
            &input_fp,
            &gen_id,
        ),
        ExactHitVerdict::EligibleForPayloadVerification { .. }
    ));

    // Adding a non-wasm target is refused at the whole-package wasm exact-hit gate.
    for target in ["c", "go", "rust"] {
        let mut req_other = req_wasm.clone();
        req_other.target = target.to_owned();
        let verdict = evaluate_exact_hit(
            &req_other,
            &ctx,
            &policy_wasm,
            &exact_key,
            &input_fp,
            &gen_id,
        );
        assert!(matches!(
            verdict,
            ExactHitVerdict::Miss(ref reasons)
            if reasons.iter().any(|r| matches!(r, WholePackageMissReason::UnsupportedTargetOrRoute { target: t, .. } if t == target))
        ));
    }

    // Full carriage and non-HIR tiers stay refused.
    let req_full = wasm_request(ProviderCarriageMode::IncludeCarried);
    assert!(matches!(
        evaluate_exact_hit(&req_full, &ctx, &policy_wasm, &exact_key, &input_fp, &gen_id),
        ExactHitVerdict::Miss(ref reasons)
        if reasons.iter().any(|r| matches!(r, WholePackageMissReason::FullCarriageNotEligible { .. }))
    ));
    let mut req_mir = req_wasm.clone();
    req_mir.capabilities.requested_tiers = vec![TierSchemaSpec::new(ArtifactTier::Mir, 4)];
    assert!(matches!(
        evaluate_exact_hit(&req_mir, &ctx, &policy_wasm, &exact_key, &input_fp, &gen_id),
        ExactHitVerdict::Miss(ref reasons)
        if reasons.iter().any(|r| matches!(r, WholePackageMissReason::UnsupportedTier { .. }))
    ));

    // Warning-bearing publish refused.
    let warn_outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: 1,
        untracked_reads_observed: false,
        untracked_reads_detail: None,
    };
    assert!(matches!(
        evaluate_publish_eligibility(
            &req_wasm,
            &warn_outcome,
            &input_fp,
            &policy_wasm,
            &ctx,
            &policy_wasm,
        ),
        WholePackagePublishEligibility::Refused { ref reasons }
        if reasons.iter().any(|r| matches!(r, WholePackageMissReason::WarningBearingBuildNotEligible { warning_count: 1 }))
    ));
}

#[test]
fn matrix_adding_target_reuses_hir_with_zero_extra_frontend_analyses() {
    let source_dir = test_temp_dir("matrix-target-src");
    let snap_dir = test_temp_dir("matrix-target-snap");
    let (live, snapshot, cold_counts, ext_faber) = capture_qualified_fixture(source_dir.path());

    assert_eq!(cold_counts.modules_analyzed, 2);
    assert!(cold_counts.library_interfaces_analyzed >= 1);

    // Evidence itself is target-neutral: adding a target never alters its top-level identity.
    // (Nested `VerifiedImportLink.target` records import resolution edges, not codegen targets.)
    let evidence_value = serde_json::to_value(&snapshot.evidence).expect("serialize evidence");
    let top_keys = evidence_value.as_object().expect("evidence object");
    assert!(!top_keys.contains_key("target"));
    assert!(!top_keys.contains_key("targets"));

    write_qualified_package_snapshot(snap_dir.path(), &snapshot).expect("write snapshot");
    let mut live_faber = faber_outputs(&live);
    live_faber.insert("ext:lib".to_owned(), ext_faber);
    let live_routes_count = live.routes.len();

    // Remove the entire source + external provider tree before target replay.
    drop(source_dir);

    for (label, encoding) in [
        ("compact", SnapshotEncoding::CompactSexp),
        ("bfab", SnapshotEncoding::Bfab),
    ] {
        let (restored, reload_counts) = phase_counts::measure(|| {
            let loaded =
                read_qualified_package_snapshot(snap_dir.path(), encoding).expect("read snapshot");
            reconstruct_qualified_package(
                &loaded,
                &snap_dir.path().join("absent-root"),
                encoding,
                None,
                None,
            )
            .expect("reconstruct package")
        });
        assert_eq!(reload_counts.modules_analyzed, 0, "{label}: local analyses");
        assert_eq!(
            reload_counts.library_interfaces_analyzed, 0,
            "{label}: provider analyses"
        );
        assert_eq!(restored.device_mode, DeviceMode::Eligible);
        assert!(restored.keep_authored_constants);
        assert_eq!(restored.routes.len(), live_routes_count);

        // Target 1: HirFaber matches live output across every module.
        assert_eq!(faber_outputs(&restored), live_faber, "{label}: HirFaber");

        // Targets 2-4: HirC (widen=true), HirGo (widen=false), HirRust (widen=false).
        let mut target_base_cfg = Config::default().with_device_mode(DeviceMode::Eligible);
        target_base_cfg.keep_authored_constants = true;
        for (target_name, plugin, target, widen) in [
            ("c", "faber-emit-c", Target::HirC, true),
            ("go", "faber-emit-go", Target::HirGo, false),
            ("rust", "faber-emit-rust", Target::HirRust, false),
        ] {
            let (_, target_counts) = phase_counts::measure(|| {
                assert_eq!(
                    preflight_external_emitter(&live, target_name, plugin).is_ok(),
                    preflight_external_emitter(&restored, target_name, plugin).is_ok(),
                    "{label}/{target_name}: preflight mismatch"
                );
                let tcfg = target_base_cfg.clone().with_target(target);
                for node in restored.nodes.values() {
                    let name = node.path.display().to_string();
                    radix_module::services::prepare_portable_hir_package_artifact(
                        &name,
                        &node.analysis,
                        &tcfg,
                        widen,
                    )
                    .unwrap_or_else(|err| {
                        panic!("{label}/{target_name}: prepare failed for {name}: {err:?}")
                    });
                }
            });
            assert_eq!(
                target_counts.modules_analyzed, 0,
                "{label}/{target_name}: zero extra local analyses"
            );
            assert_eq!(
                target_counts.library_interfaces_analyzed, 0,
                "{label}/{target_name}: zero extra provider analyses"
            );
        }

        // Target 5: MirClif qualification + lowering with mismatched Latin config pack.
        #[cfg(feature = "mir-clif")]
        {
            let (_, clif_counts) = phase_counts::measure(|| {
                let mut qualified = restored;
                let mut qualify_cfg = Config::default()
                    .with_target(Target::MirClif)
                    .with_device_mode(qualified.device_mode)
                    .with_resolved_locale_pack(latin_locale_pack());
                qualify_cfg.keep_authored_constants = qualified.keep_authored_constants;
                crate::qualify::qualify_program(&mut qualified, &qualify_cfg)
                    .expect("qualify for MirClif");
                let mut seams = test_mir_seams();
                seams.device_config_for_input = |_| Ok(crate::mir::DeviceManifestConfig::default());
                crate::mir::with_check_lowered_package_mir_qualified(
                    &qualify_cfg,
                    qualified,
                    None,
                    &seams,
                    |_lowered| (),
                )
                .expect("MIR lowering for MirClif");
            });
            assert_eq!(clif_counts.modules_analyzed, 0, "{label}/clif: local");
            assert_eq!(
                clif_counts.library_interfaces_analyzed, 0,
                "{label}/clif: provider"
            );
        }
    }
}

#[test]
fn matrix_golden_only_change_is_separate_oracle_concern() {
    let tmp = test_temp_dir("matrix-golden-only");
    let (libhome, app_root, _) =
        write_matrix_package(tmp.path(), HELPER_LA_V1, MAIN_TWO_LOCAL_V1, false);
    let pkg = app_pkg_id();
    let cfg = fhir_cfg(&libhome);
    let golden_path = app_root.join("tests/golden/expected.txt");

    let (mut base_prog, mut base_lib) =
        analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
            .expect("base analyze");
    let (base_snap, base_gt) = capture_decl_only_snapshot(
        pkg.clone(),
        &mut base_prog,
        &mut base_lib,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let spec = discover_package(&app_root).expect("discover");
    let ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &base_prog.library_resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let base_input_fp = PackageInputFingerprint::capture(&ctx).expect("base input fp");
    let base_policy_digest = baseline_policy(WASM_TARGET_NAME, "en")
        .compute_digest()
        .expect("base policy digest");

    // Mutate only the external golden expectation file.
    fs::write(&golden_path, "expected-v2\n").expect("update golden file");
    let observed_output = "expected-v1\n";
    let oracle_passed_before = observed_output == "expected-v1\n";
    let oracle_passed_after =
        observed_output == fs::read_to_string(&golden_path).expect("read golden");
    assert!(oracle_passed_before);
    assert!(
        !oracle_passed_after,
        "oracle must observe golden-only change"
    );

    // Compiler IR cache state is completely unaffected.
    assert_eq!(
        base_input_fp.revalidate(&ctx).expect("revalidate"),
        InputRevalidationOutcome::Hit
    );
    assert_eq!(
        baseline_policy(WASM_TARGET_NAME, "en")
            .compute_digest()
            .expect("after policy digest"),
        base_policy_digest
    );

    let (mut after_prog, mut after_lib) =
        analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
            .expect("after analyze");
    let (after_snap, after_gt) = capture_decl_only_snapshot(
        pkg,
        &mut after_prog,
        &mut after_lib,
        ProviderCarriageMode::OmitCarried,
        None,
    );
    let plan = plan_invalidation(Some(&base_snap), &after_snap);
    let report = audit_plan_against_fresh_builds(&plan, &base_gt, &after_gt);
    assert_eq!(report.total_false_positives, 0);
    assert_miss_set(&plan, "golden_only [FE]", &[], true);
    assert_miss_set(&plan, "golden_only [TR]", &[], false);
    assert_eq!(faber_outputs(&base_prog), faber_outputs(&after_prog));
}

#[test]
fn matrix_stale_and_corrupt_entries_fail_closed_and_rebuild_matches_fresh() {
    // 10a: Stale and tampered TransportReuseEvidence.
    let base_key = sample_transport_key("src/main.fab", "own-v1", "closure-v1");
    let entry = sample_transport_entry(&base_key, b"payload-v1");
    let stale_own = sample_transport_key("src/main.fab", "own-v2", "closure-v1");
    assert!(matches!(
        evaluate_module_transport_reuse(true, Some(&entry), &stale_own),
        TransportReuseVerdict::Miss { ref reasons }
        if reasons.contains(&TransportReuseMissReason::OwnUnitDigestMismatch)
    ));
    let stale_closure = sample_transport_key("src/main.fab", "own-v1", "closure-v2");
    assert!(matches!(
        evaluate_module_transport_reuse(true, Some(&entry), &stale_closure),
        TransportReuseVerdict::Miss { ref reasons }
        if reasons.contains(&TransportReuseMissReason::RetainedProviderClosureMismatch)
    ));
    let mut corrupt_entry = entry.clone();
    let bad = Sha256Hex::of_bytes(b"corrupt");
    corrupt_entry.transport_reuse.as_mut().unwrap().key_digest = bad.clone();
    assert!(matches!(
        evaluate_module_transport_reuse(true, Some(&corrupt_entry), &base_key),
        TransportReuseVerdict::Miss { ref reasons }
        if matches!(reasons.as_slice(), [TransportReuseMissReason::EvidenceDigestMismatch { found, .. }] if found == &bad)
    ));

    // 10b: Corrupt & truncated BlobStore payloads fail closed; republish repairs cleanly.
    let store_dir = test_temp_dir("matrix-blob-corrupt");
    let blobs = BlobStore::new(store_dir.path());
    let good_bytes = b"+++ sexp hir\n(module ok)\n";
    let (digest, pub_outcome) = blobs
        .publish_bytes(good_bytes, PayloadEncoding::Text)
        .expect("publish good");
    assert!(matches!(pub_outcome, BlobPublishOutcome::Published { .. }));
    let blob_path = blobs.blob_path(&digest.sha256).expect("blob path");

    // Flip one byte in stored blob.
    let mut flipped = fs::read(&blob_path).expect("read blob");
    flipped[0] ^= 0x5a;
    fs::write(&blob_path, &flipped).expect("write flipped");
    assert!(matches!(
        blobs.read_verified(&digest).expect("read flipped"),
        BlobReadOutcome::Miss(BlobMissReason::DigestMismatch { .. })
    ));

    // Truncate stored blob.
    fs::write(&blob_path, &good_bytes[..4]).expect("write truncated");
    assert!(matches!(
        blobs.read_verified(&digest).expect("read truncated"),
        BlobReadOutcome::Miss(BlobMissReason::LengthMismatch { .. })
    ));

    // Republish replaces corrupt entry and returns exact verified bytes.
    assert!(matches!(
        blobs.publish(&digest, good_bytes).expect("republish"),
        BlobPublishOutcome::ReplacedCorrupt { .. }
    ));
    assert_eq!(
        blobs.read_verified(&digest).expect("read repaired"),
        BlobReadOutcome::Hit(good_bytes.to_vec())
    );

    // 10c: Stale (blank-line shifted), incomplete, and corrupt DiagnosticReplayRecord fail closed.
    let diag_dir = test_temp_dir("matrix-diag-stale");
    write_file(
        diag_dir.path(),
        "main.fab",
        "main {\n    let signed unused_local ← 42\n}\n",
    );
    let cfg = clif_cfg(diag_dir.path(), en_pack());
    let (record, sources) = capture_diagnostic_record(&cfg, diag_dir.path(), &["main.fab"], true);
    let policy = DiagnosticReplayPolicy::from_config(&cfg);
    let clean_failures = ProviderFailureState::clean();

    let mut shifted_sources = sources.clone();
    shifted_sources.insert("main.fab".to_owned(), format!("\n{}", sources["main.fab"]));
    let shift_elig = evaluate_warning_bearing_hit_eligibility(
        &record,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &shifted_sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(matches!(
        shift_elig,
        DiagnosticReplayEligibility::Miss(ref reasons)
        if reasons.iter().any(|r| matches!(r, DiagnosticReplayMissReason::SourceCoordinatesShifted { .. }))
    ));

    let (incomplete_rec, _) =
        capture_diagnostic_record(&cfg, diag_dir.path(), &["main.fab"], false);
    let inc_elig = evaluate_warning_bearing_hit_eligibility(
        &incomplete_rec,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(matches!(
        inc_elig,
        DiagnosticReplayEligibility::Miss(ref reasons)
        if reasons.iter().any(|r| matches!(r, DiagnosticReplayMissReason::SuppressedFactsIncomplete { .. }))
    ));

    let mut corrupt_rec = record;
    corrupt_rec.record_digest = Sha256Hex::of_bytes(b"bad-record-digest");
    let corrupt_elig = evaluate_warning_bearing_hit_eligibility(
        &corrupt_rec,
        &DiagnosticReplayRequest {
            live_policy: &policy,
            live_sources: &sources,
            live_provider_failures: &clean_failures,
            live_deprecation_states: None,
            live_scoped_policies: None,
            require_fix_preservation: false,
        },
    );
    assert!(matches!(
        corrupt_elig,
        DiagnosticReplayEligibility::Miss(ref reasons)
        if reasons.iter().any(|r| matches!(r, DiagnosticReplayMissReason::DigestMismatch { .. }))
    ));

    // 10d: Stale handle and corrupt payload in QualifiedPackageSnapshot fail closed; rebuild matches fresh.
    let src_dir = test_temp_dir("matrix-snap-stale-src");
    let (live, snapshot, _, _) = capture_qualified_fixture(src_dir.path());
    let fresh_out = faber_outputs(&live);
    let absent_root = src_dir.path().join("absent-root");

    // Stale expected provider digest rejected explicitly.
    let stale_err = match reconstruct_qualified_package(
        &snapshot,
        &absent_root,
        SnapshotEncoding::CompactSexp,
        Some("0000000000000000000000000000000000000000000000000000000000000000"),
        None,
    ) {
        Ok(_) => panic!("stale provider handle must fail"),
        Err(diags) => diags,
    };
    assert!(has_issue(&stale_err, "stale_provider_handle"));

    // Corrupt compact & BFAB payloads rejected explicitly (zero partial graph).
    let mut corrupt_compact = snapshot.clone();
    corrupt_compact
        .compact_payloads
        .get_mut("provider")
        .expect("provider compact")
        .push(b'!');
    assert!(
        reconstruct_qualified_package(
            &corrupt_compact,
            &absent_root,
            SnapshotEncoding::CompactSexp,
            None,
            None,
        )
        .is_err()
    );
    let mut corrupt_bfab = snapshot;
    corrupt_bfab
        .bfab_payloads
        .get_mut("local:0")
        .expect("local:0 bfab")
        .push(0xff);
    assert!(
        reconstruct_qualified_package(
            &corrupt_bfab,
            &absent_root,
            SnapshotEncoding::Bfab,
            None,
            None,
        )
        .is_err()
    );

    // Clean forced rebuild after refusal matches fresh output and diagnostics identically.
    let rebuilt = analyze_package_forced_source(
        &fhir_cfg(&src_dir.path().join("libhome")),
        &src_dir.path().join("app"),
        &test_analysis_seams(),
    )
    .expect("clean rebuild");
    assert_eq!(faber_outputs(&rebuilt), fresh_out);
    assert_eq!(
        rebuilt
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.severity))
            .collect::<Vec<_>>(),
        live.diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.severity))
            .collect::<Vec<_>>()
    );

    // 10e: Stale PackageInputFingerprint detects edited source file on disk.
    let app_root = src_dir.path().join("app");
    let spec = discover_package(&app_root).expect("discover app");
    let pkg = app_pkg_id();
    let input_ctx = InputCaptureContext {
        package: &pkg,
        spec: &spec,
        library_resolver: &live.library_resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let captured_fp = PackageInputFingerprint::capture(&input_ctx).expect("capture fp");
    let main_path = app_root.join("src/main.fab");
    let orig_main = fs::read_to_string(&main_path).expect("read main");
    fs::write(&main_path, format!("{orig_main}\n# stale edit\n")).expect("write stale main");
    assert!(matches!(
        captured_fp.revalidate(&input_ctx).expect("revalidate"),
        InputRevalidationOutcome::Miss { ref reasons, .. } if !reasons.is_empty()
    ));
}
