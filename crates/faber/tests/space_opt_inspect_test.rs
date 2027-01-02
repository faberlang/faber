//! End-to-end CLI and in-process tests for compile-time space optimization inspection (`faber cost`).

use radix::module::driver::{AnalyzeRequest, Config, Session, analyze_source};
#[cfg(feature = "hir-fhir")]
use radix::module::hir::artifact::{load_hir_sexp, reconstruct_unit_space_domains_with_providers};
#[cfg(feature = "hir-fhir")]
use radix::module::hir::serialize::from_analyzed;
use radix_mir_lower::lower::space_opt_inspect::{
    HostPlanConfig, SpaceOptAlgebraicStatus, SpaceOptDeclineCategory, SpaceOptInspectOptions,
    SpaceOptPendingRuntimeGuard, SpaceOptRouteKind, collect_unit_space_opt_inspections,
    collect_unit_space_opt_inspections_with_options,
};
use radix_mir_lower::lower::{
    HostPlanDeclineReason, HostSpaceOptSelection, KernelLowering, MirLoweringOptions,
    collect_actual_lowering_space_opt_decisions,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

fn faber_binary() -> &'static str {
    env!("CARGO_BIN_EXE_faber-bare")
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/space_opt_7_1")
        .join(name)
}

fn run_cost(args: &[&str], target: &Path) -> (String, String) {
    let output = Command::new(faber_binary())
        .arg("cost")
        .args(args)
        .arg(target)
        .output()
        .expect("run faber-bare cost");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "faber-bare cost failed for {}:\nstdout:\n{stdout}\nstderr:\n{stderr}",
        target.display()
    );
    (stdout, stderr)
}

fn find_site<'a>(sites: &'a [Value], owner: &str) -> &'a Value {
    sites
        .iter()
        .find(|entry| entry["owner_function"].as_str() == Some(owner))
        .unwrap_or_else(|| panic!("missing space optimization site for `{owner}` in {sites:?}"))
}

fn assert_no_persisted_optimizer_state(text: &str) {
    for forbidden in [
        "space_opt_decisions",
        "potential_layout_cells",
        "bounded-pilot-dense-switch",
        "scratch-budget-exceeded",
        "pending_runtime_guards",
        "split_depth",
    ] {
        assert!(
            !text.contains(forbidden),
            "portable HIR must not persist optimizer state `{forbidden}`"
        );
    }
}

#[test]
fn space_opt_7_1_distinguishes_declines_dials_routes_and_runtime_guards() {
    let fixture = fixture_path("dials_and_declines.fab");
    let (human, _) = run_cost(&[], &fixture);
    let (json_raw, _) = run_cost(&["--json"], &fixture);

    assert!(human.contains("\nspace optimizations:\n"), "{human}");
    assert!(
        human.contains(
            "selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)"
        ),
        "{human}"
    );
    assert!(!human.contains("measured pruning"), "{human}");

    let payload: Value = serde_json::from_str(json_raw.trim()).expect("parse cost json");
    let sites = payload["space_optimizations"]
        .as_array()
        .expect("space_optimizations array");
    assert_eq!(sites.len(), 8);

    // 1. Dials [3, 3, 2]: algebraically legal with 1 constant term + 30-cell layout, declined only by cost model.
    let dials = find_site(sites, "dials_min");
    assert_eq!(dials["compile_time"]["operator"], "min");
    assert_eq!(dials["compile_time"]["space_name"], "Dials");
    assert_eq!(dials["compile_time"]["rank"], 3);
    assert_eq!(
        dials["compile_time"]["extents"],
        serde_json::json!([3, 3, 2])
    );
    assert_eq!(dials["compile_time"]["capacity"], 18);
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["status"],
        "legal"
    );
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["source_kind"],
        "scalar"
    );
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["constant_terms"],
        1
    );
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["potential_layout_cells"],
        30
    );
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["potential_layout_bytes"],
        240
    );
    assert_eq!(dials["compile_time"]["numeric_proof"]["status"], "proven");
    assert_eq!(
        dials["compile_time"]["cost_decision"]["status"],
        "uneconomic"
    );
    assert_eq!(dials["compile_time"]["selected_route"], "direct");
    assert_eq!(dials["compile_time"]["decline_category"], "uneconomic");
    assert_eq!(dials["runtime"]["pending_guards"], serde_json::json!([]));

    // 2. Cubic 3-axis product a * b * c: declined as unsupported higher-order product with blocking span.
    let cubic = find_site(sites, "cubic_decline");
    assert_eq!(
        cubic["compile_time"]["algebraic_legality"]["status"],
        "declined"
    );
    assert_eq!(
        cubic["compile_time"]["algebraic_legality"]["decline_category"],
        "unsupported-higher-order-product"
    );
    assert!(
        cubic["compile_time"]["algebraic_legality"]["blocking_expr_kind"]
            .as_str()
            .is_some_and(|kind| kind.contains("binary-mul"))
    );
    assert!(cubic["compile_time"]["algebraic_legality"]["blocking_span"].is_object());
    assert_eq!(cubic["compile_time"]["selected_route"], "direct");
    assert_eq!(
        cubic["compile_time"]["decline_category"],
        "unsupported-higher-order-product"
    );

    // 2b. Helper-body cubic decline: still resolves blocking expression & span inside local helper body.
    let helper_cubic = find_site(sites, "helper_cubic_decline");
    assert_eq!(
        helper_cubic["compile_time"]["algebraic_legality"]["status"],
        "declined"
    );
    assert_eq!(
        helper_cubic["compile_time"]["algebraic_legality"]["decline_category"],
        "unsupported-higher-order-product"
    );
    assert!(
        helper_cubic["compile_time"]["algebraic_legality"]["blocking_expr_kind"]
            .as_str()
            .is_some_and(|kind| kind.contains("binary-mul")),
        "{helper_cubic:?}"
    );
    assert!(
        helper_cubic["compile_time"]["algebraic_legality"]["blocking_span"].is_object(),
        "{helper_cubic:?}"
    );

    // 3. Division by axis containing 0: declined as unproven trap with blocking span.
    let trap = find_site(sites, "trap_decline");
    assert_eq!(
        trap["compile_time"]["algebraic_legality"]["status"],
        "declined"
    );
    assert_eq!(
        trap["compile_time"]["algebraic_legality"]["decline_category"],
        "unproven-trap"
    );
    assert!(
        trap["compile_time"]["algebraic_legality"]["blocking_expr_kind"]
            .as_str()
            .is_some_and(|kind| kind.contains("binary-div"))
    );
    assert!(trap["compile_time"]["algebraic_legality"]["blocking_span"].is_object());
    assert_eq!(trap["compile_time"]["selected_route"], "direct");
    assert_eq!(trap["compile_time"]["decline_category"], "unproven-trap");

    // 4. Large [400, 400] quadratic: algebraically legal, declined by 1 MiB scratch budget.
    let budget = find_site(sites, "budget_decline");
    assert_eq!(
        budget["compile_time"]["algebraic_legality"]["status"],
        "legal"
    );
    assert_eq!(
        budget["compile_time"]["algebraic_legality"]["potential_layout_cells"],
        160_801
    );
    assert_eq!(
        budget["compile_time"]["algebraic_legality"]["potential_layout_bytes"],
        1_286_408
    );
    assert_eq!(
        budget["compile_time"]["cost_decision"]["status"],
        "scratch-budget-exceeded"
    );
    assert_eq!(
        budget["compile_time"]["cost_decision"]["required_bytes"],
        1_286_408
    );
    assert_eq!(
        budget["compile_time"]["cost_decision"]["budget_bytes"],
        1_048_576
    );
    assert_eq!(budget["compile_time"]["selected_route"], "direct");
    assert_eq!(
        budget["compile_time"]["decline_category"],
        "scratch-budget-exceeded"
    );

    // 5. Factored row-sum with pending runtime input-range preflight guard.
    let factored = find_site(sites, "factored_with_preflight");
    assert_eq!(
        factored["compile_time"]["algebraic_legality"]["status"],
        "legal"
    );
    assert_eq!(
        factored["compile_time"]["algebraic_legality"]["source_kind"],
        "row-sum"
    );
    assert_eq!(factored["compile_time"]["captured_input_count"], 4);
    assert_eq!(factored["compile_time"]["selected_route"], "factored");
    assert!(factored["compile_time"]["split_depth"].is_null());
    assert_eq!(
        factored["runtime"]["pending_guards"][0]["kind"],
        "input-range-preflight"
    );
    assert_eq!(factored["runtime"]["pending_guards"][0]["tensor_count"], 4);
    assert_eq!(factored["runtime"]["pending_guards"][0]["row_extent"], 8);

    // 6. Bounded host pruning route (rank 2) with explicit split depth and pilot-dense-switch guard.
    let bounded = find_site(sites, "bounded_route");
    assert_eq!(bounded["compile_time"]["selected_route"], "bounded");
    assert_eq!(bounded["compile_time"]["split_depth"], 1);
    assert_eq!(
        bounded["runtime"]["pending_guards"][0]["kind"],
        "bounded-pilot-dense-switch"
    );
    assert_eq!(bounded["runtime"]["pending_guards"][0]["pilot_prefixes"], 4);

    // 7. Bounded rank-3 grid [12, 4, 3]: estimated_bytes includes row_extrema_bytes above base factor layout.
    let bounded_rank3 = find_site(sites, "bounded_rank3_route");
    assert_eq!(bounded_rank3["compile_time"]["selected_route"], "bounded");
    assert_eq!(bounded_rank3["compile_time"]["split_depth"], 1);
    let base_layout_bytes =
        bounded_rank3["compile_time"]["algebraic_legality"]["potential_layout_bytes"]
            .as_u64()
            .expect("potential_layout_bytes");
    let peak_estimated_bytes = bounded_rank3["compile_time"]["estimated_bytes"]
        .as_u64()
        .expect("estimated_bytes");
    assert!(
        peak_estimated_bytes > base_layout_bytes,
        "rank-3 bounded peak scratch ({peak_estimated_bytes}) must exceed base factor layout ({base_layout_bytes}) due to row_extrema_bytes"
    );
}

#[test]
fn space_opt_7_1_unrelated_program_output_and_json_schema_unchanged() {
    let fixture = fixture_path("unrelated.fab");
    let (human, _) = run_cost(&[], &fixture);
    let (json_raw, _) = run_cost(&["--json"], &fixture);

    assert!(!human.contains("space optimizations:"), "{human}");
    assert!(!human.contains("space_optimizations"), "{human}");

    let payload: Value = serde_json::from_str(json_raw.trim()).expect("parse cost json");
    let keys: BTreeSet<&str> = payload
        .as_object()
        .expect("root json object")
        .keys()
        .map(String::as_str)
        .collect();
    let expected: BTreeSet<&str> = [
        "version",
        "legend",
        "min_class",
        "package",
        "functions",
        "sites",
        "arithmetic",
    ]
    .into_iter()
    .collect();
    assert_eq!(keys, expected);
    assert!(payload.get("space_optimizations").is_none());
}

#[test]
fn space_opt_7_1_cold_and_warm_portable_hir_cli_agree() {
    let fixture = fixture_path("dials_and_declines.fab");
    let temp = tempfile::tempdir().expect("temp dir for dual HIR export");
    let dual_path = temp.path().join("dials_and_declines.dual.fab");

    let exported = Command::new(faber_binary())
        .args(["ir", "export-dual"])
        .arg(&fixture)
        .arg("-o")
        .arg(&dual_path)
        .output()
        .expect("run faber-bare ir export-dual");
    assert!(
        exported.status.success(),
        "export-dual failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&exported.stdout),
        String::from_utf8_lossy(&exported.stderr)
    );

    let dual_text = std::fs::read_to_string(&dual_path).expect("read dual document");
    assert!(dual_text.contains("+++ sexp hir"), "{dual_text}");
    assert_no_persisted_optimizer_state(&dual_text);

    let (cold_human, _) = run_cost(&[], &fixture);
    let (cold_json_raw, _) = run_cost(&["--json"], &fixture);
    let (warm_human, _) = run_cost(&[], &dual_path);
    let (warm_json_raw, _) = run_cost(&["--json"], &dual_path);

    let cold_json: Value = serde_json::from_str(cold_json_raw.trim()).expect("cold json");
    let warm_json: Value = serde_json::from_str(warm_json_raw.trim()).expect("warm json");
    assert_eq!(
        warm_json["space_optimizations"],
        cold_json["space_optimizations"]
    );

    let cold_section = cold_human
        .split_once("\nspace optimizations:\n")
        .map(|(_, section)| section)
        .expect("cold space optimizations section");
    let warm_section = warm_human
        .split_once("\nspace optimizations:\n")
        .map(|(_, section)| section)
        .expect("warm space optimizations section");
    assert_eq!(warm_section, cold_section);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn space_opt_7_1_cold_and_warm_portable_hir_reload_agree() {
    let fixture = fixture_path("dials_and_declines.fab");
    let source = std::fs::read_to_string(&fixture).expect("read dials_and_declines.fab");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(radix::Target::HirFhir);
    let session = Session::new(config);

    let cold_unit = analyze_source(
        &session,
        "dials_and_declines.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .expect("cold analyze_source");
    let cold_inspections = collect_unit_space_opt_inspections(cold_unit.application_view());
    assert_eq!(cold_inspections.len(), 8);

    let artifact = from_analyzed(&cold_unit, "", "dials_and_declines.fab");
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("validate portable HIR artifact");
    let wire = radix_hir_fhir::encode_sexp(&artifact).expect("encode portable HIR S-expression");
    assert_no_persisted_optimizer_state(&wire);

    let mut warm_unit = load_hir_sexp(&wire).expect("reload portable HIR S-expression");
    reconstruct_unit_space_domains_with_providers(
        &warm_unit.hir,
        &mut warm_unit.types,
        &mut warm_unit.resolver,
        &mut warm_unit.interner,
        &warm_unit.provider_units,
        &BTreeMap::new(),
    );
    let warm_inspections = collect_unit_space_opt_inspections(warm_unit.application_view());
    assert_eq!(warm_inspections, cold_inspections);
}

#[test]
fn space_opt_7_1_inspection_matches_actual_lowering_decisions() {
    let fixture = fixture_path("dials_and_declines.fab");
    let source = std::fs::read_to_string(&fixture).expect("read dials_and_declines.fab");
    let config = Config::default().with_dev_locale_root();
    let session = Session::new(config);

    let unit = analyze_source(
        &session,
        "dials_and_declines.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .expect("analyze dials_and_declines.fab");

    let options = SpaceOptInspectOptions {
        plan_config: HostPlanConfig::default(),
        kernel_lowering: KernelLowering::Device,
        air_lanes_as_host: false,
        imported_space_methods: Arc::default(),
    };
    let inspections =
        collect_unit_space_opt_inspections_with_options(unit.application_view(), &options);
    let decisions = collect_actual_lowering_space_opt_decisions(
        unit.application_view(),
        MirLoweringOptions::default(),
    )
    .expect("actual MIR lowering succeeds");

    assert_eq!(inspections.len(), 8);
    assert_eq!(decisions.len(), inspections.len());

    for (inspection, (decision_owner, decision)) in inspections.iter().zip(&decisions) {
        assert_eq!(decision_owner, &inspection.owner_function);
        assert_eq!(decision.reduction_expr_id, inspection.reduction_hir_id);

        let inspect_has_guard = !inspection.pending_runtime_guards.is_empty();
        match &decision.selection {
            HostSpaceOptSelection::Direct { reason } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::Direct);
                assert_eq!(inspection.split_depth, None);
                assert!(!inspect_has_guard);
                let expected_cat = match reason {
                    HostPlanDeclineReason::DeviceTarget => SpaceOptDeclineCategory::DeviceTarget,
                    HostPlanDeclineReason::CandidateDeclined(_) => {
                        SpaceOptDeclineCategory::UnsupportedCandidate
                    }
                    HostPlanDeclineReason::FilterOrEffectfulIdentity => {
                        SpaceOptDeclineCategory::FilterOrEffectfulIdentity
                    }
                    HostPlanDeclineReason::EmptyDomain => SpaceOptDeclineCategory::EmptyDomain,
                    HostPlanDeclineReason::SafetyNotSpeculatable => {
                        assert!(matches!(
                            inspection.algebraic_legality,
                            SpaceOptAlgebraicStatus::Declined {
                                category: SpaceOptDeclineCategory::UnprovenTrap
                                    | SpaceOptDeclineCategory::UnsafeEffectsOrMutation
                                    | SpaceOptDeclineCategory::NonFactorizableExpression,
                                ..
                            }
                        ));
                        continue;
                    }
                    HostPlanDeclineReason::NotFactorizable => {
                        assert!(matches!(
                            inspection.algebraic_legality,
                            SpaceOptAlgebraicStatus::Declined {
                                category: SpaceOptDeclineCategory::UnsupportedHigherOrderProduct
                                    | SpaceOptDeclineCategory::NonFactorizableExpression
                                    | SpaceOptDeclineCategory::UnprovenTrap
                                    | SpaceOptDeclineCategory::CostOverflow,
                                ..
                            }
                        ));
                        continue;
                    }
                    HostPlanDeclineReason::RangeProofDeclined => {
                        SpaceOptDeclineCategory::RangeProofDeclined
                    }
                    HostPlanDeclineReason::ScratchBudgetExceeded { .. } => {
                        SpaceOptDeclineCategory::ScratchBudgetExceeded
                    }
                    HostPlanDeclineReason::UnknownDynamicCost => {
                        SpaceOptDeclineCategory::UnknownDynamicCost
                    }
                    HostPlanDeclineReason::CostOverflow => SpaceOptDeclineCategory::CostOverflow,
                    HostPlanDeclineReason::Uneconomic { .. } => SpaceOptDeclineCategory::Uneconomic,
                    HostPlanDeclineReason::LoweringPreconditionFailed => {
                        SpaceOptDeclineCategory::LoweringPreconditionFailed
                    }
                    HostPlanDeclineReason::FloatDeclined(_) => {
                        assert_eq!(inspection.selected_route, SpaceOptRouteKind::Direct);
                        assert!(inspection.decline_category.is_some());
                        continue;
                    }
                };
                assert_eq!(inspection.decline_category, Some(expected_cat));
            }
            HostSpaceOptSelection::Factored { has_runtime_guard } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::Factored);
                assert_eq!(inspection.split_depth, None);
                assert_eq!(inspection.decline_category, None);
                let expected_guard = *has_runtime_guard;
                assert_eq!(inspect_has_guard, expected_guard);
                assert_eq!(
                    inspection.estimated_bytes,
                    decision.peak_scratch.as_ref().map(|p| p.padded_total_bytes)
                );
            }
            HostSpaceOptSelection::FloatRefined { split_depth, .. } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::FloatRefined);
                assert_eq!(inspection.split_depth, Some(*split_depth));
                assert_eq!(inspection.decline_category, None);
                assert!(!inspect_has_guard);
            }
            HostSpaceOptSelection::Bounded {
                split_depth,
                has_runtime_guard,
                pilot_prefixes,
            } => {
                assert_eq!(inspection.selected_route, SpaceOptRouteKind::Bounded);
                assert_eq!(inspection.split_depth, Some(*split_depth));
                assert_eq!(inspection.decline_category, None);
                let expected_guard = *has_runtime_guard || pilot_prefixes.is_some();
                assert_eq!(inspect_has_guard, expected_guard);
                assert_eq!(
                    inspection
                        .pending_runtime_guards
                        .iter()
                        .find_map(|g| match g {
                            SpaceOptPendingRuntimeGuard::BoundedPilotDenseSwitch {
                                pilot_prefixes,
                            } => {
                                Some(*pilot_prefixes)
                            }
                            _ => None,
                        }),
                    *pilot_prefixes
                );
                assert_eq!(
                    inspection.estimated_bytes,
                    decision
                        .bounded_estimate
                        .as_ref()
                        .map(|b| b.total_scratch_bytes)
                );
            }
        }
    }
}
