//! Space Optimization 7.3 (`#3109`): Differential controls across hosts,
//! devices, numeric policies, portable HIR reload, and scratch budgets.
//!
//! Zero embedded Faber source strings or temporary `.fab` files: loads
//! `corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab` and
//! `corpus/device/space-opt-6-8/`.

#[path = "space_opt_diff_helpers.rs"]
mod diff_helpers;
#[path = "../support/faber_bin.rs"]
mod faber_bin;

use super::space_opt_hw_test::{extended_dials_plan, make_spec, space_opt_package};
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::device::space_opt_dispatch::{
    SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptInvokeInputs,
    build_bounded_single_program, plan_device_space_opt_route,
};
use crate::package::test_support::stdout_section_lines;
use faber_device_runtime::device::space_opt_reconcile::{
    SpaceOptBackendMatrixRow, SpaceOptExecutionRoute, SpaceOptExecutionTier,
    SpaceOptTimingBreakdown,
};
use faber_emit_metal::document::emit_msl_programs;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::hir::artifact::{load_hir_sexp, reconstruct_unit_space_domains_with_providers};
use radix::module::hir::serialize::from_analyzed;
use radix_kir::build::expr::{lit_u64, lt, ne, or};
use radix_kir::ir::VarId;
use radix_kir::{Expr, Target};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_dense::SpaceOptDenseMembership;
use radix_kir_lower::space_opt_prep::SpaceOptPrepSource;
use radix_mir::{
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDeviceSpaceExtremumOp,
};
use radix_mir_lower::lower::space_opt_inspect::{
    SpaceOptDeclineCategory, SpaceOptPlanInspection, SpaceOptRouteKind,
    collect_unit_space_opt_inspections,
};
use radix_mir_lower::lower::{
    HostPlanDeclineReason, HostSpaceOptDecisionRecord, HostSpaceOptSelection, MirLoweringOptions,
    collect_actual_lowering_space_opt_decisions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn find_faber_bare_bin() -> PathBuf {
    if let Some(explicit) = std::env::var_os("CARGO_BIN_EXE_faber-bare") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let exe = std::env::current_exe().expect("current test exe");
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("target/<profile>");
    let candidate = profile_dir.join(format!("faber-bare{}", std::env::consts::EXE_SUFFIX));
    if candidate.is_file() {
        return candidate;
    }
    faber_bin::faber_bin().to_path_buf()
}

fn reference_fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab")
}

fn find_inspections<'a>(
    inspections: &'a [SpaceOptPlanInspection],
    owner: &str,
) -> Vec<&'a SpaceOptPlanInspection> {
    inspections
        .iter()
        .filter(|item| item.owner_function == owner)
        .collect()
}

fn assert_inspections_match_decisions(
    label: &str,
    inspections: &[SpaceOptPlanInspection],
    decisions: &[(String, HostSpaceOptDecisionRecord)],
) {
    assert_eq!(inspections.len(), decisions.len(), "{label}: len mismatch");
    for (insp, (owner, dec)) in inspections.iter().zip(decisions) {
        assert_eq!(owner, &insp.owner_function, "{label}: owner mismatch");
        assert_eq!(
            dec.reduction_expr_id, insp.reduction_hir_id,
            "{label}: `{owner}` id"
        );
        match &dec.selection {
            HostSpaceOptSelection::Direct { reason } => {
                assert_eq!(
                    insp.selected_route,
                    SpaceOptRouteKind::Direct,
                    "{label}: `{owner}`"
                );
                assert!(
                    insp.decline_category.is_some(),
                    "{label}: `{owner}` decline_category"
                );
                assert!(
                    !matches!(reason, HostPlanDeclineReason::DeviceTarget),
                    "{owner}"
                );
            }
            HostSpaceOptSelection::Factored { has_runtime_guard } => {
                assert_eq!(
                    insp.selected_route,
                    SpaceOptRouteKind::Factored,
                    "{label}: `{owner}`"
                );
                assert_eq!(insp.split_depth, None, "{label}: `{owner}`");
                assert_eq!(
                    !insp.pending_runtime_guards.is_empty(),
                    *has_runtime_guard,
                    "{owner}"
                );
            }
            HostSpaceOptSelection::Bounded { split_depth, .. } => {
                assert_eq!(
                    insp.selected_route,
                    SpaceOptRouteKind::Bounded,
                    "{label}: `{owner}`"
                );
                assert_eq!(insp.split_depth, Some(*split_depth), "{label}: `{owner}`");
            }
            HostSpaceOptSelection::FloatRefined { split_depth, .. } => {
                assert_eq!(
                    insp.selected_route,
                    SpaceOptRouteKind::FloatRefined,
                    "{label}: `{owner}`"
                );
                assert_eq!(insp.split_depth, Some(*split_depth), "{label}: `{owner}`");
            }
        }
    }
}

#[test]
fn space_opt_7_3_host_differential_all_four_routes_warm_compile_and_deterministic() {
    let path = reference_fixture_path();
    let (pkg_cfg, _) =
        faber_cli::package::config_with_locale(CodegenTarget::MirClif, &path, None, None)
            .expect("config_with_locale for space-opt-7-3.fab");
    let pkg = radix::program::analyze::analyze_package(
        &pkg_cfg,
        &path,
        &faber_cli::package::faber_analysis_seams(),
    )
    .expect("analyze_package space-opt-7-3.fab");
    let unit = &pkg.nodes[&pkg.entry.expect("entry id")].analysis;

    let cold_insp = collect_unit_space_opt_inspections(unit.application_view());
    let cold_dec = collect_actual_lowering_space_opt_decisions(
        unit.application_view(),
        MirLoweringOptions::default(),
    )
    .expect("cold MIR lowering decisions");
    assert_inspections_match_decisions("cold", &cold_insp, &cold_dec);

    let reached: BTreeSet<&'static str> = cold_insp
        .iter()
        .map(|s| s.selected_route.as_str())
        .collect();
    assert_eq!(
        reached,
        BTreeSet::from(["direct", "factored", "bounded", "float-refined"])
    );

    for owner in [
        "solve_r1_min",
        "solve_r1_max",
        "solve_r1_argmin",
        "solve_r1_argmax",
    ] {
        let s = find_inspections(&cold_insp, owner);
        assert_eq!(s.len(), 1, "{owner}");
        assert_eq!(s[0].selected_route, SpaceOptRouteKind::Direct, "{owner}");
        assert_eq!(s[0].rank, Some(1), "{owner}");
    }
    for owner in [
        "solve_r2_min",
        "solve_r2_max",
        "solve_r2_argmin",
        "solve_r2_argmax",
    ] {
        let s = find_inspections(&cold_insp, owner);
        assert_eq!(s.len(), 1, "{owner}");
        assert_eq!(s[0].selected_route, SpaceOptRouteKind::Factored, "{owner}");
        assert_eq!(s[0].extents, vec![9, 5], "{owner}");
    }
    for (owner, split) in [
        ("solve_r3_good_min", 1),
        ("solve_r3_good_max", 1),
        ("solve_r3_good_argmin", 1),
        ("solve_r3_good_argmax", 1),
        ("solve_r3_weak_min", 1),
        ("solve_r3_weak_argmin", 1),
        ("solve_r3_hole_min", 1),
        ("solve_r3_hole_argmin", 1),
        ("solve_r3_hole_weak_argmin", 1),
        ("solve_r4_min", 2),
        ("solve_r4_max", 2),
        ("solve_r4_argmin", 2),
        ("solve_r4_argmax", 2),
        ("solve_target_change", 1),
    ] {
        let s = find_inspections(&cold_insp, owner);
        assert_eq!(s.len(), 1, "{owner}");
        assert_eq!(s[0].selected_route, SpaceOptRouteKind::Bounded, "{owner}");
        assert_eq!(s[0].split_depth, Some(split), "{owner}");
    }
    for owner in [
        "solve_close_min",
        "solve_close_max",
        "solve_close_argmin",
        "solve_close_argmax",
    ] {
        let s = find_inspections(&cold_insp, owner);
        assert_eq!(s.len(), 1, "{owner}");
        assert_eq!(
            s[0].selected_route,
            SpaceOptRouteKind::FloatRefined,
            "{owner}"
        );
    }
    for owner in ["solve_unsafe_div_min", "solve_unsafe_div_argmin"] {
        let s = find_inspections(&cold_insp, owner);
        assert_eq!(s.len(), 1, "{owner}");
        assert_eq!(s[0].selected_route, SpaceOptRouteKind::Direct, "{owner}");
        assert_eq!(
            s[0].decline_category,
            Some(SpaceOptDeclineCategory::UnprovenTrap),
            "{owner}"
        );
    }
    let cubic = find_inspections(&cold_insp, "solve_unsafe_cubic_min");
    assert_eq!(cubic.len(), 1);
    assert!(matches!(
        cubic[0].decline_category,
        Some(
            SpaceOptDeclineCategory::UnsupportedHigherOrderProduct
                | SpaceOptDeclineCategory::NonFactorizableExpression
        )
    ));
    let empty_count = find_inspections(&cold_insp, "verify_r3_bounded")
        .into_iter()
        .filter(|s| s.decline_category == Some(SpaceOptDeclineCategory::EmptyDomain))
        .count();
    assert_eq!(empty_count, 2);

    // Cold vs warm portable HIR reload (from_analyzed -> encode_sexp -> load_hir_sexp).
    let artifact = from_analyzed(unit, "", "space-opt-7-3.fab");
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("validate HIR artifact");
    let wire = radix_hir_fhir::encode_sexp(&artifact).expect("encode portable HIR sexp");
    let mut warm = load_hir_sexp(&wire).expect("load portable HIR sexp");
    reconstruct_unit_space_domains_with_providers(
        &warm.hir,
        &mut warm.types,
        &mut warm.resolver,
        &mut warm.interner,
        &warm.provider_units,
        &BTreeMap::new(),
    );
    let warm_insp = collect_unit_space_opt_inspections(warm.application_view());
    let warm_dec = collect_actual_lowering_space_opt_decisions(
        warm.application_view(),
        MirLoweringOptions::default(),
    )
    .expect("warm MIR lowering decisions");
    assert_eq!(warm_insp, cold_insp, "warm HIR reload inspections diverged");
    assert_eq!(
        warm_dec, cold_dec,
        "warm HIR reload lowering decisions diverged"
    );

    // Run unmodified on-disk fixture under `clif-jit` and `clif-jit --deterministic`.
    let faber = find_faber_bare_bin();
    let run_norm = Command::new(&faber)
        .args(["run", "--target", "clif-jit"])
        .arg(&path)
        .output()
        .expect("run faber-bare clif-jit");
    assert!(
        run_norm.status.success(),
        "{}",
        String::from_utf8_lossy(&run_norm.stderr)
    );
    let run_det = Command::new(&faber)
        .args(["run", "--target", "clif-jit", "--deterministic"])
        .arg(&path)
        .output()
        .expect("run faber-bare clif-jit --deterministic");
    assert!(
        run_det.status.success(),
        "{}",
        String::from_utf8_lossy(&run_det.stderr)
    );
    assert_eq!(run_norm.stdout, run_det.stdout);

    let expected = stdout_section_lines(&path);
    let actual: Vec<String> = String::from_utf8_lossy(&run_norm.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(actual, expected);
    println!(
        "space_opt_7_3_host_differential: matched_sites={} reached_routes={:?} cold_vs_warm=PASS deterministic_stdout_lines={}",
        cold_insp.len(),
        reached,
        actual.len()
    );
}

#[cfg(target_os = "macos")]
fn try_in_process_metal_hw_row(pkg: &Path, budget_bytes: u64) -> SpaceOptBackendMatrixRow {
    use faber_cli::device_cli::mir_session::{
        CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
    };
    use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
    use faber_device_runtime::radix_device_metal::{
        MetalRuntime, SystemMetalDriver, system_devices,
    };
    use radix::module::driver::Config;
    use radix::module::lexer::Span;
    use radix::program::mir::{DeviceSelection, with_interpreted_bound_package_mir};
    use radix_mir::kernel_entry_name;
    use radix_mir_values::kernel_dispatch::KernelDispatcher;
    use radix_mir_values::{BufferHost, Value};

    let Some(info) = system_devices().into_iter().next() else {
        return SpaceOptBackendMatrixRow::skipped(
            "space_opt_6_8_metal",
            SpaceOptExecutionRoute::BoundedDevice,
            "metal",
            "no physical Metal device available",
            budget_bytes,
        );
    };
    let Ok(driver) = SystemMetalDriver::open(info.registry_id) else {
        return SpaceOptBackendMatrixRow::skipped(
            "space_opt_6_8_metal",
            SpaceOptExecutionRoute::BoundedDevice,
            "metal",
            "Metal device open failed",
            budget_bytes,
        );
    };
    faber_cli::emitter_protocol::faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));

    let config = Config::default().with_target(CodegenTarget::MirClif);
    let mut host = BufferHost::default();
    let mut gpu_launches = 0u64;
    let mut syncs = 0u64;
    let mut winner_score = None;
    with_interpreted_bound_package_mir(
        &config,
        pkg,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                pkg,
                DeviceSelection::Metal,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            let built = session_dispatcher(pkg, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            assert!(dispatcher.borrow().refused.is_empty());
            let by_name: BTreeMap<String, _> = validated
                .program()
                .functions
                .iter()
                .map(|f| (kernel_entry_name(f, &lowered.interner), f.id))
                .collect();
            let ext_id = *by_name.get("ext_dials_min").expect("ext_dials_min");
            let arg_id = *by_name.get("ext_dials_argmin").expect("ext_dials_argmin");
            let hook = dispatcher.clone();
            let out = hook
                .borrow_mut()
                .dispatch(ext_id, &mut [], Span::default())
                .expect("Metal ext_dials_min dispatch");
            assert_eq!(out, Some(Value::Int(1)));
            let arg_out = hook
                .borrow_mut()
                .dispatch(arg_id, &mut [], Span::default())
                .expect("Metal ext_dials_argmin dispatch");
            assert_eq!(
                arg_out,
                Some(Value::Tuple(vec![
                    Value::Int(0),
                    Value::Int(3),
                    Value::Int(2),
                ]))
            );
            winner_score = Some(1);
            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.kir_not_yet.is_empty(), "{receipt:?}");
            assert_eq!(receipt.runtime.cpu_launch_count, 0, "{receipt:?}");
            assert!(receipt.runtime.gpu_launch_count > 0, "{receipt:?}");
            gpu_launches = receipt.runtime.gpu_launch_count;
            syncs = receipt.runtime.blocking_wait_count;
            Ok(())
        },
    )
    .expect("Metal hardware dispatch succeeds");

    SpaceOptBackendMatrixRow {
        problem_name: "space_opt_6_8_metal".to_owned(),
        route: SpaceOptExecutionRoute::BoundedDevice,
        tier: SpaceOptExecutionTier::MetalHardware,
        target_id: format!("metal:{} (launches={gpu_launches})", info.name),
        executed_on_hardware: true,
        emission_only: false,
        skipped: false,
        skip_reason: None,
        winner_valid: true,
        winner_score,
        winner_ordinal: None,
        uniquely_scored_points: None,
        certified_exclusions: None,
        peak_scratch_bytes: 0,
        budget_bytes,
        sync_count: syncs,
        readback_count: 1,
        timings: SpaceOptTimingBreakdown::default(),
    }
}

#[cfg(not(target_os = "macos"))]
fn try_in_process_metal_hw_row(_pkg: &Path, budget_bytes: u64) -> SpaceOptBackendMatrixRow {
    SpaceOptBackendMatrixRow::skipped(
        "space_opt_6_8_metal",
        SpaceOptExecutionRoute::BoundedDevice,
        "metal",
        "non-macOS host",
        budget_bytes,
    )
}

fn append_metal_emission_and_optional_hw_rows(matrix: &mut Vec<SpaceOptBackendMatrixRow>) {
    let metal = Target::metal();
    let budget = SpaceOptDeviceBudgetConfig::default();
    let spec = make_spec(
        "metal_msl_rank4",
        SpaceOptPrepSource::FromMirPlan {
            plan: diff_helpers::rank4_unequal_plan(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 4 },
    );
    let SpaceOptDeviceRoute::BoundedTiled(tile_plan) =
        plan_device_space_opt_route(&spec, &metal, &budget).expect("metal bounded route")
    else {
        panic!("expected Metal BoundedTiled");
    };
    let t0 = Instant::now();
    let prog = build_bounded_single_program(&spec, &tile_plan, &metal, &budget).unwrap();
    let msl = emit_msl_programs(&[(prog, metal)], false).expect("emit MSL");
    let prep_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    assert!(msl.contains("prefix_bounds") && msl.contains("suffix_partials"));
    matrix.push(SpaceOptBackendMatrixRow::metal_emission_only(
        "rank4_3x2x3x2",
        SpaceOptExecutionRoute::BoundedDevice,
        tile_plan.target_id,
        tile_plan.peak_scratch_bytes,
        tile_plan.budget_bytes,
        prep_ns,
    ));

    let pkg = space_opt_package();
    let metal_run = run_package(request(&pkg, ClifTestTarget::Metal, &[]));
    if metal_run.is_no_device() {
        matrix.push(SpaceOptBackendMatrixRow::skipped(
            "space_opt_6_8_metal",
            SpaceOptExecutionRoute::BoundedDevice,
            "metal",
            "no physical Metal device available",
            budget.max_scratch_bytes,
        ));
    } else if metal_run.exit_status == 0 {
        let receipt = metal_run.runtime_receipt.clone().expect("Metal receipt");
        assert!(receipt.gpu_launch_count > 0, "{receipt:?}");
        assert_eq!(receipt.cpu_launch_count, 0, "{receipt:?}");
        assert_eq!(receipt.kir_not_yet_count, 0, "{receipt:?}");
        let stdout = metal_run.into_stdout_or_err().expect("Metal stdout");
        assert_eq!(stdout, stdout_section_lines(&pkg.join("src/main.fab")));
        matrix.push(SpaceOptBackendMatrixRow {
            problem_name: "space_opt_6_8_metal".to_owned(),
            route: SpaceOptExecutionRoute::BoundedDevice,
            tier: SpaceOptExecutionTier::MetalHardware,
            target_id: "metal-hw".to_owned(),
            executed_on_hardware: true,
            emission_only: false,
            skipped: false,
            skip_reason: None,
            winner_valid: true,
            winner_score: None,
            winner_ordinal: None,
            uniquely_scored_points: None,
            certified_exclusions: None,
            peak_scratch_bytes: 0,
            budget_bytes: budget.max_scratch_bytes,
            sync_count: receipt.blocking_wait_count,
            readback_count: 1,
            timings: SpaceOptTimingBreakdown::default(),
        });
    } else {
        let err = metal_run.into_stdout_or_err().expect_err("metal err");
        if err.contains("no executable `faber-emit-metal`") {
            matrix.push(try_in_process_metal_hw_row(&pkg, budget.max_scratch_bytes));
        } else {
            panic!("smallest failing case `space_opt_6_8_metal/MetalHardware`: {err}");
        }
    }
}

#[test]
fn space_opt_7_3_cross_backend_integer_matrix_reconciliation_and_budget_change() {
    let budget = SpaceOptDeviceBudgetConfig::default();
    let mut matrix = Vec::new();

    diff_helpers::verify_rank1_host_and_dense(&mut matrix);

    let r2_spec = make_spec(
        "rank2_5x4",
        SpaceOptPrepSource::FromMirPlan {
            plan: diff_helpers::rank2_unequal_plan(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 2 },
    );
    let r2_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank2_5x4",
        &r2_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| true),
    );
    assert_eq!(r2_rep.bounded_device.estimated.split_depth, Some(1));

    let r3_good_spec = make_spec(
        "rank3_dials_good",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let r3_good_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank3_dials_good",
        &r3_good_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| true),
    );
    assert!(
        r3_good_rep
            .bounded_device
            .measured
            .eliminated_prefixes
            .unwrap()
            >= 1
    );

    let r3_reord_spec = make_spec(
        "rank3_reordered_9201",
        SpaceOptPrepSource::FromMirPlan {
            plan: diff_helpers::reordered_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let r3_reord_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank3_reordered_9201",
        &r3_reord_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| true),
    );
    assert_eq!(r3_reord_rep.bounded_device.winner_ordinal, Some(10));

    let r3_weak_spec = make_spec(
        "rank3_weak_bound",
        SpaceOptPrepSource::FromMirPlan {
            plan: diff_helpers::weak_bound_reordered_plan(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let r3_weak_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank3_weak_bound",
        &r3_weak_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| true),
    );
    assert_eq!(r3_weak_rep.bounded_device.winner_ordinal, Some(0));
    assert_eq!(
        r3_weak_rep.bounded_device.measured.uniquely_scored_points,
        Some(24)
    );

    // Static hole excluding first winner (2, 3, 0) at coords (1, 2, 0) (ord=10) promotes (0, 3, 2) at ord=17.
    let mut hole_plan = diff_helpers::reordered_dials_plan(MirDeviceSpaceExtremumOp::ArgMin);
    hole_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let (c0, c1, c2) = (VarId(0), VarId(1), VarId(2));
    let mut r3_hole_spec = make_spec(
        "rank3_hole_no_ord10",
        SpaceOptPrepSource::FromMirPlan {
            plan: hole_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    r3_hole_spec.allow_masked_dense_table_reads = true;
    r3_hole_spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        value: or(
            ne(Expr::Var(c0), lit_u64(1)),
            or(ne(Expr::Var(c1), lit_u64(2)), ne(Expr::Var(c2), lit_u64(0))),
        ),
        captures: Vec::new(),
    });
    let r3_hole_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank3_hole_no_ord10",
        &r3_hole_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|ord| ord != 10),
    );
    assert_eq!(r3_hole_rep.bounded_device.winner_ordinal, Some(17));
    assert_eq!(r3_hole_rep.bounded_device.measured.static_holes, Some(1));

    let mut empty_plan = diff_helpers::reordered_dials_plan(MirDeviceSpaceExtremumOp::Min);
    empty_plan.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I64,
        has_fallback: true,
    };
    empty_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut r3_empty_spec = make_spec(
        "rank3_empty_fallback",
        SpaceOptPrepSource::FromMirPlan {
            plan: empty_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    r3_empty_spec.allow_masked_dense_table_reads = true;
    r3_empty_spec.fallback = Some(-999);
    r3_empty_spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        value: lt(Expr::Var(c0), lit_u64(0)),
        captures: Vec::new(),
    });
    let r3_empty_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank3_empty_fallback",
        &r3_empty_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| false),
    );
    assert!(!r3_empty_rep.bounded_device.winner_valid);
    assert_eq!(r3_empty_rep.bounded_device.winner_score, Some(-999));

    let r4_spec = make_spec(
        "rank4_3x2x3x2",
        SpaceOptPrepSource::FromMirPlan {
            plan: diff_helpers::rank4_unequal_plan(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 4 },
    );
    let r4_rep = diff_helpers::run_reconciled(
        &mut matrix,
        "rank4_3x2x3x2",
        &r4_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_| true),
    );
    assert_eq!(r4_rep.bounded_device.estimated.split_depth, Some(2));

    diff_helpers::verify_same_program_one_field_change(&mut matrix, &budget);
    diff_helpers::verify_budget_shrink_and_ordinary_fallback(&mut matrix);
    append_metal_emission_and_optional_hw_rows(&mut matrix);

    for row in &matrix {
        match &row.tier {
            SpaceOptExecutionTier::MetalHardware => {
                assert!(row.executed_on_hardware && !row.emission_only && !row.skipped);
            }
            SpaceOptExecutionTier::MetalEmissionOnly => {
                assert!(!row.executed_on_hardware && row.emission_only && !row.skipped);
            }
            SpaceOptExecutionTier::Skipped { .. } => {
                assert!(!row.executed_on_hardware && !row.emission_only && row.skipped);
            }
            SpaceOptExecutionTier::HostClif | SpaceOptExecutionTier::CpuKir => {
                assert!(!row.executed_on_hardware && !row.emission_only && !row.skipped);
            }
        }
    }

    println!(
        "\n{:<24} {:<15} {:<18} {:<5} {:<5} {:<5} {:<7} {:<5} {:<7} {:<6} {:<11} {}",
        "case",
        "route",
        "tier",
        "hw",
        "emit",
        "skip",
        "score",
        "ord",
        "scored",
        "excl",
        "scratch/bgt",
        "sync/rd"
    );
    for r in &matrix {
        let tier_lbl = match &r.tier {
            SpaceOptExecutionTier::HostClif => "HostClif",
            SpaceOptExecutionTier::CpuKir => "CpuKir",
            SpaceOptExecutionTier::MetalEmissionOnly => "MetalEmissionOnly",
            SpaceOptExecutionTier::MetalHardware => "MetalHardware",
            SpaceOptExecutionTier::Skipped { .. } => "Skipped",
        };
        let opt_i = |v: Option<i64>| v.map_or_else(|| "-".to_owned(), |x| x.to_string());
        let opt_u = |v: Option<u64>| v.map_or_else(|| "-".to_owned(), |x| x.to_string());
        println!(
            "{:<24} {:<15} {:<18} {:<5} {:<5} {:<5} {:<7} {:<5} {:<7} {:<6} {:>4}/{:<6} {}/{}",
            r.problem_name,
            format!("{:?}", r.route),
            tier_lbl,
            r.executed_on_hardware,
            r.emission_only,
            r.skipped,
            opt_i(r.winner_score),
            opt_u(r.winner_ordinal),
            opt_u(r.uniquely_scored_points),
            opt_u(r.certified_exclusions),
            r.peak_scratch_bytes,
            r.budget_bytes,
            r.sync_count,
            r.readback_count,
        );
    }
    println!("space_opt_7_3_matrix_rows = {}", matrix.len());
}
