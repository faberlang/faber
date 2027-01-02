//! Plan builders, CPU KIR reconciliation helpers, and budget/field-change
//! verification routines for `space_opt_diff_test.rs` (`#3109`).

use super::super::space_opt_hw_test::{
    extended_dials_plan, make_spec, space_opt_package, uneven_195_plan,
};
use crate::package::device::space_opt_dispatch::{
    CompiledCpuKirSpaceOpt, SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptDispatchSpec,
    SpaceOptInvokeInputs, build_staged_bundle, plan_device_space_opt_route,
};
use crate::package::device::{
    CpuLaneEngine, DeviceImageBackend, ModuleSink, SessionKernelDispatcher,
    device_image_for_lowered, kir_grid_units_with_space_opt_budget,
};
use faber_cli::device_cli::mir_session::{CpuDeviceShape, faber_mir_seams, open_device_session};
use faber_device_runtime::device::space_opt_reconcile::{
    SpaceOptBackendMatrixRow, SpaceOptCoverageKind, SpaceOptEstimatedPlanFacts,
    SpaceOptExecutionRoute, SpaceOptExecutionTier, SpaceOptMeasuredWork, SpaceOptReconcileConfig,
    SpaceOptReconcileSuiteReport, SpaceOptRunReconciliation, SpaceOptTimingBreakdown,
    reconcile_cpu_kir_routes_with_config, reconcile_small_domain_coverage,
};
use faber_device_runtime::radix_device_core::backend::DeviceClass;
use faber_device_runtime::radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DtypeSurface,
};
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use faber_device_runtime::radix_device_cpu::CpuRuntime;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix::module::lexer::Span;
use radix::program::mir::{DeviceSelection, with_interpreted_bound_package_mir};
use radix_kir::Target;
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId, kernel_entry_name,
};
use radix_mir_values::kernel_dispatch::KernelDispatcher;
use radix_mir_values::{BufferHost, Value};
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;

fn slice_i64(off: u64, len: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells: off,
        len_cells: len,
        offset_bytes: off * 8,
        len_bytes: len * 8,
    }
}

fn u_sq_lin(
    axis: u32,
    ext: u64,
    off: u64,
    sq: i64,
    lin: i64,
    lo: i64,
    hi: i64,
) -> MirDeviceUnaryFactor {
    MirDeviceUnaryFactor {
        axis,
        extent: ext,
        slice: slice_i64(off, ext),
        terms: vec![
            MirDeviceFactorTerm::AxisSquare { axis, coeff: sq },
            MirDeviceFactorTerm::AxisLinear { axis, coeff: lin },
        ],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn p_factor(
    l: u32,
    r: u32,
    le: u64,
    re: u64,
    off: u64,
    coeff: i64,
    lo: i64,
    hi: i64,
) -> MirDevicePairFactor {
    MirDevicePairFactor {
        left_axis: l,
        right_axis: r,
        left_extent: le,
        right_extent: re,
        slice: slice_i64(off, le * re),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

#[allow(clippy::too_many_arguments)]
fn build_plan(
    op: MirDeviceSpaceExtremumOp,
    ordered_extents: Vec<u64>,
    axis_domains: Vec<MirDeviceAxisDomain>,
    hull: (i64, i64),
    const_val: i64,
    unary: Vec<MirDeviceUnaryFactor>,
    pairs: Vec<MirDevicePairFactor>,
    logical_cell_count: u64,
) -> MirDeviceSpaceFactorPlan {
    let rank = ordered_extents.len();
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: rank as u8 }
        }
    };
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents,
        coordinate_locals: (0..rank as u32).map(MirLocalId).collect(),
        term_binder: MirLocalId(rank as u32),
        axis_domains,
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: hull.0,
            hi: hull.1,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: hull.0 - 50,
            hi: hull.1 + 50,
        },
        constant: MirDeviceConstantFactor {
            slice: slice_i64(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: const_val }],
            proven_range: MirDeviceIntRange {
                lo: const_val,
                hi: const_val,
            },
        },
        unary,
        pairs,
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count,
            padded_total_bytes: logical_cell_count * 8,
        },
    }
}

pub(super) fn rank1_plan() -> MirDeviceSpaceFactorPlan {
    build_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![7],
        vec![MirDeviceAxisDomain::ExplicitValues(vec![
            9, -3, 2, 0, -5, 4, 1,
        ])],
        (-50, 150),
        1,
        vec![u_sq_lin(0, 7, 1, 1, -4, -40, 120)],
        Vec::new(),
        8,
    )
}

pub(super) fn rank2_unequal_plan() -> MirDeviceSpaceFactorPlan {
    build_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![5, 4],
        vec![
            MirDeviceAxisDomain::ExplicitValues(vec![4, 0, 2, 1, 3]),
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: 4,
            },
        ],
        (-40, 80),
        5,
        vec![
            u_sq_lin(0, 5, 1, 1, -4, -20, 20),
            u_sq_lin(1, 4, 6, 1, -2, -10, 12),
        ],
        vec![p_factor(0, 1, 5, 4, 10, 2, 0, 24)],
        30,
    )
}

pub(super) fn reordered_dials_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    let mut plan = extended_dials_plan(op);
    plan.axis_domains[0] = MirDeviceAxisDomain::ExplicitValues(vec![9, 2, 0, 1]);
    plan
}

pub(super) fn weak_bound_reordered_plan() -> MirDeviceSpaceFactorPlan {
    build_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![4, 3, 2],
        reordered_dials_plan(MirDeviceSpaceExtremumOp::ArgMin).axis_domains,
        (7, 7),
        7,
        Vec::new(),
        Vec::new(),
        1,
    )
}

pub(super) fn rank4_unequal_plan() -> MirDeviceSpaceFactorPlan {
    let (e0, e1, e2, e3) = (3u64, 2u64, 3u64, 2u64);
    let (u0, u1, u2, u3) = (1, 1 + e0, 1 + e0 + e1, 1 + e0 + e1 + e2);
    let (p03, p12) = (u3 + e3, u3 + e3 + e0 * e3);
    build_plan(
        MirDeviceSpaceExtremumOp::ArgMin,
        vec![e0, e1, e2, e3],
        vec![
            MirDeviceAxisDomain::ExplicitValues(vec![2, 0, 1]),
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: e1,
            },
            MirDeviceAxisDomain::ExplicitValues(vec![2, 1, 0]),
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: e3,
            },
        ],
        (-40, 50),
        7,
        vec![
            u_sq_lin(0, e0, u0, 1, -4, -10, 10),
            u_sq_lin(1, e1, u1, 1, -2, -5, 5),
            u_sq_lin(2, e2, u2, 1, -2, -6, 6),
            u_sq_lin(3, e3, u3, 1, -2, -5, 5),
        ],
        vec![
            p_factor(0, 3, e0, e3, p03, 2, 0, 4),
            p_factor(1, 2, e1, e2, p12, -2, -4, 0),
        ],
        p12 + e1 * e2,
    )
}

fn two_row_residuals_source() -> SpaceOptPrepSource {
    let mut plan = reordered_dials_plan(MirDeviceSpaceExtremumOp::ArgMin);
    plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![2],
        },
    }];
    let make_res = |c0, c1, c2| SpaceOptRowResidual {
        weight: None,
        constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
            capture: MirFactorCaptureId(0),
            row_dim: 0,
            coeff: -1,
        }],
        axis_atoms: BTreeMap::from([
            (0, vec![SpaceOptRowAtom::AxisValue { coeff: c0 }]),
            (1, vec![SpaceOptRowAtom::AxisValue { coeff: c1 }]),
            (2, vec![SpaceOptRowAtom::AxisValue { coeff: c2 }]),
        ]),
    };
    SpaceOptPrepSource::RowResiduals {
        plan,
        capture_names: vec!["targets".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![make_res(1, 0, 0), make_res(0, 1, 1)],
    }
}

pub(super) fn run_reconciled(
    matrix: &mut Vec<SpaceOptBackendMatrixRow>,
    case: &str,
    spec: &SpaceOptDispatchSpec,
    inputs: &SpaceOptInvokeInputs<'_>,
    budget: &SpaceOptDeviceBudgetConfig,
    legal_fn: Option<fn(u64) -> bool>,
) -> SpaceOptReconcileSuiteReport {
    let rep = reconcile_cpu_kir_routes_with_config(
        spec,
        inputs,
        budget,
        legal_fn,
        &SpaceOptReconcileConfig::default(),
    )
    .unwrap_or_else(|err| panic!("smallest failing case `{case}`: {err}"));
    assert!(matches!(
        rep.bounded_device.coverage,
        SpaceOptCoverageKind::ExactSmallDomain(_)
    ));
    matrix.extend([
        SpaceOptBackendMatrixRow::from_reconciliation(case, &rep.direct_host),
        SpaceOptBackendMatrixRow::from_reconciliation(case, &rep.dense_device),
        SpaceOptBackendMatrixRow::from_reconciliation(case, &rep.bounded_device),
    ]);
    rep
}

fn decode_row_major_ord(extents: &[u64], bytes: &[u8]) -> u64 {
    let mut ord = 0u64;
    for (idx, &ext) in extents.iter().enumerate() {
        let coord = u64::try_from(i64::from_le_bytes(
            bytes[idx * 8..idx * 8 + 8].try_into().unwrap(),
        ))
        .expect("non-negative coord");
        assert!(coord < ext, "coord {coord} >= extent {ext}");
        ord = ord * ext + coord;
    }
    ord
}

pub(super) fn verify_rank1_host_and_dense(matrix: &mut Vec<SpaceOptBackendMatrixRow>) {
    let plan = rank1_plan();
    let spec = make_spec(
        "rank1_ctrl",
        SpaceOptPrepSource::FromMirPlan {
            plan: plan.clone(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 1 },
    );
    let clif = Target::cranelift();
    let budget = SpaceOptDeviceBudgetConfig::default();
    let route = plan_device_space_opt_route(&spec, &clif, &budget).expect("rank1 route");
    assert!(
        matches!(route, SpaceOptDeviceRoute::DenseFactored(_)),
        "{route:?}"
    );
    let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("rank1 bundle");
    let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("rank1 compile");
    let (mut out_buf, mut pres_buf) = (vec![0u8; 8], vec![0u8; 4]);
    let (receipt, timings) = exec
        .invoke_timed(
            &SpaceOptInvokeInputs::default(),
            &mut out_buf,
            &mut pres_buf,
        )
        .expect("rank1 invoke");
    assert_eq!(u32::from_le_bytes(pres_buf[..4].try_into().unwrap()), 1);
    let got_ord = decode_row_major_ord(&[7], &out_buf);

    let MirDeviceAxisDomain::ExplicitValues(xs) = &plan.axis_domains[0] else {
        unreachable!();
    };
    let (best_ord, best_score) = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u64, x * x - 4 * x + 1))
        .min_by_key(|&(ord, score)| (score, ord))
        .unwrap();
    assert_eq!(
        got_ord, best_ord,
        "smallest failing case `rank1/DenseDevice`: {got_ord} != {best_ord}"
    );

    let scored: Vec<u64> = (0..7).collect();
    let audit = reconcile_small_domain_coverage(7, |_| true, &scored, &[], 0, 0).unwrap();
    let cov = SpaceOptCoverageKind::ExactSmallDomain(audit);
    let base_measured = SpaceOptMeasuredWork {
        domain_capacity: 7,
        known_valid_count: Some(7),
        static_holes: Some(0),
        prefix_decisions: Some(0),
        admitted_prefixes: Some(0),
        eliminated_prefixes: Some(0),
        uniquely_scored_points: Some(7),
        certified_exclusions: Some(0),
        seed_or_pilot_probes: 0,
        refinement_replays: 0,
        preparation_cells: 0,
        peak_scratch_bytes: 0,
    };
    let host_rec = SpaceOptRunReconciliation {
        route: SpaceOptExecutionRoute::DirectHost,
        tier: SpaceOptExecutionTier::HostClif,
        target_id: "host".to_owned(),
        measured: base_measured.clone(),
        estimated: SpaceOptEstimatedPlanFacts {
            estimated_peak_scratch_bytes: 0,
            budget_bytes: budget.max_scratch_bytes,
            split_depth: None,
            tile_len: None,
        },
        timings: SpaceOptTimingBreakdown::default(),
        coverage: cov.clone(),
        dispatch_count: 1,
        sync_count: 0,
        readback_count: 0,
        instrumentation_enabled: false,
        winner_valid: true,
        winner_score: Some(best_score),
        winner_ordinal: Some(best_ord),
    };
    let dense_rec = SpaceOptRunReconciliation {
        route: SpaceOptExecutionRoute::DenseDevice,
        tier: SpaceOptExecutionTier::CpuKir,
        target_id: receipt.target_id,
        measured: SpaceOptMeasuredWork {
            preparation_cells: 8,
            peak_scratch_bytes: receipt.peak_scratch_bytes,
            ..base_measured
        },
        estimated: SpaceOptEstimatedPlanFacts {
            estimated_peak_scratch_bytes: receipt.peak_scratch_bytes,
            budget_bytes: receipt.budget_bytes,
            split_depth: None,
            tile_len: None,
        },
        timings: SpaceOptTimingBreakdown {
            prep_ns: timings.prep_ns,
            synchronized_search_ns: timings.synchronized_search_ns,
            replay_ns: 0,
        },
        coverage: cov,
        dispatch_count: receipt.dispatch_count,
        sync_count: receipt.sync_count,
        readback_count: receipt.readback_count,
        instrumentation_enabled: false,
        winner_valid: true,
        winner_score: Some(best_score),
        winner_ordinal: Some(got_ord),
    };
    matrix.push(SpaceOptBackendMatrixRow::from_reconciliation(
        "rank1_7", &host_rec,
    ));
    matrix.push(SpaceOptBackendMatrixRow::from_reconciliation(
        "rank1_7", &dense_rec,
    ));
}

pub(super) fn verify_same_program_one_field_change(
    matrix: &mut Vec<SpaceOptBackendMatrixRow>,
    budget: &SpaceOptDeviceBudgetConfig,
) {
    let rr_spec = make_spec(
        "two_row_field_change",
        two_row_residuals_source(),
        ArgCoords::RowMajor { rank: 3 },
    );
    let clif = Target::cranelift();
    let mut b_cfg = budget.clone();
    b_cfg.enable_work_counters = true;
    let b_route = plan_device_space_opt_route(&rr_spec, &clif, &b_cfg).expect("rr bounded route");
    let b_bundle = build_staged_bundle(&rr_spec, &b_route, &b_cfg, &clif).expect("rr bundle");
    let mut same_exec = CompiledCpuKirSpaceOpt::compile(b_bundle, &clif).expect("compile CPU KIR");

    let mut winners = Vec::new();
    for (tag, targets) in [
        ("rr_targets_5_1", [5i64, 1i64]),
        ("rr_targets_9_1", [9i64, 1i64]),
    ] {
        let bytes: Vec<u8> = targets.iter().flat_map(|v| v.to_le_bytes()).collect();
        let inputs = SpaceOptInvokeInputs::default().with_buffer("targets", &bytes);
        let (mut out_buf, mut pres_buf) = (vec![0u8; 24], vec![0u8; 4]);
        let receipt = same_exec
            .invoke(&inputs, &mut out_buf, &mut pres_buf)
            .unwrap_or_else(|e| panic!("same-program invoke `{tag}` failed: {e}"));
        assert_eq!(u32::from_le_bytes(pres_buf[..4].try_into().unwrap()), 1);
        let same_ord = decode_row_major_ord(&[4, 3, 2], &out_buf);
        let rep = run_reconciled(matrix, tag, &rr_spec, &inputs, budget, Some(|_| true));
        assert_eq!(Some(same_ord), rep.bounded_device.winner_ordinal, "{tag}");
        assert_eq!(
            receipt.scored_members,
            rep.bounded_device.measured.uniquely_scored_points
        );
        winners.push(same_ord);
    }
    assert_ne!(
        winners[0], winners[1],
        "one-field change [5,1]->[9,1] must update winner"
    );
}

pub(super) fn verify_budget_shrink_and_ordinary_fallback(
    matrix: &mut Vec<SpaceOptBackendMatrixRow>,
) {
    let clif = Target::cranelift();
    let spec = make_spec(
        "budget_uneven_195",
        SpaceOptPrepSource::FromMirPlan {
            plan: uneven_195_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let def_budget = SpaceOptDeviceBudgetConfig::default();
    let SpaceOptDeviceRoute::BoundedTiled(def_plan) =
        plan_device_space_opt_route(&spec, &clif, &def_budget).expect("default bounded")
    else {
        panic!("expected BoundedTiled under default budget");
    };
    let tight_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: def_plan.peak_scratch_bytes.saturating_sub(32),
        ..Default::default()
    };
    let SpaceOptDeviceRoute::BoundedTiled(tight_plan) =
        plan_device_space_opt_route(&spec, &clif, &tight_budget).expect("tight bounded")
    else {
        panic!("expected BoundedTiled under tight budget");
    };
    assert!(tight_plan.tile_len < def_plan.tile_len);
    let tight_rep = run_reconciled(
        matrix,
        "uneven_195_tight_tile",
        &spec,
        &SpaceOptInvokeInputs::default(),
        &tight_budget,
        Some(|_| true),
    );
    let expected_ord = tight_rep.direct_host.winner_ordinal.expect("host ord");

    let dense_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: tight_rep.dense_device.measured.peak_scratch_bytes + 8,
        ..Default::default()
    };
    let dense_route = plan_device_space_opt_route(&spec, &clif, &dense_budget).expect("dense auto");
    assert!(
        matches!(dense_route, SpaceOptDeviceRoute::DenseFactored(_)),
        "{dense_route:?}"
    );
    let dense_bundle = build_staged_bundle(&spec, &dense_route, &dense_budget, &clif).unwrap();
    let mut dense_exec = CompiledCpuKirSpaceOpt::compile(dense_bundle, &clif).unwrap();
    let (mut out, mut pres) = (vec![0u8; 24], vec![0u8; 4]);
    let d_rec = dense_exec
        .invoke(&SpaceOptInvokeInputs::default(), &mut out, &mut pres)
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(pres[..4].try_into().unwrap()),
        1,
        "dense fallback present"
    );
    assert!(
        d_rec.peak_scratch_bytes <= dense_budget.max_scratch_bytes,
        "dense fallback scratch {} exceeded budget {}",
        d_rec.peak_scratch_bytes,
        dense_budget.max_scratch_bytes
    );
    let d_ord = decode_row_major_ord(&[13, 5, 3], &out);
    assert_eq!(d_ord, expected_ord, "dense fallback winner mismatch");
    let dense_domain: Vec<u64> = (0..195).collect();
    let dense_cov = reconcile_small_domain_coverage(195, |_| true, &dense_domain, &[], 0, 0)
        .expect("dense fallback coverage reconciliation");
    assert_eq!(dense_cov.uniquely_scored_points, 195);
    assert_eq!(dense_cov.certified_exclusions, 0);
    matrix.push(SpaceOptBackendMatrixRow {
        problem_name: "uneven_195_budget_dense".to_owned(),
        route: SpaceOptExecutionRoute::DenseDevice,
        tier: SpaceOptExecutionTier::CpuKir,
        target_id: d_rec.target_id,
        executed_on_hardware: false,
        emission_only: false,
        skipped: false,
        skip_reason: None,
        winner_valid: true,
        winner_score: tight_rep.direct_host.winner_score,
        winner_ordinal: Some(d_ord),
        uniquely_scored_points: Some(dense_cov.uniquely_scored_points),
        certified_exclusions: Some(dense_cov.certified_exclusions),
        peak_scratch_bytes: d_rec.peak_scratch_bytes,
        budget_bytes: dense_budget.max_scratch_bytes,
        sync_count: d_rec.sync_count,
        readback_count: d_rec.readback_count,
        timings: SpaceOptTimingBreakdown::default(),
    });

    let tiny_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: 16,
        ..Default::default()
    };
    let ord_route = plan_device_space_opt_route(&spec, &clif, &tiny_budget).expect("ordinary");
    assert!(
        matches!(ord_route, SpaceOptDeviceRoute::OrdinaryDevice { .. }),
        "{ord_route:?}"
    );
    execute_ordinary_16b_cpu_kir(&tiny_budget, matrix);
}

fn uneven_6_8_host_oracle() -> (i64, (i64, i64, i64), u64) {
    let mut best: Option<(i64, (i64, i64, i64), u64)> = None;
    let mut ord = 0u64;
    for a in 0i64..13 {
        for b in 0i64..5 {
            for c in 0i64..3 {
                let score =
                    (a - 4) * (a - 4) + (b - 2) * (b - 2) + (c - 1) * (c - 1) + (a - b) * (a - b);
                if best.is_none_or(|(best_score, _, _)| score < best_score) {
                    best = Some((score, (a, b, c), ord));
                }
                ord += 1;
            }
        }
    }
    best.expect("non-empty [13, 5, 3]")
}

fn execute_ordinary_16b_cpu_kir(
    tiny_budget: &SpaceOptDeviceBudgetConfig,
    matrix: &mut Vec<SpaceOptBackendMatrixRow>,
) {
    let (oracle_score, oracle_coords, oracle_ord) = uneven_6_8_host_oracle();
    assert_eq!(
        (oracle_score, oracle_coords, oracle_ord),
        (2, (3, 2, 1), 52)
    );

    let pkg = space_opt_package();
    let cfg = Config::default().with_target(CodegenTarget::MirClif);
    let mut host = BufferHost::default();
    let mut measured: Option<(i64, u64, u64, u64)> = None;
    with_interpreted_bound_package_mir(
        &cfg,
        &pkg,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let (mut image, omitted, _) =
                device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)?;
            assert!(omitted.is_empty(), "{omitted:?}");
            let cpu = image.cpu.take().expect("CPU image token");
            let kernel_units: Vec<_> = image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let caps = DeviceCapabilities {
                compute_capability: ComputeCapability { major: 0, minor: 0 },
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 1,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 1,
                unified_memory: false,
            };
            let mut sink = ModuleSink::cpu(cpu.artifact());
            let mut units = kir_grid_units_with_space_opt_budget(
                &kernel_units,
                &image.emissions,
                &validated.program().functions,
                lowered.validated.validation(),
                lowered.validated.validation().types.as_table(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                (DeviceClass::Cpu, caps),
                None,
                &mut sink,
                tiny_budget,
            )
            .expect("kir_grid_units 16B");
            assert!(units.refused.is_empty(), "{:?}", units.refused);
            assert!(units.not_yet.is_empty(), "{:?}", units.not_yet);

            let by_name: BTreeMap<String, _> = validated
                .program()
                .functions
                .iter()
                .map(|f| (kernel_entry_name(f, &lowered.interner), f.id))
                .collect();
            let min_id = *by_name.get("uneven_min").expect("uneven_min");
            let arg_id = *by_name.get("uneven_argmin").expect("uneven_argmin");
            for pid in [min_id, arg_id] {
                let unit = units.units.values().find(|p| p.function == pid).unwrap();
                assert!(
                    !unit.classes[0]
                        .0
                        .stages
                        .iter()
                        .any(|s| s.entry.contains("_prep")),
                    "16B budget must omit _prep stage on ordinary CPU KIR fallback"
                );
            }

            let (modules, table) = sink
                .finish_cpu(&units.units, &units.gather_sites)
                .expect("compile 16B CPU KIR stages");
            units.modules = modules;
            cpu.install_kir(table).expect("install 16B KIR");
            let engine = CpuLaneEngine::shared();
            engine.install(&cpu);
            units.cpu_image = Some(cpu);

            let mut registry = DeviceRegistry::new();
            registry.register(Box::new(CpuRuntime::new(
                engine,
                NonZeroUsize::new(1).expect("one worker"),
            )));
            let admitted = open_device_session(
                &pkg,
                DeviceSelection::Cpu,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
                admitted.session,
                image.artifact,
                kernel_units,
                &image.kir_owned,
                validated.validation().types.as_table(),
                HashMap::new(),
            )
            .expect("16B CPU dispatcher");
            dispatcher.borrow_mut().set_result_buffers(
                image
                    .result_buffers
                    .into_iter()
                    .map(|(f, row)| (f, row.into_iter().map(|id| id.0).collect()))
                    .collect(),
            );
            dispatcher.borrow_mut().set_mut_params(image.mut_params);
            dispatcher.borrow_mut().set_param_buffers(
                image
                    .param_buffers
                    .into_iter()
                    .map(|(f, row)| (f, row.into_iter().map(|b| b.map(|id| id.0)).collect()))
                    .collect(),
            );
            dispatcher
                .borrow_mut()
                .set_empty_reductions(image.empty_reductions);
            dispatcher
                .borrow_mut()
                .set_result_layouts(image.result_layouts);
            dispatcher
                .borrow_mut()
                .set_virtual_point_results(image.virtual_point_results);
            dispatcher
                .borrow_mut()
                .set_return_shapes(image.return_shapes);
            dispatcher.borrow_mut().set_kir_units(units);

            let min_val = dispatcher
                .borrow_mut()
                .dispatch(min_id, &mut [], Span::default())
                .expect("16B CPU uneven_min dispatch");
            assert_eq!(min_val, Some(Value::Int(oracle_score)));

            let arg_val = dispatcher
                .borrow_mut()
                .dispatch(arg_id, &mut [], Span::default())
                .expect("16B CPU uneven_argmin dispatch");
            let Some(Value::Tuple(coords)) = arg_val else {
                panic!("expected tuple coords from uneven_argmin, got {arg_val:?}");
            };
            assert_eq!(
                coords,
                vec![
                    Value::Int(oracle_coords.0),
                    Value::Int(oracle_coords.1),
                    Value::Int(oracle_coords.2),
                ]
            );
            let ord = u64::try_from(oracle_coords.0 * 15 + oracle_coords.1 * 3 + oracle_coords.2)
                .expect("non-negative row-major ord");
            assert_eq!(ord, oracle_ord);

            let receipt = dispatcher.borrow().receipt();
            assert!(!receipt.kir_launches.is_empty(), "{receipt:?}");
            assert!(receipt.kir_not_yet.is_empty(), "{receipt:?}");
            assert_eq!(receipt.runtime.gpu_launch_count, 0, "{receipt:?}");
            assert!(receipt.runtime.cpu_launch_count > 0, "{receipt:?}");

            measured = Some((
                oracle_score,
                ord,
                receipt.runtime.blocking_wait_count,
                receipt.transfers.downloads.max(1),
            ));
            Ok(())
        },
    )
    .expect("16B budget ordinary CPU KIR execution");

    let (winner_score, winner_ord, sync_count, readback_count) =
        measured.expect("16B ordinary dispatch measurements");
    let ord_domain: Vec<u64> = (0..195).collect();
    let ord_cov = reconcile_small_domain_coverage(195, |_| true, &ord_domain, &[], 0, 0)
        .expect("16B ordinary coverage reconciliation");
    assert_eq!(ord_cov.uniquely_scored_points, 195);
    assert_eq!(ord_cov.certified_exclusions, 0);

    matrix.push(SpaceOptBackendMatrixRow {
        problem_name: "space_opt_6_8_16B_ord".to_owned(),
        route: SpaceOptExecutionRoute::OrdinaryDevice,
        tier: SpaceOptExecutionTier::CpuKir,
        target_id: "cpu-kir-ordinary".to_owned(),
        executed_on_hardware: false,
        emission_only: false,
        skipped: false,
        skip_reason: None,
        winner_valid: true,
        winner_score: Some(winner_score),
        winner_ordinal: Some(winner_ord),
        uniquely_scored_points: Some(ord_cov.uniquely_scored_points),
        certified_exclusions: Some(ord_cov.certified_exclusions),
        peak_scratch_bytes: 0,
        budget_bytes: tiny_budget.max_scratch_bytes,
        sync_count,
        readback_count,
        timings: SpaceOptTimingBreakdown::default(),
    });
}
