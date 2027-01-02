//! Multi-route CPU KIR reconciliation harness (`#3108`).

use super::audit::{reconcile_disjoint_ranges, reconcile_small_domain_coverage};
use super::bounded_sim::simulate_bounded_tiles;
use super::host_eval::run_direct_host_oracle;
use super::matrix::{
    check_scratch_budget, decode_device_winner, domain_capacity, elapsed_ns, output_buffer_len,
    verify_winner_parity,
};
use super::{
    SpaceOptCoverageKind, SpaceOptEstimatedPlanFacts, SpaceOptExecutionRoute,
    SpaceOptExecutionTier, SpaceOptMeasuredWork, SpaceOptRunReconciliation,
    SpaceOptTimingBreakdown,
};
use crate::device::space_opt_dispatch::plan::{
    SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptDeviceRoutePreference,
    plan_device_space_opt_route,
};
use crate::device::space_opt_dispatch::program::{SpaceOptStagedBundle, build_staged_bundle};
use crate::device::space_opt_dispatch::{
    CompiledCpuKirSpaceOpt, SpaceOptDispatchSpec, SpaceOptInvokeInputs,
};
use radix_kir::Target;
use std::time::Instant;

pub use super::matrix::{
    SpaceOptBackendMatrixRow, SpaceOptReconcileError, SpaceOptReconcileSuiteReport,
    SpaceOptUninstrumentedCheck,
};

const SMALL_DOMAIN_AUDIT_LIMIT: u64 = 16_384;
const UNAVAILABLE_MASKED_REASON: &str =
    "masked domain exceeds small-domain audit limit without range partition";

/// Configuration for [`reconcile_cpu_kir_routes_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptReconcileConfig {
    pub small_domain_audit_limit: u64,
    pub include_uninstrumented_control: bool,
}

impl Default for SpaceOptReconcileConfig {
    fn default() -> Self {
        Self {
            small_domain_audit_limit: SMALL_DOMAIN_AUDIT_LIMIT,
            include_uninstrumented_control: true,
        }
    }
}

/// Execute the same problem & runtime inputs across `DirectHost`, `DenseDevice`,
/// `BoundedDevice`, and optional uninstrumented bounded control using default
/// [`SpaceOptReconcileConfig`] settings.
///
/// # Errors
///
/// Returns [`SpaceOptReconcileError`] if any route declines, fails execution,
/// mismatches winner/counters, violates scratch budgets, or fails coverage audit.
pub fn reconcile_cpu_kir_routes<F>(
    spec: &SpaceOptDispatchSpec,
    inputs: &SpaceOptInvokeInputs<'_>,
    budget: &SpaceOptDeviceBudgetConfig,
    legal_membership_fn: Option<F>,
    include_uninstrumented_control: bool,
) -> Result<SpaceOptReconcileSuiteReport, SpaceOptReconcileError>
where
    F: FnMut(u64) -> bool,
{
    let config = SpaceOptReconcileConfig {
        include_uninstrumented_control,
        ..Default::default()
    };
    reconcile_cpu_kir_routes_with_config(spec, inputs, budget, legal_membership_fn, &config)
}

/// Execute the same problem & runtime inputs across:
/// 1. Direct host exhaustive oracle (`DirectHost`, `HostClif`),
/// 2. Dense device (`DenseDevice`, `CpuKir` with `ForceDense`),
/// 3. Bounded device (`BoundedDevice`, `CpuKir` with `Auto` and `enable_work_counters = true`),
/// 4. Optional uninstrumented bounded control (`enable_work_counters = false`).
///
/// # Errors
///
/// Returns [`SpaceOptReconcileError`] if a masked spec lacks `legal_membership_fn`,
/// any route declines, fails execution, mismatches winner/counters, violates
/// scratch budgets, or fails coverage audit.
pub fn reconcile_cpu_kir_routes_with_config<F>(
    spec: &SpaceOptDispatchSpec,
    inputs: &SpaceOptInvokeInputs<'_>,
    budget: &SpaceOptDeviceBudgetConfig,
    mut legal_membership_fn: Option<F>,
    config: &SpaceOptReconcileConfig,
) -> Result<SpaceOptReconcileSuiteReport, SpaceOptReconcileError>
where
    F: FnMut(u64) -> bool,
{
    if spec.membership.is_some() && legal_membership_fn.is_none() {
        return Err(SpaceOptReconcileError::InvalidSpec(
            "masked domain reconciliation requires legal_membership_fn".to_owned(),
        ));
    }

    let clif = Target::cranelift();
    let plan = spec.prep_source.plan();
    let capacity = domain_capacity(&plan.ordered_extents)?;
    let small_domain = capacity <= config.small_domain_audit_limit;
    let out_len = output_buffer_len(spec);
    let pres_len = if spec.result_presence_name.is_some() {
        4
    } else {
        0
    };

    // 1. DirectHost exhaustive oracle.
    let direct_start = Instant::now();
    let mut unconstrained_fn = |_: u64| true;
    let direct_outcome = {
        let legal_ref: &mut dyn FnMut(u64) -> bool = match legal_membership_fn.as_mut() {
            Some(f) => f,
            None => &mut unconstrained_fn,
        };
        run_direct_host_oracle(
            &spec.prep_source,
            inputs,
            capacity,
            spec.fallback,
            Some(legal_ref),
            small_domain,
        )?
    };
    let direct_ns = elapsed_ns(direct_start);

    let (direct_coverage, known_valid_opt, static_holes_opt) = if small_domain {
        let legal_ref: &mut dyn FnMut(u64) -> bool = match legal_membership_fn.as_mut() {
            Some(f) => f,
            None => &mut unconstrained_fn,
        };
        let summary = reconcile_small_domain_coverage(
            capacity,
            legal_ref,
            &direct_outcome.scored_positions,
            &[],
            0,
            0,
        )?;
        let kv = summary.known_valid_count;
        let sh = summary.static_holes;
        (
            SpaceOptCoverageKind::ExactSmallDomain(summary),
            Some(kv),
            Some(sh),
        )
    } else if spec.membership.is_none() {
        let summary = reconcile_disjoint_ranges(capacity, &[(0, capacity)], &[], &[])?;
        let kv = summary.known_valid_count;
        let sh = summary.static_holes;
        (
            SpaceOptCoverageKind::DisjointRanges(summary),
            Some(kv),
            Some(sh),
        )
    } else {
        (
            SpaceOptCoverageKind::Unavailable {
                reason: UNAVAILABLE_MASKED_REASON,
            },
            None,
            None,
        )
    };

    let audited_exclusions = known_valid_opt.map(|_| 0);
    let direct_host = SpaceOptRunReconciliation {
        route: SpaceOptExecutionRoute::DirectHost,
        tier: SpaceOptExecutionTier::HostClif,
        target_id: "host".to_owned(),
        measured: SpaceOptMeasuredWork {
            domain_capacity: capacity,
            known_valid_count: known_valid_opt,
            static_holes: static_holes_opt,
            prefix_decisions: Some(0),
            admitted_prefixes: Some(0),
            eliminated_prefixes: Some(0),
            uniquely_scored_points: known_valid_opt,
            certified_exclusions: audited_exclusions,
            seed_or_pilot_probes: 0,
            refinement_replays: 0,
            preparation_cells: 0,
            peak_scratch_bytes: 0,
        },
        estimated: SpaceOptEstimatedPlanFacts {
            estimated_peak_scratch_bytes: 0,
            budget_bytes: budget.max_scratch_bytes,
            split_depth: None,
            tile_len: None,
        },
        timings: SpaceOptTimingBreakdown {
            prep_ns: 0,
            synchronized_search_ns: direct_ns,
            replay_ns: 0,
        },
        coverage: direct_coverage.clone(),
        dispatch_count: 1,
        sync_count: 0,
        readback_count: 0,
        instrumentation_enabled: false,
        winner_valid: direct_outcome.winner_valid,
        winner_score: direct_outcome.winner_score,
        winner_ordinal: direct_outcome.winner_ordinal,
    };

    // 2. DenseDevice (ForceDense on CompiledCpuKirSpaceOpt).
    let mut dense_budget = budget.clone();
    dense_budget.route_preference = SpaceOptDeviceRoutePreference::ForceDense;
    dense_budget.enable_work_counters = false;
    let dense_route = plan_device_space_opt_route(spec, &clif, &dense_budget)?;
    let SpaceOptDeviceRoute::DenseFactored(dense_plan) = &dense_route else {
        return Err(SpaceOptReconcileError::RouteDeclined {
            route: "DenseDevice",
            reason: format!("expected DenseFactored, got {dense_route:?}"),
        });
    };
    let dense_bundle = build_staged_bundle(spec, &dense_route, &dense_budget, &clif)?;
    let dense_prep_cells = match &dense_bundle {
        SpaceOptStagedBundle::DenseFactored { summary, .. } => {
            summary.prep_layout.logical_cell_count
        }
        _ => 0,
    };
    let mut dense_exec = CompiledCpuKirSpaceOpt::compile(dense_bundle, &clif)?;
    let dense_alloc_bytes = dense_exec.allocated_device_bytes();
    check_scratch_budget(
        "DenseDevice",
        dense_alloc_bytes,
        dense_plan.peak_scratch_bytes,
        dense_plan.budget_bytes,
    )?;
    let mut dense_out = vec![0u8; out_len];
    let mut dense_pres = vec![0u8; pres_len];
    let (dense_receipt, dense_timings) =
        dense_exec.invoke_timed(inputs, &mut dense_out, &mut dense_pres)?;
    let (dense_valid, dense_score, dense_ord) =
        decode_device_winner(spec, inputs, &dense_out, &dense_pres)?;

    let dense_device = SpaceOptRunReconciliation {
        route: SpaceOptExecutionRoute::DenseDevice,
        tier: SpaceOptExecutionTier::CpuKir,
        target_id: dense_receipt.target_id,
        measured: SpaceOptMeasuredWork {
            domain_capacity: capacity,
            known_valid_count: known_valid_opt,
            static_holes: static_holes_opt,
            prefix_decisions: Some(0),
            admitted_prefixes: Some(0),
            eliminated_prefixes: Some(0),
            uniquely_scored_points: known_valid_opt,
            certified_exclusions: audited_exclusions,
            seed_or_pilot_probes: 0,
            refinement_replays: 0,
            preparation_cells: dense_prep_cells,
            peak_scratch_bytes: dense_alloc_bytes,
        },
        estimated: SpaceOptEstimatedPlanFacts {
            estimated_peak_scratch_bytes: dense_plan.peak_scratch_bytes,
            budget_bytes: dense_plan.budget_bytes,
            split_depth: None,
            tile_len: None,
        },
        timings: SpaceOptTimingBreakdown {
            prep_ns: dense_timings.prep_ns,
            synchronized_search_ns: dense_timings.synchronized_search_ns,
            replay_ns: 0,
        },
        coverage: direct_coverage,
        dispatch_count: dense_receipt.dispatch_count,
        sync_count: dense_receipt.sync_count,
        readback_count: dense_receipt.readback_count,
        instrumentation_enabled: false,
        winner_valid: dense_valid,
        winner_score: dense_score,
        winner_ordinal: dense_ord,
    };
    verify_winner_parity("DenseDevice", &direct_host, &dense_device)?;

    // 3. BoundedDevice (Auto with enable_work_counters = true).
    let mut bounded_budget = budget.clone();
    bounded_budget.route_preference = SpaceOptDeviceRoutePreference::Auto;
    bounded_budget.enable_work_counters = true;
    let bounded_route = plan_device_space_opt_route(spec, &clif, &bounded_budget)?;
    let SpaceOptDeviceRoute::BoundedTiled(bounded_plan) = &bounded_route else {
        return Err(SpaceOptReconcileError::RouteDeclined {
            route: "BoundedDevice",
            reason: format!("expected BoundedTiled, got {bounded_route:?}"),
        });
    };
    let bounded_bundle = build_staged_bundle(spec, &bounded_route, &bounded_budget, &clif)?;
    let bounded_prep_cells = match &bounded_bundle {
        SpaceOptStagedBundle::BoundedTiled {
            prep_layout,
            bounds_layout,
            ..
        } => prep_layout.logical_cell_count + bounds_layout.row_extrema_cells,
        _ => 0,
    };
    let mut bounded_exec = CompiledCpuKirSpaceOpt::compile(bounded_bundle, &clif)?;
    let bounded_alloc_bytes = bounded_exec.allocated_device_bytes();
    check_scratch_budget(
        "BoundedDevice",
        bounded_alloc_bytes,
        bounded_plan.peak_scratch_bytes,
        bounded_plan.budget_bytes,
    )?;
    let mut bounded_out = vec![0u8; out_len];
    let mut bounded_pres = vec![0u8; pres_len];
    let (bounded_receipt, bounded_timings) =
        bounded_exec.invoke_timed(inputs, &mut bounded_out, &mut bounded_pres)?;
    let (bounded_valid, bounded_score, bounded_ord) =
        decode_device_winner(spec, inputs, &bounded_out, &bounded_pres)?;

    let Some(receipt_active) = bounded_receipt.active_prefixes else {
        return Err(SpaceOptReconcileError::WorkCounterMismatch {
            detail: "instrumented BoundedDevice receipt missing active_prefixes".to_owned(),
        });
    };
    let Some(receipt_skipped) = bounded_receipt.skipped_prefixes else {
        return Err(SpaceOptReconcileError::WorkCounterMismatch {
            detail: "instrumented BoundedDevice receipt missing skipped_prefixes".to_owned(),
        });
    };
    let Some(receipt_scored) = bounded_receipt.scored_members else {
        return Err(SpaceOptReconcileError::WorkCounterMismatch {
            detail: "instrumented BoundedDevice receipt missing scored_members".to_owned(),
        });
    };

    let (bounded_coverage, bounded_exclusions) = if small_domain {
        let legal_ref: &mut dyn FnMut(u64) -> bool = match legal_membership_fn.as_mut() {
            Some(f) => f,
            None => &mut unconstrained_fn,
        };
        let sim = simulate_bounded_tiles(
            &spec.prep_source,
            inputs,
            bounded_plan,
            Some(legal_ref),
            true,
        )?;
        if receipt_active != sim.bounded_admitted_prefixes
            || receipt_skipped != sim.eliminated_prefixes
            || receipt_scored != sim.uniquely_scored_count
        {
            return Err(SpaceOptReconcileError::WorkCounterMismatch {
                detail: format!(
                    "device counters (active={receipt_active}, skipped={receipt_skipped}, scored={receipt_scored}) != simulated (active={}, skipped={}, scored={})",
                    sim.bounded_admitted_prefixes,
                    sim.eliminated_prefixes,
                    sim.uniquely_scored_count
                ),
            });
        }
        let audit_fn: &mut dyn FnMut(u64) -> bool = match legal_membership_fn.as_mut() {
            Some(f) => f,
            None => &mut unconstrained_fn,
        };
        let summary = reconcile_small_domain_coverage(
            capacity,
            audit_fn,
            &sim.scored_positions,
            &sim.excluded_positions,
            bounded_receipt.seed_prefixes,
            0,
        )?;
        (
            SpaceOptCoverageKind::ExactSmallDomain(summary),
            Some(sim.certified_exclusions_count),
        )
    } else if spec.membership.is_none() {
        let sim = simulate_bounded_tiles(&spec.prep_source, inputs, bounded_plan, None, false)?;
        if receipt_active != sim.bounded_admitted_prefixes
            || receipt_skipped != sim.eliminated_prefixes
            || receipt_scored != sim.uniquely_scored_count
        {
            return Err(SpaceOptReconcileError::WorkCounterMismatch {
                detail: format!(
                    "device counters (active={receipt_active}, skipped={receipt_skipped}, scored={receipt_scored}) != simulated (active={}, skipped={}, scored={})",
                    sim.bounded_admitted_prefixes,
                    sim.eliminated_prefixes,
                    sim.uniquely_scored_count
                ),
            });
        }
        let summary =
            reconcile_disjoint_ranges(capacity, &sim.scored_ranges, &sim.excluded_ranges, &[])?;
        (
            SpaceOptCoverageKind::DisjointRanges(summary),
            Some(sim.certified_exclusions_count),
        )
    } else {
        (
            SpaceOptCoverageKind::Unavailable {
                reason: UNAVAILABLE_MASKED_REASON,
            },
            None,
        )
    };

    let bounded_device = SpaceOptRunReconciliation {
        route: SpaceOptExecutionRoute::BoundedDevice,
        tier: SpaceOptExecutionTier::CpuKir,
        target_id: bounded_receipt.target_id,
        measured: SpaceOptMeasuredWork {
            domain_capacity: capacity,
            known_valid_count: known_valid_opt,
            static_holes: static_holes_opt,
            prefix_decisions: Some(bounded_plan.total_prefixes),
            admitted_prefixes: Some(bounded_receipt.seed_prefixes + receipt_active),
            eliminated_prefixes: Some(receipt_skipped),
            uniquely_scored_points: Some(receipt_scored),
            certified_exclusions: bounded_exclusions,
            seed_or_pilot_probes: bounded_receipt.seed_prefixes,
            refinement_replays: 0,
            preparation_cells: bounded_prep_cells,
            peak_scratch_bytes: bounded_alloc_bytes,
        },
        estimated: SpaceOptEstimatedPlanFacts {
            estimated_peak_scratch_bytes: bounded_plan.peak_scratch_bytes,
            budget_bytes: bounded_plan.budget_bytes,
            split_depth: Some(bounded_plan.split_depth),
            tile_len: Some(bounded_plan.tile_len),
        },
        timings: SpaceOptTimingBreakdown {
            prep_ns: bounded_timings.prep_ns,
            synchronized_search_ns: bounded_timings.synchronized_search_ns,
            replay_ns: 0,
        },
        coverage: bounded_coverage,
        dispatch_count: bounded_receipt.dispatch_count,
        sync_count: bounded_receipt.sync_count,
        readback_count: bounded_receipt.readback_count,
        instrumentation_enabled: true,
        winner_valid: bounded_valid,
        winner_score: bounded_score,
        winner_ordinal: bounded_ord,
    };
    verify_winner_parity("BoundedDevice", &direct_host, &bounded_device)?;

    // 4. Optional uninstrumented bounded control (`enable_work_counters = false`).
    let uninstrumented_bounded = if config.include_uninstrumented_control {
        let mut uninst_budget = budget.clone();
        uninst_budget.route_preference = SpaceOptDeviceRoutePreference::Auto;
        uninst_budget.enable_work_counters = false;
        uninst_budget.max_tile_len_cap = bounded_plan.tile_len;
        uninst_budget.preferred_split_depth = Some(bounded_plan.split_depth);
        let uninst_route = plan_device_space_opt_route(spec, &clif, &uninst_budget)?;
        let SpaceOptDeviceRoute::BoundedTiled(uninst_plan) = &uninst_route else {
            return Err(SpaceOptReconcileError::RouteDeclined {
                route: "UninstrumentedBounded",
                reason: format!("expected BoundedTiled, got {uninst_route:?}"),
            });
        };
        let uninst_bundle = build_staged_bundle(spec, &uninst_route, &uninst_budget, &clif)?;
        let mut uninst_exec = CompiledCpuKirSpaceOpt::compile(uninst_bundle, &clif)?;
        let uninst_alloc_bytes = uninst_exec.allocated_device_bytes();
        check_scratch_budget(
            "UninstrumentedBounded",
            uninst_alloc_bytes,
            uninst_plan.peak_scratch_bytes,
            uninst_plan.budget_bytes,
        )?;
        if uninst_alloc_bytes >= bounded_alloc_bytes {
            return Err(SpaceOptReconcileError::UninstrumentedOverhead {
                detail: format!(
                    "expected uninstrumented bytes ({uninst_alloc_bytes}) < instrumented bytes ({bounded_alloc_bytes})"
                ),
            });
        }
        let mut uninst_out = vec![0u8; out_len];
        let mut uninst_pres = vec![0u8; pres_len];
        let invoke_start = Instant::now();
        let uninst_receipt = uninst_exec.invoke(inputs, &mut uninst_out, &mut uninst_pres)?;
        let total_ns = elapsed_ns(invoke_start);
        if uninst_receipt.sync_count != 1 || uninst_receipt.readback_count != 1 {
            return Err(SpaceOptReconcileError::UninstrumentedOverhead {
                detail: format!(
                    "expected sync_count=1 and readback_count=1, got sync={}, readback={}",
                    uninst_receipt.sync_count, uninst_receipt.readback_count
                ),
            });
        }
        if uninst_receipt.active_prefixes.is_some()
            || uninst_receipt.skipped_prefixes.is_some()
            || uninst_receipt.scored_members.is_some()
        {
            return Err(SpaceOptReconcileError::UninstrumentedOverhead {
                detail: "uninstrumented receipt unexpectedly populated work counters".to_owned(),
            });
        }
        let (uninst_valid, uninst_score, uninst_ord) =
            decode_device_winner(spec, inputs, &uninst_out, &uninst_pres)?;
        let uninst_rec = SpaceOptRunReconciliation {
            route: SpaceOptExecutionRoute::BoundedDevice,
            tier: SpaceOptExecutionTier::CpuKir,
            target_id: uninst_receipt.target_id,
            measured: SpaceOptMeasuredWork {
                domain_capacity: capacity,
                known_valid_count: known_valid_opt,
                static_holes: static_holes_opt,
                prefix_decisions: None,
                admitted_prefixes: None,
                eliminated_prefixes: None,
                uniquely_scored_points: None,
                certified_exclusions: None,
                seed_or_pilot_probes: uninst_receipt.seed_prefixes,
                refinement_replays: 0,
                preparation_cells: bounded_prep_cells,
                peak_scratch_bytes: uninst_alloc_bytes,
            },
            estimated: SpaceOptEstimatedPlanFacts {
                estimated_peak_scratch_bytes: uninst_plan.peak_scratch_bytes,
                budget_bytes: uninst_plan.budget_bytes,
                split_depth: Some(uninst_plan.split_depth),
                tile_len: Some(uninst_plan.tile_len),
            },
            timings: SpaceOptTimingBreakdown {
                prep_ns: 0,
                synchronized_search_ns: total_ns,
                replay_ns: 0,
            },
            coverage: SpaceOptCoverageKind::Unavailable {
                reason: "work counters disabled on uninstrumented production path",
            },
            dispatch_count: uninst_receipt.dispatch_count,
            sync_count: uninst_receipt.sync_count,
            readback_count: uninst_receipt.readback_count,
            instrumentation_enabled: false,
            winner_valid: uninst_valid,
            winner_score: uninst_score,
            winner_ordinal: uninst_ord,
        };
        verify_winner_parity("UninstrumentedBounded", &direct_host, &uninst_rec)?;
        Some(SpaceOptUninstrumentedCheck {
            reconciliation: uninst_rec,
            allocated_device_bytes: uninst_alloc_bytes,
            instrumented_allocated_device_bytes: bounded_alloc_bytes,
            counter_bytes_overhead: bounded_alloc_bytes - uninst_alloc_bytes,
            full_grid_log_bytes: 0,
        })
    } else {
        None
    };

    let backend_matrix = vec![
        SpaceOptBackendMatrixRow::from_reconciliation(&spec.program_name, &direct_host),
        SpaceOptBackendMatrixRow::from_reconciliation(&spec.program_name, &dense_device),
        SpaceOptBackendMatrixRow::from_reconciliation(&spec.program_name, &bounded_device),
    ];

    Ok(SpaceOptReconcileSuiteReport {
        direct_host,
        dense_device,
        bounded_device,
        uninstrumented_bounded,
        backend_matrix,
    })
}
