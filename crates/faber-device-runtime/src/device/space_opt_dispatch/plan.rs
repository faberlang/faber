//! Checked memory-budget planner and route selector for device space optimization.

use super::{SpaceOptDispatchError, SpaceOptDispatchSpec};
use radix_kir::capability::Feature;
use radix_kir::{ScalarType, Target, TargetKind};
use radix_kir_lower::space_opt_bounds::{
    SpaceOptPrefixBoundsConfig, build_row_extrema_and_prefix_bounds_stages,
};
use radix_kir_lower::space_opt_compact::{SpaceOptCompactConfig, build_survivor_compaction_stages};
use radix_kir_lower::space_opt_dense::{
    SpaceOptPartialScratchLayout, is_statically_proven_overflow_free,
    validate_output_contract_fields, validate_workgroup_geometry_params,
};
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepLayout, SpaceOptPrepSource, build_factor_prep_stage,
};
use radix_mir::{MirDeviceIntWidth, MirDeviceMembership, MirDeviceSpaceFactorPlan};

/// Route preference policy for device space-optimization dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpaceOptDeviceRoutePreference {
    /// Prefer `BoundedTiled`, falling back to `DenseFactored` then `OrdinaryDevice`.
    #[default]
    Auto,
    /// Same as `Auto`, preferring bounded prefix pruning whenever feasible.
    PreferBounded,
    /// Skip bounded prefix pruning and attempt `DenseFactored` directly, then `OrdinaryDevice`.
    ForceDense,
    /// Bypass factored optimization and keep ordinary device `grid_reduce`.
    ForceOrdinary,
}

/// Explicit memory-budget and launch configuration for device space optimization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptDeviceBudgetConfig {
    pub max_scratch_bytes: u64,
    pub max_tile_len_cap: u64,
    pub preferred_split_depth: Option<usize>,
    pub seed_prefixes_cap: u64,
    pub enable_work_counters: bool,
    pub route_preference: SpaceOptDeviceRoutePreference,
    pub workgroup_x_override: Option<u32>,
    pub max_workgroups: u32,
}

impl Default for SpaceOptDeviceBudgetConfig {
    fn default() -> Self {
        Self {
            max_scratch_bytes: 1_048_576,
            max_tile_len_cap: 4096,
            preferred_split_depth: None,
            seed_prefixes_cap: 1,
            enable_work_counters: false,
            route_preference: SpaceOptDeviceRoutePreference::Auto,
            workgroup_x_override: None,
            max_workgroups: 8,
        }
    }
}

/// Admitted bounded-tiled execution plan with exact live coexistence byte accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptBoundedTilePlan {
    pub split_depth: usize,
    pub total_prefixes: u64,
    pub suffix_size: u64,
    pub seed_tile_len: u64,
    pub tile_len: u64,
    pub num_bounded_tiles: u64,
    pub workgroups: u32,
    pub peak_scratch_bytes: u64,
    pub factor_table_bytes: u64,
    pub row_extrema_bytes: u64,
    pub flags_bytes: u64,
    pub compact_scratch_bytes: u64,
    pub survivor_ids_bytes: u64,
    pub active_count_bytes: u64,
    pub partials_bytes: u64,
    pub incumbent_ping_pong_bytes: u64,
    pub tmp_out_bytes: u64,
    pub tmp_present_bytes: u64,
    pub counter_bytes: u64,
    pub budget_bytes: u64,
    pub target_id: String,
}

/// Admitted dense factored execution summary when bounded prefix pruning is declined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptDensePlanSummary {
    pub workgroups: u32,
    pub peak_scratch_bytes: u64,
    pub factor_table_bytes: u64,
    pub partials_bytes: u64,
    pub budget_bytes: u64,
    pub target_id: String,
    pub bounded_decline_reason: String,
}

/// Route selected by [`plan_device_space_opt_route`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptDeviceRoute {
    BoundedTiled(SpaceOptBoundedTilePlan),
    DenseFactored(SpaceOptDensePlanSummary),
    OrdinaryDevice {
        reason: String,
        target_id: String,
        budget_bytes: u64,
    },
}

const RESERVED_INTERNAL_NAMES: &[&str] = &[
    "factor_table",
    "row_extrema",
    "survivor_flags",
    "survivor_ids",
    "active_count",
    "compact_local_offsets",
    "compact_group_counts",
    "compact_group_offsets",
    "partial_valid",
    "partial_score",
    "partial_ordinal",
    "partial_overflow",
    "partial_scored",
    "tile_tmp_out",
    "tile_tmp_present",
    "inc_a_valid",
    "inc_a_score",
    "inc_a_ordinal",
    "inc_b_valid",
    "inc_b_score",
    "inc_b_ordinal",
    "inc_in_valid",
    "inc_in_score",
    "inc_in_ordinal",
    "inc_out_valid",
    "inc_out_score",
    "inc_out_ordinal",
    "tile_scored_count",
    "total_active_count",
    "total_scored_count",
    "prefix_offset",
    "tile_len",
    "incumbent_valid",
    "incumbent_score",
];

fn validate_spec_and_target(
    spec: &SpaceOptDispatchSpec,
    target: &Target,
    budget: &SpaceOptDeviceBudgetConfig,
) -> Result<(u64, SpaceOptPrepLayout, bool), SpaceOptDispatchError> {
    if !target.supports(Feature::Int64) {
        return Err(SpaceOptDispatchError::UnsupportedTarget(
            "space-opt device dispatch requires Feature::Int64",
        ));
    }
    if spec.program_name.is_empty() {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "program_name cannot be empty",
        ));
    }
    if budget.max_workgroups == 0 {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "max_workgroups must be at least 1",
        ));
    }
    if budget.max_tile_len_cap == 0 {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "max_tile_len_cap must be at least 1",
        ));
    }
    if budget.seed_prefixes_cap == 0 {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "seed_prefixes_cap must be at least 1",
        ));
    }

    let plan = spec.prep_source.plan();
    if !matches!(plan.device_max_bits, 32 | 64) {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "device_max_bits must be 32 or 64",
        ));
    }
    if plan.table_cell_width > plan.accumulator_width
        || plan.accumulator_width.bits() > plan.device_max_bits
    {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "factor table or accumulator width exceeds device_max_bits",
        ));
    }
    if plan.ordered_extents.is_empty() || plan.ordered_extents.contains(&0) {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "ordered_extents must be non-empty and positive",
        ));
    }
    let capacity = plan
        .ordered_extents
        .iter()
        .try_fold(1u64, |acc, &e| acc.checked_mul(e))
        .ok_or(SpaceOptDispatchError::InvalidPlan(
            "domain capacity overflows u64",
        ))?;

    let proven_overflow_free = is_statically_proven_overflow_free(&spec.prep_source);
    if !proven_overflow_free {
        if matches!(spec.prep_source, SpaceOptPrepSource::RowResiduals { .. })
            && (plan.table_cell_width == MirDeviceIntWidth::I32
                || plan.accumulator_width == MirDeviceIntWidth::I32)
        {
            return Err(SpaceOptDispatchError::InvalidPlan(
                "RowResiduals with I32 width wraps intermediates",
            ));
        }
        if plan.accumulator_width == MirDeviceIntWidth::I32 {
            return Err(SpaceOptDispatchError::InvalidPlan(
                "runtime-captured plan requires I64 accumulator_width",
            ));
        }
    }

    validate_output_contract_fields(
        &spec.output_name,
        spec.output_elem,
        spec.output_policy,
        spec.arg_coords,
        spec.result_presence_name.as_deref(),
        spec.fallback,
        capacity,
        &plan.ordered_extents,
        plan.op,
        plan.output_binding,
        plan.proven_score_range,
        proven_overflow_free,
    )?;

    if RESERVED_INTERNAL_NAMES.contains(&spec.output_name.as_str())
        || spec
            .result_presence_name
            .as_deref()
            .is_some_and(|n| RESERVED_INTERNAL_NAMES.contains(&n))
        || spec
            .prep_source
            .capture_names()
            .iter()
            .any(|n| RESERVED_INTERNAL_NAMES.contains(&n.as_str()))
        || spec.membership.as_ref().is_some_and(|m| {
            m.captures.iter().any(|c| {
                let name = match c {
                    radix_kir_lower::grid_reduce::TermCapture::Tensor { name, .. }
                    | radix_kir_lower::grid_reduce::TermCapture::Scalar { name, .. }
                    | radix_kir_lower::grid_reduce::TermCapture::Record { name, .. } => {
                        name.as_str()
                    }
                };
                RESERVED_INTERNAL_NAMES.contains(&name)
            })
        })
    {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "spec buffer or capture name collides with reserved internal name",
        ));
    }

    let mut prep_cfg = SpaceOptPrepConfig::new(&spec.program_name, plan.scratch.max_scratch_bytes);
    prep_cfg.tier = spec.tier;
    prep_cfg.determinism = spec.determinism;
    prep_cfg.workgroup_x_override = budget.workgroup_x_override;
    let (_, _, prep_layout) = build_factor_prep_stage(&spec.prep_source, &prep_cfg, target)?;

    Ok((capacity, prep_layout, proven_overflow_free))
}

fn choose_split_depth(
    plan: &MirDeviceSpaceFactorPlan,
    preferred: Option<usize>,
) -> Result<Result<usize, String>, SpaceOptDispatchError> {
    let rank = plan.ordered_extents.len();
    if rank < 2 {
        return Ok(Err("rank < 2 has no prefix/suffix split".to_owned()));
    }
    if let Some(d) = preferred {
        if d == 0 || d >= rank {
            return Err(SpaceOptDispatchError::InvalidPlan(
                "preferred_split_depth must satisfy 1 <= d < rank",
            ));
        }
        let prefixes = plan.ordered_extents[..d]
            .iter()
            .try_fold(1u64, |acc, &e| acc.checked_mul(e))
            .unwrap_or(0);
        if prefixes < 2 {
            return Ok(Err(format!(
                "split_depth {d} yields only {prefixes} prefix (< 2)"
            )));
        }
        return Ok(Ok(d));
    }

    let prefix_count = |d: usize| -> u64 {
        plan.ordered_extents[..d]
            .iter()
            .try_fold(1u64, |acc, &e| acc.checked_mul(e))
            .unwrap_or(0)
    };

    if rank <= 3 && prefix_count(1) >= 2 {
        return Ok(Ok(1));
    }
    let start = (rank / 2).max(1);
    for d in (start..rank).chain(1..start) {
        if prefix_count(d) >= 2 {
            return Ok(Ok(d));
        }
    }
    Ok(Err("no split_depth yields at least 2 prefixes".to_owned()))
}

struct BoundedCostProbe {
    total_prefixes: u64,
    suffix_size: u64,
    factor_table_bytes: u64,
    row_extrema_bytes: u64,
    max_address_bytes: u64,
    suffix_wg_x: u32,
    acc_scalar: ScalarType,
    incumbent_ping_pong_bytes: u64,
    tmp_out_bytes: u64,
    tmp_present_bytes: u64,
    counter_bytes: u64,
}

struct BoundedTileCost {
    seed_tile_len: u64,
    workgroups: u32,
    peak_scratch_bytes: u64,
    flags_bytes: u64,
    compact_scratch_bytes: u64,
    survivor_ids_bytes: u64,
    active_count_bytes: u64,
    partials_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn eval_bounded_tile_cost(
    probe: &BoundedCostProbe,
    seed_prefixes_cap: u64,
    tile_len: u64,
    max_workgroups: u32,
    workgroup_x_override: Option<u32>,
    enable_work_counters: bool,
    target: &Target,
) -> Option<BoundedTileCost> {
    let addr_limit = probe.max_address_bytes.min(u64::from(u32::MAX));
    if probe.factor_table_bytes > addr_limit || probe.row_extrema_bytes > addr_limit {
        return None;
    }

    let seed_tile_len = seed_prefixes_cap
        .min(tile_len)
        .min(probe.total_prefixes - 1)
        .max(1);
    let max_tile_len = tile_len.max(seed_tile_len);

    let flags_bytes = max_tile_len.checked_mul(4)?;
    let mut compact_cfg = SpaceOptCompactConfig::new("probe", max_tile_len, u64::MAX);
    compact_cfg.workgroup_x_override = workgroup_x_override;
    let compact_stages = build_survivor_compaction_stages(&compact_cfg, target).ok()?;
    let compact_scratch_bytes = compact_stages.layout.total_scratch_bytes;
    let survivor_ids_bytes = compact_stages.layout.survivor_ids_max_bytes;
    let active_count_bytes = compact_stages.layout.active_count_bytes;

    if flags_bytes > addr_limit
        || compact_scratch_bytes > addr_limit
        || survivor_ids_bytes > addr_limit
    {
        return None;
    }

    let max_work_items = max_tile_len.checked_mul(probe.suffix_size)?;
    let (_, workgroups, _) = validate_workgroup_geometry_params(
        Some(probe.suffix_wg_x),
        max_workgroups,
        max_work_items,
        probe.acc_scalar,
        true,
        if enable_work_counters { 8 } else { 0 },
        target,
    )
    .ok()?;

    let partial_layout = SpaceOptPartialScratchLayout::new(
        "partial_valid",
        "partial_score",
        "partial_ordinal",
        probe.acc_scalar,
        workgroups,
    )
    .ok()?
    .with_overflow("partial_overflow")
    .ok()?;
    let partial_scored_bytes = if enable_work_counters {
        u64::from(workgroups).checked_mul(8)?
    } else {
        0
    };
    let partials_bytes = partial_layout
        .total_bytes
        .checked_add(partial_scored_bytes)?;
    if partials_bytes > addr_limit
        || probe.factor_table_bytes.checked_add(partials_bytes)? > addr_limit
    {
        return None;
    }

    let peak_scratch_bytes = probe
        .factor_table_bytes
        .checked_add(probe.row_extrema_bytes)?
        .checked_add(flags_bytes)?
        .checked_add(compact_scratch_bytes)?
        .checked_add(survivor_ids_bytes)?
        .checked_add(active_count_bytes)?
        .checked_add(partials_bytes)?
        .checked_add(probe.incumbent_ping_pong_bytes)?
        .checked_add(probe.tmp_out_bytes)?
        .checked_add(probe.tmp_present_bytes)?
        .checked_add(probe.counter_bytes)?;

    Some(BoundedTileCost {
        seed_tile_len,
        workgroups,
        peak_scratch_bytes,
        flags_bytes,
        compact_scratch_bytes,
        survivor_ids_bytes,
        active_count_bytes,
        partials_bytes,
    })
}

fn try_plan_bounded(
    spec: &SpaceOptDispatchSpec,
    prep_layout: &SpaceOptPrepLayout,
    target: &Target,
    budget: &SpaceOptDeviceBudgetConfig,
) -> Result<Result<SpaceOptBoundedTilePlan, String>, SpaceOptDispatchError> {
    let plan = spec.prep_source.plan();
    if plan.membership != MirDeviceMembership::Unconstrained && !spec.allow_masked_dense_table_reads
    {
        return Ok(Err(
            "masked space requires allow_masked_dense_table_reads for prefix bounds".to_owned(),
        ));
    }

    let split_depth = match choose_split_depth(plan, budget.preferred_split_depth)? {
        Ok(d) => d,
        Err(reason) => return Ok(Err(reason)),
    };

    let mut prep_cfg = SpaceOptPrepConfig::new(&spec.program_name, plan.scratch.max_scratch_bytes);
    prep_cfg.tier = spec.tier;
    prep_cfg.determinism = spec.determinism;
    prep_cfg.workgroup_x_override = budget.workgroup_x_override;
    let mut bounds_cfg = SpaceOptPrefixBoundsConfig::new(
        spec.prep_source.clone(),
        prep_cfg,
        split_depth,
        1,
        u64::MAX,
    );
    bounds_cfg.allow_masked_dense_table_reads = spec.allow_masked_dense_table_reads;
    bounds_cfg.workgroup_x_override = budget.workgroup_x_override;

    let (_, _, _, bounds_layout) =
        match build_row_extrema_and_prefix_bounds_stages(&bounds_cfg, prep_layout, target) {
            Ok(ok) => ok,
            Err(err) => return Ok(Err(format!("prefix bounds declined: {err}"))),
        };

    let suffix_wg_x = match budget.workgroup_x_override {
        Some(wg) => wg,
        None => match target.kind {
            TargetKind::Cranelift => 1,
            _ => 64.min(target.max_workgroup),
        },
    };
    let acc_bytes = u64::from(prep_layout.acc_scalar.size_bytes());
    let incumbent_ping_pong_bytes = 2u64 * (4u64 + acc_bytes + 8u64);
    let out_cells = match spec.arg_coords {
        radix_kir_lower::grid_reduce::ArgCoords::Flat => 1u64,
        radix_kir_lower::grid_reduce::ArgCoords::RowMajor { rank } => u64::from(rank),
    };
    let tmp_out_bytes = out_cells
        .checked_mul(u64::from(spec.output_elem.size_bytes()))
        .ok_or(SpaceOptDispatchError::InvalidPlan(
            "tmp_out_bytes overflowed u64",
        ))?;
    let tmp_present_bytes = if spec.result_presence_name.is_some() {
        4
    } else {
        0
    };
    let counter_bytes = if budget.enable_work_counters { 24 } else { 0 };

    let probe = BoundedCostProbe {
        total_prefixes: bounds_layout.total_prefixes,
        suffix_size: bounds_layout.suffix_size,
        factor_table_bytes: prep_layout.padded_total_bytes,
        row_extrema_bytes: bounds_layout.row_extrema_bytes,
        max_address_bytes: plan.scratch.max_address_bytes,
        suffix_wg_x,
        acc_scalar: prep_layout.acc_scalar,
        incumbent_ping_pong_bytes,
        tmp_out_bytes,
        tmp_present_bytes,
        counter_bytes,
    };

    let max_hi = (bounds_layout.total_prefixes - 1).min(budget.max_tile_len_cap);
    let Some(min_cost) = eval_bounded_tile_cost(
        &probe,
        budget.seed_prefixes_cap,
        1,
        budget.max_workgroups,
        budget.workgroup_x_override,
        budget.enable_work_counters,
        target,
    ) else {
        return Ok(Err(
            "bounded tile geometry is unsupported on target".to_owned()
        ));
    };
    if min_cost.peak_scratch_bytes > budget.max_scratch_bytes {
        return Ok(Err(format!(
            "minimum bounded tile requires {} bytes, exceeding budget {} bytes",
            min_cost.peak_scratch_bytes, budget.max_scratch_bytes
        )));
    }

    let mut lo = 1u64;
    let mut hi = max_hi;
    let mut best_tile_len = 1u64;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        match eval_bounded_tile_cost(
            &probe,
            budget.seed_prefixes_cap,
            mid,
            budget.max_workgroups,
            budget.workgroup_x_override,
            budget.enable_work_counters,
            target,
        ) {
            Some(cost) if cost.peak_scratch_bytes <= budget.max_scratch_bytes => {
                best_tile_len = mid;
                lo = mid + 1;
            }
            _ => {
                if mid == 1 {
                    break;
                }
                hi = mid - 1;
            }
        }
    }

    let Some(best_cost) = eval_bounded_tile_cost(
        &probe,
        budget.seed_prefixes_cap,
        best_tile_len,
        budget.max_workgroups,
        budget.workgroup_x_override,
        budget.enable_work_counters,
        target,
    ) else {
        return Ok(Err("failed to finalize bounded tile geometry".to_owned()));
    };

    let remaining_prefixes = bounds_layout.total_prefixes - best_cost.seed_tile_len;
    let tile_len = best_tile_len.min(remaining_prefixes);
    let effective_tile_len = tile_len.max(best_cost.seed_tile_len);
    let Some(final_cost) = eval_bounded_tile_cost(
        &probe,
        budget.seed_prefixes_cap,
        effective_tile_len,
        budget.max_workgroups,
        budget.workgroup_x_override,
        budget.enable_work_counters,
        target,
    ) else {
        return Ok(Err("failed to finalize effective tile geometry".to_owned()));
    };
    if final_cost.peak_scratch_bytes > budget.max_scratch_bytes {
        return Ok(Err(format!(
            "effective bounded tile requires {} bytes, exceeding budget {} bytes",
            final_cost.peak_scratch_bytes, budget.max_scratch_bytes
        )));
    }
    let num_bounded_tiles = remaining_prefixes.div_ceil(tile_len);

    Ok(Ok(SpaceOptBoundedTilePlan {
        split_depth,
        total_prefixes: bounds_layout.total_prefixes,
        suffix_size: bounds_layout.suffix_size,
        seed_tile_len: final_cost.seed_tile_len,
        tile_len,
        num_bounded_tiles,
        workgroups: final_cost.workgroups,
        peak_scratch_bytes: final_cost.peak_scratch_bytes,
        factor_table_bytes: prep_layout.padded_total_bytes,
        row_extrema_bytes: bounds_layout.row_extrema_bytes,
        flags_bytes: final_cost.flags_bytes,
        compact_scratch_bytes: final_cost.compact_scratch_bytes,
        survivor_ids_bytes: final_cost.survivor_ids_bytes,
        active_count_bytes: final_cost.active_count_bytes,
        partials_bytes: final_cost.partials_bytes,
        incumbent_ping_pong_bytes,
        tmp_out_bytes,
        tmp_present_bytes,
        counter_bytes,
        budget_bytes: budget.max_scratch_bytes,
        target_id: target.id.0.clone(),
    }))
}

fn try_plan_dense(
    capacity: u64,
    max_address_bytes: u64,
    prep_layout: &SpaceOptPrepLayout,
    proven_overflow_free: bool,
    target: &Target,
    budget: &SpaceOptDeviceBudgetConfig,
    bounded_decline_reason: String,
) -> Result<SpaceOptDensePlanSummary, String> {
    let track_overflow = !proven_overflow_free;
    let (_, workgroups, _) = validate_workgroup_geometry_params(
        budget.workgroup_x_override,
        budget.max_workgroups,
        capacity,
        prep_layout.acc_scalar,
        track_overflow,
        0,
        target,
    )
    .map_err(|err| format!("dense workgroup geometry declined: {err}"))?;

    let mut partial_layout = SpaceOptPartialScratchLayout::new(
        "partial_valid",
        "partial_score",
        "partial_ordinal",
        prep_layout.acc_scalar,
        workgroups,
    )
    .map_err(|err| format!("dense partial layout declined: {err}"))?;
    if track_overflow {
        partial_layout = partial_layout
            .with_overflow("partial_overflow")
            .map_err(|err| format!("dense overflow layout declined: {err}"))?;
    }

    let factor_table_bytes = prep_layout.padded_total_bytes;
    let partials_bytes = partial_layout.total_bytes;
    let peak_scratch_bytes = factor_table_bytes
        .checked_add(partials_bytes)
        .ok_or_else(|| "dense scratch byte total overflowed u64".to_owned())?;
    let addr_limit = max_address_bytes.min(u64::from(u32::MAX));
    if peak_scratch_bytes > addr_limit {
        return Err(format!(
            "dense factored fold requires {peak_scratch_bytes} bytes, exceeding address limit {addr_limit} bytes"
        ));
    }

    if peak_scratch_bytes > budget.max_scratch_bytes {
        return Err(format!(
            "dense factored fold requires {peak_scratch_bytes} bytes, exceeding budget {} bytes",
            budget.max_scratch_bytes
        ));
    }

    Ok(SpaceOptDensePlanSummary {
        workgroups,
        peak_scratch_bytes,
        factor_table_bytes,
        partials_bytes,
        budget_bytes: budget.max_scratch_bytes,
        target_id: target.id.0.clone(),
        bounded_decline_reason,
    })
}

/// Plan an admitted device execution route under a checked memory budget.
///
/// Never allows `peak_scratch_bytes > budget.max_scratch_bytes` on `BoundedTiled`
/// or `DenseFactored`, and never falls back to silent CPU scoring.
///
/// # Errors
///
/// Returns [`SpaceOptDispatchError`] if the target lacks required capabilities,
/// or the plan/spec is structurally invalid or overflows.
pub fn plan_device_space_opt_route(
    spec: &SpaceOptDispatchSpec,
    target: &Target,
    budget: &SpaceOptDeviceBudgetConfig,
) -> Result<SpaceOptDeviceRoute, SpaceOptDispatchError> {
    let (capacity, prep_layout, proven_overflow_free) =
        validate_spec_and_target(spec, target, budget)?;

    if budget.route_preference == SpaceOptDeviceRoutePreference::ForceOrdinary {
        return Ok(SpaceOptDeviceRoute::OrdinaryDevice {
            reason: "route preference forced OrdinaryDevice".to_owned(),
            target_id: target.id.0.clone(),
            budget_bytes: budget.max_scratch_bytes,
        });
    }

    if prep_layout.padded_total_bytes > budget.max_scratch_bytes {
        return Ok(SpaceOptDeviceRoute::OrdinaryDevice {
            reason: format!(
                "factor table requires {} bytes, exceeding budget {} bytes",
                prep_layout.padded_total_bytes, budget.max_scratch_bytes
            ),
            target_id: target.id.0.clone(),
            budget_bytes: budget.max_scratch_bytes,
        });
    }

    let bounded_decline_reason =
        if budget.route_preference == SpaceOptDeviceRoutePreference::ForceDense {
            "route preference forced DenseFactored".to_owned()
        } else {
            match try_plan_bounded(spec, &prep_layout, target, budget)? {
                Ok(bounded) => return Ok(SpaceOptDeviceRoute::BoundedTiled(bounded)),
                Err(reason) => reason,
            }
        };

    match try_plan_dense(
        capacity,
        spec.prep_source.plan().scratch.max_address_bytes,
        &prep_layout,
        proven_overflow_free,
        target,
        budget,
        bounded_decline_reason,
    ) {
        Ok(dense) => Ok(SpaceOptDeviceRoute::DenseFactored(dense)),
        Err(dense_reason) => Ok(SpaceOptDeviceRoute::OrdinaryDevice {
            reason: dense_reason,
            target_id: target.id.0.clone(),
            budget_bytes: budget.max_scratch_bytes,
        }),
    }
}
