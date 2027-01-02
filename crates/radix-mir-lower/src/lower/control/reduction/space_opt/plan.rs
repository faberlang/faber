//! Pure, overflow-checked host planner and dispatch driver for whole-space extremum optimization.
//!
//! Computes peak scratch bytes via [`FactorTableLayout::plan`], compares checked `u64` direct vs.
//! factored host work estimates under a conservative 25% crossover margin, derives exact `O(1)`
//! dynamic row-extent crossover thresholds, and connects deterministic host planning to ordinary
//! space-reduction dispatch without emitting any MIR on declined or direct paths.

use super::super::ReductionExpr;
use super::candidate::{ExtremumDirection, NumericArithmeticPolicy, SpaceExtremumCandidate, SpaceExtremumDecline};
use super::deps::DependencyBudget;
use super::float_contract::FloatDeterminismMode;
use super::float_plan::{FloatHostPlanDecline, plan_host_float_space_extremum};
use super::float_refine::{FloatRefinementMirCounters, FloatRefinementSeedMode, HostFloatRefinedFoldRequest};
use super::host_bounded::{HostBoundedCounters, HostBoundedFoldRequest, HostBoundedSeedMode, HostPrefixOrder};
use super::host_fold::{compute_guarded_row_sum_full_ranges, prove_row_plan_for_host_with_extent};
use super::host_prep::{HostFactorPrepRequest, HostFactorSource};
use super::layout::{FactorLayoutConfig, FactorLayoutDecline, FactorLayoutRequest, FactorTableLayout};
use super::normalize::{NormalizeBudget, NormalizedQuadratic};
use super::prefix_bounds::{plan_prefix_bounds, plan_prefix_bounds_for_guarded_row_sum};
use super::range_proof::{
    DynamicPreflightGuard, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
    prove_normalized_quadratic_ranges,
};
use super::row_factors::{RowAtomSource, RowAxisIndexMode, RowExtentSpec, RowFactorPlan, RowTensorRead, RowWeightTerm};
use super::safety::{InputStability, SafetyInputFacts, SpaceSafetyReport};
use crate::lower::FunctionBuilder;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind,
    HirId, HirLiteral, HirObjectKey, HirRangeKind, HirReductionOp, HirStatement, HirStatementKind, HirUnOp,
};
use radix_mir::MirOperand;
use radix_types::{AccessMarker, NumericWidth, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};

/// Default invocation-local host scratch budget (1 MiB, matching CLIF warm child pool ceiling).
pub const DEFAULT_HOST_SCRATCH_BUDGET_BYTES: u64 = 1_048_576;

pub const OP_TENSOR_LOAD: u64 = 4;
pub const OP_TENSOR_STORE: u64 = 5;
pub const OP_ARITH: u64 = 1;
pub const OP_CONVERT_CELL_I128: u64 = 2;
pub const ALLOC_FIXED_OVERHEAD: u64 = 64;
pub const PER_CELL_SCRATCH_COST_I64: u64 = 2;
pub const PER_CELL_SCRATCH_COST_I128: u64 = 4;
pub const PREFLIGHT_PER_ELEMENT_COST: u64 = 3;
pub const CROSSOVER_NUMERATOR: u64 = 4;
pub const CROSSOVER_DENOMINATOR: u64 = 3;

/// Internal configuration governing host space-extremum planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPlanConfig {
    pub max_scratch_bytes: u64,
    pub bounded_counters: Option<HostBoundedCounters>,
}

impl Default for HostPlanConfig {
    fn default() -> Self {
        Self { max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES, bounded_counters: None }
    }
}

/// Pure peak scratch byte estimate derived directly from [`FactorTableLayout::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeakScratchEstimate {
    pub logical_cell_count: u64,
    pub logical_bytes: u64,
    pub padded_total_bytes: u64,
    pub budget_bytes: u64,
}

/// Structural source parameters for pure host work estimation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostWorkSource {
    Scalar {
        present_unary: u64,
        present_pairs: u64,
        unary_cells: u64,
        pair_cells: u64,
        expanded_squares: u64,
    },
    RowSum {
        row_extent: Option<u64>,
        residual_count: u64,
        axis_reads_per_row: u64,
        row_only_reads_per_row: u64,
        weight_reads_per_row: u64,
        present_unary: u64,
        present_pairs: u64,
        unary_cells: u64,
        pair_cells: u64,
        preflight_elements_per_row: u64,
    },
}

/// Pure input parameters for estimating direct vs. factored host execution work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostWorkInput {
    pub capacity: u64,
    pub admitted_member_count: Option<u64>,
    pub source: HostWorkSource,
    pub logical_cell_count: u64,
    pub cell_width: ProvenIntWidth,
    pub accumulator_width: ProvenIntWidth,
    pub has_runtime_preflight: bool,
}

/// Checked `u64` cost breakdown comparing direct and factored host execution routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostWorkEstimate {
    pub scored_points: u64,
    pub direct_work: u64,
    pub setup_and_guard_work: u64,
    pub prep_work: u64,
    pub lookup_work: u64,
    pub factored_work: u64,
    pub economic: bool,
}

/// Structured reason host space-extremum planning selected ordinary direct lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostPlanDeclineReason {
    DeviceTarget,
    CandidateDeclined(SpaceExtremumDecline),
    EmptyDomain,
    FilterOrEffectfulIdentity,
    SafetyNotSpeculatable,
    NotFactorizable,
    RangeProofDeclined,
    ScratchBudgetExceeded { required_bytes: u64, budget_bytes: u64 },
    UnknownDynamicCost,
    CostOverflow,
    Uneconomic { direct_work: u64, factored_work: u64 },
    LoweringPreconditionFailed,
    FloatDeclined(FloatHostPlanDecline),
}

/// Checked `u64` cost and scratch estimate for a selected bounded split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostBoundedPlanEstimate {
    pub split_depth: usize,
    pub prefix_count: u64,
    pub suffix_size: u64,
    pub row_extrema_cells: u64,
    pub row_extrema_bytes: u64,
    pub total_scratch_bytes: u64,
    pub row_extrema_work: u64,
    pub prefix_bound_work: u64,
    pub worst_case_bounded_work: u64,
    pub pilot_prefixes: Option<u64>,
    pub candidate_splits_evaluated: usize,
}

/// Selected host execution route for a space extremum reduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostSpaceOptSelection {
    Direct {
        reason: HostPlanDeclineReason,
    },
    Factored {
        has_runtime_guard: bool,
    },
    Bounded {
        split_depth: usize,
        has_runtime_guard: bool,
        pilot_prefixes: Option<u64>,
    },
    FloatRefined {
        split_depth: usize,
        screened: bool,
        screen_scale_exp: Option<u16>,
    },
}

/// Internal inspection record emitted on [`FunctionBuilder`] per space extremum decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSpaceOptDecisionRecord {
    pub reduction_expr_id: HirId,
    pub selection: HostSpaceOptSelection,
    pub peak_scratch: Option<PeakScratchEstimate>,
    pub work_estimate: Option<HostWorkEstimate>,
    pub bounded_estimate: Option<HostBoundedPlanEstimate>,
    pub min_crossover_rows: Option<u64>,
}

/// Accounting of legal exclusions across bounded prefix pruning.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExclusionCount {
    Exact(u64),
    Unknown {
        pruned_prefixes: u64,
        rectangular_capacity_skipped: u64,
    },
}

/// Raw execution counters collected from bounded host execution for coverage reconciliation.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostBoundedRawCounts {
    pub prefixes_pruned: u64,
    pub prefixes_retained: u64,
    pub distinct_scored_members: u64,
    pub seed_probes: u64,
    pub pilot_prefixes_tested: u64,
    pub refinements: u64,
    pub switched_to_dense: bool,
}

/// Exact coverage and work accounting for a bounded host space extremum execution.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostSearchCoverage {
    pub capacity: u64,
    pub distinct_scored_members: u64,
    pub certified_legal_exclusions: ExclusionCount,
    pub static_holes: Option<u64>,
    pub prefixes_pruned: u64,
    pub prefixes_retained: u64,
    pub seed_probes: u64,
    pub pilot_prefixes_tested: u64,
    pub refinements: u64,
    pub switched_to_dense: bool,
}

fn add_u64(a: u64, b: u64) -> Result<u64, HostPlanDeclineReason> {
    a.checked_add(b).ok_or(HostPlanDeclineReason::CostOverflow)
}

fn mul_u64(a: u64, b: u64) -> Result<u64, HostPlanDeclineReason> {
    a.checked_mul(b).ok_or(HostPlanDeclineReason::CostOverflow)
}

fn add_u128(a: u128, b: u128) -> Result<u128, HostPlanDeclineReason> {
    a.checked_add(b).ok_or(HostPlanDeclineReason::CostOverflow)
}

fn mul_u128(a: u128, b: u128) -> Result<u128, HostPlanDeclineReason> {
    a.checked_mul(b).ok_or(HostPlanDeclineReason::CostOverflow)
}

pub(in crate::lower) fn plan_host_factor_layout(
    extents: &[u64],
    present_unary_axes: &[usize],
    present_pairs: &[(usize, usize)],
    cell_width: ProvenIntWidth,
    config: HostPlanConfig,
) -> Result<(FactorTableLayout, PeakScratchEstimate), HostPlanDeclineReason> {
    let layout_config = match cell_width {
        ProvenIntWidth::I32 | ProvenIntWidth::I64 => FactorLayoutConfig::host_i64(config.max_scratch_bytes),
        ProvenIntWidth::I128 => FactorLayoutConfig::host_i128(config.max_scratch_bytes),
    };
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: extents.to_vec(),
        present_unary_axes: present_unary_axes.to_vec(),
        present_pairs: present_pairs.to_vec(),
        config: layout_config,
    })
    .map_err(|decline| match decline {
        FactorLayoutDecline::ScratchBudgetExceeded { required_bytes, budget_bytes } => {
            HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes, budget_bytes }
        }
        FactorLayoutDecline::ArithmeticOverflow | FactorLayoutDecline::AddressRangeExceeded { .. } => {
            HostPlanDeclineReason::CostOverflow
        }
        FactorLayoutDecline::InvalidCellSize(_)
        | FactorLayoutDecline::InvalidAlignment(_)
        | FactorLayoutDecline::AxisOutOfRange { .. }
        | FactorLayoutDecline::SelfPairNotAllowed(_) => HostPlanDeclineReason::LoweringPreconditionFailed,
    })?;

    let estimate = PeakScratchEstimate {
        logical_cell_count: layout.logical_cell_count,
        logical_bytes: layout.logical_bytes,
        padded_total_bytes: layout.padded_total_bytes,
        budget_bytes: config.max_scratch_bytes,
    };
    Ok((layout, estimate))
}

/// Estimate peak host scratch bytes and logical cell count using [`FactorTableLayout::plan`].
///
/// # Errors
/// Returns [`HostPlanDeclineReason::ScratchBudgetExceeded`] when `padded_total_bytes` exceeds
/// `config.max_scratch_bytes`, [`HostPlanDeclineReason::CostOverflow`] on arithmetic or address
/// overflow, or [`HostPlanDeclineReason::LoweringPreconditionFailed`] on invalid layout geometry.
#[allow(dead_code)]
pub fn estimate_peak_scratch_bytes(
    extents: &[u64],
    present_unary_axes: &[usize],
    present_pairs: &[(usize, usize)],
    cell_width: ProvenIntWidth,
    config: HostPlanConfig,
) -> Result<PeakScratchEstimate, HostPlanDeclineReason> {
    plan_host_factor_layout(extents, present_unary_axes, present_pairs, cell_width, config).map(|(_, est)| est)
}

const fn conversion_cost(cell_width: ProvenIntWidth, accumulator_width: ProvenIntWidth) -> u64 {
    if matches!(cell_width, ProvenIntWidth::I128) || matches!(accumulator_width, ProvenIntWidth::I128) {
        OP_CONVERT_CELL_I128
    } else {
        0
    }
}

const fn cell_scratch_cost(cell_width: ProvenIntWidth) -> u64 {
    if matches!(cell_width, ProvenIntWidth::I128) {
        PER_CELL_SCRATCH_COST_I128
    } else {
        PER_CELL_SCRATCH_COST_I64
    }
}

/// Estimate checked `u64` direct vs. factored host work and check the 25% crossover margin.
///
/// # Errors
/// Returns [`HostPlanDeclineReason::EmptyDomain`] when `scored_points == 0`,
/// [`HostPlanDeclineReason::UnknownDynamicCost`] when `row_extent` is `None`, or
/// [`HostPlanDeclineReason::CostOverflow`] on any `u64` arithmetic overflow.
pub fn estimate_host_work(input: &HostWorkInput) -> Result<HostWorkEstimate, HostPlanDeclineReason> {
    let scored_points = input
        .admitted_member_count
        .map_or(input.capacity, |count| count.min(input.capacity));
    if scored_points == 0 {
        return Err(HostPlanDeclineReason::EmptyDomain);
    }

    let conv_cost = conversion_cost(input.cell_width, input.accumulator_width);
    let scratch_per_cell = cell_scratch_cost(input.cell_width);
    let cell_overhead = mul_u64(input.logical_cell_count, add_u64(scratch_per_cell, conv_cost)?)?;
    let base_setup = add_u64(ALLOC_FIXED_OVERHEAD, cell_overhead)?;

    let (direct_work, setup_and_guard_work, prep_work, lookup_work) = match &input.source {
        HostWorkSource::Scalar { present_unary, present_pairs, unary_cells, pair_cells, expanded_squares } => {
            let active_factors = add_u64(*present_unary, *present_pairs)?;
            let sq_cost = mul_u64(*expanded_squares, 4)?;
            let per_point = mul_u64(add_u64(active_factors, sq_cost)?, OP_ARITH)?;
            let direct_work = mul_u64(scored_points, per_point)?;

            let unary_cost = add_u64(add_u64(mul_u64(4, OP_ARITH)?, OP_TENSOR_STORE)?, conv_cost)?;
            let pair_cost = add_u64(add_u64(mul_u64(3, OP_ARITH)?, OP_TENSOR_STORE)?, conv_cost)?;
            let prep_work = add_u64(
                add_u64(OP_TENSOR_STORE, mul_u64(*unary_cells, unary_cost)?)?,
                mul_u64(*pair_cells, pair_cost)?,
            )?;

            let per_lookup = add_u64(add_u64(OP_TENSOR_LOAD, OP_ARITH)?, conv_cost)?;
            let lookup_work = mul_u64(mul_u64(scored_points, active_factors)?, per_lookup)?;

            (direct_work, base_setup, prep_work, lookup_work)
        }
        HostWorkSource::RowSum {
            row_extent,
            residual_count,
            axis_reads_per_row,
            row_only_reads_per_row,
            weight_reads_per_row,
            present_unary,
            present_pairs,
            unary_cells,
            pair_cells,
            preflight_elements_per_row,
        } => {
            let Some(rows) = *row_extent else {
                return Err(HostPlanDeclineReason::UnknownDynamicCost);
            };
            let total_reads = add_u64(add_u64(*axis_reads_per_row, *row_only_reads_per_row)?, *weight_reads_per_row)?;
            let arith_ops = add_u64(
                add_u64(*axis_reads_per_row, *row_only_reads_per_row)?,
                add_u64(2, *residual_count)?,
            )?;
            let per_point_per_row = add_u64(mul_u64(total_reads, OP_TENSOR_LOAD)?, mul_u64(arith_ops, OP_ARITH)?)?;
            let point_rows = mul_u64(scored_points, rows)?;
            let direct_work = mul_u64(point_rows, per_point_per_row)?;

            let preflight_work = if input.has_runtime_preflight {
                mul_u64(mul_u64(rows, *preflight_elements_per_row)?, PREFLIGHT_PER_ELEMENT_COST)?
            } else {
                0
            };
            let setup_and_guard_work = add_u64(base_setup, preflight_work)?;

            let const_per_row = add_u64(mul_u64(*row_only_reads_per_row, OP_TENSOR_LOAD)?, mul_u64(3, OP_ARITH)?)?;
            let const_prep = add_u64(mul_u64(rows, const_per_row)?, OP_TENSOR_STORE)?;

            let unary_per_row = add_u64(mul_u64(2, OP_TENSOR_LOAD)?, mul_u64(5, OP_ARITH)?)?;
            let unary_per_cell = add_u64(mul_u64(rows, unary_per_row)?, add_u64(OP_TENSOR_STORE, conv_cost)?)?;
            let unary_prep = mul_u64(*unary_cells, unary_per_cell)?;

            let pair_per_row = add_u64(mul_u64(2, OP_TENSOR_LOAD)?, mul_u64(4, OP_ARITH)?)?;
            let pair_per_cell = add_u64(mul_u64(rows, pair_per_row)?, add_u64(OP_TENSOR_STORE, conv_cost)?)?;
            let pair_prep = mul_u64(*pair_cells, pair_per_cell)?;

            let prep_work = add_u64(add_u64(const_prep, unary_prep)?, pair_prep)?;

            let active_factors = add_u64(*present_unary, *present_pairs)?;
            let per_lookup = add_u64(add_u64(OP_TENSOR_LOAD, OP_ARITH)?, conv_cost)?;
            let lookup_work = mul_u64(mul_u64(scored_points, active_factors)?, per_lookup)?;

            (direct_work, setup_and_guard_work, prep_work, lookup_work)
        }
    };

    let factored_work = add_u64(add_u64(setup_and_guard_work, prep_work)?, lookup_work)?;
    let factored_scaled = mul_u64(factored_work, CROSSOVER_NUMERATOR)?;
    let direct_scaled = mul_u64(direct_work, CROSSOVER_DENOMINATOR)?;
    let economic = factored_work < direct_work && factored_scaled <= direct_scaled;

    Ok(HostWorkEstimate {
        scored_points,
        direct_work,
        setup_and_guard_work,
        prep_work,
        lookup_work,
        factored_work,
        economic,
    })
}

/// Compute the exact minimal integer row count `min_r >= 1` at which a dynamic `RowSum` crosses
/// over the 25% work margin within `[1, max_rows]`.
///
/// # Errors
/// Returns [`HostPlanDeclineReason::LoweringPreconditionFailed`] for non-dynamic or non-`RowSum`
/// inputs, [`HostPlanDeclineReason::EmptyDomain`] when `scored_points == 0`,
/// [`HostPlanDeclineReason::Uneconomic`] when factoring never crosses over within `max_rows`, or
/// [`HostPlanDeclineReason::CostOverflow`] on arithmetic overflow.
pub fn compute_min_crossover_rows(input: &HostWorkInput, max_rows: u64) -> Result<u64, HostPlanDeclineReason> {
    let HostWorkSource::RowSum {
        row_extent: None,
        residual_count,
        axis_reads_per_row,
        row_only_reads_per_row,
        weight_reads_per_row,
        present_unary,
        present_pairs,
        unary_cells,
        pair_cells,
        preflight_elements_per_row,
    } = &input.source
    else {
        return Err(HostPlanDeclineReason::LoweringPreconditionFailed);
    };

    let scored_points = input
        .admitted_member_count
        .map_or(input.capacity, |count| count.min(input.capacity));
    if scored_points == 0 {
        return Err(HostPlanDeclineReason::EmptyDomain);
    }

    let conv_cost = u128::from(conversion_cost(input.cell_width, input.accumulator_width));
    let scratch_per_cell = u128::from(cell_scratch_cost(input.cell_width));
    let store_cost = u128::from(OP_TENSOR_STORE);
    let load_cost = u128::from(OP_TENSOR_LOAD);
    let arith_cost = u128::from(OP_ARITH);
    let scored = u128::from(scored_points);

    let setup_fixed = add_u128(
        u128::from(ALLOC_FIXED_OVERHEAD),
        mul_u128(u128::from(input.logical_cell_count), add_u128(scratch_per_cell, conv_cost)?)?,
    )?;
    let cell_store_conv = add_u128(store_cost, conv_cost)?;
    let prep_fixed = add_u128(
        store_cost,
        mul_u128(add_u128(u128::from(*unary_cells), u128::from(*pair_cells))?, cell_store_conv)?,
    )?;
    let active_factors = add_u128(u128::from(*present_unary), u128::from(*present_pairs))?;
    let per_lookup = add_u128(add_u128(load_cost, arith_cost)?, conv_cost)?;
    let lookup_work = mul_u128(mul_u128(scored, active_factors)?, per_lookup)?;
    let fixed_f = add_u128(add_u128(setup_fixed, prep_fixed)?, lookup_work)?;

    let preflight_slope = if input.has_runtime_preflight {
        mul_u128(u128::from(*preflight_elements_per_row), u128::from(PREFLIGHT_PER_ELEMENT_COST))?
    } else {
        0
    };
    let const_slope = add_u128(
        mul_u128(u128::from(*row_only_reads_per_row), load_cost)?,
        mul_u128(3, arith_cost)?,
    )?;
    let unary_slope = mul_u128(
        u128::from(*unary_cells),
        add_u128(mul_u128(2, load_cost)?, mul_u128(5, arith_cost)?)?,
    )?;
    let pair_slope = mul_u128(
        u128::from(*pair_cells),
        add_u128(mul_u128(2, load_cost)?, mul_u128(4, arith_cost)?)?,
    )?;
    let slope_f = add_u128(add_u128(preflight_slope, const_slope)?, add_u128(unary_slope, pair_slope)?)?;

    let total_reads = add_u128(
        add_u128(u128::from(*axis_reads_per_row), u128::from(*row_only_reads_per_row))?,
        u128::from(*weight_reads_per_row),
    )?;
    let arith_ops = add_u128(
        add_u128(u128::from(*axis_reads_per_row), u128::from(*row_only_reads_per_row))?,
        add_u128(2, u128::from(*residual_count))?,
    )?;
    let per_point_per_row = add_u128(mul_u128(total_reads, load_cost)?, mul_u128(arith_ops, arith_cost)?)?;
    let slope_d = mul_u128(scored, per_point_per_row)?;

    let four_slope_f = mul_u128(u128::from(CROSSOVER_NUMERATOR), slope_f)?;
    let three_slope_d = mul_u128(u128::from(CROSSOVER_DENOMINATOR), slope_d)?;

    let decline_at_max = || -> HostPlanDeclineReason {
        let mut bounded_input = input.clone();
        if let HostWorkSource::RowSum { row_extent, .. } = &mut bounded_input.source {
            *row_extent = Some(max_rows);
        }
        match estimate_host_work(&bounded_input) {
            Ok(est) => {
                HostPlanDeclineReason::Uneconomic { direct_work: est.direct_work, factored_work: est.factored_work }
            }
            Err(err) => err,
        }
    };

    if four_slope_f >= three_slope_d {
        return Err(decline_at_max());
    }
    let denom = three_slope_d - four_slope_f;
    let four_fixed_f = mul_u128(u128::from(CROSSOVER_NUMERATOR), fixed_f)?;
    let min_r_u128 = four_fixed_f.div_ceil(denom).max(1);
    if min_r_u128 > u128::from(max_rows) {
        return Err(decline_at_max());
    }
    let min_r = u64::try_from(min_r_u128).map_err(|_| HostPlanDeclineReason::CostOverflow)?;

    let mut verify_input = input.clone();
    if let HostWorkSource::RowSum { row_extent, .. } = &mut verify_input.source {
        *row_extent = Some(min_r);
    }
    let est = estimate_host_work(&verify_input)?;
    if !est.economic {
        return Err(HostPlanDeclineReason::Uneconomic {
            direct_work: est.direct_work,
            factored_work: est.factored_work,
        });
    }
    Ok(min_r)
}

#[allow(clippy::too_many_arguments)]
fn estimate_bounded_split_candidate(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    guarded_full_ranges: Option<&FactorIntermediateRanges>,
    safety: &SpaceSafetyReport,
    direction: ExtremumDirection,
    factored_work_estimate: &HostWorkEstimate,
    config: HostPlanConfig,
    split_depth: usize,
    prefix_count: u64,
    suffix_size: u64,
    words_per_cell: u64,
) -> Option<HostBoundedPlanEstimate> {
    let rank = descriptor.rank();
    let extents = descriptor.extents();
    let prefix_plan = match guarded_full_ranges {
        Some(full_ranges) => plan_prefix_bounds_for_guarded_row_sum(
            descriptor,
            layout,
            proof,
            full_ranges,
            safety,
            split_depth,
            direction,
        ),
        None => plan_prefix_bounds(descriptor, layout, proof, safety, split_depth, direction),
    }
    .ok()?;

    let row_extrema_cells = prefix_plan.row_extrema_cell_count();
    let row_extrema_bytes = row_extrema_cells
        .checked_mul(words_per_cell)?
        .checked_mul(8)?;
    let total_scratch_bytes = layout.padded_total_bytes.checked_add(row_extrema_bytes)?;
    if total_scratch_bytes > config.max_scratch_bytes {
        return None;
    }

    let mut row_extrema_work = if row_extrema_cells > 0 { ALLOC_FIXED_OVERHEAD } else { 0 };
    for &(left, right) in &prefix_plan.present_free_free_pairs {
        let ext_l = extents[left];
        let ext_r = extents[right];
        let per_row = ext_r
            .checked_mul(OP_TENSOR_LOAD + OP_ARITH)?
            .checked_add(OP_TENSOR_STORE)?;
        let pair_work = ext_l.checked_mul(per_row)?;
        row_extrema_work = row_extrema_work.checked_add(pair_work)?;
    }

    let mut fixed_terms = 1u64;
    for p in 0..split_depth {
        if layout.unary.contains_key(&p) {
            fixed_terms = fixed_terms.checked_add(1)?;
        }
        for q in (p + 1)..split_depth {
            if layout.pairs.contains_key(&(p, q)) {
                fixed_terms = fixed_terms.checked_add(1)?;
            }
        }
    }
    let mut per_prefix_work = fixed_terms.checked_mul(OP_TENSOR_LOAD + OP_ARITH)?;
    for axis_i in split_depth..rank {
        let mut reads_per_x = u64::from(layout.unary.contains_key(&axis_i));
        for p in 0..split_depth {
            if layout.pairs.contains_key(&(p, axis_i)) {
                reads_per_x = reads_per_x.checked_add(1)?;
            }
        }
        for j in (axis_i + 1)..rank {
            if layout.pairs.contains_key(&(axis_i, j)) {
                reads_per_x = reads_per_x.checked_add(1)?;
            }
        }
        if reads_per_x > 0 {
            let axis_work = extents[axis_i].checked_mul(reads_per_x.checked_mul(OP_TENSOR_LOAD + OP_ARITH)?)?;
            per_prefix_work = per_prefix_work.checked_add(axis_work)?;
        }
    }
    per_prefix_work = per_prefix_work.checked_add(OP_ARITH)?;
    let prefix_bound_work = prefix_count.checked_mul(per_prefix_work)?;
    let worst_case_bounded_work = factored_work_estimate
        .factored_work
        .checked_add(row_extrema_work)?
        .checked_add(prefix_bound_work)?;
    let pilot_prefixes = Some((prefix_count / 4).clamp(4, 16));

    Some(HostBoundedPlanEstimate {
        split_depth,
        prefix_count,
        suffix_size,
        row_extrema_cells,
        row_extrema_bytes,
        total_scratch_bytes,
        row_extrema_work,
        prefix_bound_work,
        worst_case_bounded_work,
        pilot_prefixes,
        candidate_splits_evaluated: 0,
    })
}

/// Evaluate contiguous declaration-order splits `1..rank` and select the lowest-cost legal
/// bounded host split within `config.max_scratch_bytes`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn estimate_and_select_bounded_split(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    guarded_full_ranges: Option<&FactorIntermediateRanges>,
    safety: &SpaceSafetyReport,
    direction: ExtremumDirection,
    factored_work_estimate: &HostWorkEstimate,
    config: HostPlanConfig,
) -> Option<HostBoundedPlanEstimate> {
    let rank = descriptor.rank();
    if rank < 2 {
        return None;
    }
    let capacity = u64::try_from(descriptor.capacity()).ok()?;
    if capacity < 48 {
        return None;
    }
    let extents = descriptor.extents();
    let words_per_cell = if proof.accumulator_width == ProvenIntWidth::I128 {
        2u64
    } else {
        1u64
    };
    let mut candidate_splits_evaluated = 0usize;
    let mut best: Option<HostBoundedPlanEstimate> = None;

    for split_depth in 1..rank {
        let Some(prefix_count) = extents[..split_depth]
            .iter()
            .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        else {
            continue;
        };
        let Some(suffix_size) = extents[split_depth..]
            .iter()
            .try_fold(1u64, |acc, &ext| acc.checked_mul(ext))
        else {
            continue;
        };
        if prefix_count < 8 || suffix_size < 6 {
            continue;
        }
        candidate_splits_evaluated += 1;

        let Some(candidate) = estimate_bounded_split_candidate(
            descriptor,
            layout,
            proof,
            guarded_full_ranges,
            safety,
            direction,
            factored_work_estimate,
            config,
            split_depth,
            prefix_count,
            suffix_size,
            words_per_cell,
        ) else {
            continue;
        };
        let replace = match best {
            None => true,
            Some(prev) => {
                (
                    candidate.worst_case_bounded_work,
                    candidate.total_scratch_bytes,
                    candidate.split_depth,
                ) < (prev.worst_case_bounded_work, prev.total_scratch_bytes, prev.split_depth)
            }
        };
        if replace {
            best = Some(candidate);
        }
    }

    best.map(|mut est| {
        est.candidate_splits_evaluated = candidate_splits_evaluated;
        est
    })
}

/// Reconcile raw execution counters with descriptor capacity and membership constraints into
/// [`HostSearchCoverage`].
///
/// # Errors
/// Returns [`HostPlanDeclineReason::LoweringPreconditionFailed`] when `split_depth` is outside
/// `1..rank` or [`HostPlanDeclineReason::CostOverflow`] when `capacity` or skipped capacity
/// overflows `u64`.
#[allow(dead_code)]
pub fn build_host_search_coverage(
    descriptor: &SpaceLoweringDescriptor,
    split_depth: usize,
    raw: HostBoundedRawCounts,
) -> Result<HostSearchCoverage, HostPlanDeclineReason> {
    let capacity = u64::try_from(descriptor.capacity()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;
    let extents = descriptor.extents();
    if split_depth == 0 || split_depth >= extents.len() {
        return Err(HostPlanDeclineReason::LoweringPreconditionFailed);
    }
    let mut suffix_size = 1u64;
    for &ext in &extents[split_depth..] {
        suffix_size = mul_u64(suffix_size, ext)?;
    }
    let rectangular_capacity_skipped = mul_u64(raw.prefixes_pruned, suffix_size)?;
    let (certified_legal_exclusions, static_holes) = if descriptor.requires_membership_guard() {
        (
            ExclusionCount::Unknown { pruned_prefixes: raw.prefixes_pruned, rectangular_capacity_skipped },
            None,
        )
    } else {
        (ExclusionCount::Exact(rectangular_capacity_skipped), Some(0))
    };

    Ok(HostSearchCoverage {
        capacity,
        distinct_scored_members: raw.distinct_scored_members,
        certified_legal_exclusions,
        static_holes,
        prefixes_pruned: raw.prefixes_pruned,
        prefixes_retained: raw.prefixes_retained,
        seed_probes: raw.seed_probes,
        pilot_prefixes_tested: raw.pilot_prefixes_tested,
        refinements: raw.refinements,
        switched_to_dense: raw.switched_to_dense,
    })
}

/// Verify exact conservation `distinct_scored_members + exact_exclusions == independent_legal_count`
/// for unconstrained bounded host search spaces.
///
/// # Errors
/// Returns an error string when `certified_legal_exclusions` is `Unknown`, `static_holes != Some(0)`,
/// sums overflow, or total accounted members disagree with `independent_legal_count` or `capacity`.
#[allow(dead_code)]
pub fn reconcile_coverage_exact(coverage: &HostSearchCoverage, independent_legal_count: u64) -> Result<(), String> {
    let ExclusionCount::Exact(exclusions) = coverage.certified_legal_exclusions else {
        return Err(String::from(
            "cannot reconcile exact coverage when certified_legal_exclusions is Unknown",
        ));
    };
    let Some(accounted) = coverage.distinct_scored_members.checked_add(exclusions) else {
        return Err(String::from("coverage sum overflowed u64"));
    };
    if coverage.static_holes != Some(0) {
        return Err(format!("expected static_holes == Some(0), got {:?}", coverage.static_holes));
    }
    if accounted != independent_legal_count {
        return Err(format!(
            "coverage mismatch: distinct_scored_members ({}) + exact_exclusions ({}) = {} != independent_legal_count ({})",
            coverage.distinct_scored_members, exclusions, accounted, independent_legal_count
        ));
    }
    if accounted != coverage.capacity {
        return Err(format!(
            "unconstrained coverage ({accounted}) != capacity ({})",
            coverage.capacity
        ));
    }
    Ok(())
}

fn peel_aliases_and_access(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        let (_, unaccess) = types.peel_access_marker(ty);
        if let Type::Alias(_, inner) = types.get(unaccess) {
            ty = *inner;
        } else {
            return unaccess;
        }
    }
}

fn plain_exact_int_bounds(types: &TypeTable, ty: TypeId) -> Option<(i128, i128)> {
    let (marker, _) = types.peel_access_marker(ty);
    if marker.is_some() {
        return None;
    }
    match types.get(peel_aliases_and_access(types, ty)) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        Type::Primitive(Primitive::Unsigned) => Some((0, i128::from(u64::MAX))),
        Type::SizedNumeric(Primitive::Int, width) => width.integer_range(),
        _ => None,
    }
}

fn is_unbounded_int_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases_and_access(types, ty)),
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
    )
}

fn is_lossless_identity_conversion(
    types: Option<&TypeTable>,
    src_ty: Option<TypeId>,
    target: &HirConversionTarget,
) -> bool {
    let Some(src) = src_ty else {
        return false;
    };
    let HirConversionTarget::Type(dst) = target;
    let Some(types) = types else {
        return src == *dst;
    };
    let peeled_src = peel_aliases_and_access(types, src);
    let peeled_dst = peel_aliases_and_access(types, *dst);
    if types.equals(peeled_src, peeled_dst) {
        return true;
    }
    if let Some((s_lo, s_hi)) = plain_exact_int_bounds(types, peeled_src) {
        if is_unbounded_int_type(types, peeled_dst) {
            return true;
        }
        if let Some((d_lo, d_hi)) = plain_exact_int_bounds(types, peeled_dst) {
            return s_lo >= d_lo && s_hi <= d_hi;
        }
    }
    false
}

fn is_pure_identity_expr_inner(types: Option<&TypeTable>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) | HirExpressionKind::Empty | HirExpressionKind::Path(_) => true,
        HirExpressionKind::Unary(_, inner) | HirExpressionKind::Field(inner, _) => {
            is_pure_identity_expr_inner(types, inner)
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            !matches!(
                op,
                HirBinOp::Div
                    | HirBinOp::TrueDiv
                    | HirBinOp::Mod
                    | HirBinOp::HadamardDiv
                    | HirBinOp::Dot
                    | HirBinOp::Cross
                    | HirBinOp::TensorProduct
                    | HirBinOp::Hadamard
                    | HirBinOp::Shl
                    | HirBinOp::Shr
            ) && is_pure_identity_expr_inner(types, lhs)
                && is_pure_identity_expr_inner(types, rhs)
        }
        HirExpressionKind::Widen { operand, .. } => is_pure_identity_expr_inner(types, operand),
        HirExpressionKind::Ascribe { source, entries, .. } => {
            is_pure_identity_expr_inner(types, source)
                && entries.as_ref().is_none_or(|fields| {
                    fields.iter().all(|field| {
                        let key_ok = match &field.key {
                            HirObjectKey::Ident(_) | HirObjectKey::String(_) => true,
                            HirObjectKey::Computed(k) | HirObjectKey::Spread(k) => {
                                is_pure_identity_expr_inner(types, k)
                            }
                        };
                        let val_ok = field
                            .value
                            .as_ref()
                            .is_none_or(|v| is_pure_identity_expr_inner(types, v));
                        key_ok && val_ok
                    })
                })
        }
        HirExpressionKind::Conversion { source, target, recovery, route, .. } => {
            recovery.is_none()
                && route.is_none()
                && is_lossless_identity_conversion(types, source.ty, target)
                && is_pure_identity_expr_inner(types, source)
        }
        HirExpressionKind::Marked { marker, expr: inner } => {
            !matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) && is_pure_identity_expr_inner(types, inner)
        }
        HirExpressionKind::Tuple(elems, _) => elems.iter().all(|e| is_pure_identity_expr_inner(types, e)),
        HirExpressionKind::Array(elems) => elems.iter().all(|elem| match elem {
            HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => is_pure_identity_expr_inner(types, e),
            HirArrayElement::Infer(_) => false,
        }),
        HirExpressionKind::Struct(_, fields) => fields
            .iter()
            .all(|(_, val)| is_pure_identity_expr_inner(types, val)),
        _ => false,
    }
}

/// Strictly check that `reduction.identity` contains ONLY pure, trap-free value expressions.
#[allow(dead_code)]
#[must_use]
pub fn is_pure_identity_expr(expr: &HirExpression) -> bool {
    is_pure_identity_expr_inner(None, expr)
}

pub(in crate::lower) fn is_pure_identity_expr_with_types(types: &TypeTable, expr: &HirExpression) -> bool {
    is_pure_identity_expr_inner(Some(types), expr)
}

enum PlannedFoldSource<'a> {
    Scalar {
        normalized: NormalizedQuadratic,
        proof: IntegerRangeProof,
    },
    RowSum {
        plan: RowFactorPlan,
        proof: IntegerRangeProof,
        dynamic_expr: Option<&'a HirExpression>,
        max_rows: Option<u64>,
    },
}

pub(in crate::lower) fn find_expr_in_block(block: &HirBlock, target: HirId) -> Option<&HirExpression> {
    for stmt in &block.statements {
        if let Some(found) = find_expr_in_stmt(stmt, target) {
            return Some(found);
        }
    }
    block
        .expr
        .as_deref()
        .and_then(|e| find_expr_in_expr(e, target))
}

fn find_expr_in_stmt(stmt: &HirStatement, target: HirId) -> Option<&HirExpression> {
    match &stmt.kind {
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .and_then(|e| find_expr_in_expr(e, target)),
        HirStatementKind::Expr(e) | HirStatementKind::ReduceNext(e) => find_expr_in_expr(e, target),
        HirStatementKind::Return(opt) | HirStatementKind::ReturnThread(opt) => {
            opt.as_ref().and_then(|e| find_expr_in_expr(e, target))
        }
        HirStatementKind::IncDec(d) => find_expr_in_expr(&d.target, target),
        HirStatementKind::Guard(g) => g
            .clauses
            .iter()
            .find_map(|c| find_expr_in_expr(&c.cond, target).or_else(|| find_expr_in_block(&c.body, target))),
        HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => None,
    }
}

fn find_expr_in_expr(expr: &HirExpression, target: HirId) -> Option<&HirExpression> {
    if expr.id == target {
        return Some(expr);
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Index(lhs, rhs) => {
            find_expr_in_expr(lhs, target).or_else(|| find_expr_in_expr(rhs, target))
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Field(inner, _)
        | HirExpressionKind::Widen { operand: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Conversion { source: inner, recovery: None, .. } => find_expr_in_expr(inner, target),
        HirExpressionKind::Conversion { source, recovery: Some(rec), .. } => {
            find_expr_in_expr(source, target).or_else(|| find_expr_in_expr(rec, target))
        }
        HirExpressionKind::Ascribe { source, .. } => find_expr_in_expr(source, target),
        HirExpressionKind::Tuple(elems, _) => elems.iter().find_map(|e| find_expr_in_expr(e, target)),
        HirExpressionKind::Array(elems) => elems.iter().find_map(|el| match el {
            HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => find_expr_in_expr(e, target),
            HirArrayElement::Infer(_) => None,
        }),
        HirExpressionKind::Block(block) => find_expr_in_block(block, target),
        HirExpressionKind::Range { start, end, step, .. } => find_expr_in_expr(start, target)
            .or_else(|| find_expr_in_expr(end, target))
            .or_else(|| step.as_deref().and_then(|s| find_expr_in_expr(s, target))),
        HirExpressionKind::Reduction { source, filter, body, identity, .. } => find_expr_in_expr(source, target)
            .or_else(|| filter.as_deref().and_then(|f| find_expr_in_expr(f, target)))
            .or_else(|| body.as_ref().and_then(|b| find_expr_in_block(b, target)))
            .or_else(|| {
                identity
                    .as_deref()
                    .and_then(|id| find_expr_in_expr(id, target))
            }),
        HirExpressionKind::If { cond, then_block, else_block, .. } => find_expr_in_expr(cond, target)
            .or_else(|| find_expr_in_block(then_block, target))
            .or_else(|| {
                else_block
                    .as_ref()
                    .and_then(|b| find_expr_in_block(b, target))
            }),
        _ => None,
    }
}

pub(in crate::lower) fn collect_body_local_defs(block: &HirBlock, out: &mut FxHashSet<DefId>) {
    for stmt in &block.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            out.insert(local.def_id);
        }
    }
}

pub(in crate::lower) fn expr_references_any_def(expr: &HirExpression, forbidden: &FxHashSet<DefId>) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => forbidden.contains(def_id),
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Widen { operand: inner, .. }
        | HirExpressionKind::Ascribe { source: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Conversion { source: inner, .. } => expr_references_any_def(inner, forbidden),
        HirExpressionKind::Binary(_, lhs, rhs) => {
            expr_references_any_def(lhs, forbidden) || expr_references_any_def(rhs, forbidden)
        }
        _ => false,
    }
}

fn ranged_int_upper_bound(types: &TypeTable, ty: Option<TypeId>) -> Option<u64> {
    let mut current = ty?;
    loop {
        let (_, unaccess) = types.peel_access_marker(current);
        if let Type::Alias(_, inner) = types.get(unaccess) {
            current = *inner;
        } else {
            current = unaccess;
            break;
        }
    }
    match types.get(current) {
        Type::RangedInt { lo, hi, .. } if *lo >= 0 && *hi >= *lo => u64::try_from(*hi).ok(),
        _ => None,
    }
}

fn static_tensor_extents_for_expr(types: &TypeTable, base: &HirExpression) -> Option<Vec<u64>> {
    let ty = base.ty?;
    let (marker, mut peeled) = types.peel_access_marker(ty);
    if matches!(marker, Some(AccessMarker::Mut)) {
        return None;
    }
    while let Type::Alias(_, inner) = types.get(peeled) {
        peeled = *inner;
    }
    match types.get(peeled) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Vector(_, shape) => {
            let dims = i64s_from_literal_index(*shape, types)?;
            dims.into_iter().map(|d| u64::try_from(d).ok()).collect()
        }
        _ => None,
    }
}

fn extract_const_zero(mut expr: &HirExpression) -> bool {
    loop {
        match &expr.kind {
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            HirExpressionKind::Conversion { source, implicit: Some(_), .. } => expr = source,
            HirExpressionKind::Literal(HirLiteral::Int(0) | HirLiteral::IntText { value: 0, .. }) => return true,
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => expr = inner,
            _ => return false,
        }
    }
}

fn collect_row_var_tensor_bounds_in_block(
    block: &HirBlock,
    row_var: DefId,
    types: &TypeTable,
    bound: &mut Option<u64>,
) {
    for stmt in &block.statements {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    collect_row_var_tensor_bounds_in_expr(init, row_var, types, bound);
                }
            }
            HirStatementKind::Expr(e) | HirStatementKind::ReduceNext(e) => {
                collect_row_var_tensor_bounds_in_expr(e, row_var, types, bound);
            }
            HirStatementKind::Return(Some(e)) | HirStatementKind::ReturnThread(Some(e)) => {
                collect_row_var_tensor_bounds_in_expr(e, row_var, types, bound);
            }
            _ => {}
        }
    }
    if let Some(tail) = &block.expr {
        collect_row_var_tensor_bounds_in_expr(tail, row_var, types, bound);
    }
}

fn collect_row_var_tensor_bounds_in_expr(
    expr: &HirExpression,
    row_var: DefId,
    types: &TypeTable,
    bound: &mut Option<u64>,
) {
    match &expr.kind {
        HirExpressionKind::Index(base, idx) => {
            if let Some(extents) = static_tensor_extents_for_expr(types, base) {
                let components: Vec<&HirExpression> = match &idx.kind {
                    HirExpressionKind::Tuple(elems, _) => elems.iter().collect(),
                    HirExpressionKind::Array(elems) => elems
                        .iter()
                        .filter_map(|el| match el {
                            HirArrayElement::Expr(e) => Some(e),
                            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
                        })
                        .collect(),
                    _ => vec![idx.as_ref()],
                };
                for (dim, comp) in components.into_iter().enumerate() {
                    if matches!(comp.kind, HirExpressionKind::Path(id) if id == row_var)
                        && let Some(&ext) = extents.get(dim)
                    {
                        *bound = Some(bound.map_or(ext, |prev| prev.min(ext)));
                    }
                }
            }
            collect_row_var_tensor_bounds_in_expr(base, row_var, types, bound);
            collect_row_var_tensor_bounds_in_expr(idx, row_var, types, bound);
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            collect_row_var_tensor_bounds_in_expr(lhs, row_var, types, bound);
            collect_row_var_tensor_bounds_in_expr(rhs, row_var, types, bound);
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Field(inner, _)
        | HirExpressionKind::Widen { operand: inner, .. }
        | HirExpressionKind::Ascribe { source: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Conversion { source: inner, .. } => {
            collect_row_var_tensor_bounds_in_expr(inner, row_var, types, bound);
        }
        HirExpressionKind::Block(block) => collect_row_var_tensor_bounds_in_block(block, row_var, types, bound),
        HirExpressionKind::If { cond, then_block, else_block, .. } => {
            collect_row_var_tensor_bounds_in_expr(cond, row_var, types, bound);
            collect_row_var_tensor_bounds_in_block(then_block, row_var, types, bound);
            if let Some(eb) = else_block {
                collect_row_var_tensor_bounds_in_block(eb, row_var, types, bound);
            }
        }
        _ => {}
    }
}

pub(in crate::lower) fn seed_dynamic_row_var_extents_in_block(
    block: &HirBlock,
    types: &TypeTable,
    facts: &mut SafetyInputFacts,
) {
    for stmt in &block.statements {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    seed_dynamic_row_var_extents_in_expr(init, types, facts);
                }
            }
            HirStatementKind::Expr(e) | HirStatementKind::ReduceNext(e) => {
                seed_dynamic_row_var_extents_in_expr(e, types, facts);
            }
            HirStatementKind::Return(Some(e)) | HirStatementKind::ReturnThread(Some(e)) => {
                seed_dynamic_row_var_extents_in_expr(e, types, facts);
            }
            _ => {}
        }
    }
    if let Some(tail) = &block.expr {
        seed_dynamic_row_var_extents_in_expr(tail, types, facts);
    }
}

fn seed_dynamic_row_var_extents_in_expr(expr: &HirExpression, types: &TypeTable, facts: &mut SafetyInputFacts) {
    match &expr.kind {
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source,
            binding: Some((row_id, _)),
            body: Some(inner_body),
            ..
        } => {
            if let HirExpressionKind::Range { start, end, kind: HirRangeKind::Exclusive, .. } = &source.kind
                && extract_const_zero(start)
            {
                let mut bound = ranged_int_upper_bound(types, end.ty);
                collect_row_var_tensor_bounds_in_block(inner_body, *row_id, types, &mut bound);
                if let Some(ext) = bound
                    && ext > 0
                {
                    facts.row_var_extents.insert(*row_id, ext);
                }
            }
            seed_dynamic_row_var_extents_in_block(inner_body, types, facts);
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            seed_dynamic_row_var_extents_in_expr(lhs, types, facts);
            seed_dynamic_row_var_extents_in_expr(rhs, types, facts);
        }
        HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Widen { operand: inner, .. }
        | HirExpressionKind::Ascribe { source: inner, .. }
        | HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Conversion { source: inner, .. } => {
            seed_dynamic_row_var_extents_in_expr(inner, types, facts);
        }
        HirExpressionKind::Block(block) => seed_dynamic_row_var_extents_in_block(block, types, facts),
        HirExpressionKind::If { cond, then_block, else_block, .. } => {
            seed_dynamic_row_var_extents_in_expr(cond, types, facts);
            seed_dynamic_row_var_extents_in_block(then_block, types, facts);
            if let Some(eb) = else_block {
                seed_dynamic_row_var_extents_in_block(eb, types, facts);
            }
        }
        _ => {}
    }
}

pub(in crate::lower) fn infer_dynamic_max_rows(
    plan: &RowFactorPlan,
    safety: &SpaceSafetyReport,
    facts: &SafetyInputFacts,
    types: &TypeTable,
    dyn_expr: &HirExpression,
) -> Option<u64> {
    let mut max_rows = ranged_int_upper_bound(types, dyn_expr.ty);
    if let Some(&seeded_extent) = facts.row_var_extents.get(&plan.row_var) {
        max_rows = Some(max_rows.map_or(seeded_extent, |prev| prev.min(seeded_extent)));
    }
    let mut apply_read = |read: &RowTensorRead| -> bool {
        let Some(InputStability::ProvenReadOnlyContainer { extents }) = safety.captured_inputs.get(&read.tensor_def_id)
        else {
            return false;
        };
        let Some(&ext) = extents.get(read.row_dim) else {
            return false;
        };
        max_rows = Some(max_rows.map_or(ext, |prev| prev.min(ext)));
        true
    };

    for res in &plan.residuals {
        if let Some(RowWeightTerm::RowRead(read)) = &res.weight
            && !apply_read(read)
        {
            return None;
        }
        for atom in &res.constant_atoms {
            if let RowAtomSource::RowOnlyRead(read) = &atom.source
                && !apply_read(read)
            {
                return None;
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if let RowAtomSource::AxisRead(read) = &atom.source
                    && !apply_read(read)
                {
                    return None;
                }
            }
        }
    }
    max_rows
}

fn collect_plan_reads_for_tensor(plan: &RowFactorPlan, tensor_def_id: DefId) -> Vec<&RowTensorRead> {
    let mut reads = Vec::new();
    for res in &plan.residuals {
        if let Some(RowWeightTerm::RowRead(read)) = &res.weight
            && read.tensor_def_id == tensor_def_id
        {
            reads.push(read);
        }
        for atom in &res.constant_atoms {
            if let RowAtomSource::RowOnlyRead(read) = &atom.source
                && read.tensor_def_id == tensor_def_id
            {
                reads.push(read);
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if let RowAtomSource::AxisRead(read) = &atom.source
                    && read.tensor_def_id == tensor_def_id
                {
                    reads.push(read);
                }
            }
        }
    }
    reads
}

fn preflight_elements_per_row(
    plan: &RowFactorPlan,
    extents: &[u64],
    guard: Option<&DynamicPreflightGuard>,
) -> Result<(bool, u64), HostPlanDeclineReason> {
    let Some(guard) = guard else {
        return Ok((false, 0));
    };
    if guard.input_guards.is_empty() {
        return Ok((false, 0));
    }
    let mut total = 0u64;
    for input in &guard.input_guards {
        let reads = collect_plan_reads_for_tensor(plan, input.tensor_def_id);
        let mut patterns: Vec<(usize, Option<(usize, usize, RowAxisIndexMode)>)> = Vec::new();
        for read in &reads {
            let pat = (read.row_dim, read.axis_slot.map(|s| (s.dim, s.axis_index, s.mode)));
            if !patterns.contains(&pat) {
                patterns.push(pat);
            }
        }
        if patterns.is_empty() {
            total = add_u64(total, 1)?;
            continue;
        }
        for (_, slot) in patterns {
            let elems = match slot {
                None => 1,
                Some((_, axis_index, _)) => extents
                    .get(axis_index)
                    .copied()
                    .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?,
            };
            total = add_u64(total, elems)?;
        }
    }
    Ok((true, total))
}

pub(in crate::lower) fn build_row_sum_work_source(
    plan: &RowFactorPlan,
    descriptor: &SpaceLoweringDescriptor,
    proof: &IntegerRangeProof,
    dynamic: bool,
) -> Result<(bool, HostWorkSource), HostPlanDeclineReason> {
    let extents = descriptor.extents();
    let row_extent = if dynamic {
        None
    } else {
        match plan.row_extent {
            RowExtentSpec::Static(n) => Some(n),
            RowExtentSpec::Dynamic { .. } => None,
        }
    };

    let mut axis_reads_per_row = 0u64;
    let mut row_only_reads_per_row = 0u64;
    let mut weight_reads_per_row = 0u64;
    for res in &plan.residuals {
        if matches!(res.weight, Some(RowWeightTerm::RowRead(_))) {
            weight_reads_per_row = add_u64(weight_reads_per_row, 1)?;
        }
        for atom in &res.constant_atoms {
            if matches!(atom.source, RowAtomSource::RowOnlyRead(_)) {
                row_only_reads_per_row = add_u64(row_only_reads_per_row, 1)?;
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if matches!(atom.source, RowAtomSource::AxisRead(_)) {
                    axis_reads_per_row = add_u64(axis_reads_per_row, 1)?;
                }
            }
        }
    }

    let mut unary_cells = 0u64;
    for &axis_index in &plan.present_unary_axes {
        let ext = extents
            .get(axis_index)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        unary_cells = add_u64(unary_cells, ext)?;
    }

    let mut pair_cells = 0u64;
    for &(left, right) in &plan.present_pairs {
        let le = extents
            .get(left)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        let re = extents
            .get(right)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        pair_cells = add_u64(pair_cells, mul_u64(le, re)?)?;
    }

    let (has_preflight, preflight_elems) = preflight_elements_per_row(plan, extents, proof.preflight.as_ref())?;
    let residual_count = u64::try_from(plan.residuals.len()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;
    let present_unary =
        u64::try_from(plan.present_unary_axes.len()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;
    let present_pairs = u64::try_from(plan.present_pairs.len()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;

    Ok((
        has_preflight,
        HostWorkSource::RowSum {
            row_extent,
            residual_count,
            axis_reads_per_row,
            row_only_reads_per_row,
            weight_reads_per_row,
            present_unary,
            present_pairs,
            unary_cells,
            pair_cells,
            preflight_elements_per_row: preflight_elems,
        },
    ))
}

pub(in crate::lower) fn build_scalar_work_source(
    normalized: &NormalizedQuadratic,
    descriptor: &SpaceLoweringDescriptor,
) -> Result<HostWorkSource, HostPlanDeclineReason> {
    let extents = descriptor.extents();
    let mut unary_cells = 0u64;
    for &axis_index in normalized.unary.keys() {
        let ext = extents
            .get(axis_index)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        unary_cells = add_u64(unary_cells, ext)?;
    }

    let mut pair_cells = 0u64;
    for &(left, right) in normalized.pairs.keys() {
        let le = extents
            .get(left)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        let re = extents
            .get(right)
            .copied()
            .ok_or(HostPlanDeclineReason::LoweringPreconditionFailed)?;
        pair_cells = add_u64(pair_cells, mul_u64(le, re)?)?;
    }

    let present_unary = u64::try_from(normalized.unary.len()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;
    let present_pairs = u64::try_from(normalized.pairs.len()).map_err(|_| HostPlanDeclineReason::CostOverflow)?;
    let expanded_squares =
        u64::try_from(normalized.expanded_squares).map_err(|_| HostPlanDeclineReason::CostOverflow)?;

    Ok(HostWorkSource::Scalar { present_unary, present_pairs, unary_cells, pair_cells, expanded_squares })
}

impl FunctionBuilder<'_> {
    fn push_space_opt_decline(
        &mut self,
        reduction_expr_id: HirId,
        reason: HostPlanDeclineReason,
        peak_scratch: Option<PeakScratchEstimate>,
        work_estimate: Option<HostWorkEstimate>,
        min_crossover_rows: Option<u64>,
    ) {
        self.space_opt_decisions.push(HostSpaceOptDecisionRecord {
            reduction_expr_id,
            selection: HostSpaceOptSelection::Direct { reason },
            peak_scratch,
            work_estimate,
            bounded_estimate: None,
            min_crossover_rows,
        });
    }

    fn try_commit_staged_space_opt<T>(&mut self, emit: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let mut staged = self.reduction_snapshot();
        staged.divergence_mark = None;
        let queues = self.context.tensor_edges.clone();
        staged.context.tensor_edges.pending_limes = Default::default();
        staged.context.tensor_edges.pending_sort_directions = Default::default();
        staged.context.tensor_edges.pending_tensor_policies = Default::default();
        let error_count = self.errors.len();

        let result = emit(&mut staged)?;
        if staged.errors.len() != error_count || !staged.current_is_open() {
            return None;
        }

        let staged_queues = staged.context.tensor_edges.clone();
        let (
            Ok(mut limes),
            Ok(mut sorts),
            Ok(mut policies),
            Ok(mut new_limes),
            Ok(mut new_sorts),
            Ok(mut new_policies),
        ) = (
            queues.pending_limes.lock(),
            queues.pending_sort_directions.lock(),
            queues.pending_tensor_policies.lock(),
            staged_queues.pending_limes.lock(),
            staged_queues.pending_sort_directions.lock(),
            staged_queues.pending_tensor_policies.lock(),
        )
        else {
            return None;
        };
        limes.extend(new_limes.drain(..));
        sorts.extend(new_sorts.drain(..));
        policies.extend(new_policies.drain(..));
        staged.context.tensor_edges = queues.clone();
        *self = staged;
        Some(result)
    }

    /// Record a `DeviceTarget` decline without emitting MIR.
    pub(in crate::lower) fn record_space_opt_device_target(&mut self, reduction: ReductionExpr<'_>) {
        self.push_space_opt_decline(reduction.expr.id, HostPlanDeclineReason::DeviceTarget, None, None, None);
    }

    /// Plan and optionally lower a host space extremum reduction via prepared factor tables.
    ///
    /// Returns `None` with zero MIR statements, blocks, locals, temps, or errors emitted whenever
    /// any eligibility, safety, range, scratch-budget, or cost-crossover check declines so
    /// [`FunctionBuilder::lower_reduction_expr_staged`] executes ordinary direct lowering untouched.
    pub(in crate::lower) fn try_lower_planned_host_space_extremum(
        &mut self,
        reduction: ReductionExpr<'_>,
    ) -> Option<MirOperand> {
        let reduction_expr_id = reduction.expr.id;
        if self.is_device_lowering() {
            self.record_space_opt_device_target(reduction);
            return None;
        }

        let candidate = match self.discover_space_extremum_candidate(reduction) {
            Ok(cand) => cand,
            Err(decline) => {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::CandidateDeclined(decline),
                    None,
                    None,
                    None,
                );
                return None;
            }
        };

        if reduction.filter.is_some()
            || reduction
                .identity
                .is_some_and(|id| !is_pure_identity_expr_with_types(self.types, id))
        {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::FilterOrEffectfulIdentity,
                None,
                None,
                None,
            );
            return None;
        }

        let descriptor = match SpaceLoweringDescriptor::from_space_def(candidate.space_def_id, self.types) {
            Some(Ok(desc)) => desc,
            _ => {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::CandidateDeclined(SpaceExtremumDecline::UnresolvedConcreteDomain),
                    None,
                    None,
                    None,
                );
                return None;
            }
        };
        if descriptor.is_empty() || descriptor.is_constantly_false {
            self.push_space_opt_decline(reduction_expr_id, HostPlanDeclineReason::EmptyDomain, None, None, None);
            return None;
        }

        let Ok(deps) = self.analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
        else {
            self.push_space_opt_decline(reduction_expr_id, HostPlanDeclineReason::NotFactorizable, None, None, None);
            return None;
        };

        let mut facts = SafetyInputFacts::default();
        for (&def_id, binding) in &self.bindings {
            if self
                .storage
                .locals
                .iter()
                .any(|decl| decl.id == binding.local && decl.mutable)
            {
                facts.mutable_defs.insert(def_id);
            }
        }
        if let Some(body) = reduction.body {
            seed_dynamic_row_var_extents_in_block(body, self.types, &mut facts);
        }

        let safety = self.analyze_space_extremum_safety(&candidate, reduction, &deps, &facts);
        if safety.domain_empty || safety.admitted_member_count == Some(0) {
            self.push_space_opt_decline(reduction_expr_id, HostPlanDeclineReason::EmptyDomain, None, None, None);
            return None;
        }
        if !safety.can_speculate_unconditionally() {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::SafetyNotSpeculatable,
                None,
                None,
                None,
            );
            return None;
        }

        if matches!(candidate.arithmetic_policy.term_policy, NumericArithmeticPolicy::Float { .. }) {
            return self.try_lower_planned_host_float_space_extremum(reduction, &candidate, &descriptor, &safety);
        }

        let planned = if let Ok(normalized) =
            self.normalize_space_extremum_quadratic(&candidate, reduction, &safety, NormalizeBudget::default())
        {
            let Ok(proof) = prove_normalized_quadratic_ranges(
                &candidate,
                &descriptor,
                &safety,
                &normalized,
                ExecutionTargetContract::HostExact,
            ) else {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::RangeProofDeclined,
                    None,
                    None,
                    None,
                );
                return None;
            };
            PlannedFoldSource::Scalar { normalized, proof }
        } else if let Ok(plan) =
            self.extract_space_extremum_row_factors(&candidate, reduction, &safety, NormalizeBudget::default())
        {
            match plan.row_extent {
                RowExtentSpec::Static(row_extent) => {
                    let Some(proof) = prove_row_plan_for_host_with_extent(&candidate, &plan, &safety, row_extent)
                    else {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::RangeProofDeclined,
                            None,
                            None,
                            None,
                        );
                        return None;
                    };
                    PlannedFoldSource::RowSum { plan, proof, dynamic_expr: None, max_rows: None }
                }
                RowExtentSpec::Dynamic { source_expr_id } => {
                    let Some(body) = reduction.body else {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::UnknownDynamicCost,
                            None,
                            None,
                            None,
                        );
                        return None;
                    };
                    let Some(dyn_expr) = find_expr_in_block(body, source_expr_id) else {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::UnknownDynamicCost,
                            None,
                            None,
                            None,
                        );
                        return None;
                    };
                    let mut forbidden = FxHashSet::default();
                    forbidden.insert(candidate.binders.point_binding);
                    forbidden.insert(plan.row_var);
                    for coord_id in candidate.binders.coordinate_bindings.iter().flatten() {
                        forbidden.insert(*coord_id);
                    }
                    for axis_bind in &candidate.binders.destructured_axes {
                        forbidden.insert(axis_bind.local_def_id);
                    }
                    collect_body_local_defs(body, &mut forbidden);
                    if expr_references_any_def(dyn_expr, &forbidden)
                        || self
                            .validate_dynamic_row_extent_expr(dyn_expr, source_expr_id)
                            .is_err()
                    {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::UnknownDynamicCost,
                            None,
                            None,
                            None,
                        );
                        return None;
                    }
                    let Some(max_rows) = infer_dynamic_max_rows(&plan, &safety, &facts, self.types, dyn_expr) else {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::UnknownDynamicCost,
                            None,
                            None,
                            None,
                        );
                        return None;
                    };
                    let Some(proof) = prove_row_plan_for_host_with_extent(&candidate, &plan, &safety, max_rows) else {
                        self.push_space_opt_decline(
                            reduction_expr_id,
                            HostPlanDeclineReason::RangeProofDeclined,
                            None,
                            None,
                            None,
                        );
                        return None;
                    };
                    PlannedFoldSource::RowSum { plan, proof, dynamic_expr: Some(dyn_expr), max_rows: Some(max_rows) }
                }
            }
        } else {
            self.push_space_opt_decline(reduction_expr_id, HostPlanDeclineReason::NotFactorizable, None, None, None);
            return None;
        };

        let (present_unary_axes, present_pairs, proof_ref) = match &planned {
            PlannedFoldSource::Scalar { normalized, proof } => {
                (normalized.present_unary_axes(), normalized.present_pairs(), proof)
            }
            PlannedFoldSource::RowSum { plan, proof, .. } => {
                (plan.present_unary_axes.clone(), plan.present_pairs.clone(), proof)
            }
        };

        let (layout, peak_scratch) = match plan_host_factor_layout(
            descriptor.extents(),
            &present_unary_axes,
            &present_pairs,
            proof_ref.table_cell_width,
            self.space_opt_plan_config,
        ) {
            Ok(pair) => pair,
            Err(reason) => {
                self.push_space_opt_decline(reduction_expr_id, reason, None, None, None);
                return None;
            }
        };

        let Ok(capacity) = u64::try_from(descriptor.capacity()) else {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::CostOverflow,
                Some(peak_scratch),
                None,
                None,
            );
            return None;
        };
        let admitted_member_count = safety
            .admitted_member_count
            .map(|c| u64::try_from(c).unwrap_or(capacity));

        let is_scalar = matches!(&planned, PlannedFoldSource::Scalar { .. });
        let (has_runtime_preflight, work_source, dynamic_max_rows) = match &planned {
            PlannedFoldSource::Scalar { normalized, .. } => match build_scalar_work_source(normalized, &descriptor) {
                Ok(ws) => (false, ws, None),
                Err(reason) => {
                    self.push_space_opt_decline(reduction_expr_id, reason, Some(peak_scratch), None, None);
                    return None;
                }
            },
            PlannedFoldSource::RowSum { plan, proof, max_rows, .. } => {
                match build_row_sum_work_source(plan, &descriptor, proof, max_rows.is_some()) {
                    Ok((has_pre, ws)) => (has_pre, ws, *max_rows),
                    Err(reason) => {
                        self.push_space_opt_decline(reduction_expr_id, reason, Some(peak_scratch), None, None);
                        return None;
                    }
                }
            }
        };

        let work_input = HostWorkInput {
            capacity,
            admitted_member_count,
            source: work_source,
            logical_cell_count: peak_scratch.logical_cell_count,
            cell_width: proof_ref.table_cell_width,
            accumulator_width: proof_ref.accumulator_width,
            has_runtime_preflight,
        };

        let (work_estimate, min_crossover_rows) = if let Some(max_r) = dynamic_max_rows {
            let min_r = match compute_min_crossover_rows(&work_input, max_r) {
                Ok(r) => r,
                Err(reason) => {
                    self.push_space_opt_decline(reduction_expr_id, reason, Some(peak_scratch), None, None);
                    return None;
                }
            };
            if i64::try_from(min_r).is_err() {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::CostOverflow,
                    Some(peak_scratch),
                    None,
                    None,
                );
                return None;
            }
            let mut est_input = work_input;
            if let HostWorkSource::RowSum { row_extent, .. } = &mut est_input.source {
                *row_extent = Some(min_r);
            }
            let est = match estimate_host_work(&est_input) {
                Ok(e) => e,
                Err(reason) => {
                    self.push_space_opt_decline(reduction_expr_id, reason, Some(peak_scratch), None, None);
                    return None;
                }
            };
            (est, Some(min_r))
        } else {
            let est = match estimate_host_work(&work_input) {
                Ok(e) => e,
                Err(reason) => {
                    self.push_space_opt_decline(reduction_expr_id, reason, Some(peak_scratch), None, None);
                    return None;
                }
            };
            if !is_scalar && !est.economic {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::Uneconomic {
                        direct_work: est.direct_work,
                        factored_work: est.factored_work,
                    },
                    Some(peak_scratch),
                    Some(est),
                    None,
                );
                return None;
            }
            (est, None)
        };

        let guarded_full_ranges = match &planned {
            PlannedFoldSource::RowSum { plan, proof, .. } if proof.preflight.is_some() => {
                compute_guarded_row_sum_full_ranges(plan, proof)
            }
            _ => None,
        };

        let bounded_estimate = estimate_and_select_bounded_split(
            &descriptor,
            &layout,
            proof_ref,
            guarded_full_ranges.as_ref(),
            &safety,
            candidate.op.direction(),
            &work_estimate,
            self.space_opt_plan_config,
        );

        let can_try_factored = min_crossover_rows.is_some() || work_estimate.economic;
        if bounded_estimate.is_none() && !can_try_factored {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::Uneconomic {
                    direct_work: work_estimate.direct_work,
                    factored_work: work_estimate.factored_work,
                },
                Some(peak_scratch),
                Some(work_estimate),
                min_crossover_rows,
            );
            return None;
        }

        if !self.can_emit_stream_fold_static(reduction, &candidate, &descriptor, proof_ref) {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::LoweringPreconditionFailed,
                Some(peak_scratch),
                Some(work_estimate),
                min_crossover_rows,
            );
            return None;
        }

        let source = match &planned {
            PlannedFoldSource::Scalar { normalized, .. } => HostFactorSource::Scalar(normalized),
            PlannedFoldSource::RowSum { plan, dynamic_expr, .. } => {
                HostFactorSource::RowSum { plan, dynamic_row_extent_expr: *dynamic_expr }
            }
        };
        let prep_request = HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source,
            proof: proof_ref,
            max_scratch_bytes: self.space_opt_plan_config.max_scratch_bytes,
            span: reduction.expr.span,
        };

        if self
            .validate_host_prep_request_with_crossover(&prep_request, min_crossover_rows)
            .is_err()
        {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::LoweringPreconditionFailed,
                Some(peak_scratch),
                Some(work_estimate),
                min_crossover_rows,
            );
            return None;
        }

        let has_runtime_guard = has_runtime_preflight || min_crossover_rows.is_some();
        if let Some(bounded_est) = bounded_estimate {
            let counters = self
                .space_opt_plan_config
                .bounded_counters
                .unwrap_or_default();
            let max_scratch_bytes = self.space_opt_plan_config.max_scratch_bytes;
            let bounded_operand = self.try_commit_staged_space_opt(|staged| {
                let tables = staged
                    .emit_prepare_host_factor_tables_with_crossover(&prep_request, min_crossover_rows)
                    .ok()?;
                let bounded_res = staged
                    .emit_host_bounded_branch(HostBoundedFoldRequest {
                        reduction,
                        candidate: &candidate,
                        descriptor: &descriptor,
                        tables: &tables,
                        proof: proof_ref,
                        safety: &safety,
                        guarded_full_ranges: guarded_full_ranges.as_ref(),
                        split_depth: bounded_est.split_depth,
                        max_scratch_bytes,
                        prefix_order: HostPrefixOrder::Forward,
                        seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 64 },
                        pilot_prefixes: bounded_est.pilot_prefixes,
                        counters,
                    })
                    .ok()?;
                Some(bounded_res.operand)
            });
            if let Some(operand) = bounded_operand {
                self.space_opt_decisions.push(HostSpaceOptDecisionRecord {
                    reduction_expr_id,
                    selection: HostSpaceOptSelection::Bounded {
                        split_depth: bounded_est.split_depth,
                        has_runtime_guard,
                        pilot_prefixes: bounded_est.pilot_prefixes,
                    },
                    peak_scratch: Some(peak_scratch),
                    work_estimate: Some(work_estimate),
                    bounded_estimate: Some(bounded_est),
                    min_crossover_rows,
                });
                return Some(operand);
            }
            if !can_try_factored {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::LoweringPreconditionFailed,
                    Some(peak_scratch),
                    Some(work_estimate),
                    min_crossover_rows,
                );
                return None;
            }
        }

        let factored_result = self.try_commit_staged_space_opt(|staged| {
            let tables = staged
                .emit_prepare_host_factor_tables_with_crossover(&prep_request, min_crossover_rows)
                .ok()?;
            staged.emit_factored_branch(reduction, &candidate, &descriptor, &tables, None)
        });
        let Some(result) = factored_result else {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::LoweringPreconditionFailed,
                Some(peak_scratch),
                Some(work_estimate),
                min_crossover_rows,
            );
            return None;
        };

        self.space_opt_decisions.push(HostSpaceOptDecisionRecord {
            reduction_expr_id,
            selection: HostSpaceOptSelection::Factored { has_runtime_guard },
            peak_scratch: Some(peak_scratch),
            work_estimate: Some(work_estimate),
            bounded_estimate: None,
            min_crossover_rows,
        });
        Some(result.operand)
    }

    fn try_lower_planned_host_float_space_extremum(
        &mut self,
        reduction: ReductionExpr<'_>,
        candidate: &SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        safety: &SpaceSafetyReport,
    ) -> Option<MirOperand> {
        let reduction_expr_id = reduction.expr.id;
        let plan = match plan_host_float_space_extremum(
            self,
            candidate,
            reduction,
            descriptor,
            safety,
            FloatDeterminismMode::Bounded,
            self.space_opt_plan_config,
        ) {
            Ok(plan) => plan,
            Err(decline) => {
                self.push_space_opt_decline(
                    reduction_expr_id,
                    HostPlanDeclineReason::FloatDeclined(decline),
                    None,
                    None,
                    None,
                );
                return None;
            }
        };

        let refined = self.try_commit_staged_space_opt(|staged| {
            let mode = plan.refinement_mode();
            staged
                .emit_host_float_refined_fold(HostFloatRefinedFoldRequest {
                    reduction,
                    candidate,
                    descriptor,
                    safety,
                    mode,
                    prefix_order: HostPrefixOrder::Forward,
                    seed_mode: FloatRefinementSeedMode::FirstFeasible { max_probes: 64 },
                    counters: FloatRefinementMirCounters::default(),
                })
                .ok()
        });
        let Some(refined) = refined else {
            self.push_space_opt_decline(
                reduction_expr_id,
                HostPlanDeclineReason::FloatDeclined(FloatHostPlanDecline::LoweringFailed),
                Some(plan.peak_scratch),
                None,
                None,
            );
            return None;
        };

        self.space_opt_decisions.push(HostSpaceOptDecisionRecord {
            reduction_expr_id,
            selection: HostSpaceOptSelection::FloatRefined {
                split_depth: plan.split_depth,
                screened: plan.screen.is_some(),
                screen_scale_exp: plan.screen.as_ref().map(|s| s.scale.scale_exp()),
            },
            peak_scratch: Some(plan.peak_scratch),
            work_estimate: None,
            bounded_estimate: None,
            min_crossover_rows: None,
        });
        Some(refined.operand)
    }

    pub(in crate::lower) fn validate_dynamic_row_extent_readonly(
        &self,
        expr: &HirExpression,
        source_expr_id: HirId,
    ) -> bool {
        self.validate_dynamic_row_extent_expr(expr, source_expr_id)
            .is_ok()
    }

    pub(in crate::lower) fn can_emit_stream_fold_static_readonly(
        &self,
        reduction: ReductionExpr<'_>,
        candidate: &super::candidate::SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        proof: &IntegerRangeProof,
    ) -> bool {
        self.can_emit_stream_fold_static(reduction, candidate, descriptor, proof)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn validate_host_prep_scalar_readonly(
        &self,
        candidate: &super::candidate::SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        normalized: &NormalizedQuadratic,
        proof: &IntegerRangeProof,
        max_scratch_bytes: u64,
        span: radix_lexer::Span,
        min_crossover_rows: Option<u64>,
    ) -> bool {
        let req = HostFactorPrepRequest {
            candidate,
            descriptor,
            source: HostFactorSource::Scalar(normalized),
            proof,
            max_scratch_bytes,
            span,
        };
        self.validate_host_prep_request_with_crossover(&req, min_crossover_rows)
            .is_ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn validate_host_prep_row_sum_readonly(
        &self,
        candidate: &super::candidate::SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        plan: &RowFactorPlan,
        dynamic_row_extent_expr: Option<&HirExpression>,
        proof: &IntegerRangeProof,
        max_scratch_bytes: u64,
        span: radix_lexer::Span,
        min_crossover_rows: Option<u64>,
    ) -> bool {
        let req = HostFactorPrepRequest {
            candidate,
            descriptor,
            source: HostFactorSource::RowSum { plan, dynamic_row_extent_expr },
            proof,
            max_scratch_bytes,
            span,
        };
        self.validate_host_prep_request_with_crossover(&req, min_crossover_rows)
            .is_ok()
    }
}

pub(in crate::lower) fn prove_row_plan_for_host_with_extent_readonly(
    candidate: &super::candidate::SpaceExtremumCandidate,
    plan: &RowFactorPlan,
    safety: &SpaceSafetyReport,
    row_extent: u64,
) -> Option<IntegerRangeProof> {
    prove_row_plan_for_host_with_extent(candidate, plan, safety, row_extent)
}

pub(in crate::lower) fn compute_guarded_row_sum_full_ranges_readonly(
    plan: &RowFactorPlan,
    proof: &IntegerRangeProof,
) -> Option<super::range_proof::FactorIntermediateRanges> {
    compute_guarded_row_sum_full_ranges(plan, proof)
}
