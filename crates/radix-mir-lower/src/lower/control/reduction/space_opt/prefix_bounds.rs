//! Conservative directional prefix bounds derived from unary and pair factor tables.
//!
//! Computes pure, explicitly checkable lower/upper bounds for every legal completion of a
//! contiguous declaration-order prefix `0..split_depth` without assuming pairwise minimizers are
//! mutually consistent and without emitting any MIR.

use super::candidate::ExtremumDirection;
use super::layout::{FactorIndexError, FactorTableLayout};
use super::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
};
use super::safety::{ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use super::seed::IncumbentState;
use crate::lower::space::SpaceLoweringDescriptor;
use std::collections::BTreeMap;

/// Static worst-case intermediate interval summary for a prefix-bound recipe.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBoundRangeSummary {
    pub fixed_cost_range: ExactIntRange,
    pub free_axis_contrib_ranges: BTreeMap<usize, ExactIntRange>,
    pub total_bound_range: ExactIntRange,
    pub overall_intermediate_hull: ExactIntRange,
}

/// Precomputed directional row extrema `min_y V_{i,j}(x, y)` or `max_y V_{i,j}(x, y)` for one
/// present free-free pair `(left_axis, right_axis)` with `split_depth <= left_axis < right_axis`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairRowExtrema {
    pub left_axis: usize,
    pub right_axis: usize,
    pub left_extent: u64,
    pub right_extent: u64,
    pub direction: ExtremumDirection,
    pub row_extrema: Vec<i128>,
}

/// Structured breakdown of a conservative prefix bound evaluation.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBoundBreakdown {
    pub direction: ExtremumDirection,
    pub split_depth: usize,
    pub fixed_cost: i128,
    pub free_axis_bounds: Vec<(usize, i128)>,
    pub total_bound: i128,
}

/// Result of evaluating a prefix bound for a concrete prefix `0..split_depth`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixBoundEvaluation {
    Bounded(PrefixBoundBreakdown),
    EmptySuffix,
}

/// Structured decline when conservative prefix bounding cannot be proven or evaluated safely.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixBoundDecline {
    InvalidSplitDepth {
        split_depth: usize,
        rank: usize,
    },
    ExtentMismatch {
        layout_extents: Vec<u64>,
        descriptor_extents: Vec<u64>,
    },
    InvalidLayoutSlice(&'static str),
    CellSizeTooSmall {
        cell_size_bytes: u64,
        required_bytes: u64,
    },
    CellCountMismatch {
        actual_cells: u64,
        expected_cells: u64,
    },
    CellValueOutOfRange {
        cell_index: u64,
        value: i128,
        expected_width: ProvenIntWidth,
    },
    InvalidPrefixLength {
        expected: usize,
        actual: usize,
    },
    MaskedReadRequiresGuard,
    SafetyNotAdmitted(SafetyDeclineReason),
    DynamicPreflightNotSupported,
    UnprovenOriginalStoreEquivalence,
    TargetWidthNotAuthorized {
        target: ExecutionTargetContract,
        width: ProvenIntWidth,
    },
    IncompatibleWidths {
        table_cell_width: ProvenIntWidth,
        accumulator_width: ProvenIntWidth,
    },
    InvalidProofRange,
    FactorProofLayoutMismatch,
    MissingRowExtrema {
        left_axis: usize,
        right_axis: usize,
    },
    DirectionMismatch,
    AccumulatorRangeExceeded {
        accumulator_width: ProvenIntWidth,
        required_range: Option<ExactIntRange>,
    },
    AccumulatorOverflow,
    IndexError(FactorIndexError),
}

impl From<FactorIndexError> for PrefixBoundDecline {
    fn from(value: FactorIndexError) -> Self {
        Self::IndexError(value)
    }
}

/// Validated prefix-bound plan/recipe prior to binding concrete factor-table cells.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBoundPlan {
    pub authorized_target: ExecutionTargetContract,
    pub layout: FactorTableLayout,
    pub split_depth: usize,
    pub direction: ExtremumDirection,
    pub table_cell_width: ProvenIntWidth,
    pub accumulator_width: ProvenIntWidth,
    pub present_free_free_pairs: Vec<(usize, usize)>,
    pub has_empty_suffix: bool,
    pub range_summary: PrefixBoundRangeSummary,
    row_extrema_cells: u64,
}

/// Alias matching downstream recipe terminology.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub type PrefixBoundRecipe = PrefixBoundPlan;

/// Prepared prefix-bound evaluator holding validated factor cells and precomputed free-free row
/// extrema for a fixed `(split_depth, direction)`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBoundTable {
    pub plan: PrefixBoundPlan,
    cells: Vec<i128>,
    pair_row_extrema: BTreeMap<(usize, usize), PairRowExtrema>,
}

fn validate_safety_for_superset_bounds(
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
) -> Result<(), PrefixBoundDecline> {
    if descriptor.requires_membership_guard() {
        return if safety.can_speculate_unconditionally() {
            Ok(())
        } else {
            Err(PrefixBoundDecline::MaskedReadRequiresGuard)
        };
    }
    match &safety.legality {
        ReuseLegality::SpeculatableUnconditionally => {
            if !safety.domain_empty || descriptor.is_empty() {
                Ok(())
            } else {
                Err(PrefixBoundDecline::SafetyNotAdmitted(
                    SafetyDeclineReason::UnsupportedExpression,
                ))
            }
        }
        ReuseLegality::GuardedByMaskOnly { guarded_exprs } if guarded_exprs.is_empty() && descriptor.is_empty() => {
            Ok(())
        }
        ReuseLegality::GuardedByMaskOnly { .. } => Err(PrefixBoundDecline::MaskedReadRequiresGuard),
        ReuseLegality::Declined { reason, .. } => Err(PrefixBoundDecline::SafetyNotAdmitted(reason.clone())),
    }
}

fn check_slice_span(offset: u64, len: u64, logical_cells: u64, msg: &'static str) -> Result<(), PrefixBoundDecline> {
    let end = offset
        .checked_add(len)
        .ok_or(PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
    if end > logical_cells {
        Err(PrefixBoundDecline::InvalidLayoutSlice(msg))
    } else {
        Ok(())
    }
}

fn validate_layout_against_descriptor(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
) -> Result<(), PrefixBoundDecline> {
    if layout.extents != descriptor.extents() {
        return Err(PrefixBoundDecline::ExtentMismatch {
            layout_extents: layout.extents.clone(),
            descriptor_extents: descriptor.extents().to_vec(),
        });
    }
    if layout.constant.len_cells != 1 {
        return Err(PrefixBoundDecline::InvalidLayoutSlice("constant slice must contain 1 cell"));
    }
    check_slice_span(
        layout.constant.offset_cells,
        1,
        layout.logical_cell_count,
        "constant slice out of bounds",
    )?;
    let rank = layout.extents.len();
    for (&axis, slice) in &layout.unary {
        if axis >= rank
            || slice.axis_index != axis
            || slice.extent != layout.extents[axis]
            || slice.slice.len_cells != slice.extent
        {
            return Err(PrefixBoundDecline::InvalidLayoutSlice("unary slice metadata mismatch"));
        }
        check_slice_span(
            slice.slice.offset_cells,
            slice.slice.len_cells,
            layout.logical_cell_count,
            "unary bounds",
        )?;
    }
    for (&(left, right), slice) in &layout.pairs {
        let expected_cells = slice
            .left_extent
            .checked_mul(slice.right_extent)
            .ok_or(PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
        if left >= right
            || right >= rank
            || slice.left_axis != left
            || slice.right_axis != right
            || slice.left_extent != layout.extents[left]
            || slice.right_extent != layout.extents[right]
            || slice.slice.len_cells != expected_cells
        {
            return Err(PrefixBoundDecline::InvalidLayoutSlice("pair slice metadata mismatch"));
        }
        check_slice_span(
            slice.slice.offset_cells,
            slice.slice.len_cells,
            layout.logical_cell_count,
            "pair bounds",
        )?;
    }
    Ok(())
}

fn width_allowed_for_target(target: ExecutionTargetContract, width: ProvenIntWidth) -> bool {
    match target {
        ExecutionTargetContract::HostExact => matches!(width, ProvenIntWidth::I64 | ProvenIntWidth::I128),
        ExecutionTargetContract::DeviceFinite { max_accumulator_bits } => {
            width != ProvenIntWidth::I128 && width.bits() <= max_accumulator_bits
        }
    }
}

fn validate_proof_common(
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    ranges: &FactorIntermediateRanges,
) -> Result<(), PrefixBoundDecline> {
    if !proof.original_store_proven_equivalent {
        return Err(PrefixBoundDecline::UnprovenOriginalStoreEquivalence);
    }
    if !width_allowed_for_target(proof.authorized_target, proof.table_cell_width) {
        return Err(PrefixBoundDecline::TargetWidthNotAuthorized {
            target: proof.authorized_target,
            width: proof.table_cell_width,
        });
    }
    if !width_allowed_for_target(proof.authorized_target, proof.accumulator_width) {
        return Err(PrefixBoundDecline::TargetWidthNotAuthorized {
            target: proof.authorized_target,
            width: proof.accumulator_width,
        });
    }
    if proof.table_cell_width > proof.accumulator_width {
        return Err(PrefixBoundDecline::IncompatibleWidths {
            table_cell_width: proof.table_cell_width,
            accumulator_width: proof.accumulator_width,
        });
    }
    let required_bytes = u64::from(proof.table_cell_width.bits() / 8);
    if layout.config.cell_size_bytes < required_bytes {
        return Err(PrefixBoundDecline::CellSizeTooSmall {
            cell_size_bytes: layout.config.cell_size_bytes,
            required_bytes,
        });
    }

    if ranges.constant_range.lo > ranges.constant_range.hi {
        return Err(PrefixBoundDecline::InvalidProofRange);
    }
    let zero = ExactIntRange::singleton(0);
    for (&axis, &range) in &ranges.unary_ranges {
        if range.lo > range.hi {
            return Err(PrefixBoundDecline::InvalidProofRange);
        }
        if !layout.unary.contains_key(&axis) && range != zero {
            return Err(PrefixBoundDecline::FactorProofLayoutMismatch);
        }
    }
    for (&(left, right), &range) in &ranges.pair_ranges {
        if range.lo > range.hi {
            return Err(PrefixBoundDecline::InvalidProofRange);
        }
        if left >= right || (!layout.pairs.contains_key(&(left, right)) && range != zero) {
            return Err(PrefixBoundDecline::FactorProofLayoutMismatch);
        }
    }
    Ok(())
}

fn validate_proof_against_layout(
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
) -> Result<(), PrefixBoundDecline> {
    if proof.preflight.is_some() {
        return Err(PrefixBoundDecline::DynamicPreflightNotSupported);
    }
    validate_proof_common(layout, proof, &proof.ranges)
}

const fn full_cell_range(width: ProvenIntWidth) -> ExactIntRange {
    ExactIntRange { lo: width.min_value(), hi: width.max_value() }
}

fn check_interval_fits(width: ProvenIntWidth, range: ExactIntRange) -> Result<(), PrefixBoundDecline> {
    if width.fits(range) {
        Ok(())
    } else {
        Err(PrefixBoundDecline::AccumulatorRangeExceeded { accumulator_width: width, required_range: Some(range) })
    }
}

fn add_checked_interval(
    acc: ExactIntRange,
    term: ExactIntRange,
    width: ProvenIntWidth,
    hull: &mut ExactIntRange,
) -> Result<ExactIntRange, PrefixBoundDecline> {
    check_interval_fits(width, term)?;
    *hull = ExactIntRange::hull(*hull, term);
    let Some(sum) = acc.checked_add(term) else {
        return Err(PrefixBoundDecline::AccumulatorRangeExceeded { accumulator_width: width, required_range: None });
    };
    check_interval_fits(width, sum)?;
    *hull = ExactIntRange::hull(*hull, sum);
    Ok(sum)
}

fn proven_unary_range(
    layout: &FactorTableLayout,
    ranges: &FactorIntermediateRanges,
    cell_width: ProvenIntWidth,
    axis: usize,
) -> ExactIntRange {
    if !layout.unary.contains_key(&axis) {
        ExactIntRange::singleton(0)
    } else {
        ranges
            .unary_ranges
            .get(&axis)
            .copied()
            .unwrap_or_else(|| full_cell_range(cell_width))
    }
}

fn proven_pair_range(
    layout: &FactorTableLayout,
    ranges: &FactorIntermediateRanges,
    cell_width: ProvenIntWidth,
    left: usize,
    right: usize,
) -> ExactIntRange {
    let key = if left < right { (left, right) } else { (right, left) };
    if !layout.pairs.contains_key(&key) {
        ExactIntRange::singleton(0)
    } else {
        ranges
            .pair_ranges
            .get(&key)
            .copied()
            .unwrap_or_else(|| full_cell_range(cell_width))
    }
}

fn prove_prefix_bound_ranges_with_ranges(
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    ranges: &FactorIntermediateRanges,
    split_depth: usize,
) -> Result<PrefixBoundRangeSummary, PrefixBoundDecline> {
    let rank = layout.extents.len();
    if split_depth > rank {
        return Err(PrefixBoundDecline::InvalidSplitDepth { split_depth, rank });
    }
    let acc_width = proof.accumulator_width;
    let cell_width = proof.table_cell_width;
    let has_empty_suffix = layout.extents[split_depth..]
        .iter()
        .any(|&extent| extent == 0);

    let mut fixed_acc = ranges.constant_range;
    check_interval_fits(acc_width, fixed_acc)?;
    let mut hull = fixed_acc;

    for p in 0..split_depth {
        if layout.unary.contains_key(&p) {
            fixed_acc = add_checked_interval(
                fixed_acc,
                proven_unary_range(layout, ranges, cell_width, p),
                acc_width,
                &mut hull,
            )?;
        }
        for q in (p + 1)..split_depth {
            if layout.pairs.contains_key(&(p, q)) {
                fixed_acc = add_checked_interval(
                    fixed_acc,
                    proven_pair_range(layout, ranges, cell_width, p, q),
                    acc_width,
                    &mut hull,
                )?;
            }
        }
    }

    let mut free_axis_contrib_ranges = BTreeMap::new();
    let mut total_acc = fixed_acc;
    if !has_empty_suffix {
        for i in split_depth..rank {
            let mut contrib_acc = if layout.unary.contains_key(&i) {
                let u_range = proven_unary_range(layout, ranges, cell_width, i);
                check_interval_fits(acc_width, u_range)?;
                hull = ExactIntRange::hull(hull, u_range);
                u_range
            } else {
                let zero = ExactIntRange::singleton(0);
                check_interval_fits(acc_width, zero)?;
                hull = ExactIntRange::hull(hull, zero);
                zero
            };

            for p in 0..split_depth {
                if layout.pairs.contains_key(&(p, i)) {
                    contrib_acc = add_checked_interval(
                        contrib_acc,
                        proven_pair_range(layout, ranges, cell_width, p, i),
                        acc_width,
                        &mut hull,
                    )?;
                }
            }
            for j in (i + 1)..rank {
                if layout.pairs.contains_key(&(i, j)) {
                    // Every row extremum lies within the pair's proven value range.
                    contrib_acc = add_checked_interval(
                        contrib_acc,
                        proven_pair_range(layout, ranges, cell_width, i, j),
                        acc_width,
                        &mut hull,
                    )?;
                }
            }
            free_axis_contrib_ranges.insert(i, contrib_acc);
            total_acc = add_checked_interval(total_acc, contrib_acc, acc_width, &mut hull)?;
        }
    }

    Ok(PrefixBoundRangeSummary {
        fixed_cost_range: fixed_acc,
        free_axis_contrib_ranges,
        total_bound_range: total_acc,
        overall_intermediate_hull: hull,
    })
}

/// Statically prove that every intermediate sum in the conservative prefix-bound recipe fits
/// within `proof.accumulator_width`, including inconsistent independent free-axis choices.
///
/// # Errors
/// Returns [`PrefixBoundDecline`] when `proof` violates target/width/preflight/layout invariants,
/// `split_depth > layout.extents.len()`, or any intermediate interval overflows `i128` or exceeds
/// `proof.accumulator_width`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn prove_prefix_bound_ranges(
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    split_depth: usize,
) -> Result<PrefixBoundRangeSummary, PrefixBoundDecline> {
    validate_proof_against_layout(layout, proof)?;
    prove_prefix_bound_ranges_with_ranges(layout, proof, &proof.ranges, split_depth)
}

fn build_prefix_bound_plan(
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    split_depth: usize,
    direction: ExtremumDirection,
    range_summary: PrefixBoundRangeSummary,
) -> Result<PrefixBoundPlan, PrefixBoundDecline> {
    let has_empty_suffix = layout.extents[split_depth..]
        .iter()
        .any(|&extent| extent == 0);
    let mut present_free_free_pairs = Vec::new();
    let mut row_extrema_cells = 0u64;

    for &(left, right) in layout.pairs.keys() {
        if left >= split_depth {
            present_free_free_pairs.push((left, right));
            if !has_empty_suffix {
                row_extrema_cells = row_extrema_cells
                    .checked_add(layout.extents[left])
                    .ok_or(PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
            }
        }
    }

    Ok(PrefixBoundPlan {
        authorized_target: proof.authorized_target,
        layout: layout.clone(),
        split_depth,
        direction,
        table_cell_width: proof.table_cell_width,
        accumulator_width: proof.accumulator_width,
        present_free_free_pairs,
        has_empty_suffix,
        range_summary,
        row_extrema_cells,
    })
}

/// Plan and statically validate a conservative prefix-bound recipe over `layout` and `proof`.
///
/// # Errors
/// Returns [`PrefixBoundDecline`] when safety forbids superset speculation, layout/descriptor
/// invariants mismatch, `split_depth > rank`, `proof` fails validation, or static worst-case
/// intermediate bounds exceed `proof.accumulator_width`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn plan_prefix_bounds(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    safety: &SpaceSafetyReport,
    split_depth: usize,
    direction: ExtremumDirection,
) -> Result<PrefixBoundPlan, PrefixBoundDecline> {
    validate_safety_for_superset_bounds(descriptor, safety)?;
    validate_layout_against_descriptor(descriptor, layout)?;
    let rank = layout.extents.len();
    if split_depth > rank {
        return Err(PrefixBoundDecline::InvalidSplitDepth { split_depth, rank });
    }

    let range_summary = prove_prefix_bound_ranges(layout, proof, split_depth)?;
    build_prefix_bound_plan(layout, proof, split_depth, direction, range_summary)
}

/// Plan and statically validate a conservative prefix-bound recipe for a guarded `RowSum` proof
/// using proven full-summed axis-keyed [`FactorIntermediateRanges`].
///
/// Keeps [`plan_prefix_bounds`] strictly closed to preflighted proofs while validating the same
/// target, store-equivalence, safety, layout-key coverage, and worst-case inconsistent-minimizer
/// accumulator bounds.
///
/// # Errors
/// Returns [`PrefixBoundDecline`] when `proof.preflight` is absent, safety/layout checks fail,
/// `full_ranges` omits or mismatches any layout slice, or intermediate bounds exceed
/// `proof.accumulator_width`.
#[allow(dead_code)]
pub fn plan_prefix_bounds_for_guarded_row_sum(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
    full_ranges: &FactorIntermediateRanges,
    safety: &SpaceSafetyReport,
    split_depth: usize,
    direction: ExtremumDirection,
) -> Result<PrefixBoundPlan, PrefixBoundDecline> {
    let Some(guard) = &proof.preflight else {
        return Err(PrefixBoundDecline::DynamicPreflightNotSupported);
    };
    for input in &guard.input_guards {
        if !input.provenance_safe_to_preflight {
            return Err(PrefixBoundDecline::SafetyNotAdmitted(
                SafetyDeclineReason::MutableOrAliasedInput(input.tensor_def_id),
            ));
        }
        if input.allowed_range.lo > input.allowed_range.hi {
            return Err(PrefixBoundDecline::InvalidProofRange);
        }
    }
    validate_safety_for_superset_bounds(descriptor, safety)?;
    validate_layout_against_descriptor(descriptor, layout)?;
    let rank = layout.extents.len();
    if split_depth > rank {
        return Err(PrefixBoundDecline::InvalidSplitDepth { split_depth, rank });
    }
    validate_proof_common(layout, proof, full_ranges)?;
    for &axis in layout.unary.keys() {
        if !full_ranges.unary_ranges.contains_key(&axis) {
            return Err(PrefixBoundDecline::FactorProofLayoutMismatch);
        }
    }
    for &pair in layout.pairs.keys() {
        if !full_ranges.pair_ranges.contains_key(&pair) {
            return Err(PrefixBoundDecline::FactorProofLayoutMismatch);
        }
    }

    let range_summary = prove_prefix_bound_ranges_with_ranges(layout, proof, full_ranges, split_depth)?;
    build_prefix_bound_plan(layout, proof, split_depth, direction, range_summary)
}

/// Plan and materialize precomputed free-free row extrema from factor-table `cells`.
///
/// # Errors
/// Propagates [`PrefixBoundDecline`] from [`plan_prefix_bounds`] and [`PrefixBoundPlan::build_table`].
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn build_prefix_bound_table(
    layout: &FactorTableLayout,
    cells: &[i128],
    proof: &IntegerRangeProof,
    safety: &SpaceSafetyReport,
    descriptor: &SpaceLoweringDescriptor,
    split_depth: usize,
    direction: ExtremumDirection,
) -> Result<PrefixBoundTable, PrefixBoundDecline> {
    plan_prefix_bounds(descriptor, layout, proof, safety, split_depth, direction)?.build_table(cells)
}

fn read_cell(cells: &[i128], cell_index: u64) -> Result<i128, PrefixBoundDecline> {
    let idx = usize::try_from(cell_index)
        .map_err(|_| PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
    cells
        .get(idx)
        .copied()
        .ok_or(PrefixBoundDecline::CellCountMismatch {
            actual_cells: u64::try_from(cells.len()).unwrap_or(u64::MAX),
            expected_cells: cell_index.saturating_add(1),
        })
}

fn checked_acc_value(value: i128, width: ProvenIntWidth) -> Result<i128, PrefixBoundDecline> {
    if width.fits(ExactIntRange::singleton(value)) {
        Ok(value)
    } else {
        Err(PrefixBoundDecline::AccumulatorOverflow)
    }
}

fn checked_acc_add(acc: i128, delta: i128, width: ProvenIntWidth) -> Result<i128, PrefixBoundDecline> {
    let lhs = checked_acc_value(acc, width)?;
    let rhs = checked_acc_value(delta, width)?;
    let sum = lhs
        .checked_add(rhs)
        .ok_or(PrefixBoundDecline::AccumulatorOverflow)?;
    checked_acc_value(sum, width)
}

const fn choose_extremum(direction: ExtremumDirection, current: i128, candidate: i128) -> i128 {
    // Direct comparison avoids negating signed minimums such as i64::MIN / i128::MIN.
    match direction {
        ExtremumDirection::Min => {
            if candidate < current {
                candidate
            } else {
                current
            }
        }
        ExtremumDirection::Max => {
            if candidate > current {
                candidate
            } else {
                current
            }
        }
    }
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl PrefixBoundPlan {
    /// Return `true` only when this plan was authorized for `requested`.
    #[must_use]
    pub fn authorizes(&self, requested: ExecutionTargetContract) -> bool {
        self.authorized_target == requested
    }

    /// Logical cell count required to store precomputed free-free directional row extrema.
    #[must_use]
    pub const fn row_extrema_cell_count(&self) -> u64 {
        self.row_extrema_cells
    }

    /// Logical byte count required for precomputed free-free directional row extrema.
    #[must_use]
    pub fn row_extrema_byte_count(&self) -> Option<u64> {
        self.row_extrema_cells
            .checked_mul(self.layout.config.cell_size_bytes)
    }

    /// Validate `cells` and precompute directional row extrema for every present free-free pair.
    ///
    /// # Errors
    /// Returns [`PrefixBoundDecline`] when cell count or cell widths fail validation or indexing
    /// overflows.
    pub fn build_table(&self, cells: &[i128]) -> Result<PrefixBoundTable, PrefixBoundDecline> {
        let actual_cells = u64::try_from(cells.len())
            .map_err(|_| PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
        if actual_cells != self.layout.logical_cell_count {
            return Err(PrefixBoundDecline::CellCountMismatch {
                actual_cells,
                expected_cells: self.layout.logical_cell_count,
            });
        }
        for (idx, &value) in cells.iter().enumerate() {
            if !self.table_cell_width.fits(ExactIntRange::singleton(value)) {
                let cell_index = u64::try_from(idx)
                    .map_err(|_| PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
                return Err(PrefixBoundDecline::CellValueOutOfRange {
                    cell_index,
                    value,
                    expected_width: self.table_cell_width,
                });
            }
        }

        let mut pair_row_extrema = BTreeMap::new();
        for &(left_axis, right_axis) in &self.present_free_free_pairs {
            let left_extent = self.layout.extents[left_axis];
            let right_extent = self.layout.extents[right_axis];
            let mut row_extrema = Vec::new();
            if !self.has_empty_suffix && left_extent > 0 && right_extent > 0 {
                let left_cap = usize::try_from(left_extent)
                    .map_err(|_| PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
                row_extrema.reserve(left_cap);
                for x in 0..left_extent {
                    let first_cell = self.layout.pair_cell_index(left_axis, x, right_axis, 0)?;
                    let mut best = read_cell(cells, first_cell)?;
                    for y in 1..right_extent {
                        let cell_idx = self.layout.pair_cell_index(left_axis, x, right_axis, y)?;
                        best = choose_extremum(self.direction, best, read_cell(cells, cell_idx)?);
                    }
                    row_extrema.push(best);
                }
            }
            pair_row_extrema.insert(
                (left_axis, right_axis),
                PairRowExtrema {
                    left_axis,
                    right_axis,
                    left_extent,
                    right_extent,
                    direction: self.direction,
                    row_extrema,
                },
            );
        }

        Ok(PrefixBoundTable { plan: self.clone(), cells: cells.to_vec(), pair_row_extrema })
    }
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl PrefixBoundTable {
    /// Return `true` only when this bound table was authorized for `requested`.
    #[must_use]
    pub fn authorizes(&self, requested: ExecutionTargetContract) -> bool {
        self.plan.authorizes(requested)
    }

    /// Logical cell count stored in precomputed free-free row extrema.
    #[must_use]
    pub const fn row_extrema_cell_count(&self) -> u64 {
        self.plan.row_extrema_cell_count()
    }

    /// Logical byte count stored in precomputed free-free row extrema.
    #[must_use]
    pub fn row_extrema_byte_count(&self) -> Option<u64> {
        self.plan.row_extrema_byte_count()
    }

    /// Retrieve precomputed row extrema for free-free pair `(left_axis, right_axis)`.
    #[must_use]
    pub fn pair_row_extrema(&self, left_axis: usize, right_axis: usize) -> Option<&PairRowExtrema> {
        self.pair_row_extrema.get(&(left_axis, right_axis))
    }

    /// Evaluate the conservative bound for fixed declaration-order `prefix_indices[0..split_depth]`.
    ///
    /// # Errors
    /// Returns [`PrefixBoundDecline`] when `prefix_indices` mismatches `split_depth`, any prefix
    /// coordinate is out of bounds, precomputed row extrema are missing/mismatched, or any
    /// checked addition overflows `accumulator_width`.
    pub fn evaluate_prefix_bound(&self, prefix_indices: &[u64]) -> Result<PrefixBoundEvaluation, PrefixBoundDecline> {
        let k = self.plan.split_depth;
        if prefix_indices.len() != k {
            return Err(PrefixBoundDecline::InvalidPrefixLength { expected: k, actual: prefix_indices.len() });
        }
        for (p, &pos) in prefix_indices.iter().enumerate() {
            let extent = self.plan.layout.extents[p];
            if pos >= extent {
                return Err(PrefixBoundDecline::IndexError(FactorIndexError::PositionOutOfBounds {
                    axis: p,
                    position: pos,
                    extent,
                }));
            }
        }
        if self.plan.has_empty_suffix {
            return Ok(PrefixBoundEvaluation::EmptySuffix);
        }

        let acc_width = self.plan.accumulator_width;
        let const_val = read_cell(&self.cells, self.plan.layout.constant.offset_cells)?;
        let mut fixed_cost = checked_acc_value(const_val, acc_width)?;

        for p in 0..k {
            if self.plan.layout.unary.contains_key(&p) {
                let idx = self.plan.layout.unary_cell_index(p, prefix_indices[p])?;
                fixed_cost = checked_acc_add(fixed_cost, read_cell(&self.cells, idx)?, acc_width)?;
            }
            for q in (p + 1)..k {
                if self.plan.layout.pairs.contains_key(&(p, q)) {
                    let idx = self
                        .plan
                        .layout
                        .pair_cell_index(p, prefix_indices[p], q, prefix_indices[q])?;
                    fixed_cost = checked_acc_add(fixed_cost, read_cell(&self.cells, idx)?, acc_width)?;
                }
            }
        }

        let rank = self.plan.layout.extents.len();
        let mut free_axis_bounds = Vec::with_capacity(rank - k);
        let mut total_bound = fixed_cost;

        for i in k..rank {
            let extent_i = self.plan.layout.extents[i];
            let has_unary_i = self.plan.layout.unary.contains_key(&i);
            let mut best_axis_contrib: Option<i128> = None;

            for x in 0..extent_i {
                let mut contrib = if has_unary_i {
                    let idx = self.plan.layout.unary_cell_index(i, x)?;
                    checked_acc_value(read_cell(&self.cells, idx)?, acc_width)?
                } else {
                    checked_acc_value(0, acc_width)?
                };

                for p in 0..k {
                    if self.plan.layout.pairs.contains_key(&(p, i)) {
                        let idx = self
                            .plan
                            .layout
                            .pair_cell_index(p, prefix_indices[p], i, x)?;
                        contrib = checked_acc_add(contrib, read_cell(&self.cells, idx)?, acc_width)?;
                    }
                }
                for j in (i + 1)..rank {
                    if self.plan.layout.pairs.contains_key(&(i, j)) {
                        let row_ext = self
                            .pair_row_extrema
                            .get(&(i, j))
                            .ok_or(PrefixBoundDecline::MissingRowExtrema { left_axis: i, right_axis: j })?;
                        if row_ext.direction != self.plan.direction {
                            return Err(PrefixBoundDecline::DirectionMismatch);
                        }
                        let x_usize = usize::try_from(x)
                            .map_err(|_| PrefixBoundDecline::IndexError(FactorIndexError::ArithmeticOverflow))?;
                        let val = row_ext
                            .row_extrema
                            .get(x_usize)
                            .copied()
                            .ok_or(PrefixBoundDecline::IndexError(FactorIndexError::PositionOutOfBounds {
                                axis: i,
                                position: x,
                                extent: extent_i,
                            }))?;
                        contrib = checked_acc_add(contrib, val, acc_width)?;
                    }
                }
                best_axis_contrib = Some(match best_axis_contrib {
                    None => contrib,
                    Some(prev) => choose_extremum(self.plan.direction, prev, contrib),
                });
            }

            let axis_bound =
                best_axis_contrib.ok_or(PrefixBoundDecline::IndexError(FactorIndexError::PositionOutOfBounds {
                    axis: i,
                    position: 0,
                    extent: extent_i,
                }))?;
            free_axis_bounds.push((i, axis_bound));
            total_bound = checked_acc_add(total_bound, axis_bound, acc_width)?;
        }

        Ok(PrefixBoundEvaluation::Bounded(PrefixBoundBreakdown {
            direction: self.plan.direction,
            split_depth: k,
            fixed_cost,
            free_axis_bounds,
            total_bound,
        }))
    }
}

/// Strict prefix-pruning decision against a verified feasible incumbent.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixPruneDecision {
    Keep,
    EliminateStrict,
    EmptySuffix,
    Unseeded,
}

/// Return `true` only when `bound` strictly excludes every completion better than or tied with
/// `incumbent_score` in `direction` (`bound == incumbent_score` always keeps).
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[must_use]
pub const fn prefix_bound_strictly_eliminates(
    direction: ExtremumDirection,
    bound: i128,
    incumbent_score: i128,
) -> bool {
    match direction {
        ExtremumDirection::Min => bound > incumbent_score,
        ExtremumDirection::Max => bound < incumbent_score,
    }
}

/// Decide whether a prefix evaluation may be strictly pruned against `incumbent` in `direction`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[must_use]
pub fn decide_prefix_pruning(
    evaluation: &PrefixBoundEvaluation,
    incumbent: &IncumbentState,
    direction: ExtremumDirection,
) -> PrefixPruneDecision {
    match evaluation {
        PrefixBoundEvaluation::EmptySuffix => PrefixPruneDecision::EmptySuffix,
        PrefixBoundEvaluation::Bounded(breakdown) => {
            if breakdown.direction != direction {
                return PrefixPruneDecision::Keep;
            }
            match incumbent {
                IncumbentState::Absent => PrefixPruneDecision::Unseeded,
                IncumbentState::Present(inc) => {
                    if prefix_bound_strictly_eliminates(direction, breakdown.total_bound, inc.score) {
                        PrefixPruneDecision::EliminateStrict
                    } else {
                        PrefixPruneDecision::Keep
                    }
                }
            }
        }
    }
}
