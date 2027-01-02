//! Feasible first-member seeding, bounded single-axis refinement, and stable extremum
//! comparison for host whole-space optimization.

use super::candidate::{ExtremumDirection, SpaceComparisonPolicy, TieBreakPolicy};
use super::layout::{FactorIndexError, FactorTableLayout};
use super::normalize::NormalizedQuadratic;
use super::range_proof::{ExactIntRange, ExecutionTargetContract, IntegerRangeProof, ProvenIntWidth};
use crate::lower::space::SpaceLoweringDescriptor;
use radix_types::{DecodedSpacePoint, DensePosition, SpaceAxisValue, SpaceDecodeError};
use std::collections::BTreeMap;

/// Structured reason host search seeding, factor evaluation, or seed injection declined.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeedDecline {
    TargetNotAuthorized,
    UnprovenOriginalStoreEquivalence,
    IncompatibleProofWidths {
        table_cell_width: ProvenIntWidth,
        accumulator_width: ProvenIntWidth,
    },
    LayoutDescriptorMismatch,
    LayoutFactorMismatch,
    CellCountMismatch {
        expected: u64,
        actual: usize,
    },
    CellValueOutOfRange {
        cell_index: u64,
        value: i128,
        width: ProvenIntWidth,
    },
    RankMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidFactorIndex(FactorIndexError),
    AccumulatorOverflow {
        width: ProvenIntWidth,
    },
    BufferLengthOverflow,
    UnsupportedAxisValue(usize),
    MaterializeOverflow,
    DecodeError(SpaceDecodeError),
    InfeasibleSeedPosition,
}

/// Verified feasible incumbent point with its exact evaluated score and coordinates.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchIncumbent {
    pub score: i128,
    pub dense_position: DensePosition,
    pub axis_indices: Vec<u64>,
    pub coordinates: Vec<SpaceAxisValue>,
}

/// Explicit incumbent slot distinguishing `Absent` from any valid evaluated member.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum IncumbentState {
    #[default]
    Absent,
    Present(SearchIncumbent),
}

/// Alias matching downstream slot terminology.
#[allow(dead_code)]
pub type SearchIncumbentSlot = IncumbentState;

#[allow(dead_code)]
impl IncumbentState {
    /// Return `true` when a valid feasible incumbent has been recorded.
    #[must_use]
    pub const fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }

    /// Borrow the current winning incumbent, if any.
    #[must_use]
    pub const fn get(&self) -> Option<&SearchIncumbent> {
        match self {
            Self::Absent => None,
            Self::Present(incumbent) => Some(incumbent),
        }
    }

    /// Offer a verified candidate using the stable comparator, returning `true` when updated.
    pub fn offer(&mut self, cand: SearchIncumbent, policy: SpaceComparisonPolicy) -> bool {
        if let Self::Present(cur) = self {
            let wins = incumbent_beats(cand.score, cand.dense_position, cur.score, cur.dense_position, policy);
            if wins {
                *cur = cand;
            }
            return wins;
        }
        *self = Self::Present(cand);
        true
    }
}

/// Stable extremum comparator matching `combine_reduction_bucket` tie semantics.
#[allow(dead_code)]
#[must_use]
pub fn incumbent_beats(
    cand_score: i128,
    cand_pos: DensePosition,
    cur_score: i128,
    cur_pos: DensePosition,
    policy: SpaceComparisonPolicy,
) -> bool {
    if cand_score == cur_score {
        return match policy.tie_break {
            TieBreakPolicy::FirstByDeclarationOrdinal => cand_pos < cur_pos,
        };
    }
    match policy.direction {
        ExtremumDirection::Min => cand_score < cur_score,
        ExtremumDirection::Max => cand_score > cur_score,
    }
}

/// Deterministic probe and evaluation budgets for host search seeding.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedBudget {
    pub max_membership_probes: u64,
    pub max_axis_probes: u64,
    pub max_score_evaluations: u64,
}

impl Default for SeedBudget {
    fn default() -> Self {
        Self { max_membership_probes: 4096, max_axis_probes: 64, max_score_evaluations: 64 }
    }
}

/// Configuration controlling bounded host search seeding.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedConfig {
    pub budget: SeedBudget,
    pub enable_single_axis_pass: bool,
}

impl Default for SeedConfig {
    fn default() -> Self {
        Self { budget: SeedBudget::default(), enable_single_axis_pass: true }
    }
}

/// Separate accounting of membership probes, rejected points, and distinct scored positions.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SeedAccounting {
    pub membership_probes: u64,
    pub rejected_membership_probes: u64,
    pub seed_score_evaluations: u64,
    pub unique_scored_positions: Vec<DensePosition>,
    pub single_axis_improvements: u64,
    pub budget_exhausted: bool,
}

#[allow(dead_code)]
impl SeedAccounting {
    /// Count distinct legal positions actually scored during seeding.
    #[must_use]
    pub fn unique_scored_count(&self) -> u64 {
        self.unique_scored_positions.len() as u64
    }
}

/// Result of seeding a host space search.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedOutcome {
    pub incumbent: IncumbentState,
    pub accounting: SeedAccounting,
}

fn to_usize(value: u64) -> Result<usize, SeedDecline> {
    usize::try_from(value).map_err(|_| SeedDecline::BufferLengthOverflow)
}

fn validate_host_proof(proof: &IntegerRangeProof) -> Result<(), SeedDecline> {
    if !proof.authorizes(ExecutionTargetContract::HostExact) {
        return Err(SeedDecline::TargetNotAuthorized);
    }
    if !proof.original_store_proven_equivalent {
        return Err(SeedDecline::UnprovenOriginalStoreEquivalence);
    }
    if proof.table_cell_width > proof.accumulator_width {
        return Err(SeedDecline::IncompatibleProofWidths {
            table_cell_width: proof.table_cell_width,
            accumulator_width: proof.accumulator_width,
        });
    }
    Ok(())
}

fn validate_cells(
    descriptor: Option<&SpaceLoweringDescriptor>,
    layout: &FactorTableLayout,
    cells: &[i128],
    proof: &IntegerRangeProof,
) -> Result<(), SeedDecline> {
    validate_host_proof(proof)?;
    if descriptor.is_some_and(|d| layout.extents != d.extents()) {
        return Err(SeedDecline::LayoutDescriptorMismatch);
    }
    if u64::try_from(cells.len()).map_err(|_| SeedDecline::BufferLengthOverflow)? != layout.logical_cell_count {
        return Err(SeedDecline::CellCountMismatch { expected: layout.logical_cell_count, actual: cells.len() });
    }
    for (idx, &value) in cells.iter().enumerate() {
        if !proof.table_cell_width.fits(ExactIntRange::singleton(value)) {
            return Err(SeedDecline::CellValueOutOfRange {
                cell_index: idx as u64,
                value,
                width: proof.table_cell_width,
            });
        }
    }
    Ok(())
}

/// Materialize checked factor-table cells from a [`NormalizedQuadratic`] matching `layout` and `proof`.
///
/// # Errors
/// Returns [`SeedDecline`] if `proof` does not authorize [`ExecutionTargetContract::HostExact`],
/// lacks original store equivalence, has incompatible widths, `layout` mismatches `descriptor` or
/// `normalized`, an axis domain is non-integer, or any cell overflows.
#[allow(dead_code)]
pub fn materialize_factor_cells(
    normalized: &NormalizedQuadratic,
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    proof: &IntegerRangeProof,
) -> Result<Vec<i128>, SeedDecline> {
    validate_host_proof(proof)?;
    if layout.extents != descriptor.extents() {
        return Err(SeedDecline::LayoutDescriptorMismatch);
    }
    if !normalized
        .unary
        .keys()
        .all(|k| layout.unary.contains_key(k))
        || !normalized
            .pairs
            .keys()
            .all(|k| layout.pairs.contains_key(k))
    {
        return Err(SeedDecline::LayoutFactorMismatch);
    }
    let mut cells = vec![0i128; to_usize(layout.logical_cell_count)?];
    *cells
        .get_mut(to_usize(layout.constant.offset_cells)?)
        .ok_or(SeedDecline::BufferLengthOverflow)? = normalized.constant;
    let extents = descriptor.extents();
    let mut axis_values: BTreeMap<usize, Vec<i128>> = BTreeMap::new();
    for (axis_idx, axis) in descriptor.spec.axes.iter().enumerate() {
        if !layout.unary.contains_key(&axis_idx)
            && !layout
                .pairs
                .keys()
                .any(|&(l, r)| l == axis_idx || r == axis_idx)
        {
            continue;
        }
        let extent = *extents
            .get(axis_idx)
            .ok_or(SeedDecline::LayoutDescriptorMismatch)?;
        let vals = (0..extent)
            .map(|pos| match axis.domain.decode_index(axis.order, pos, None) {
                Ok(SpaceAxisValue::Int(v)) => Ok(v),
                Ok(_) => Err(SeedDecline::UnsupportedAxisValue(axis_idx)),
                Err(e) => Err(SeedDecline::DecodeError(e)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        axis_values.insert(axis_idx, vals);
    }
    for (&axis_idx, slice) in &layout.unary {
        let vals = axis_values
            .get(&axis_idx)
            .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange {
                axis: axis_idx,
                rank: descriptor.rank(),
            }))?;
        for pos in 0..slice.extent {
            let axis_val = *vals
                .get(to_usize(pos)?)
                .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::PositionOutOfBounds {
                    axis: axis_idx,
                    position: pos,
                    extent: vals.len() as u64,
                }))?;
            let val = normalized
                .evaluate_unary(axis_idx, axis_val)
                .ok_or(SeedDecline::MaterializeOverflow)?;
            let idx = layout
                .unary_cell_index(axis_idx, pos)
                .map_err(SeedDecline::InvalidFactorIndex)?;
            *cells
                .get_mut(to_usize(idx)?)
                .ok_or(SeedDecline::BufferLengthOverflow)? = val;
        }
    }
    for (&(left, right), slice) in &layout.pairs {
        let lvals = axis_values
            .get(&left)
            .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange {
                axis: left,
                rank: descriptor.rank(),
            }))?;
        let rvals = axis_values
            .get(&right)
            .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange {
                axis: right,
                rank: descriptor.rank(),
            }))?;
        for pl in 0..slice.left_extent {
            let lv = *lvals
                .get(to_usize(pl)?)
                .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::PositionOutOfBounds {
                    axis: left,
                    position: pl,
                    extent: lvals.len() as u64,
                }))?;
            for pr in 0..slice.right_extent {
                let rv = *rvals
                    .get(to_usize(pr)?)
                    .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::PositionOutOfBounds {
                        axis: right,
                        position: pr,
                        extent: rvals.len() as u64,
                    }))?;
                let val = normalized
                    .evaluate_pair(left, right, lv, rv)
                    .ok_or(SeedDecline::MaterializeOverflow)?;
                let idx = layout
                    .pair_cell_index(left, pl, right, pr)
                    .map_err(SeedDecline::InvalidFactorIndex)?;
                *cells
                    .get_mut(to_usize(idx)?)
                    .ok_or(SeedDecline::BufferLengthOverflow)? = val;
            }
        }
    }
    validate_cells(Some(descriptor), layout, &cells, proof)?;
    Ok(cells)
}

fn eval_validated_point(
    layout: &FactorTableLayout,
    cells: &[i128],
    width: ProvenIntWidth,
    axis_indices: &[u64],
) -> Result<i128, SeedDecline> {
    if axis_indices.len() != layout.extents.len() {
        return Err(SeedDecline::RankMismatch { expected: layout.extents.len(), actual: axis_indices.len() });
    }
    for (axis, (&position, &extent)) in axis_indices.iter().zip(&layout.extents).enumerate() {
        if position >= extent {
            return Err(SeedDecline::InvalidFactorIndex(FactorIndexError::PositionOutOfBounds {
                axis,
                position,
                extent,
            }));
        }
    }
    let add_cell = |acc: i128, cell_idx: u64| -> Result<i128, SeedDecline> {
        let delta = *cells
            .get(to_usize(cell_idx)?)
            .ok_or(SeedDecline::CellCountMismatch { expected: layout.logical_cell_count, actual: cells.len() })?;
        if !width.fits(ExactIntRange::singleton(acc)) || !width.fits(ExactIntRange::singleton(delta)) {
            return Err(SeedDecline::AccumulatorOverflow { width });
        }
        let next = acc
            .checked_add(delta)
            .ok_or(SeedDecline::AccumulatorOverflow { width })?;
        if !width.fits(ExactIntRange::singleton(next)) {
            return Err(SeedDecline::AccumulatorOverflow { width });
        }
        Ok(next)
    };
    let rank = layout.extents.len();
    let mut total = add_cell(0, layout.constant.offset_cells)?;
    for &axis in layout.unary.keys() {
        let position = *axis_indices
            .get(axis)
            .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange { axis, rank }))?;
        total = add_cell(
            total,
            layout
                .unary_cell_index(axis, position)
                .map_err(SeedDecline::InvalidFactorIndex)?,
        )?;
    }
    for &(l, r) in layout.pairs.keys() {
        let left_pos =
            *axis_indices
                .get(l)
                .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange {
                    axis: l,
                    rank,
                }))?;
        let right_pos =
            *axis_indices
                .get(r)
                .ok_or(SeedDecline::InvalidFactorIndex(FactorIndexError::AxisOutOfRange {
                    axis: r,
                    rank,
                }))?;
        total = add_cell(
            total,
            layout
                .pair_cell_index(l, left_pos, r, right_pos)
                .map_err(SeedDecline::InvalidFactorIndex)?,
        )?;
    }
    Ok(total)
}

/// Evaluate one point directly over `layout` and `cells` in canonical sum order, checking every
/// intermediate total against `proof.accumulator_width`.
///
/// # Errors
/// Returns [`SeedDecline`] if `proof` does not authorize [`ExecutionTargetContract::HostExact`],
/// `cells` or `axis_indices` are invalid, or any running total overflows `proof.accumulator_width`.
#[allow(dead_code)]
pub fn evaluate_factored_point_checked(
    layout: &FactorTableLayout,
    cells: &[i128],
    proof: &IntegerRangeProof,
    axis_indices: &[u64],
) -> Result<i128, SeedDecline> {
    validate_cells(None, layout, cells, proof)?;
    eval_validated_point(layout, cells, proof.accumulator_width, axis_indices)
}

struct SeedEnv<'a> {
    desc: &'a SpaceLoweringDescriptor,
    layout: &'a FactorTableLayout,
    cells: &'a [i128],
    acc_w: ProvenIntWidth,
}

impl SeedEnv<'_> {
    fn score_point(&self, pt: DecodedSpacePoint) -> Result<SearchIncumbent, SeedDecline> {
        let score = eval_validated_point(self.layout, self.cells, self.acc_w, &pt.axis_indices)?;
        Ok(SearchIncumbent {
            score,
            dense_position: pt.dense_position,
            axis_indices: pt.axis_indices,
            coordinates: pt.coordinates,
        })
    }

    fn probe(
        &self,
        pos: DensePosition,
        acct: &mut SeedAccounting,
        filter: &mut impl FnMut(&DecodedSpacePoint) -> bool,
    ) -> Result<Option<SearchIncumbent>, SeedDecline> {
        let pt = self
            .desc
            .decode_dense_position(pos)
            .map_err(SeedDecline::DecodeError)?;
        acct.membership_probes += 1;
        if !pt.is_member || !filter(&pt) {
            acct.rejected_membership_probes += 1;
            return Ok(None);
        }
        let incumbent = self.score_point(pt)?;
        acct.seed_score_evaluations += 1;
        if !acct.unique_scored_positions.contains(&pos) {
            acct.unique_scored_positions.push(pos);
        }
        Ok(Some(incumbent))
    }
}

/// Seed a bounded host space search with the first feasible member in source order, followed by
/// an optional bounded single-axis coordinate pass over `0..rank`.
///
/// # Errors
/// Returns [`SeedDecline`] if preflight checks fail, or if decoding or checked score evaluation fails.
#[allow(dead_code)]
pub fn seed_host_search(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    cells: &[i128],
    proof: &IntegerRangeProof,
    policy: SpaceComparisonPolicy,
    config: SeedConfig,
    mut extra_filter: impl FnMut(&DecodedSpacePoint) -> bool,
) -> Result<SeedOutcome, SeedDecline> {
    validate_cells(Some(descriptor), layout, cells, proof)?;
    if descriptor.is_empty() || descriptor.is_constantly_false {
        return Ok(SeedOutcome { incumbent: IncumbentState::Absent, accounting: SeedAccounting::default() });
    }
    let env = SeedEnv { desc: descriptor, layout, cells, acc_w: proof.accumulator_width };
    let mut acct = SeedAccounting::default();
    let mut incumbent = IncumbentState::Absent;
    for pos in 0..descriptor.capacity() {
        if acct.membership_probes >= config.budget.max_membership_probes
            || acct.seed_score_evaluations >= config.budget.max_score_evaluations
        {
            acct.budget_exhausted = true;
            break;
        }
        if let Some(cand) = env.probe(DensePosition(pos), &mut acct, &mut extra_filter)? {
            incumbent.offer(cand, policy);
            break;
        }
    }
    if !incumbent.is_present() || !config.enable_single_axis_pass {
        return Ok(SeedOutcome { incumbent, accounting: acct });
    }
    let extents = descriptor.extents();
    let mut axis_probes = 0u64;
    'phase_b: for axis in 0..descriptor.rank() {
        let Some(cur) = incumbent.get() else {
            break;
        };
        let base = cur.axis_indices.clone();
        let anchor = *base
            .get(axis)
            .ok_or(SeedDecline::RankMismatch { expected: descriptor.rank(), actual: base.len() })?;
        let extent = *extents
            .get(axis)
            .ok_or(SeedDecline::LayoutDescriptorMismatch)?;
        for cand_idx in 0..extent {
            if cand_idx == anchor {
                continue;
            }
            if axis_probes >= config.budget.max_axis_probes
                || acct.membership_probes >= config.budget.max_membership_probes
                || acct.seed_score_evaluations >= config.budget.max_score_evaluations
            {
                acct.budget_exhausted = true;
                break 'phase_b;
            }
            axis_probes += 1;
            let mut idx_vec = base.clone();
            let idx_len = idx_vec.len();
            let slot = idx_vec
                .get_mut(axis)
                .ok_or(SeedDecline::RankMismatch { expected: descriptor.rank(), actual: idx_len })?;
            *slot = cand_idx;
            let cand_pos = descriptor
                .encode_dense_indices(&idx_vec)
                .map_err(SeedDecline::DecodeError)?;
            if let Some(cand) = env.probe(cand_pos, &mut acct, &mut extra_filter)?
                && incumbent.offer(cand, policy)
            {
                acct.single_axis_improvements += 1;
            }
        }
    }
    Ok(SeedOutcome { incumbent, accounting: acct })
}

/// Independently verify and score one candidate dense position for seed injection tests.
///
/// # Errors
/// Returns [`SeedDecline::InfeasibleSeedPosition`] if `candidate_pos` is out of range or rejected
/// by the space predicate or `extra_filter`, or another [`SeedDecline`] on validation/overflow.
#[allow(dead_code)]
pub fn inject_verified_seed(
    descriptor: &SpaceLoweringDescriptor,
    layout: &FactorTableLayout,
    cells: &[i128],
    proof: &IntegerRangeProof,
    candidate_pos: DensePosition,
    mut extra_filter: impl FnMut(&DecodedSpacePoint) -> bool,
) -> Result<SearchIncumbent, SeedDecline> {
    validate_cells(Some(descriptor), layout, cells, proof)?;
    let Ok(pt) = descriptor.decode_dense_position(candidate_pos) else {
        return Err(SeedDecline::InfeasibleSeedPosition);
    };
    if !pt.is_member || !extra_filter(&pt) {
        return Err(SeedDecline::InfeasibleSeedPosition);
    }
    SeedEnv { desc: descriptor, layout, cells, acc_w: proof.accumulator_width }.score_point(pt)
}
