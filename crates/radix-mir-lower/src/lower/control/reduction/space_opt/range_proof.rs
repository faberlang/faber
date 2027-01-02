//! Conservative exact-integer range and accumulator-width proofs for factored space extrema.
//!
//! Guards factored execution against any change in overflow, destination store policy, or
//! pre-cancellation intermediate range introduced by quadratic factoring. Strictly isolates
//! host exact integer widening from finite device accumulator ceilings and supports bounded
//! runtime preflight guards for proven read-only dynamic tensor inputs.

use super::candidate::{NumericArithmeticPolicy, SpaceExtremumCandidate};
use super::normalize::NormalizedQuadratic;
use super::safety::{InputStability, ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_types::{DensePosition, IntPolicy, SpaceAxisDomain, SpaceAxisValue};
use std::collections::BTreeMap;

const PREFLIGHT_PROBE_LIMIT: u128 = 4096;

/// Target execution contract isolating host widening from finite device ceilings.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTargetContract {
    /// Host exact integer widening (`i64` or `i128` intermediates/accumulators allowed,
    /// checking width once at destination store).
    HostExact,
    /// Finite device kernel contract (e.g. 64-bit ceiling; never widens to `i128` and never
    /// authorizes host execution).
    DeviceFinite { max_accumulator_bits: u16 },
}

/// Proven signed integer carrier width for factored tables and accumulators.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProvenIntWidth {
    I32,
    I64,
    I128,
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl ProvenIntWidth {
    /// Minimum signed value representable by this carrier width.
    #[must_use]
    pub const fn min_value(self) -> i128 {
        match self {
            Self::I32 => i32::MIN as i128,
            Self::I64 => i64::MIN as i128,
            Self::I128 => i128::MIN,
        }
    }

    /// Maximum signed value representable by this carrier width.
    #[must_use]
    pub const fn max_value(self) -> i128 {
        match self {
            Self::I32 => i32::MAX as i128,
            Self::I64 => i64::MAX as i128,
            Self::I128 => i128::MAX,
        }
    }

    /// Bit width of this signed integer carrier.
    #[must_use]
    pub const fn bits(self) -> u16 {
        match self {
            Self::I32 => 32,
            Self::I64 => 64,
            Self::I128 => 128,
        }
    }

    /// Return `true` when every integer in `range` fits in this carrier width.
    #[must_use]
    pub const fn fits(self, range: ExactIntRange) -> bool {
        range.lo <= range.hi && range.lo >= self.min_value() && range.hi <= self.max_value()
    }

    /// Select the smallest carrier width fitting `range` allowed by `target`.
    #[must_use]
    pub fn smallest_fitting(range: ExactIntRange, target: ExecutionTargetContract) -> Option<Self> {
        let candidates: &[Self] = match target {
            ExecutionTargetContract::HostExact => &[Self::I64, Self::I128],
            ExecutionTargetContract::DeviceFinite { max_accumulator_bits } => {
                if max_accumulator_bits >= 64 {
                    &[Self::I32, Self::I64]
                } else if max_accumulator_bits >= 32 {
                    &[Self::I32]
                } else {
                    &[]
                }
            }
        };
        candidates.iter().copied().find(|width| width.fits(range))
    }
}

/// Closed inclusive `i128` interval `[lo, hi]` with overflow-checked arithmetic.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactIntRange {
    pub lo: i128,
    pub hi: i128,
}

fn checked_square_i128(value: i128) -> Option<i128> {
    let abs = value.unsigned_abs();
    let sq = abs.checked_mul(abs)?;
    i128::try_from(sq).ok()
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl ExactIntRange {
    /// Singleton interval `[v, v]`.
    #[must_use]
    pub const fn singleton(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    /// Construct `[lo, hi]`, returning `None` when `lo > hi`.
    #[must_use]
    pub const fn new(lo: i128, hi: i128) -> Option<Self> {
        if lo <= hi { Some(Self { lo, hi }) } else { None }
    }

    /// Convex hull `[min(a.lo, b.lo), max(a.hi, b.hi)]`.
    #[must_use]
    pub fn hull(a: Self, b: Self) -> Self {
        Self { lo: a.lo.min(b.lo), hi: a.hi.max(b.hi) }
    }

    /// Checked interval addition.
    #[must_use]
    pub fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self { lo: self.lo.checked_add(other.lo)?, hi: self.hi.checked_add(other.hi)? })
    }

    /// Checked interval subtraction.
    #[must_use]
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        Some(Self { lo: self.lo.checked_sub(other.hi)?, hi: self.hi.checked_sub(other.lo)? })
    }

    /// Checked interval negation (returns `None` if `lo == i128::MIN`).
    #[must_use]
    pub fn checked_neg(self) -> Option<Self> {
        Some(Self { lo: self.hi.checked_neg()?, hi: self.lo.checked_neg()? })
    }

    /// Checked interval multiplication.
    #[must_use]
    pub fn checked_mul(self, other: Self) -> Option<Self> {
        let p1 = self.lo.checked_mul(other.lo)?;
        let p2 = self.lo.checked_mul(other.hi)?;
        let p3 = self.hi.checked_mul(other.lo)?;
        let p4 = self.hi.checked_mul(other.hi)?;
        Some(Self { lo: p1.min(p2).min(p3).min(p4), hi: p1.max(p2).max(p3).max(p4) })
    }

    /// Exact checked interval square without calling `.abs()` on signed minimums.
    #[must_use]
    pub fn checked_square(self) -> Option<Self> {
        if self.lo <= 0 && 0 <= self.hi {
            let max_abs = self.lo.unsigned_abs().max(self.hi.unsigned_abs());
            let hi = i128::try_from(max_abs.checked_mul(max_abs)?).ok()?;
            Some(Self { lo: 0, hi })
        } else {
            let s_lo = checked_square_i128(self.lo)?;
            let s_hi = checked_square_i128(self.hi)?;
            Some(Self { lo: s_lo.min(s_hi), hi: s_lo.max(s_hi) })
        }
    }

    /// Checked scaling by a constant `c`.
    #[must_use]
    pub fn checked_scale_const(self, c: i128) -> Option<Self> {
        self.checked_mul(Self::singleton(c))
    }
}

/// Conservative pre-cancellation intermediate and score ranges for a normalized quadratic.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorIntermediateRanges {
    pub constant_range: ExactIntRange,
    pub unary_ranges: BTreeMap<usize, ExactIntRange>,
    pub pair_ranges: BTreeMap<(usize, usize), ExactIntRange>,
    pub running_total_peak: ExactIntRange,
    pub final_score_range: ExactIntRange,
    pub overall_intermediate_hull: ExactIntRange,
}

/// Runtime bound required on one proven read-only dynamic tensor input.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicInputBounds {
    pub tensor_def_id: DefId,
    pub allowed_range: ExactIntRange,
    pub provenance_safe_to_preflight: bool,
}

/// Runtime preflight guard validating observed dynamic tensor input ranges before factored writes.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicPreflightGuard {
    pub row_extent: u64,
    pub input_guards: Vec<DynamicInputBounds>,
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl DynamicPreflightGuard {
    /// Admit factored execution only when every required read-only tensor is observed within bounds.
    #[must_use]
    pub fn check_runtime_inputs(&self, observed_ranges: &FxHashMap<DefId, ExactIntRange>) -> RuntimePreflightDecision {
        for guard in &self.input_guards {
            if !guard.provenance_safe_to_preflight {
                return RuntimePreflightDecision::FallbackToOriginal { failing_tensor: guard.tensor_def_id };
            }
            let Some(&observed) = observed_ranges.get(&guard.tensor_def_id) else {
                return RuntimePreflightDecision::FallbackToOriginal { failing_tensor: guard.tensor_def_id };
            };
            if observed.lo > observed.hi || observed.lo < guard.allowed_range.lo || observed.hi > guard.allowed_range.hi
            {
                return RuntimePreflightDecision::FallbackToOriginal { failing_tensor: guard.tensor_def_id };
            }
        }
        RuntimePreflightDecision::AdmitFactored
    }
}

/// Runtime dispatch verdict from checking dynamic preflight bounds.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimePreflightDecision {
    AdmitFactored,
    FallbackToOriginal { failing_tensor: DefId },
}

/// Target-scoped exact-integer range proof authorizing factored execution on one contract.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerRangeProof {
    pub authorized_target: ExecutionTargetContract,
    pub table_cell_width: ProvenIntWidth,
    pub accumulator_width: ProvenIntWidth,
    pub original_store_proven_equivalent: bool,
    pub ranges: FactorIntermediateRanges,
    pub preflight: Option<DynamicPreflightGuard>,
}

#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
impl IntegerRangeProof {
    /// Return `true` only when this proof was built specifically for `requested`.
    #[must_use]
    pub fn authorizes(&self, requested: ExecutionTargetContract) -> bool {
        self.authorized_target == requested
    }
}

/// Structured reason range validation declined factored execution.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeProofDecline {
    SafetyNotAdmitted(SafetyDeclineReason),
    NonExactArithmeticPolicy,
    OriginalStorePolicyWouldChange,
    AxisDomainNotBoundedInt(usize),
    IntermediateOverflow128,
    TargetWidthExceeded {
        target: ExecutionTargetContract,
        required_hull: ExactIntRange,
    },
    UnsafeDynamicPreflight(DefId),
    DynamicInputBoundsTooWide {
        target: ExecutionTargetContract,
    },
}

fn signed_carrier_bounds(bits: u16) -> Option<(i128, i128)> {
    if bits == 0 || bits > 128 {
        return None;
    }
    if bits == 128 {
        Some((i128::MIN, i128::MAX))
    } else {
        let half = 1i128 << (bits - 1);
        Some((-half, half - 1))
    }
}

fn unsigned_carrier_bounds(bits: u16) -> Option<(i128, i128)> {
    if bits == 0 || bits > 127 {
        return None;
    }
    let hi = (1i128 << bits) - 1;
    Some((0, hi))
}

#[derive(Clone, Copy)]
struct CarrierConstraint {
    bounds: Option<(i128, i128)>,
    width_bits: Option<u16>,
}

fn validate_numeric_policy(
    policy: NumericArithmeticPolicy,
    allow_non_numeric_other: bool,
) -> Result<Option<CarrierConstraint>, RangeProofDecline> {
    match policy {
        NumericArithmeticPolicy::ExactSignedInt { width_bits, policy: int_policy, ranged } => {
            if ranged
                || matches!(
                    int_policy,
                    Some(IntPolicy::Wrapping | IntPolicy::Saturating | IntPolicy::Trapping)
                )
            {
                return Err(RangeProofDecline::OriginalStorePolicyWouldChange);
            }
            let Some(bits) = width_bits else {
                return Err(RangeProofDecline::OriginalStorePolicyWouldChange);
            };
            let bounds = signed_carrier_bounds(bits).ok_or(RangeProofDecline::OriginalStorePolicyWouldChange)?;
            Ok(Some(CarrierConstraint { bounds: Some(bounds), width_bits: Some(bits) }))
        }
        NumericArithmeticPolicy::ExactUnsignedInt { width_bits, policy: int_policy, ranged } => {
            if ranged
                || matches!(
                    int_policy,
                    Some(IntPolicy::Wrapping | IntPolicy::Saturating | IntPolicy::Trapping)
                )
            {
                return Err(RangeProofDecline::OriginalStorePolicyWouldChange);
            }
            let Some(bits) = width_bits else {
                return Err(RangeProofDecline::OriginalStorePolicyWouldChange);
            };
            let bounds = unsigned_carrier_bounds(bits).ok_or(RangeProofDecline::OriginalStorePolicyWouldChange)?;
            Ok(Some(CarrierConstraint { bounds: Some(bounds), width_bits: Some(bits) }))
        }
        NumericArithmeticPolicy::UnboundedInt => Ok(Some(CarrierConstraint { bounds: None, width_bits: None })),
        NumericArithmeticPolicy::Other(_) if allow_non_numeric_other => Ok(None),
        NumericArithmeticPolicy::Float { .. }
        | NumericArithmeticPolicy::ExactRational
        | NumericArithmeticPolicy::Other(_) => Err(RangeProofDecline::NonExactArithmeticPolicy),
    }
}

fn check_final_fits_carrier(
    final_range: ExactIntRange,
    constraint: Option<CarrierConstraint>,
) -> Result<(), RangeProofDecline> {
    if let Some(CarrierConstraint { bounds: Some((lo, hi)), .. }) = constraint
        && (final_range.lo < lo || final_range.hi > hi)
    {
        return Err(RangeProofDecline::OriginalStorePolicyWouldChange);
    }
    Ok(())
}

fn extract_dense_axis_range(axis_index: usize, domain: &SpaceAxisDomain) -> Result<ExactIntRange, RangeProofDecline> {
    match domain {
        SpaceAxisDomain::Values(values) => {
            let mut min_val: Option<i128> = None;
            let mut max_val: Option<i128> = None;
            for value in values {
                let SpaceAxisValue::Int(v) = value else {
                    return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
                };
                min_val = Some(min_val.map_or(*v, |m| m.min(*v)));
                max_val = Some(max_val.map_or(*v, |m| m.max(*v)));
            }
            match (min_val, max_val) {
                (Some(lo), Some(hi)) => Ok(ExactIntRange { lo, hi }),
                _ => Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index)),
            }
        }
        SpaceAxisDomain::IntRange { start, end, inclusive, step } => {
            let (SpaceAxisValue::Int(lo), SpaceAxisValue::Int(end_val)) = (start, end) else {
                return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
            };
            if *step == 0 {
                return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
            }
            let hi_bound = if *inclusive {
                *end_val
            } else {
                end_val
                    .checked_sub(1)
                    .ok_or(RangeProofDecline::IntermediateOverflow128)?
            };
            if hi_bound < *lo {
                return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
            }
            let delta = hi_bound.abs_diff(*lo);
            let step_u128 = u128::from(*step);
            let last_offset = (delta / step_u128) * step_u128;
            let actual_hi = lo
                .checked_add_unsigned(last_offset)
                .ok_or(RangeProofDecline::IntermediateOverflow128)?;
            Ok(ExactIntRange { lo: *lo, hi: actual_hi })
        }
        SpaceAxisDomain::Space(_) => Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index)),
    }
}

fn probe_admitted_axis_ranges(descriptor: &SpaceLoweringDescriptor) -> Option<Vec<ExactIntRange>> {
    if descriptor.capacity() > PREFLIGHT_PROBE_LIMIT {
        return None;
    }
    let rank = descriptor.rank();
    let mut mins: Vec<Option<i128>> = vec![None; rank];
    let mut maxs: Vec<Option<i128>> = vec![None; rank];
    let mut admitted_count = 0u128;

    for pos in 0..descriptor.capacity() {
        let point = descriptor.decode_dense_position(DensePosition(pos)).ok()?;
        if !point.is_member {
            continue;
        }
        admitted_count += 1;
        for (axis_idx, coord) in point.coordinates.iter().enumerate() {
            let SpaceAxisValue::Int(v) = coord else {
                return None;
            };
            mins[axis_idx] = Some(mins[axis_idx].map_or(*v, |m| m.min(*v)));
            maxs[axis_idx] = Some(maxs[axis_idx].map_or(*v, |m| m.max(*v)));
        }
    }

    if admitted_count == 0 {
        return None;
    }

    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let (Some(lo), Some(hi)) = (mins[i], maxs[i]) else {
            return None;
        };
        out.push(ExactIntRange { lo, hi });
    }
    Some(out)
}

fn select_width_with_carrier_floor(
    range: ExactIntRange,
    target: ExecutionTargetContract,
    carrier_floor: ProvenIntWidth,
) -> Result<ProvenIntWidth, RangeProofDecline> {
    let Some(width) = ProvenIntWidth::smallest_fitting(range, target) else {
        return Err(RangeProofDecline::TargetWidthExceeded { target, required_hull: range });
    };
    let promoted = match target {
        ExecutionTargetContract::HostExact => width.max(ProvenIntWidth::I64),
        ExecutionTargetContract::DeviceFinite { max_accumulator_bits } => {
            if carrier_floor.bits() <= max_accumulator_bits && carrier_floor != ProvenIntWidth::I128 {
                width.max(carrier_floor)
            } else {
                width
            }
        }
    };
    Ok(promoted)
}

/// Prove conservative exact-integer intermediate and destination ranges for a normalized quadratic.
///
/// # Errors
/// Returns [`RangeProofDecline`] if safety was declined, arithmetic/store policies are non-exact
/// or would change under factoring, axis domains lack integer bounds, intermediates overflow
/// `i128`, or the target's accumulator width is exceeded.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn prove_normalized_quadratic_ranges(
    candidate: &SpaceExtremumCandidate,
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    normalized: &NormalizedQuadratic,
    target: ExecutionTargetContract,
) -> Result<IntegerRangeProof, RangeProofDecline> {
    if !safety.can_reuse_under_mask() {
        let reason = match &safety.legality {
            ReuseLegality::Declined { reason, .. } => reason.clone(),
            _ => SafetyDeclineReason::UnsupportedExpression,
        };
        return Err(RangeProofDecline::SafetyNotAdmitted(reason));
    }

    let term_constraint = validate_numeric_policy(candidate.arithmetic_policy.term_policy, false)?;
    let result_constraint =
        validate_numeric_policy(candidate.arithmetic_policy.result_policy, candidate.op.is_arg_extremum())?;

    if descriptor.spec.axes.len() != candidate.axes.len() {
        return Err(RangeProofDecline::AxisDomainNotBoundedInt(0));
    }

    let mut axis_ranges = Vec::with_capacity(descriptor.spec.axes.len());
    for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
        axis_ranges.push(extract_dense_axis_range(axis_index, &axis.domain)?);
    }
    if !descriptor.is_unconstrained
        && matches!(safety.legality, ReuseLegality::GuardedByMaskOnly { .. })
        && let Some(probed) = probe_admitted_axis_ranges(descriptor)
    {
        axis_ranges = probed;
    }

    let constant_range = ExactIntRange::singleton(normalized.constant);
    let mut overall_hull = constant_range;
    let mut table_hull = constant_range;

    let mut unary_ranges = BTreeMap::new();
    let mut unary_eval_ranges = BTreeMap::new();
    for (&axis_index, term) in &normalized.unary {
        let Some(&x_range) = axis_ranges.get(axis_index) else {
            return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
        };
        overall_hull = ExactIntRange::hull(overall_hull, x_range);

        let sq_term = if term.square_coeff != 0 {
            let x_sq = x_range
                .checked_square()
                .ok_or(RangeProofDecline::IntermediateOverflow128)?;
            overall_hull = ExactIntRange::hull(overall_hull, x_sq);
            let scaled = x_sq
                .checked_scale_const(term.square_coeff)
                .ok_or(RangeProofDecline::IntermediateOverflow128)?;
            overall_hull = ExactIntRange::hull(overall_hull, scaled);
            Some(scaled)
        } else {
            None
        };

        let lin_term = if term.linear_coeff != 0 {
            let scaled = x_range
                .checked_scale_const(term.linear_coeff)
                .ok_or(RangeProofDecline::IntermediateOverflow128)?;
            overall_hull = ExactIntRange::hull(overall_hull, scaled);
            Some(scaled)
        } else {
            None
        };

        let (unary_sum, unary_entry_hull) = match (sq_term, lin_term) {
            (Some(sq), Some(lin)) => {
                let sum = sq
                    .checked_add(lin)
                    .ok_or(RangeProofDecline::IntermediateOverflow128)?;
                let entry_hull = ExactIntRange::hull(sum, ExactIntRange::hull(sq, lin));
                (sum, entry_hull)
            }
            (Some(sq), None) => (sq, sq),
            (None, Some(lin)) => (lin, lin),
            (None, None) => {
                let zero = ExactIntRange::singleton(0);
                (zero, zero)
            }
        };

        overall_hull = ExactIntRange::hull(overall_hull, unary_entry_hull);
        table_hull = ExactIntRange::hull(table_hull, unary_entry_hull);
        unary_ranges.insert(axis_index, unary_entry_hull);
        unary_eval_ranges.insert(axis_index, unary_sum);
    }

    let mut pair_ranges = BTreeMap::new();
    let mut pair_eval_ranges = BTreeMap::new();
    for (&(left, right), term) in &normalized.pairs {
        let Some(&lx) = axis_ranges.get(left) else {
            return Err(RangeProofDecline::AxisDomainNotBoundedInt(left));
        };
        let Some(&rx) = axis_ranges.get(right) else {
            return Err(RangeProofDecline::AxisDomainNotBoundedInt(right));
        };
        let prod = lx
            .checked_mul(rx)
            .ok_or(RangeProofDecline::IntermediateOverflow128)?;
        overall_hull = ExactIntRange::hull(overall_hull, prod);

        let pair_term = prod
            .checked_scale_const(term.coeff)
            .ok_or(RangeProofDecline::IntermediateOverflow128)?;
        overall_hull = ExactIntRange::hull(overall_hull, pair_term);

        let pair_entry_hull = ExactIntRange::hull(pair_term, prod);
        table_hull = ExactIntRange::hull(table_hull, pair_entry_hull);
        pair_ranges.insert((left, right), pair_entry_hull);
        pair_eval_ranges.insert((left, right), pair_term);
    }

    let mut acc = constant_range;
    let mut running_total_peak = acc;
    for &axis_index in normalized.unary.keys() {
        let Some(&term_range) = unary_eval_ranges.get(&axis_index) else {
            return Err(RangeProofDecline::AxisDomainNotBoundedInt(axis_index));
        };
        acc = acc
            .checked_add(term_range)
            .ok_or(RangeProofDecline::IntermediateOverflow128)?;
        running_total_peak = ExactIntRange::hull(running_total_peak, acc);
        overall_hull = ExactIntRange::hull(overall_hull, acc);
    }
    for &pair_key in normalized.pairs.keys() {
        let Some(&term_range) = pair_eval_ranges.get(&pair_key) else {
            return Err(RangeProofDecline::AxisDomainNotBoundedInt(pair_key.0));
        };
        acc = acc
            .checked_add(term_range)
            .ok_or(RangeProofDecline::IntermediateOverflow128)?;
        running_total_peak = ExactIntRange::hull(running_total_peak, acc);
        overall_hull = ExactIntRange::hull(overall_hull, acc);
    }

    let final_score_range = acc;
    check_final_fits_carrier(final_score_range, term_constraint)?;
    check_final_fits_carrier(final_score_range, result_constraint)?;

    let carrier_floor = match term_constraint.and_then(|c| c.width_bits) {
        Some(bits) if bits <= 32 => ProvenIntWidth::I32,
        _ => ProvenIntWidth::I64,
    };

    let acc_hull = ExactIntRange::hull(overall_hull, running_total_peak);
    let table_cell_width = select_width_with_carrier_floor(table_hull, target, carrier_floor)?;
    let accumulator_width = select_width_with_carrier_floor(acc_hull, target, carrier_floor)?;

    Ok(IntegerRangeProof {
        authorized_target: target,
        table_cell_width,
        accumulator_width,
        original_store_proven_equivalent: true,
        ranges: FactorIntermediateRanges {
            constant_range,
            unary_ranges,
            pair_ranges,
            running_total_peak,
            final_score_range,
            overall_intermediate_hull: overall_hull,
        },
        preflight: None,
    })
}

fn target_max_width(target: ExecutionTargetContract) -> Result<ProvenIntWidth, RangeProofDecline> {
    match target {
        ExecutionTargetContract::HostExact => Ok(ProvenIntWidth::I128),
        ExecutionTargetContract::DeviceFinite { max_accumulator_bits } => {
            if max_accumulator_bits >= 64 {
                Ok(ProvenIntWidth::I64)
            } else if max_accumulator_bits >= 32 {
                Ok(ProvenIntWidth::I32)
            } else {
                Err(RangeProofDecline::TargetWidthExceeded { target, required_hull: ExactIntRange::singleton(0) })
            }
        }
    }
}

fn simulate_preflight_ranges(
    row_extent: u64,
    term_count_per_row: usize,
    weight: ExactIntRange,
    max_abs: i128,
) -> Option<FactorIntermediateRanges> {
    let x = ExactIntRange::new(-max_abs, max_abs)?;
    if row_extent == 0 || term_count_per_row == 0 || weight == ExactIntRange::singleton(0) {
        let zero = ExactIntRange::singleton(0);
        return Some(FactorIntermediateRanges {
            constant_range: zero,
            unary_ranges: BTreeMap::new(),
            pair_ranges: BTreeMap::new(),
            running_total_peak: zero,
            final_score_range: zero,
            overall_intermediate_hull: ExactIntRange::hull(zero, x),
        });
    }

    let k = i128::try_from(term_count_per_row).ok()?;
    let pair_count_usize = term_count_per_row.checked_mul(term_count_per_row - 1)? / 2;
    let pair_count = i128::try_from(pair_count_usize).ok()?;
    let rows = i128::try_from(row_extent).ok()?;

    let x_sq = x.checked_square()?;
    let x_pair = x.checked_mul(x)?;
    let two_x_pair = x_pair.checked_scale_const(2)?;

    let w_sq = x_sq.checked_mul(weight)?;
    let w_pair = two_x_pair.checked_mul(weight)?;

    let unary_sum_per_row = w_sq.checked_scale_const(k)?;
    let pair_sum_per_row = w_pair.checked_scale_const(pair_count)?;
    let row_total = unary_sum_per_row.checked_add(pair_sum_per_row)?;
    let all_rows_total = row_total.checked_scale_const(rows)?;

    let res_sum = x.checked_scale_const(k)?;
    let res_sq = res_sum.checked_square()?;
    let w_res_sq = res_sq.checked_mul(weight)?;
    let all_rows_unfactored = w_res_sq.checked_scale_const(rows)?;

    let mut hull = x;
    for part in [
        x_sq,
        x_pair,
        two_x_pair,
        w_sq,
        w_pair,
        unary_sum_per_row,
        pair_sum_per_row,
        row_total,
        all_rows_total,
        res_sum,
        res_sq,
        w_res_sq,
        all_rows_unfactored,
    ] {
        hull = ExactIntRange::hull(hull, part);
    }

    let zero = ExactIntRange::singleton(0);
    let running_total_peak = ExactIntRange::hull(zero, ExactIntRange::hull(all_rows_total, all_rows_unfactored));

    let mut unary_ranges = BTreeMap::new();
    for axis in 0..term_count_per_row {
        unary_ranges.insert(axis, w_sq);
    }
    let mut pair_ranges = BTreeMap::new();
    if term_count_per_row >= 2 {
        pair_ranges.insert((0, 1), ExactIntRange::hull(w_pair, x_pair));
    }

    Some(FactorIntermediateRanges {
        constant_range: zero,
        unary_ranges,
        pair_ranges,
        running_total_peak,
        final_score_range: ExactIntRange::hull(all_rows_total, all_rows_unfactored),
        overall_intermediate_hull: hull,
    })
}

/// Derive a conservative dynamic preflight guard bounding proven read-only tensor inputs.
///
/// # Errors
/// Returns [`RangeProofDecline`] if any tensor input is not proven read-only (`UnsafeDynamicPreflight`),
/// `weight_bound` is inverted, or even `[-1, 1]` exceeds `target`'s accumulator ceiling (`TargetWidthExceeded`).
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn prove_dynamic_row_sum_preflight(
    row_extent: u64,
    term_count_per_row: usize,
    tensor_inputs: &[(DefId, InputStability)],
    weight_bound: Option<ExactIntRange>,
    target: ExecutionTargetContract,
) -> Result<IntegerRangeProof, RangeProofDecline> {
    for (def_id, stability) in tensor_inputs {
        if !matches!(stability, InputStability::ProvenReadOnlyContainer { .. }) {
            return Err(RangeProofDecline::UnsafeDynamicPreflight(*def_id));
        }
    }

    let weight = weight_bound.unwrap_or_else(|| ExactIntRange::singleton(1));
    if weight.lo > weight.hi {
        return Err(RangeProofDecline::DynamicInputBoundsTooWide { target });
    }

    let max_width = target_max_width(target)?;
    let max_limit = u128::try_from(max_width.max_value()).unwrap_or(0);
    if max_limit == 0 {
        return Err(RangeProofDecline::TargetWidthExceeded { target, required_hull: ExactIntRange::singleton(0) });
    }

    let Some(min_ranges) = simulate_preflight_ranges(row_extent, term_count_per_row, weight, 1) else {
        return Err(RangeProofDecline::TargetWidthExceeded {
            target,
            required_hull: ExactIntRange { lo: i128::MIN, hi: i128::MAX },
        });
    };
    if !max_width.fits(min_ranges.overall_intermediate_hull) {
        return Err(RangeProofDecline::TargetWidthExceeded {
            target,
            required_hull: min_ranges.overall_intermediate_hull,
        });
    }

    let mut lo = 1u128;
    let mut hi = max_limit;
    let mut best_ranges = min_ranges;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let fits = i128::try_from(mid)
            .ok()
            .and_then(|m| simulate_preflight_ranges(row_extent, term_count_per_row, weight, m))
            .filter(|ranges| max_width.fits(ranges.overall_intermediate_hull));
        if let Some(ranges) = fits {
            lo = mid;
            best_ranges = ranges;
        } else {
            hi = mid - 1;
        }
    }

    let best_m = i128::try_from(lo).map_err(|_| RangeProofDecline::IntermediateOverflow128)?;
    let allowed_range = ExactIntRange { lo: -best_m, hi: best_m };

    let input_guards = tensor_inputs
        .iter()
        .map(|(def_id, _)| DynamicInputBounds {
            tensor_def_id: *def_id,
            allowed_range,
            provenance_safe_to_preflight: true,
        })
        .collect();

    let cell_hull = best_ranges
        .unary_ranges
        .values()
        .chain(best_ranges.pair_ranges.values())
        .copied()
        .fold(best_ranges.constant_range, ExactIntRange::hull);
    let acc_hull = ExactIntRange::hull(best_ranges.overall_intermediate_hull, best_ranges.running_total_peak);

    let floor = match target {
        ExecutionTargetContract::HostExact | ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64.. } => {
            ProvenIntWidth::I64
        }
        ExecutionTargetContract::DeviceFinite { .. } => ProvenIntWidth::I32,
    };

    let table_cell_width = select_width_with_carrier_floor(cell_hull, target, floor)?;
    let accumulator_width = select_width_with_carrier_floor(acc_hull, target, floor)?;

    Ok(IntegerRangeProof {
        authorized_target: target,
        table_cell_width,
        accumulator_width,
        original_store_proven_equivalent: true,
        ranges: best_ranges,
        preflight: Some(DynamicPreflightGuard { row_extent, input_guards }),
    })
}

/// Validate target authorization and evaluate optional dynamic preflight bounds for dispatch.
///
/// # Errors
/// Returns [`RangeProofDecline::TargetWidthExceeded`] when `proof` was not proven for `requested`.
#[allow(dead_code)] // Consumed by downstream optimization phases and tests.
pub fn select_host_or_device_route(
    proof: &IntegerRangeProof,
    requested: ExecutionTargetContract,
    observed: Option<&FxHashMap<DefId, ExactIntRange>>,
) -> Result<RuntimePreflightDecision, RangeProofDecline> {
    if !proof.authorizes(requested) {
        return Err(RangeProofDecline::TargetWidthExceeded {
            target: requested,
            required_hull: proof.ranges.overall_intermediate_hull,
        });
    }
    match (&proof.preflight, observed) {
        (Some(guard), Some(obs)) => Ok(guard.check_runtime_inputs(obs)),
        (Some(guard), None) => match guard.input_guards.first() {
            Some(first) => Ok(RuntimePreflightDecision::FallbackToOriginal { failing_tensor: first.tensor_def_id }),
            None => Ok(RuntimePreflightDecision::AdmitFactored),
        },
        (None, _) => Ok(RuntimePreflightDecision::AdmitFactored),
    }
}
