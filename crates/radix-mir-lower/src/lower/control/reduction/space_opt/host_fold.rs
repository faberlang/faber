//! Full, unpruned streaming host extrema folding over prepared factor tables.
//!
//! Streams valid dense space ordinals over [`PreparedHostFactorTables`] without materializing
//! full-grid score buffers or per-point `Point` aggregates inside the loop, retaining the earliest
//! declaration-order winner on ties across both sequential and partitioned folds.

use super::super::{ReductionBucketSetup, ReductionExpr, TensorReductionResult};
use super::candidate::{NumericArithmeticPolicy, SpaceExtremumCandidate, SpaceExtremumOp, body_has_effects};
use super::deps::DependencyBudget;
use super::host_prep::{HostFactorPrepRequest, HostFactorSource, HostPrepDecline, PreparedHostFactorTables};
use super::normalize::NormalizeBudget;
use super::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
    prove_dynamic_row_sum_preflight, prove_normalized_quadratic_ranges,
};
use super::row_factors::{RowAtomSource, RowExtentSpec, RowFactorPlan, RowWeightTerm};
use super::safety::{InputStability, SafetyInputFacts, SpaceSafetyReport};
use crate::lower::expr::HirExpressionLoweringVisitor;
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{FunctionBuilder, LocalBinding, MirLocalDecl, ReductionBucket};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirReductionOp, HirStatement, HirStatementKind};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirIntrinsic, MirLocalId, MirOperand,
    MirPlace, MirTerminatorKind, MirType,
};
use radix_types::{IntPolicy, NumericWidth, Primitive, SpaceRef, Type, TypeId, TypeTable};

/// Internal execution route selector (not exposed as a user-facing CLI flag).
#[allow(dead_code)] // Consumed by Phase 3.2 route-mode harness and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostSpaceOptRouteMode {
    Direct,
    Factored,
}

/// Partial extremum fold state carrying bucket validity and winning source ordinal.
#[derive(Clone)]
pub(in crate::lower) struct HostFactoredPartial {
    pub op: SpaceExtremumOp,
    pub bucket: ReductionBucket,
    /// Dense source ordinal (`0..capacity`) of the current winning member (valid iff `bucket.seen`).
    pub winner_ordinal: MirLocalId,
    pub term_ty: MirType,
    pub accumulator_ty: MirType,
}

/// Request for streaming a whole-space or partitioned extremum fold over prepared factor tables.
pub(in crate::lower) struct HostFactoredFoldRequest<'a> {
    pub reduction: ReductionExpr<'a>,
    pub candidate: &'a SpaceExtremumCandidate,
    pub descriptor: &'a SpaceLoweringDescriptor,
    pub tables: &'a PreparedHostFactorTables,
    /// Optional dense ordinal slice `[start, end)` for partitioned execution tests; `None` walks `0..capacity`.
    pub ordinal_range: Option<(u64, u64)>,
    /// Optional internal `i64` local incremented once per valid admitted member visited (after membership check).
    pub visit_counter: Option<MirLocalId>,
}

/// Structured decline returned before emitting any MIR when factored folding cannot apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostFoldDecline {
    UnsupportedOperator,
    CapacityOverflow,
    OrdinalRangeInvalid {
        start: u64,
        end: u64,
        capacity: u64,
    },
    MissingType(&'static str),
    MissingTermType,
    MissingResultType,
    WidthConversionUnsupported,
    #[allow(dead_code)] // Retained as structured diagnostic variant for callers inspecting route failures.
    PrepDeclined(HostPrepDecline),
}

impl From<HostPrepDecline> for HostFoldDecline {
    fn from(value: HostPrepDecline) -> Self {
        Self::PrepDeclined(value)
    }
}

/// Fold result operand and CFG trace metadata for MIR inspection.
#[allow(dead_code)] // Consumed by Phase 3.2 route-mode harness and MIR tests.
#[derive(Debug, Clone)]
pub struct HostFactoredFoldResult {
    pub operand: MirOperand,
    pub fold_entry_block: MirBlockId,
    pub fold_exit_block: MirBlockId,
    pub point_loop_blocks: Vec<MirBlockId>,
}

/// Options governing internal route-mode harness execution.
pub(in crate::lower) struct HostRouteOptions<'a> {
    pub mode: HostSpaceOptRouteMode,
    pub max_scratch_bytes: u64,
    pub dynamic_row_extent_expr: Option<&'a HirExpression>,
    pub visit_counter: Option<MirLocalId>,
    pub preflight_override: Option<IntegerRangeProof>,
}

pub(super) struct ValidatedFoldInputs {
    pub(super) op: SpaceExtremumOp,
    pub(super) hir_op: HirReductionOp,
    pub(super) start_i64: i64,
    pub(super) end_i64: i64,
    pub(super) extents_i64: Vec<i64>,
    pub(super) strides_i64: Vec<i64>,
    pub(super) term_id: TypeId,
    pub(super) term_ty: MirType,
    pub(super) accumulator_ty: MirType,
    pub(super) acc_id: TypeId,
    pub(super) acc_ty: MirType,
    pub(super) int_ty: MirType,
    pub(super) bool_ty: MirType,
}

const fn to_hir_op(op: SpaceExtremumOp) -> HirReductionOp {
    match op {
        SpaceExtremumOp::Min => HirReductionOp::Min,
        SpaceExtremumOp::Max => HirReductionOp::Max,
        SpaceExtremumOp::ArgMin => HirReductionOp::ArgMin,
        SpaceExtremumOp::ArgMax => HirReductionOp::ArgMax,
    }
}

fn from_hir_op(op: HirReductionOp) -> Result<SpaceExtremumOp, HostFoldDecline> {
    match op {
        HirReductionOp::Min => Ok(SpaceExtremumOp::Min),
        HirReductionOp::Max => Ok(SpaceExtremumOp::Max),
        HirReductionOp::ArgMin => Ok(SpaceExtremumOp::ArgMin),
        HirReductionOp::ArgMax => Ok(SpaceExtremumOp::ArgMax),
        _ => Err(HostFoldDecline::UnsupportedOperator),
    }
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

pub(super) fn is_supported_integer_term(types: &TypeTable, term_id: TypeId) -> bool {
    let peeled = peel_aliases_and_access(types, term_id);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        Type::Primitive(Primitive::Unsigned) => false,
        Type::SizedNumeric(Primitive::Int, width) => {
            if *width == NumericWidth::Inf {
                true
            } else if width.is_signed_int() {
                width.int_bit_width().is_some_and(|bits| bits <= 64)
            } else if width.is_unsigned_int() {
                width.int_bit_width().is_some_and(|bits| bits <= 32)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn result_matches_integer_term(types: &TypeTable, op: SpaceExtremumOp, result_id: TypeId, term_id: TypeId) -> bool {
    if op.is_arg_extremum() {
        return true;
    }
    let peeled_res = peel_aliases_and_access(types, result_id);
    let inner_res = types.nullable_inner(peeled_res).unwrap_or(peeled_res);
    let inner_res = peel_aliases_and_access(types, inner_res);
    let peeled_term = peel_aliases_and_access(types, term_id);
    types.equals(inner_res, peeled_term)
}

fn extract_term_type(body: &HirBlock) -> Option<TypeId> {
    struct TermType(Option<TypeId>);
    impl HirVisitor for TermType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                self.0 = value.ty;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if !matches!(
                expr.kind,
                HirExpressionKind::Closure(..)
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Sort { .. }
            ) {
                walk_expr(self, expr);
            }
        }
    }
    let mut term = TermType(None);
    term.visit_block(body);
    term.0
        .or_else(|| body.expr.as_ref().and_then(|tail| tail.ty))
}

pub(super) fn collect_inner_sum_row_vars(body: Option<&HirBlock>, out: &mut Vec<DefId>) {
    struct RowVarFinder<'a>(&'a mut Vec<DefId>);
    impl HirVisitor for RowVarFinder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { op: HirReductionOp::Sum, binding: Some((row_id, _)), .. } = &expr.kind
                && !self.0.contains(row_id)
            {
                self.0.push(*row_id);
            }
            walk_expr(self, expr);
        }
    }
    if let Some(body) = body {
        let mut finder = RowVarFinder(out);
        finder.visit_block(body);
    }
}

#[derive(Clone, Copy)]
enum HostCarrierBound {
    Unbounded,
    Bounded { lo: i128, hi: i128 },
}

fn signed_carrier_bounds(bits: u16) -> Option<(i128, i128)> {
    if bits == 0 || bits > 64 {
        return None;
    }
    let half = 1i128 << (bits - 1);
    Some((-half, half - 1))
}

fn unsigned_carrier_bounds(bits: u16) -> Option<(i128, i128)> {
    if bits == 0 || bits > 32 {
        return None;
    }
    let hi = (1i128 << bits) - 1;
    Some((0, hi))
}

fn classify_host_carrier_bound(
    policy: NumericArithmeticPolicy,
    allow_non_numeric_other: bool,
) -> Option<Option<HostCarrierBound>> {
    match policy {
        NumericArithmeticPolicy::ExactSignedInt { width_bits, policy: int_policy, ranged } => {
            if ranged
                || matches!(
                    int_policy,
                    Some(IntPolicy::Wrapping | IntPolicy::Saturating | IntPolicy::Trapping)
                )
            {
                return None;
            }
            let bits = width_bits?;
            let (lo, hi) = signed_carrier_bounds(bits)?;
            Some(Some(HostCarrierBound::Bounded { lo, hi }))
        }
        NumericArithmeticPolicy::ExactUnsignedInt { width_bits, policy: int_policy, ranged } => {
            if ranged
                || matches!(
                    int_policy,
                    Some(IntPolicy::Wrapping | IntPolicy::Saturating | IntPolicy::Trapping)
                )
            {
                return None;
            }
            let bits = width_bits?;
            let (lo, hi) = unsigned_carrier_bounds(bits)?;
            Some(Some(HostCarrierBound::Bounded { lo, hi }))
        }
        NumericArithmeticPolicy::UnboundedInt => Some(Some(HostCarrierBound::Unbounded)),
        NumericArithmeticPolicy::Other(_) if allow_non_numeric_other => Some(None),
        NumericArithmeticPolicy::Float { .. }
        | NumericArithmeticPolicy::ExactRational
        | NumericArithmeticPolicy::Other(_) => None,
    }
}

fn intersect_host_bounds(a: HostCarrierBound, b: Option<HostCarrierBound>) -> HostCarrierBound {
    match (a, b) {
        (bound, None) | (bound, Some(HostCarrierBound::Unbounded)) => bound,
        (HostCarrierBound::Unbounded, Some(bound)) => bound,
        (HostCarrierBound::Bounded { lo: alo, hi: ahi }, Some(HostCarrierBound::Bounded { lo: blo, hi: bhi })) => {
            HostCarrierBound::Bounded { lo: alo.max(blo), hi: ahi.min(bhi) }
        }
    }
}

fn range_fits_bounds(range: ExactIntRange, lo: i128, hi: i128) -> bool {
    range.lo <= range.hi && range.lo >= lo && range.hi <= hi
}

struct RowSumFactorRangeSummary {
    ranges: FactorIntermediateRanges,
    unfactored_total: ExactIntRange,
}

fn compute_row_sum_factor_ranges_inner(
    plan: &RowFactorPlan,
    row_extent: u64,
    weight: i128,
    m: i128,
    width_lo: i128,
    width_hi: i128,
) -> Option<RowSumFactorRangeSummary> {
    if plan.constant_recipe.scalar_constant != 0 || plan.residuals.len() > 1 {
        return None;
    }
    let x = m.checked_neg().and_then(|lo| ExactIntRange::new(lo, m))?;
    if !range_fits_bounds(x, width_lo, width_hi) {
        return None;
    }
    let zero = ExactIntRange::singleton(0);
    if !range_fits_bounds(zero, width_lo, width_hi) {
        return None;
    }

    let rows_i128 = i128::from(row_extent);
    if rows_i128 == 0 || plan.residuals.is_empty() {
        let mut unary_ranges = std::collections::BTreeMap::new();
        for &axis_index in &plan.present_unary_axes {
            unary_ranges.insert(axis_index, zero);
        }
        let mut pair_ranges = std::collections::BTreeMap::new();
        for &(left, right) in &plan.present_pairs {
            if left >= right {
                return None;
            }
            pair_ranges.insert((left, right), zero);
        }
        return Some(RowSumFactorRangeSummary {
            ranges: FactorIntermediateRanges {
                constant_range: zero,
                unary_ranges,
                pair_ranges,
                running_total_peak: zero,
                final_score_range: zero,
                overall_intermediate_hull: ExactIntRange::hull(zero, x),
            },
            unfactored_total: zero,
        });
    }

    let res = &plan.residuals[0];
    for atom in &res.constant_atoms {
        if !matches!(atom.coeff, -1 | 1) || !matches!(atom.source, RowAtomSource::RowOnlyRead(_)) {
            return None;
        }
    }
    for atoms in res.axis_atoms.values() {
        for atom in atoms {
            if !matches!(atom.coeff, -1 | 1) || !matches!(atom.source, RowAtomSource::AxisRead(_)) {
                return None;
            }
        }
    }

    let Ok(k_c) = i128::try_from(res.constant_atoms.len()) else {
        return None;
    };
    let c_range = x.checked_scale_const(k_c)?;
    let c_sq = c_range.checked_square()?;
    let w_c_sq = c_sq.checked_scale_const(weight)?;
    let const_total = w_c_sq.checked_scale_const(rows_i128)?;
    let mut hull = x;
    for part in [c_range, c_sq, w_c_sq, const_total] {
        if !range_fits_bounds(part, width_lo, width_hi) {
            return None;
        }
        hull = ExactIntRange::hull(hull, part);
    }

    let mut total_atoms = k_c;
    let mut running = const_total;
    let mut running_peak = const_total;
    let mut axis_ranges = std::collections::BTreeMap::new();

    for (&axis_index, atoms) in &res.axis_atoms {
        let Ok(k_a) = i128::try_from(atoms.len()) else {
            return None;
        };
        total_atoms = total_atoms.checked_add(k_a)?;
        let u_a = x.checked_scale_const(k_a)?;
        if !range_fits_bounds(u_a, width_lo, width_hi) {
            return None;
        }
        hull = ExactIntRange::hull(hull, u_a);
        axis_ranges.insert(axis_index, u_a);
    }

    let mut unary_ranges = std::collections::BTreeMap::new();
    for &axis_index in &plan.present_unary_axes {
        let &u_a = axis_ranges.get(&axis_index)?;
        let u_sq = u_a.checked_square()?;
        let c_u = c_range.checked_mul(u_a)?;
        let two_c_u = c_u.checked_scale_const(2)?;
        let unary_inner = u_sq.checked_add(two_c_u)?;
        let w_unary = unary_inner.checked_scale_const(weight)?;
        let unary_total = w_unary.checked_scale_const(rows_i128)?;
        for part in [u_a, u_sq, c_u, two_c_u, unary_inner, w_unary, unary_total] {
            if !range_fits_bounds(part, width_lo, width_hi) {
                return None;
            }
            hull = ExactIntRange::hull(hull, part);
        }
        running = running.checked_add(unary_total)?;
        if !range_fits_bounds(running, width_lo, width_hi) {
            return None;
        }
        hull = ExactIntRange::hull(hull, running);
        running_peak = ExactIntRange::hull(running_peak, running);
        unary_ranges.insert(axis_index, unary_total);
    }

    let mut pair_ranges = std::collections::BTreeMap::new();
    for &(left, right) in &plan.present_pairs {
        if left >= right {
            return None;
        }
        let (&u_l, &u_r) = (axis_ranges.get(&left)?, axis_ranges.get(&right)?);
        let prod = u_l.checked_mul(u_r)?;
        let two_prod = prod.checked_scale_const(2)?;
        let w_pair = two_prod.checked_scale_const(weight)?;
        let pair_total = w_pair.checked_scale_const(rows_i128)?;
        for part in [prod, two_prod, w_pair, pair_total] {
            if !range_fits_bounds(part, width_lo, width_hi) {
                return None;
            }
            hull = ExactIntRange::hull(hull, part);
        }
        running = running.checked_add(pair_total)?;
        if !range_fits_bounds(running, width_lo, width_hi) {
            return None;
        }
        hull = ExactIntRange::hull(hull, running);
        running_peak = ExactIntRange::hull(running_peak, running);
        pair_ranges.insert((left, right), pair_total);
    }

    let res_sum = x.checked_scale_const(total_atoms)?;
    let res_sq = res_sum.checked_square()?;
    let w_res_sq = res_sq.checked_scale_const(weight)?;
    let unfactored_total = w_res_sq.checked_scale_const(rows_i128)?;
    for part in [res_sum, res_sq, w_res_sq, unfactored_total] {
        if !range_fits_bounds(part, width_lo, width_hi) {
            return None;
        }
        hull = ExactIntRange::hull(hull, part);
    }

    let final_score_range = ExactIntRange::hull(running, unfactored_total);
    let running_total_peak = ExactIntRange::hull(running_peak, unfactored_total);
    Some(RowSumFactorRangeSummary {
        ranges: FactorIntermediateRanges {
            constant_range: const_total,
            unary_ranges,
            pair_ranges,
            running_total_peak,
            final_score_range,
            overall_intermediate_hull: hull,
        },
        unfactored_total,
    })
}

fn check_row_sum_m_fits(
    plan: &RowFactorPlan,
    row_extent: u64,
    weight: i128,
    m: i128,
    width_lo: i128,
    width_hi: i128,
    score_lo: i128,
    score_hi: i128,
) -> bool {
    let Some(summary) = compute_row_sum_factor_ranges_inner(plan, row_extent, weight, m, width_lo, width_hi) else {
        return false;
    };
    range_fits_bounds(summary.unfactored_total, score_lo, score_hi)
}

/// Compute exact worst-case `FactorIntermediateRanges` keyed by actual space axes for a guarded
/// `RowSum` plan over `row_extent` rows when every captured input element satisfies `|input| <= m`.
pub(super) fn compute_row_sum_full_factor_ranges(
    plan: &RowFactorPlan,
    row_extent: u64,
    weight: i128,
    m: i128,
    width: ProvenIntWidth,
) -> Option<FactorIntermediateRanges> {
    compute_row_sum_factor_ranges_inner(plan, row_extent, weight, m, width.min_value(), width.max_value())
        .map(|summary| summary.ranges)
}

/// Derive full-summed axis-keyed `FactorIntermediateRanges` from a proven guarded `RowSum`
/// [`IntegerRangeProof`] when `proof.preflight` bounds every captured tensor input.
pub(super) fn compute_guarded_row_sum_full_ranges(
    plan: &RowFactorPlan,
    proof: &IntegerRangeProof,
) -> Option<FactorIntermediateRanges> {
    let guard = proof.preflight.as_ref()?;
    if let RowExtentSpec::Static(n) = plan.row_extent
        && n > guard.row_extent
    {
        return None;
    }
    let weight = match plan.residuals.as_slice() {
        [] => 1i128,
        [res] => match &res.weight {
            None => 1i128,
            Some(RowWeightTerm::Constant(0)) if guard.row_extent > 0 => return None,
            Some(RowWeightTerm::Constant(c)) => *c,
            Some(RowWeightTerm::RowRead(_)) => return None,
        },
        _ => return None,
    };

    let mut max_abs = 0u128;
    for input in &guard.input_guards {
        if !input.provenance_safe_to_preflight || input.allowed_range.lo > input.allowed_range.hi {
            return None;
        }
        let abs = input
            .allowed_range
            .lo
            .unsigned_abs()
            .max(input.allowed_range.hi.unsigned_abs());
        max_abs = max_abs.max(abs);
    }

    let has_guard = |tensor_id: DefId| {
        guard
            .input_guards
            .iter()
            .any(|g| g.tensor_def_id == tensor_id)
    };
    for &tensor_id in &plan.captured_tensors {
        if !has_guard(tensor_id) {
            return None;
        }
    }
    for res in &plan.residuals {
        if let Some(RowWeightTerm::RowRead(read)) = &res.weight
            && !has_guard(read.tensor_def_id)
        {
            return None;
        }
        for atom in &res.constant_atoms {
            if let RowAtomSource::RowOnlyRead(read) = &atom.source
                && !has_guard(read.tensor_def_id)
            {
                return None;
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if let RowAtomSource::AxisRead(read) = &atom.source
                    && !has_guard(read.tensor_def_id)
                {
                    return None;
                }
            }
        }
    }

    let m = i128::try_from(max_abs).ok()?;
    compute_row_sum_full_factor_ranges(plan, guard.row_extent, weight, m, proof.table_cell_width)
}

pub(super) fn prove_row_plan_for_host(
    candidate: &SpaceExtremumCandidate,
    plan: &RowFactorPlan,
    safety: &SpaceSafetyReport,
) -> Option<IntegerRangeProof> {
    let RowExtentSpec::Static(row_extent) = plan.row_extent else {
        return None;
    };
    prove_row_plan_for_host_with_extent(candidate, plan, safety, row_extent)
}

pub(super) fn prove_row_plan_for_host_with_extent(
    candidate: &SpaceExtremumCandidate,
    plan: &RowFactorPlan,
    safety: &SpaceSafetyReport,
    row_extent: u64,
) -> Option<IntegerRangeProof> {
    if plan.constant_recipe.scalar_constant != 0 {
        return None;
    }
    let term_bound = classify_host_carrier_bound(candidate.arithmetic_policy.term_policy, false)??;
    let res_bound_opt =
        classify_host_carrier_bound(candidate.arithmetic_policy.result_policy, candidate.op.is_arg_extremum())?;
    let score_bound = intersect_host_bounds(term_bound, res_bound_opt);

    let (weight, weight_bound) = match plan.residuals.as_slice() {
        [] => (1i128, None),
        [res] => match &res.weight {
            None => (1i128, None),
            Some(RowWeightTerm::Constant(0)) if row_extent > 0 => return None,
            Some(RowWeightTerm::Constant(c)) => (*c, Some(ExactIntRange::singleton(*c))),
            Some(RowWeightTerm::RowRead(_)) => return None,
        },
        _ => return None,
    };

    let mut term_count_per_row = 0usize;
    if let Some(res) = plan.residuals.first() {
        for atom in &res.constant_atoms {
            if !matches!(atom.coeff, -1 | 1) || !matches!(atom.source, RowAtomSource::RowOnlyRead(_)) {
                return None;
            }
            term_count_per_row += 1;
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if !matches!(atom.coeff, -1 | 1) || !matches!(atom.source, RowAtomSource::AxisRead(_)) {
                    return None;
                }
                term_count_per_row += 1;
            }
        }
    }

    let mut tensor_inputs = Vec::with_capacity(plan.captured_tensors.len());
    for &tensor_id in &plan.captured_tensors {
        let stability = safety.captured_inputs.get(&tensor_id)?.clone();
        if !matches!(stability, InputStability::ProvenReadOnlyContainer { .. }) {
            return None;
        }
        tensor_inputs.push((tensor_id, stability));
    }

    let mut proof = prove_dynamic_row_sum_preflight(
        row_extent,
        term_count_per_row,
        &tensor_inputs,
        weight_bound,
        ExecutionTargetContract::HostExact,
    )
    .ok()?;

    let (chosen_width, width_lo, width_hi, score_lo, score_hi) = match score_bound {
        HostCarrierBound::Unbounded => (
            ProvenIntWidth::I128,
            ProvenIntWidth::I128.min_value(),
            ProvenIntWidth::I128.max_value(),
            i128::MIN,
            i128::MAX,
        ),
        HostCarrierBound::Bounded { lo: s_lo, hi: s_hi } => {
            if s_lo > s_hi {
                return None;
            }
            (
                ProvenIntWidth::I64,
                ProvenIntWidth::I64.min_value(),
                ProvenIntWidth::I64.max_value(),
                s_lo,
                s_hi,
            )
        }
    };

    let guard = proof.preflight.as_mut()?;
    let mut hi_cap = i128::MAX;
    for input in &guard.input_guards {
        if input.allowed_range.hi < 1 || input.allowed_range.lo > -1 {
            return None;
        }
        hi_cap = hi_cap
            .min(input.allowed_range.hi)
            .min(input.allowed_range.lo.saturating_neg());
    }
    if hi_cap < 1 || !check_row_sum_m_fits(plan, row_extent, weight, 1, width_lo, width_hi, score_lo, score_hi) {
        return None;
    }

    let mut lo = 1i128;
    let mut hi = hi_cap;
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if check_row_sum_m_fits(plan, row_extent, weight, mid, width_lo, width_hi, score_lo, score_hi) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let tightened = ExactIntRange { lo: -lo, hi: lo };
    for input in &mut guard.input_guards {
        input.allowed_range = tightened;
    }
    proof.table_cell_width = chosen_width;
    proof.accumulator_width = chosen_width;
    Some(proof)
}

pub(super) enum PreparedFoldPlan {
    Scalar(super::normalize::NormalizedQuadratic, IntegerRangeProof),
    RowSum(RowFactorPlan, IntegerRangeProof),
}

impl FunctionBuilder<'_> {
    fn validate_common_fold_preconditions(
        &self,
        reduction: ReductionExpr<'_>,
        candidate: &SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        cell_width: ProvenIntWidth,
        accumulator_width: ProvenIntWidth,
    ) -> Result<(SpaceExtremumOp, HirReductionOp, TypeId, TypeId, TypeId), HostFoldDecline> {
        if self.storage.frontier.current().is_none() || !self.current_is_open() {
            return Err(HostFoldDecline::UnsupportedOperator);
        }
        let hir_op = reduction.op;
        let op = from_hir_op(hir_op)?;
        if op != candidate.op {
            return Err(HostFoldDecline::UnsupportedOperator);
        }
        if reduction.group.is_some()
            || !reduction.lockstep.is_empty()
            || reduction.filum.is_some()
            || reduction.filter.is_some()
        {
            return Err(HostFoldDecline::UnsupportedOperator);
        }
        if descriptor.rank() != descriptor.spec.axes.len() {
            return Err(HostFoldDecline::CapacityOverflow);
        }
        let capacity_u128 = descriptor.capacity();
        if u64::try_from(capacity_u128).is_err() || i64::try_from(capacity_u128).is_err() {
            return Err(HostFoldDecline::CapacityOverflow);
        }
        for &ext in descriptor.extents() {
            if i64::try_from(ext).is_err() {
                return Err(HostFoldDecline::CapacityOverflow);
            }
        }
        for &stride in descriptor.dense_strides() {
            if i64::try_from(stride).is_err() {
                return Err(HostFoldDecline::CapacityOverflow);
            }
        }

        let result_id = reduction
            .expr
            .ty
            .ok_or(HostFoldDecline::MissingResultType)?;
        let term_id = reduction
            .body
            .and_then(extract_term_type)
            .ok_or(HostFoldDecline::MissingTermType)?;
        if !is_supported_integer_term(self.types, term_id)
            || !result_matches_integer_term(self.types, op, result_id, term_id)
        {
            return Err(HostFoldDecline::WidthConversionUnsupported);
        }

        if op.is_arg_extremum()
            && self
                .types
                .find_equal(&Type::Point(SpaceRef::Named(descriptor.space_def_id)))
                .is_none()
        {
            return Err(HostFoldDecline::MissingType("point type"));
        }

        let int_id = self.types.primitive(Primitive::Int);
        if self.types.find_array(int_id).is_none() {
            return Err(HostFoldDecline::MissingType("host factor index array"));
        }
        if cell_width > accumulator_width {
            return Err(HostFoldDecline::WidthConversionUnsupported);
        }
        let acc_id = match accumulator_width {
            ProvenIntWidth::I32 | ProvenIntWidth::I64 => int_id,
            ProvenIntWidth::I128 => self
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::SignedBits(128))
                .ok_or(HostFoldDecline::WidthConversionUnsupported)?,
        };

        Ok((op, hir_op, term_id, acc_id, int_id))
    }

    pub(super) fn validate_fold_inputs(
        &self,
        request: &HostFactoredFoldRequest<'_>,
    ) -> Result<ValidatedFoldInputs, HostFoldDecline> {
        let (op, hir_op, term_id, acc_id, int_id) = self.validate_common_fold_preconditions(
            request.reduction,
            request.candidate,
            request.descriptor,
            request.tables.cell_width,
            request.tables.accumulator_width,
        )?;

        let capacity_u64 =
            u64::try_from(request.descriptor.capacity()).map_err(|_| HostFoldDecline::CapacityOverflow)?;
        let (start, end) = request.ordinal_range.unwrap_or((0, capacity_u64));
        if start > end || end > capacity_u64 {
            return Err(HostFoldDecline::OrdinalRangeInvalid { start, end, capacity: capacity_u64 });
        }
        let start_i64 = i64::try_from(start).map_err(|_| HostFoldDecline::CapacityOverflow)?;
        let end_i64 = i64::try_from(end).map_err(|_| HostFoldDecline::CapacityOverflow)?;

        if request.tables.layout.extents != request.descriptor.extents() {
            return Err(HostFoldDecline::CapacityOverflow);
        }
        let rank = request.descriptor.rank();
        if i64::try_from(request.tables.layout.logical_cell_count).is_err()
            || i64::try_from(request.tables.layout.constant.offset_cells).is_err()
        {
            return Err(HostFoldDecline::CapacityOverflow);
        }
        for (&axis_index, slice) in &request.tables.layout.unary {
            if axis_index >= rank || i64::try_from(slice.slice.offset_cells).is_err() {
                return Err(HostFoldDecline::CapacityOverflow);
            }
        }
        for (&(left, right), slice) in &request.tables.layout.pairs {
            if left >= right
                || right >= rank
                || i64::try_from(slice.slice.offset_cells).is_err()
                || i64::try_from(slice.right_extent).is_err()
            {
                return Err(HostFoldDecline::CapacityOverflow);
            }
        }

        let mut extents_i64 = Vec::with_capacity(rank);
        for &ext in request.descriptor.extents() {
            extents_i64.push(i64::try_from(ext).map_err(|_| HostFoldDecline::CapacityOverflow)?);
        }
        let mut strides_i64 = Vec::with_capacity(rank);
        for &stride in request.descriptor.dense_strides() {
            strides_i64.push(i64::try_from(stride).map_err(|_| HostFoldDecline::CapacityOverflow)?);
        }

        let bool_id = self.types.primitive(Primitive::Bool);
        let term_ty = MirType::semantic(term_id);
        Ok(ValidatedFoldInputs {
            op,
            hir_op,
            start_i64,
            end_i64,
            extents_i64,
            strides_i64,
            term_id,
            term_ty,
            accumulator_ty: term_ty,
            acc_id,
            acc_ty: MirType::semantic(acc_id),
            int_ty: MirType::semantic(int_id),
            bool_ty: MirType::semantic(bool_id),
        })
    }

    pub(super) fn emit_convert_score(
        &mut self,
        operand: MirOperand,
        src_id: TypeId,
        dst_id: TypeId,
        span: Span,
    ) -> MirOperand {
        if self.types.equals(src_id, dst_id) {
            return operand;
        }
        let dst_ty = MirType::semantic(dst_id);
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(src_id),
                target_ty: dst_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![operand],
            dst_ty,
            span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_update_factored_partial(
        &mut self,
        dst: &HostFactoredPartial,
        cand_score: MirOperand,
        cand_accumulator: MirOperand,
        cand_coordinates: &[MirOperand],
        cand_ordinal: MirOperand,
        span: Span,
    ) {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));

        let absent = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Temp(dst.bucket.seen),
            MirOperand::Constant(MirConstant::Bool(false)),
            bool_ty,
            span,
        );
        let comparison = match dst.op.direction() {
            super::candidate::ExtremumDirection::Max => MirBinOp::Gt,
            super::candidate::ExtremumDirection::Min => MirBinOp::Lt,
        };
        let better = self.binary_temp(
            comparison,
            cand_score.clone(),
            MirOperand::Temp(dst.bucket.score),
            bool_ty,
            span,
        );
        let score_nan = self.binary_temp(
            MirBinOp::NotEq,
            MirOperand::Temp(dst.bucket.score),
            MirOperand::Temp(dst.bucket.score),
            bool_ty,
            span,
        );
        let cand_number = self.binary_temp(MirBinOp::Eq, cand_score.clone(), cand_score.clone(), bool_ty, span);
        let replaces_nan = self.binary_temp(MirBinOp::And, score_nan, cand_number, bool_ty, span);
        let better_or_nan = self.binary_temp(MirBinOp::Or, better, replaces_nan, bool_ty, span);

        let equal_score = self.binary_temp(
            MirBinOp::Eq,
            cand_score.clone(),
            MirOperand::Temp(dst.bucket.score),
            bool_ty,
            span,
        );
        let earlier_ordinal = self.binary_temp(
            MirBinOp::Lt,
            cand_ordinal.clone(),
            MirOperand::Place(MirPlace::local(dst.winner_ordinal)),
            bool_ty,
            span,
        );
        let tie_win = self.binary_temp(MirBinOp::And, equal_score, earlier_ordinal, bool_ty, span);
        let better_total = self.binary_temp(MirBinOp::Or, better_or_nan, tie_win, bool_ty, span);
        let take = self.binary_temp(MirBinOp::Or, absent, better_total, bool_ty, span);

        let selected = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: take, then_block: selected, else_block: join },
            span,
        );

        self.switch_to(selected);
        self.assign(MirPlace::temp(dst.bucket.score), cand_score, dst.term_ty, span);
        self.assign(
            MirPlace::temp(dst.bucket.accumulator),
            cand_accumulator,
            dst.accumulator_ty,
            span,
        );
        for (winner, cand_coord) in dst.bucket.coordinates.iter().zip(cand_coordinates) {
            self.assign(MirPlace::temp(*winner), cand_coord.clone(), int_ty, span);
        }
        self.assign(
            MirPlace::temp(dst.bucket.seen),
            MirOperand::Constant(MirConstant::Bool(true)),
            bool_ty,
            span,
        );
        self.assign(MirPlace::local(dst.winner_ordinal), cand_ordinal, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
    }

    pub(super) fn init_empty_partial(
        &mut self,
        op: SpaceExtremumOp,
        hir_op: HirReductionOp,
        term_id: TypeId,
        term_ty: MirType,
        accumulator_ty: MirType,
        rank: usize,
        span: Span,
    ) -> Result<HostFactoredPartial, HostFoldDecline> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let buckets = self.initialize_reduction_buckets(ReductionBucketSetup {
            op: hir_op,
            count: 1,
            initial: MirConstant::Int(0),
            term: term_id,
            term_ty,
            accumulator_ty,
            boolean: bool_ty,
            integer: int_ty,
            grouped_arg: false,
            rank,
            span,
        });
        let bucket = buckets
            .into_iter()
            .next()
            .ok_or(HostFoldDecline::MissingTermType)?;
        let winner_ordinal = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: winner_ordinal, name: None, ty: int_ty, mutable: true, span });
        self.assign(
            MirPlace::local(winner_ordinal),
            MirOperand::Constant(MirConstant::Int(0)),
            int_ty,
            span,
        );
        Ok(HostFactoredPartial { op, bucket, winner_ordinal, term_ty, accumulator_ty })
    }

    pub(super) fn emit_decode_positions(
        &mut self,
        request: &HostFactoredFoldRequest<'_>,
        validated: &ValidatedFoldInputs,
        ordinal_local: MirLocalId,
        span: Span,
    ) -> Result<Vec<MirLocalId>, HostFoldDecline> {
        let rank = request.descriptor.rank();
        let mut positions = Vec::with_capacity(rank);
        for axis_index in 0..rank {
            let stride = validated
                .strides_i64
                .get(axis_index)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let extent = validated
                .extents_i64
                .get(axis_index)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let mut coord_pos = MirOperand::Place(MirPlace::local(ordinal_local));
            if stride != 1 {
                coord_pos = self.binary_temp(
                    MirBinOp::Div,
                    coord_pos,
                    MirOperand::Constant(MirConstant::Int(stride)),
                    validated.int_ty,
                    span,
                );
            }
            if axis_index != 0 {
                coord_pos = self.binary_temp(
                    MirBinOp::Mod,
                    coord_pos,
                    MirOperand::Constant(MirConstant::Int(extent)),
                    validated.int_ty,
                    span,
                );
            }
            let pos_local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: pos_local,
                name: request
                    .reduction
                    .coordinates
                    .get(axis_index)
                    .map(|(_, name)| *name),
                ty: validated.int_ty,
                mutable: false,
                span,
            });
            self.assign(MirPlace::local(pos_local), coord_pos, validated.int_ty, span);
            if let Some((id, _)) = request.reduction.coordinates.get(axis_index) {
                self.bindings
                    .insert(*id, LocalBinding { local: pos_local, ty: validated.int_ty });
            }
            positions.push(pos_local);
        }
        Ok(positions)
    }

    pub(super) fn emit_loop_membership_guard(
        &mut self,
        request: &HostFactoredFoldRequest<'_>,
        validated: &ValidatedFoldInputs,
        positions: &[MirLocalId],
        increment: MirBlockId,
        span: Span,
    ) -> Result<(), HostFoldDecline> {
        if !request.descriptor.requires_membership_guard() {
            return Ok(());
        }

        let rank = request.descriptor.rank();
        let mut axes = Vec::with_capacity(rank);
        let mut axis_locals = Vec::with_capacity(rank);
        for (axis_index, axis) in request.descriptor.spec.axes.iter().enumerate() {
            let extent = validated
                .extents_i64
                .get(axis_index)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let pos_local = positions
                .get(axis_index)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let value = self
                .lower_space_axis_nested_at(axis, MirOperand::Place(MirPlace::local(pos_local)), extent, span)
                .ok_or(HostFoldDecline::UnsupportedOperator)?;
            let local = self.next_local_id();
            let ty = MirType::semantic(axis.ty);
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            self.assign(MirPlace::local(local), value, ty, span);
            axes.push(MirPlace::local(local));
            axis_locals.push(local);
        }
        self.bind_named_axis_witnesses(request.reduction.expr.id, request.descriptor, &axis_locals)?;

        let member = self
            .lower_space_predicate_bool(&request.descriptor.spec.predicate, &request.descriptor.spec, &axes, span)
            .ok_or(HostFoldDecline::UnsupportedOperator)?;
        let admitted = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: increment },
            span,
        );
        self.switch_to(admitted);

        Ok(())
    }

    pub(super) fn emit_factored_score(
        &mut self,
        tables: &PreparedHostFactorTables,
        const_local: MirLocalId,
        positions: &[MirLocalId],
        validated: &ValidatedFoldInputs,
        span: Span,
    ) -> Result<MirOperand, HostFoldDecline> {
        let mut acc = MirOperand::Place(MirPlace::local(const_local));
        for &axis_index in tables.layout.unary.keys() {
            let pos_local = positions
                .get(axis_index)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let pos = MirOperand::Place(MirPlace::local(pos_local));
            let u_val = self
                .emit_read_unary_factor(tables, axis_index, pos, span)
                .ok_or(HostFoldDecline::MissingType("host factor unary read"))?;
            acc = self.binary_temp(MirBinOp::Add, acc, u_val, validated.acc_ty, span);
        }
        for &(left, right) in tables.layout.pairs.keys() {
            let left_local = positions
                .get(left)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let right_local = positions
                .get(right)
                .copied()
                .ok_or(HostFoldDecline::CapacityOverflow)?;
            let left_pos = MirOperand::Place(MirPlace::local(left_local));
            let right_pos = MirOperand::Place(MirPlace::local(right_local));
            let p_val = self
                .emit_read_pair_factor(tables, left, right, left_pos, right_pos, span)
                .ok_or(HostFoldDecline::MissingType("host factor pair read"))?;
            acc = self.binary_temp(MirBinOp::Add, acc, p_val, validated.acc_ty, span);
        }
        Ok(self.emit_convert_score(acc, validated.acc_id, validated.term_id, span))
    }

    /// Emit streaming MIR folding valid members over prepared host factor tables.
    ///
    /// Validates all preconditions before emitting any MIR statements, locals, blocks, or errors.
    /// Hoists the constant factor read once before the loop, guards membership before reading
    /// unary/pair tables, avoids constructing `Point` aggregates inside the loop, and records
    /// every loop `MirBlockId` in the returned `Vec<MirBlockId>`.
    ///
    /// # Errors
    /// Returns [`HostFoldDecline`] without mutating the builder when static preconditions fail.
    #[allow(dead_code)] // Consumed by route harness and unit tests.
    pub(in crate::lower) fn emit_stream_factored_partial(
        &mut self,
        request: HostFactoredFoldRequest<'_>,
    ) -> Result<(HostFactoredPartial, Vec<MirBlockId>), HostFoldDecline> {
        let validated = self.validate_fold_inputs(&request)?;
        let span = request.reduction.expr.span;
        let partial = self.init_empty_partial(
            validated.op,
            validated.hir_op,
            validated.term_id,
            validated.term_ty,
            validated.accumulator_ty,
            request.descriptor.rank(),
            span,
        )?;

        if request.descriptor.is_empty()
            || request.descriptor.is_constantly_false
            || validated.start_i64 == validated.end_i64
        {
            return Ok((partial, Vec::new()));
        }

        // Hoist the constant factor read once before the point loop.
        let const_val = self
            .emit_read_constant_factor(request.tables, span)
            .ok_or(HostFoldDecline::MissingType("host factor constant read"))?;
        let const_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: const_local,
            name: None,
            ty: validated.acc_ty,
            mutable: false,
            span,
        });
        self.assign(MirPlace::local(const_local), const_val, validated.acc_ty, span);

        let ordinal_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: ordinal_local,
            name: None,
            ty: validated.int_ty,
            mutable: true,
            span,
        });
        self.assign(
            MirPlace::local(ordinal_local),
            MirOperand::Constant(MirConstant::Int(validated.start_i64)),
            validated.int_ty,
            span,
        );

        let after = self.fresh_block(span);
        let loop_start_idx = self.blocks.len();
        let condition = self.fresh_block(span);
        let decode = self.fresh_block(span);
        let increment = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(ordinal_local)),
            MirOperand::Constant(MirConstant::Int(validated.end_i64)),
            validated.bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: after },
            span,
        );

        self.switch_to(decode);
        let loop_body_res: Result<(), HostFoldDecline> = self.with_bindings_snapshot(|builder| {
            let positions = builder.emit_decode_positions(&request, &validated, ordinal_local, span)?;
            builder.emit_loop_membership_guard(&request, &validated, &positions, increment, span)?;

            if let Some(counter) = request.visit_counter {
                let next_count = builder.binary_temp(
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(counter)),
                    MirOperand::Constant(MirConstant::Int(1)),
                    validated.int_ty,
                    span,
                );
                builder.assign(MirPlace::local(counter), next_count, validated.int_ty, span);
            }

            let score_val = builder.emit_factored_score(request.tables, const_local, &positions, &validated, span)?;
            let coord_operands: Vec<MirOperand> = positions
                .iter()
                .map(|&p| MirOperand::Place(MirPlace::local(p)))
                .collect();
            builder.emit_update_factored_partial(
                &partial,
                score_val.clone(),
                score_val,
                &coord_operands,
                MirOperand::Place(MirPlace::local(ordinal_local)),
                span,
            );
            builder.terminate_open_current(MirTerminatorKind::Goto(increment), span);
            Ok(())
        });
        loop_body_res?;

        self.switch_to(increment);
        let next_ord = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(ordinal_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            validated.int_ty,
            span,
        );
        self.assign(MirPlace::local(ordinal_local), next_ord, validated.int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);

        let loop_end_idx = self.blocks.len();
        let mut point_loop_blocks = Vec::with_capacity(loop_end_idx.saturating_sub(loop_start_idx));
        for idx in loop_start_idx..loop_end_idx {
            let block_u32 = u32::try_from(idx).map_err(|_| HostFoldDecline::CapacityOverflow)?;
            point_loop_blocks.push(MirBlockId(block_u32));
        }

        self.switch_to(after);
        Ok((partial, point_loop_blocks))
    }

    /// Merge `src` partial extremum state into `dst` in-place, preserving empty validity and
    /// earliest declaration-order tie-breaking (`winner_ordinal`).
    ///
    /// # Errors
    /// Returns [`HostFoldDecline`] when partial operators, coordinate ranks, or types mismatch.
    #[allow(dead_code)] // Consumed by partitioned fold tests and downstream passes.
    pub(in crate::lower) fn emit_merge_factored_partials(
        &mut self,
        dst: &HostFactoredPartial,
        src: &HostFactoredPartial,
        span: Span,
    ) -> Result<(), HostFoldDecline> {
        if dst.op != src.op || dst.bucket.coordinates.len() != src.bucket.coordinates.len() {
            return Err(HostFoldDecline::UnsupportedOperator);
        }
        if dst.term_ty != src.term_ty || dst.accumulator_ty != src.accumulator_ty {
            return Err(HostFoldDecline::WidthConversionUnsupported);
        }

        let src_seen_block = self.fresh_block(span);
        let done_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(src.bucket.seen),
                then_block: src_seen_block,
                else_block: done_block,
            },
            span,
        );

        self.switch_to(src_seen_block);
        let src_coords: Vec<MirOperand> = src
            .bucket
            .coordinates
            .iter()
            .map(|&coord| MirOperand::Temp(coord))
            .collect();
        self.emit_update_factored_partial(
            dst,
            MirOperand::Temp(src.bucket.score),
            MirOperand::Temp(src.bucket.accumulator),
            &src_coords,
            MirOperand::Place(MirPlace::local(src.winner_ordinal)),
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(done_block), span);
        self.switch_to(done_block);
        Ok(())
    }

    /// Finalize a [`HostFactoredPartial`] into the reduction's exact boundary value or optional/identity result.
    ///
    /// Reuses [`FunctionBuilder::finish_space_arg_extremum`] for `ArgMin`/`ArgMax` (decoding the
    /// winning `Point` strictly once at the result boundary) and [`FunctionBuilder::finish_tensor_reduction`]
    /// for `Min`/`Max`.
    ///
    /// # Errors
    /// Returns [`HostFoldDecline`] if result or point type metadata is missing.
    #[allow(dead_code)] // Consumed by route harness and unit tests.
    pub(in crate::lower) fn emit_finish_factored_partial(
        &mut self,
        partial: &HostFactoredPartial,
        reduction: ReductionExpr<'_>,
        descriptor: &SpaceLoweringDescriptor,
        identity: Option<MirOperand>,
    ) -> Result<MirOperand, HostFoldDecline> {
        let span = reduction.expr.span;
        let result_id = reduction
            .expr
            .ty
            .ok_or(HostFoldDecline::MissingResultType)?;
        let result_ty = MirType::semantic(result_id);
        let hir_op = to_hir_op(partial.op);

        if descriptor.is_empty() || descriptor.is_constantly_false {
            if partial.op.is_arg_extremum() {
                return Ok(identity.unwrap_or(MirOperand::Constant(MirConstant::Nil)));
            }
            return self
                .finish_tensor_reduction(TensorReductionResult {
                    op: hir_op,
                    grouped: false,
                    dynamic_output: None,
                    identity,
                    buckets: std::slice::from_ref(&partial.bucket),
                    result_ty,
                    accumulator_ty: partial.accumulator_ty,
                    group_dims: &[],
                    rank: descriptor.rank(),
                    unfiltered: false,
                    dimensions: None,
                    span,
                })
                .ok_or(HostFoldDecline::MissingResultType);
        }

        let known_nonempty =
            reduction.filter.is_none() && !matches!(self.types.get(result_ty.semantic_id()), Type::Option(_));
        if partial.op.is_arg_extremum() {
            let point_id = self
                .types
                .find_equal(&Type::Point(SpaceRef::Named(descriptor.space_def_id)))
                .ok_or(HostFoldDecline::MissingType("point type"))?;
            return self
                .finish_space_arg_extremum(
                    descriptor,
                    &partial.bucket,
                    MirType::semantic(point_id),
                    result_ty,
                    identity,
                    known_nonempty,
                    span,
                )
                .ok_or(HostFoldDecline::MissingResultType);
        }

        let dimensions = [1];
        self.finish_tensor_reduction(TensorReductionResult {
            op: hir_op,
            grouped: false,
            dynamic_output: None,
            identity,
            buckets: std::slice::from_ref(&partial.bucket),
            result_ty,
            accumulator_ty: partial.accumulator_ty,
            group_dims: &[],
            rank: descriptor.rank(),
            unfiltered: reduction.filter.is_none() && known_nonempty,
            dimensions: known_nonempty.then_some(&dimensions),
            span,
        })
        .ok_or(HostFoldDecline::MissingResultType)
    }

    pub(super) fn try_prepare_factored_plan(
        &self,
        reduction: ReductionExpr<'_>,
        options: &HostRouteOptions<'_>,
    ) -> Option<(SpaceExtremumCandidate, SpaceLoweringDescriptor, PreparedFoldPlan)> {
        if reduction.filter.is_some() {
            return None;
        }
        if let Some(identity) = reduction.identity {
            let empty_body = HirBlock::simple(Vec::new(), None, identity.span);
            if body_has_effects(&empty_body, Some(identity)) {
                return None;
            }
        }
        let candidate = self.discover_space_extremum_candidate(reduction).ok()?;
        let descriptor = match SpaceLoweringDescriptor::from_space_def(candidate.space_def_id, self.types) {
            Some(Ok(desc)) => desc,
            _ => return None,
        };
        if descriptor.is_empty() || descriptor.is_constantly_false {
            return None;
        }
        let deps = self
            .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
            .ok()?;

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
        if let Some(guard) = options
            .preflight_override
            .as_ref()
            .and_then(|p| p.preflight.as_ref())
        {
            let mut row_vars = Vec::new();
            collect_inner_sum_row_vars(reduction.body, &mut row_vars);
            for row_var in row_vars {
                facts.row_var_extents.insert(row_var, guard.row_extent);
            }
        }

        let safety = self.analyze_space_extremum_safety(&candidate, reduction, &deps, &facts);
        if !safety.can_speculate_unconditionally() || safety.domain_empty {
            return None;
        }

        if let Ok(normalized) =
            self.normalize_space_extremum_quadratic(&candidate, reduction, &safety, NormalizeBudget::default())
        {
            let proof = match &options.preflight_override {
                Some(override_proof) => override_proof.clone(),
                None => prove_normalized_quadratic_ranges(
                    &candidate,
                    &descriptor,
                    &safety,
                    &normalized,
                    ExecutionTargetContract::HostExact,
                )
                .ok()?,
            };
            return Some((candidate, descriptor, PreparedFoldPlan::Scalar(normalized, proof)));
        }

        if let Ok(plan) =
            self.extract_space_extremum_row_factors(&candidate, reduction, &safety, NormalizeBudget::default())
        {
            let proof = match &options.preflight_override {
                Some(override_proof) => override_proof.clone(),
                None => prove_row_plan_for_host(&candidate, &plan, &safety)?,
            };
            return Some((candidate, descriptor, PreparedFoldPlan::RowSum(plan, proof)));
        }

        None
    }

    pub(super) fn lower_direct_route_result(&mut self, reduction: ReductionExpr<'_>) -> Option<HostFactoredFoldResult> {
        let fold_entry_block = self.storage.frontier.current()?;
        let operand = self.lower_space_reduction(reduction)?;
        let fold_exit_block = self.storage.frontier.current().unwrap_or(fold_entry_block);
        Some(HostFactoredFoldResult { operand, fold_entry_block, fold_exit_block, point_loop_blocks: Vec::new() })
    }

    pub(super) fn can_emit_stream_fold_static(
        &self,
        reduction: ReductionExpr<'_>,
        candidate: &SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        proof: &IntegerRangeProof,
    ) -> bool {
        self.validate_common_fold_preconditions(
            reduction,
            candidate,
            descriptor,
            proof.table_cell_width,
            proof.accumulator_width,
        )
        .is_ok()
    }

    pub(super) fn emit_factored_branch(
        &mut self,
        reduction: ReductionExpr<'_>,
        candidate: &SpaceExtremumCandidate,
        descriptor: &SpaceLoweringDescriptor,
        tables: &PreparedHostFactorTables,
        visit_counter: Option<MirLocalId>,
    ) -> Option<HostFactoredFoldResult> {
        let span = reduction.expr.span;
        let result_ty = MirType::semantic(reduction.expr.ty?);
        let dest = self.push_temp(result_ty, span);
        let then_block = self.fresh_block(span);
        let else_block = self.fresh_block(span);
        let join_block = self.fresh_block(span);

        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(tables.ready_local)),
                then_block,
                else_block,
            },
            span,
        );

        self.switch_to(then_block);
        let identity = match reduction.identity {
            Some(value) => {
                let lowered = self.lower_expr_value(value)?;
                if !self.current_is_open() {
                    return None;
                }
                Some(lowered)
            }
            None => None,
        };
        let Ok((partial, point_loop_blocks)) = self.emit_stream_factored_partial(HostFactoredFoldRequest {
            reduction,
            candidate,
            descriptor,
            tables,
            ordinal_range: None,
            visit_counter,
        }) else {
            return None;
        };
        let Ok(factored_operand) = self.emit_finish_factored_partial(&partial, reduction, descriptor, identity) else {
            return None;
        };
        self.assign(MirPlace::temp(dest), factored_operand, result_ty, span);
        self.terminate_open_current(MirTerminatorKind::Goto(join_block), span);

        self.switch_to(else_block);
        let direct_operand = self.lower_space_reduction(reduction)?;
        self.assign(MirPlace::temp(dest), direct_operand, result_ty, span);
        self.terminate_open_current(MirTerminatorKind::Goto(join_block), span);

        self.switch_to(join_block);
        Some(HostFactoredFoldResult {
            operand: MirOperand::Temp(dest),
            fold_entry_block: tables.prep_entry_block,
            fold_exit_block: join_block,
            point_loop_blocks,
        })
    }

    /// Internal execution route harness selecting direct or factored host space extremum lowering
    /// without altering ordinary `lower_space_reduction` dispatch.
    #[allow(dead_code)] // Consumed by Phase 3.2 parity & MIR tests.
    pub(in crate::lower) fn lower_space_extremum_with_route_mode(
        &mut self,
        reduction: ReductionExpr<'_>,
        options: HostRouteOptions<'_>,
    ) -> Option<HostFactoredFoldResult> {
        if options.mode == HostSpaceOptRouteMode::Direct {
            return self.lower_direct_route_result(reduction);
        }

        let Some((candidate, descriptor, plan)) = self.try_prepare_factored_plan(reduction, &options) else {
            return self.lower_direct_route_result(reduction);
        };

        let span = reduction.expr.span;
        let (proof, source) = match &plan {
            PreparedFoldPlan::Scalar(normalized, proof) => (proof, HostFactorSource::Scalar(normalized)),
            PreparedFoldPlan::RowSum(row_plan, proof) => (
                proof,
                HostFactorSource::RowSum { plan: row_plan, dynamic_row_extent_expr: options.dynamic_row_extent_expr },
            ),
        };

        if !self.can_emit_stream_fold_static(reduction, &candidate, &descriptor, proof) {
            return self.lower_direct_route_result(reduction);
        }

        let Ok(tables) = self.emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source,
            proof,
            max_scratch_bytes: options.max_scratch_bytes,
            span,
        }) else {
            return self.lower_direct_route_result(reduction);
        };

        self.emit_factored_branch(reduction, &candidate, &descriptor, &tables, options.visit_counter)
    }

    fn bind_named_axis_witnesses(
        &mut self,
        expr_id: radix_hir::HirId,
        descriptor: &SpaceLoweringDescriptor,
        axis_locals: &[MirLocalId],
    ) -> Result<(), HostFoldDecline> {
        let labels = self
            .context
            .body_tables
            .reduction_labeled_coordinates
            .clone();
        for witness in labels.iter() {
            if witness.expr != expr_id || witness.stmt_id.is_some() {
                continue;
            }
            let axis_index = descriptor
                .spec
                .axes
                .iter()
                .position(|axis| axis.name == witness.label)
                .ok_or(HostFoldDecline::UnsupportedOperator)?;
            let axis_ty = MirType::semantic(descriptor.spec.axes[axis_index].ty);
            self.bindings.insert(
                witness.label_local,
                LocalBinding { local: axis_locals[axis_index], ty: axis_ty },
            );
        }
        Ok(())
    }
}
