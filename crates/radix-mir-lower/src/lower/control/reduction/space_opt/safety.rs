//! Read-only legality, safety, and guard-propagation analysis for whole-space extremum reductions.
//!
//! Classifies every subexpression in a reduction body and filter as [`ExprSafetyClass::Total`],
//! [`ExprSafetyClass::TotalOnAdmittedMembers`], or [`ExprSafetyClass::PotentiallyTrapping`], and
//! decides whether a reduction term can be speculated unconditionally over the dense bounding box,
//! reused only under the domain membership/filter guard, or must decline to ordinary enumeration.

use super::super::ReductionExpr;
use super::candidate::SpaceExtremumCandidate;
use super::deps::{DependencyDecline, SpaceExprDependencies};
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirConversionRoute, HirConversionTarget,
    HirExpression, HirExpressionKind, HirFunction, HirId, HirLiteral, HirParamMode, HirRangeKind, HirRangeStepFact,
    HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::{
    AccessMarker, DensePosition, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, Type, TypeId, TypeTable,
    i64s_from_literal_index,
};

const MASK_PROBE_LIMIT: u128 = 4096;
const MAX_HELPER_CALL_DEPTH: usize = 8;

/// Reason a space-reduction term or subexpression cannot be speculated or reused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyDeclineReason {
    /// Outer write, throw, panic, assert, route, sink, await, yield, or mutable binder.
    EffectfulOperation,
    /// Callee is not a statically resolved side-effect-free local helper or zero-arg space method.
    OpaqueOrUnprovenCall(Option<DefId>),
    /// Captured input is mutable, has unknown aliasing, or is not proven read-only.
    MutableOrAliasedInput(DefId),
    /// Index access whose container lacks known static extents or whose index interval is unproven.
    UnprovenIndexBounds,
    /// Division or modulo whose divisor may be zero on an admitted member (or cannot be proved nonzero).
    PotentialDivisionOrModByZero,
    /// Narrowing conversion, float-to-int, signed-to-unsigned, policy store, or `MIN / -1` without proof.
    PotentialArithmeticOverflow,
    /// Null assertion, optional chain, or pointer dereference.
    PotentialNullDeref,
    /// Term is safe only under the membership/filter guard and cannot be speculated over holes.
    #[allow(dead_code)] // Part of the safety taxonomy for downstream pass callers.
    MaskedTrapRequiresGuard,
    /// Dependency analysis declined before safety analysis could prove reuse.
    #[allow(dead_code)] // Part of the safety taxonomy for downstream pass callers.
    DependencyUnavailable(DependencyDecline),
    /// Conservative fallback for any unhandled HIR node.
    UnsupportedExpression,
}

/// Per-expression safety classification across the dense box vs admitted members.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprSafetyClass {
    /// Provably effect-free and trap-free over the entire dense rectangular bounding box.
    Total,
    /// Provably trap-free only on admitted domain members (or under a branch guard / empty domain).
    TotalOnAdmittedMembers,
    /// May trap or perform effects even on admitted members (or cannot be proven safe).
    PotentiallyTrapping(SafetyDeclineReason),
}

/// Proven read-only / aliasing classification for an externally captured input binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputStability {
    ProvenReadOnlyScalar,
    ProvenReadOnlyContainer { extents: Vec<u64> },
    UnknownOrMutableAlias,
}

/// Caller-supplied stability and bounds facts for captured bindings and row variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SafetyInputFacts {
    pub input_stability: FxHashMap<DefId, InputStability>,
    pub mutable_defs: FxHashSet<DefId>,
    pub row_var_extents: FxHashMap<DefId, u64>,
}

/// Whole-reduction reuse and speculation legality verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReuseLegality {
    /// Every subexpression is `Total`, domain is nonempty, and no mask-dependent traps exist.
    SpeculatableUnconditionally,
    /// Safe only over admitted members while preserving the membership/filter guard (or empty domain).
    GuardedByMaskOnly { guarded_exprs: Vec<HirId> },
    /// Unsafe for reuse or speculation; retain ordinary enumeration with original faults/values.
    Declined {
        failing_expr: Option<HirId>,
        reason: SafetyDeclineReason,
    },
}

/// Complete read-only safety report produced for an eligible space extremum reduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceSafetyReport {
    pub legality: ReuseLegality,
    pub expr_safety: FxHashMap<HirId, ExprSafetyClass>,
    pub captured_inputs: FxHashMap<DefId, InputStability>,
    pub domain_empty: bool,
    pub admitted_member_count: Option<u128>,
}

impl SpaceSafetyReport {
    /// Return `true` only when the reduction term is safe to precompute over the whole dense box.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn can_speculate_unconditionally(&self) -> bool {
        matches!(self.legality, ReuseLegality::SpeculatableUnconditionally) && !self.domain_empty
    }

    /// Return `true` when the reduction term can be reused while keeping the domain/filter guard.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn can_reuse_under_mask(&self) -> bool {
        matches!(
            self.legality,
            ReuseLegality::SpeculatableUnconditionally | ReuseLegality::GuardedByMaskOnly { .. }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntInterval {
    lo: i128,
    hi: i128,
}

impl IntInterval {
    const fn point(value: i128) -> Self {
        Self { lo: value, hi: value }
    }

    fn join(self, other: Self) -> Self {
        Self { lo: self.lo.min(other.lo), hi: self.hi.max(other.hi) }
    }

    fn contains(self, value: i128) -> bool {
        self.lo <= value && value <= self.hi
    }

    const fn is_nonzero(self) -> bool {
        self.lo > 0 || self.hi < 0
    }

    fn is_within_extent(self, extent: u64) -> bool {
        if extent == 0 || self.lo < 0 {
            return false;
        }
        i128::try_from(extent - 1).is_ok_and(|max_idx| self.hi <= max_idx)
    }

    fn is_subset_of(self, lo: i128, hi: i128) -> bool {
        self.lo >= lo && self.hi <= hi
    }

    fn add(self, other: Self) -> Option<Self> {
        Some(Self { lo: self.lo.checked_add(other.lo)?, hi: self.hi.checked_add(other.hi)? })
    }

    fn sub(self, other: Self) -> Option<Self> {
        Some(Self { lo: self.lo.checked_sub(other.hi)?, hi: self.hi.checked_sub(other.lo)? })
    }

    fn neg(self) -> Option<Self> {
        Some(Self { lo: self.hi.checked_neg()?, hi: self.lo.checked_neg()? })
    }

    fn mul(self, other: Self) -> Option<Self> {
        let p1 = self.lo.checked_mul(other.lo)?;
        let p2 = self.lo.checked_mul(other.hi)?;
        let p3 = self.hi.checked_mul(other.lo)?;
        let p4 = self.hi.checked_mul(other.hi)?;
        Some(Self { lo: p1.min(p2).min(p3).min(p4), hi: p1.max(p2).max(p3).max(p4) })
    }

    fn div_nonneg(self, other: Self) -> Option<Self> {
        if self.lo < 0 || other.lo <= 0 {
            return None;
        }
        Some(Self { lo: self.lo / other.hi, hi: self.hi / other.lo })
    }

    fn mod_nonneg(self, other: Self) -> Option<Self> {
        if self.lo < 0 || other.lo <= 0 {
            return None;
        }
        let hi_rem = other.hi.checked_sub(1)?;
        Some(Self { lo: 0, hi: self.hi.min(hi_rem) })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RegionFact {
    interval: Option<IntInterval>,
    nonzero: bool,
}

impl RegionFact {
    const fn from_interval(interval: IntInterval) -> Self {
        Self { interval: Some(interval), nonzero: interval.is_nonzero() }
    }

    const fn from_opt(interval: Option<IntInterval>, nonzero: bool) -> Self {
        let nz = match interval {
            Some(iv) => iv.is_nonzero() || nonzero,
            None => nonzero,
        };
        Self { interval, nonzero: nz }
    }

    const fn is_nonzero(self) -> bool {
        match self.interval {
            Some(iv) => iv.is_nonzero() || self.nonzero,
            None => self.nonzero,
        }
    }

    fn may_contain(self, value: i128) -> bool {
        if value == 0 && self.is_nonzero() {
            return false;
        }
        self.interval.is_none_or(|iv| iv.contains(value))
    }

    fn is_within_extent(self, extent: u64) -> bool {
        self.interval.is_some_and(|iv| iv.is_within_extent(extent))
    }

    fn is_subset_of(self, lo: i128, hi: i128) -> bool {
        self.interval.is_some_and(|iv| iv.is_subset_of(lo, hi))
    }

    fn join(self, other: Self) -> Self {
        let interval = match (self.interval, other.interval) {
            (Some(a), Some(b)) => Some(a.join(b)),
            _ => None,
        };
        Self::from_opt(interval, self.is_nonzero() && other.is_nonzero())
    }

    fn combine_add(self, other: Self) -> (Self, bool) {
        match (self.interval, other.interval) {
            (Some(a), Some(b)) => match a.add(b) {
                Some(iv) => (Self::from_interval(iv), false),
                None => (Self::default(), true),
            },
            _ => (Self::default(), false),
        }
    }

    fn combine_sub(self, other: Self) -> (Self, bool) {
        match (self.interval, other.interval) {
            (Some(a), Some(b)) => match a.sub(b) {
                Some(iv) => (Self::from_interval(iv), false),
                None => (Self::default(), true),
            },
            _ => (Self::default(), false),
        }
    }

    fn combine_neg(self) -> (Self, bool) {
        match self.interval {
            Some(a) => match a.neg() {
                Some(iv) => (Self::from_interval(iv), false),
                None => (Self::default(), true),
            },
            None => (Self::default(), false),
        }
    }

    fn combine_mul(self, other: Self) -> (Self, bool) {
        match (self.interval, other.interval) {
            (Some(a), Some(b)) => match a.mul(b) {
                Some(iv) => (Self::from_interval(iv), false),
                None => (Self::default(), true),
            },
            _ => (Self::default(), false),
        }
    }

    fn combine_div_nonneg(self, other: Self) -> Self {
        let interval = self
            .interval
            .zip(other.interval)
            .and_then(|(a, b)| a.div_nonneg(b));
        Self::from_opt(interval, false)
    }

    fn combine_mod_nonneg(self, other: Self) -> Self {
        let interval = self
            .interval
            .zip(other.interval)
            .and_then(|(a, b)| a.mod_nonneg(b));
        Self::from_opt(interval, false)
    }

    fn refine_ne_zero(self) -> Self {
        let narrowed = self.interval.and_then(|iv| {
            if iv.lo == 0 && iv.hi == 0 {
                None
            } else if iv.lo == 0 {
                Some(IntInterval { lo: 1, hi: iv.hi })
            } else if iv.hi == 0 {
                Some(IntInterval { lo: iv.lo, hi: -1 })
            } else {
                Some(iv)
            }
        });
        Self { interval: narrowed, nonzero: true }
    }

    fn refine_eq_const(self, c: i128) -> Self {
        let iv = match self.interval {
            Some(existing) if existing.contains(c) => IntInterval::point(c),
            Some(existing) => existing,
            None => IntInterval::point(c),
        };
        Self::from_interval(iv)
    }

    fn refine_ge_const(self, c: i128) -> Self {
        let iv = match self.interval {
            Some(existing) => {
                let lo = existing.lo.max(c);
                if lo <= existing.hi {
                    IntInterval { lo, hi: existing.hi }
                } else {
                    existing
                }
            }
            None => IntInterval { lo: c, hi: i128::MAX },
        };
        Self::from_interval(iv)
    }

    fn refine_le_const(self, c: i128) -> Self {
        let iv = match self.interval {
            Some(existing) => {
                let hi = existing.hi.min(c);
                if existing.lo <= hi {
                    IntInterval { lo: existing.lo, hi }
                } else {
                    existing
                }
            }
            None => IntInterval { lo: i128::MIN, hi: c },
        };
        Self::from_interval(iv)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TripleBounds {
    dense: RegionFact,
    admitted: RegionFact,
    reached: RegionFact,
}

impl TripleBounds {
    const fn constant(value: i128) -> Self {
        let fact = RegionFact::from_interval(IntInterval::point(value));
        Self { dense: fact, admitted: fact, reached: fact }
    }

    fn join(self, other: Self) -> Self {
        Self {
            dense: self.dense.join(other.dense),
            admitted: self.admitted.join(other.admitted),
            reached: self.reached.join(other.reached),
        }
    }

    fn add(self, other: Self) -> (Self, [bool; 3]) {
        let (dense, d_ov) = self.dense.combine_add(other.dense);
        let (admitted, a_ov) = self.admitted.combine_add(other.admitted);
        let (reached, r_ov) = self.reached.combine_add(other.reached);
        (Self { dense, admitted, reached }, [d_ov, a_ov, r_ov])
    }

    fn sub(self, other: Self) -> (Self, [bool; 3]) {
        let (dense, d_ov) = self.dense.combine_sub(other.dense);
        let (admitted, a_ov) = self.admitted.combine_sub(other.admitted);
        let (reached, r_ov) = self.reached.combine_sub(other.reached);
        (Self { dense, admitted, reached }, [d_ov, a_ov, r_ov])
    }

    fn neg(self) -> (Self, [bool; 3]) {
        let (dense, d_ov) = self.dense.combine_neg();
        let (admitted, a_ov) = self.admitted.combine_neg();
        let (reached, r_ov) = self.reached.combine_neg();
        (Self { dense, admitted, reached }, [d_ov, a_ov, r_ov])
    }

    fn mul(self, other: Self) -> (Self, [bool; 3]) {
        let (dense, d_ov) = self.dense.combine_mul(other.dense);
        let (admitted, a_ov) = self.admitted.combine_mul(other.admitted);
        let (reached, r_ov) = self.reached.combine_mul(other.reached);
        (Self { dense, admitted, reached }, [d_ov, a_ov, r_ov])
    }

    fn div_nonneg(self, other: Self) -> Self {
        Self {
            dense: self.dense.combine_div_nonneg(other.dense),
            admitted: self.admitted.combine_div_nonneg(other.admitted),
            reached: self.reached.combine_div_nonneg(other.reached),
        }
    }

    fn mod_nonneg(self, other: Self) -> Self {
        Self {
            dense: self.dense.combine_mod_nonneg(other.dense),
            admitted: self.admitted.combine_mod_nonneg(other.admitted),
            reached: self.reached.combine_mod_nonneg(other.reached),
        }
    }
}

struct DomainBounds {
    axis_bounds: Vec<TripleBounds>,
    coord_bounds: Vec<TripleBounds>,
    domain_empty: bool,
    admitted_member_count: Option<u128>,
}

fn dense_axis_fact(domain: &SpaceAxisDomain, types: &TypeTable) -> RegionFact {
    match domain {
        SpaceAxisDomain::Values(values) => {
            let mut min_val: Option<i128> = None;
            let mut max_val: Option<i128> = None;
            let mut saw_zero = false;
            for value in values {
                let Some(v) = value.as_i128(types) else {
                    return RegionFact::default();
                };
                if v == 0 {
                    saw_zero = true;
                }
                min_val = Some(min_val.map_or(v, |m| m.min(v)));
                max_val = Some(max_val.map_or(v, |m| m.max(v)));
            }
            match (min_val, max_val) {
                (Some(lo), Some(hi)) => RegionFact::from_opt(Some(IntInterval { lo, hi }), !saw_zero),
                _ => RegionFact::default(),
            }
        }
        SpaceAxisDomain::IntRange { start, end, inclusive, step } => {
            let Some(lo) = start.as_i128(types) else {
                return RegionFact::default();
            };
            let Some(end_val) = end.as_i128(types) else {
                return RegionFact::default();
            };
            if *step == 0 {
                return RegionFact::default();
            }
            let hi_bound = if *inclusive {
                Some(end_val)
            } else {
                end_val.checked_sub(1)
            };
            let Some(hi_bound) = hi_bound else {
                return RegionFact::default();
            };
            let Some(delta) = hi_bound
                .checked_sub(lo)
                .and_then(|d| u128::try_from(d).ok())
            else {
                return RegionFact::default();
            };
            let step_u128 = u128::from(*step);
            let last_offset = (delta / step_u128) * step_u128;
            let Some(actual_hi) = i128::try_from(last_offset)
                .ok()
                .and_then(|off| lo.checked_add(off))
            else {
                return RegionFact::default();
            };
            let contains_zero = if lo <= 0 && 0 <= actual_hi {
                u128::try_from(-lo).is_ok_and(|neg_lo| neg_lo % step_u128 == 0)
            } else {
                false
            };
            RegionFact::from_opt(Some(IntInterval { lo, hi: actual_hi }), !contains_zero)
        }
        SpaceAxisDomain::Space(_) => RegionFact::default(),
    }
}

fn dense_coord_fact(extent: u64) -> RegionFact {
    if extent == 0 {
        return RegionFact::default();
    }
    match i128::try_from(extent - 1) {
        Ok(hi) => RegionFact::from_opt(Some(IntInterval { lo: 0, hi }), false),
        Err(_) => RegionFact::default(),
    }
}

struct ProbedDomainStats {
    admitted_count: u128,
    axis_facts: Vec<RegionFact>,
    coord_facts: Vec<RegionFact>,
}

fn probe_constrained_domain(descriptor: &SpaceLoweringDescriptor, types: &TypeTable) -> Option<ProbedDomainStats> {
    let rank = descriptor.rank();
    let mut val_min: Vec<Option<i128>> = vec![None; rank];
    let mut val_max: Vec<Option<i128>> = vec![None; rank];
    let mut val_all_int = vec![true; rank];
    let mut val_saw_zero = vec![false; rank];
    let mut coord_min: Vec<Option<i128>> = vec![None; rank];
    let mut coord_max: Vec<Option<i128>> = vec![None; rank];
    let mut coord_saw_zero = vec![false; rank];
    let mut admitted_count = 0u128;

    for pos in 0..descriptor.capacity() {
        let Ok(point) = descriptor.decode_dense_position(DensePosition(pos)) else {
            return None;
        };
        if !point.is_member {
            continue;
        }
        admitted_count += 1;
        for (axis_idx, (&idx, coord)) in point
            .axis_indices
            .iter()
            .zip(point.coordinates.iter())
            .enumerate()
        {
            let idx_i128 = i128::from(idx);
            if idx_i128 == 0 {
                coord_saw_zero[axis_idx] = true;
            }
            coord_min[axis_idx] = Some(coord_min[axis_idx].map_or(idx_i128, |m| m.min(idx_i128)));
            coord_max[axis_idx] = Some(coord_max[axis_idx].map_or(idx_i128, |m| m.max(idx_i128)));
            if val_all_int[axis_idx] {
                if let Some(v) = coord.as_i128(types) {
                    if v == 0 {
                        val_saw_zero[axis_idx] = true;
                    }
                    val_min[axis_idx] = Some(val_min[axis_idx].map_or(v, |m| m.min(v)));
                    val_max[axis_idx] = Some(val_max[axis_idx].map_or(v, |m| m.max(v)));
                } else {
                    val_all_int[axis_idx] = false;
                }
            }
        }
    }

    let axis_facts = (0..rank)
        .map(|i| {
            if !val_all_int[i] {
                RegionFact::default()
            } else if let (Some(lo), Some(hi)) = (val_min[i], val_max[i]) {
                RegionFact::from_opt(Some(IntInterval { lo, hi }), !val_saw_zero[i])
            } else {
                RegionFact::default()
            }
        })
        .collect();
    let coord_facts = (0..rank)
        .map(|i| {
            if let (Some(lo), Some(hi)) = (coord_min[i], coord_max[i]) {
                RegionFact::from_opt(Some(IntInterval { lo, hi }), !coord_saw_zero[i])
            } else {
                RegionFact::default()
            }
        })
        .collect();

    Some(ProbedDomainStats { admitted_count, axis_facts, coord_facts })
}

fn compute_domain_bounds(
    candidate: &SpaceExtremumCandidate,
    descriptor: &SpaceLoweringDescriptor,
    types: &TypeTable,
) -> DomainBounds {
    let dense_axes: Vec<RegionFact> = descriptor
        .spec
        .axes
        .iter()
        .map(|axis| dense_axis_fact(&axis.domain, types))
        .collect();
    let dense_coords: Vec<RegionFact> = descriptor
        .extents()
        .iter()
        .map(|&extent| dense_coord_fact(extent))
        .collect();
    let has_filter = candidate.membership.reduction_filter.is_some();

    if descriptor.is_empty() || descriptor.is_constantly_false {
        let axis_bounds = dense_axes
            .into_iter()
            .map(|dense| TripleBounds { dense, admitted: RegionFact::default(), reached: RegionFact::default() })
            .collect();
        let coord_bounds = dense_coords
            .into_iter()
            .map(|dense| TripleBounds { dense, admitted: RegionFact::default(), reached: RegionFact::default() })
            .collect();
        return DomainBounds { axis_bounds, coord_bounds, domain_empty: true, admitted_member_count: Some(0) };
    }

    if descriptor.is_unconstrained {
        let axis_bounds = dense_axes
            .into_iter()
            .map(|fact| TripleBounds { dense: fact, admitted: fact, reached: fact })
            .collect();
        let coord_bounds = dense_coords
            .into_iter()
            .map(|fact| TripleBounds { dense: fact, admitted: fact, reached: fact })
            .collect();
        return DomainBounds {
            axis_bounds,
            coord_bounds,
            domain_empty: false,
            admitted_member_count: (!has_filter).then_some(descriptor.capacity()),
        };
    }

    if descriptor.capacity() <= MASK_PROBE_LIMIT
        && let Some(probed) = probe_constrained_domain(descriptor, types)
    {
        if probed.admitted_count == 0 {
            let axis_bounds = dense_axes
                .into_iter()
                .map(|dense| TripleBounds { dense, admitted: RegionFact::default(), reached: RegionFact::default() })
                .collect();
            let coord_bounds = dense_coords
                .into_iter()
                .map(|dense| TripleBounds { dense, admitted: RegionFact::default(), reached: RegionFact::default() })
                .collect();
            return DomainBounds { axis_bounds, coord_bounds, domain_empty: true, admitted_member_count: Some(0) };
        }
        let axis_bounds = dense_axes
            .into_iter()
            .zip(probed.axis_facts)
            .map(|(dense, admitted)| TripleBounds { dense, admitted, reached: admitted })
            .collect();
        let coord_bounds = dense_coords
            .into_iter()
            .zip(probed.coord_facts)
            .map(|(dense, admitted)| TripleBounds { dense, admitted, reached: admitted })
            .collect();
        return DomainBounds {
            axis_bounds,
            coord_bounds,
            domain_empty: false,
            admitted_member_count: (!has_filter).then_some(probed.admitted_count),
        };
    }

    let axis_bounds = dense_axes
        .into_iter()
        .map(|fact| TripleBounds { dense: fact, admitted: fact, reached: fact })
        .collect();
    let coord_bounds = dense_coords
        .into_iter()
        .map(|fact| TripleBounds { dense: fact, admitted: fact, reached: fact })
        .collect();
    DomainBounds { axis_bounds, coord_bounds, domain_empty: false, admitted_member_count: None }
}

#[derive(Clone)]
enum ScopeEntry {
    Point,
    Axis(usize, TripleBounds),
    Value(TripleBounds),
    CapturedTensor { root_def: DefId, ty: Option<TypeId> },
}

struct SafetyScope {
    scopes: Vec<FxHashMap<DefId, ScopeEntry>>,
}

impl SafetyScope {
    fn new(root: FxHashMap<DefId, ScopeEntry>) -> Self {
        Self { scopes: vec![root] }
    }

    fn push(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    fn pop(&mut self) {
        self.scopes.pop();
    }

    fn bind(&mut self, def_id: DefId, entry: ScopeEntry) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(def_id, entry);
        }
    }

    fn lookup(&self, def_id: DefId) -> Option<&ScopeEntry> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&def_id))
    }
}

#[derive(Clone, Copy)]
enum RefinementTarget {
    Local(DefId),
    Axis(usize),
}

#[derive(Clone, Copy)]
enum GuardPredicate {
    NeZero(RefinementTarget),
    EqConst(RefinementTarget, i128),
    GeConst(RefinementTarget, i128),
    LeConst(RefinementTarget, i128),
}

#[derive(Clone)]
struct SafetyEval {
    safety: ExprSafetyClass,
    bounds: TripleBounds,
}

impl SafetyEval {
    const fn total(bounds: TripleBounds) -> Self {
        Self { safety: ExprSafetyClass::Total, bounds }
    }

    const fn decline(reason: SafetyDeclineReason) -> Self {
        Self {
            safety: ExprSafetyClass::PotentiallyTrapping(reason),
            bounds: TripleBounds {
                dense: RegionFact { interval: None, nonzero: false },
                admitted: RegionFact { interval: None, nonzero: false },
                reached: RegionFact { interval: None, nonzero: false },
            },
        }
    }
}

fn combine_safety_class(a: &ExprSafetyClass, b: &ExprSafetyClass) -> ExprSafetyClass {
    match (a, b) {
        (ExprSafetyClass::PotentiallyTrapping(r), _) | (_, ExprSafetyClass::PotentiallyTrapping(r)) => {
            ExprSafetyClass::PotentiallyTrapping(r.clone())
        }
        (ExprSafetyClass::TotalOnAdmittedMembers, _) | (_, ExprSafetyClass::TotalOnAdmittedMembers) => {
            ExprSafetyClass::TotalOnAdmittedMembers
        }
        (ExprSafetyClass::Total, ExprSafetyClass::Total) => ExprSafetyClass::Total,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumericCarrier {
    ExactInt {
        lo: i128,
        hi: i128,
        policy: Option<IntPolicy>,
    },
    UnboundedInt,
    Float {
        policy: Option<FloatPolicyLike>,
        ranged: bool,
    },
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FloatPolicyLike {
    Policy,
}

fn classify_numeric_carrier(types: &TypeTable, ty: TypeId) -> NumericCarrier {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            NumericCarrier::ExactInt { lo: i128::from(i64::MIN), hi: i128::from(i64::MAX), policy: None }
        }
        Type::Primitive(Primitive::Unsigned) => {
            NumericCarrier::ExactInt { lo: 0, hi: i128::from(u64::MAX), policy: None }
        }
        Type::Primitive(Primitive::Float) => NumericCarrier::Float { policy: None, ranged: false },
        Type::SizedNumeric(_, width) if *width == NumericWidth::Inf => NumericCarrier::UnboundedInt,
        Type::SizedNumeric(_, width) if width.is_float() => NumericCarrier::Float { policy: None, ranged: false },
        Type::SizedNumeric(_, width) => match width.integer_range() {
            Some((lo, hi)) => NumericCarrier::ExactInt { lo, hi, policy: None },
            None => NumericCarrier::Other,
        },
        Type::ModularWord(width) => match width.integer_range() {
            Some((lo, hi)) => NumericCarrier::ExactInt { lo, hi, policy: Some(IntPolicy::Wrapping) },
            None => NumericCarrier::Other,
        },
        Type::SaturatingWord(width) => match width.integer_range() {
            Some((lo, hi)) => NumericCarrier::ExactInt { lo, hi, policy: Some(IntPolicy::Saturating) },
            None => NumericCarrier::Other,
        },
        Type::RangedInt { policy, lo, hi, .. } => NumericCarrier::ExactInt { lo: *lo, hi: *hi, policy: Some(*policy) },
        Type::WitnessRangedInt { .. } => NumericCarrier::Other,
        Type::PolicyFloat(..) => NumericCarrier::Float { policy: Some(FloatPolicyLike::Policy), ranged: false },
        Type::RangedFloat { .. } => NumericCarrier::Float { policy: Some(FloatPolicyLike::Policy), ranged: true },
        Type::Rational => NumericCarrier::Other,
        _ => NumericCarrier::Other,
    }
}

fn signed_carrier_min(types: &TypeTable, ty: Option<TypeId>) -> Option<i128> {
    let ty = ty?;
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(i128::from(i64::MIN)),
        Type::SizedNumeric(_, width) if width.is_signed_int() => width.integer_range().map(|(lo, _)| lo),
        Type::SaturatingWord(width) | Type::RangedInt { width, .. } if width.is_signed_int() => {
            width.integer_range().map(|(lo, _)| lo)
        }
        _ => None,
    }
}

fn extract_const_int(mut expr: &HirExpression) -> Option<i128> {
    let mut neg = false;
    loop {
        match &expr.kind {
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            HirExpressionKind::Conversion { source, implicit: Some(_), .. } => expr = source,
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                neg = !neg;
                expr = inner;
            }
            HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
                let raw = i128::try_from(*v).ok()?;
                return if neg { raw.checked_neg() } else { Some(raw) };
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => {
                let raw = digits.parse::<i128>().ok()?;
                return if neg { raw.checked_neg() } else { Some(raw) };
            }
            _ => return None,
        }
    }
}

fn extract_range_bounds(source: &HirExpression) -> Option<(Option<IntInterval>, bool)> {
    let HirExpressionKind::Range { start, end, step, descending, kind, step_fact, .. } = &source.kind else {
        return None;
    };
    if *step_fact == HirRangeStepFact::KnownNonpositive {
        return None;
    }
    if let Some(step_expr) = step
        && *step_fact != HirRangeStepFact::KnownPositive
        && extract_const_int(step_expr).is_none_or(|s| s <= 0)
    {
        return None;
    }
    let lo = extract_const_int(start)?;
    let end_val = extract_const_int(end)?;
    let hi = match kind {
        HirRangeKind::Inclusive => end_val,
        HirRangeKind::Exclusive => end_val.checked_sub(1)?,
    };
    if lo > hi {
        if *descending { None } else { Some((None, true)) }
    } else {
        Some((Some(IntInterval { lo, hi }), false))
    }
}

fn extract_index_components(idx: &HirExpression) -> Option<Vec<&HirExpression>> {
    match &idx.kind {
        HirExpressionKind::Tuple(elems, _) => Some(elems.iter().collect()),
        HirExpressionKind::Array(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for elem in elems {
                match elem {
                    HirArrayElement::Expr(e) => out.push(e),
                    HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => return None,
                }
            }
            Some(out)
        }
        _ => Some(vec![idx]),
    }
}

fn inspect_direct_tensor_path(mut expr: &HirExpression, types: &TypeTable) -> Option<(DefId, bool)> {
    let mut mut_or_own = false;
    loop {
        if expr
            .ty
            .is_some_and(|t| matches!(types.peel_access_marker(t).0, Some(AccessMarker::Mut | AccessMarker::Own)))
        {
            mut_or_own = true;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => return Some((*def_id, mut_or_own)),
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    mut_or_own = true;
                }
                expr = inner;
            }
            _ => return None,
        }
    }
}

fn inspect_index_root(mut expr: &HirExpression, types: &TypeTable) -> Option<(DefId, bool, bool)> {
    let mut mut_or_own = false;
    let mut has_nested_index = false;
    loop {
        if expr
            .ty
            .is_some_and(|t| matches!(types.peel_access_marker(t).0, Some(AccessMarker::Mut | AccessMarker::Own)))
        {
            mut_or_own = true;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => return Some((*def_id, mut_or_own, has_nested_index)),
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    mut_or_own = true;
                }
                expr = inner;
            }
            HirExpressionKind::Field(inner, _) => expr = inner,
            HirExpressionKind::Index(inner, _) => {
                has_nested_index = true;
                expr = inner;
            }
            _ => return None,
        }
    }
}

fn is_immutable_value_scalar(types: &TypeTable, ty: TypeId) -> bool {
    let (marker, peeled) = types.peel_access_marker(ty);
    if matches!(marker, Some(AccessMarker::Mut)) {
        return false;
    }
    matches!(
        types.get(peeled),
        Type::Primitive(
            Primitive::Ascii
                | Primitive::String
                | Primitive::Int
                | Primitive::Float
                | Primitive::Bool
                | Primitive::None
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Decimal
                | Primitive::Instant
        ) | Type::SizedNumeric(..)
            | Type::Bits(..)
            | Type::ModularWord(..)
            | Type::SaturatingWord(..)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(..)
            | Type::Rational
            | Type::Enum(..)
            | Type::Point(..)
            | Type::Space(..)
    )
}

fn infer_container_extents(types: &TypeTable, ty: TypeId) -> Option<Vec<u64>> {
    let (marker, peeled) = types.peel_access_marker(ty);
    if matches!(marker, Some(AccessMarker::Mut)) {
        return None;
    }
    match types.get(peeled) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Vector(_, shape) => {
            let dims = i64s_from_literal_index(*shape, types)?;
            dims.into_iter().map(|d| u64::try_from(d).ok()).collect()
        }
        Type::RangedArray { min, max: Some(max), .. } if min == max => Some(vec![*min]),
        _ => None,
    }
}

struct SafetyAnalyzer<'a> {
    candidate: &'a SpaceExtremumCandidate,
    descriptor: &'a SpaceLoweringDescriptor,
    types: &'a TypeTable,
    frozen: &'a FrozenDeclarationMaps<'a>,
    input_facts: &'a SafetyInputFacts,
    domain_empty: bool,
    expr_safety: FxHashMap<HirId, ExprSafetyClass>,
    captured_inputs: FxHashMap<DefId, InputStability>,
    guarded_exprs: Vec<HirId>,
    first_decline: Option<(Option<HirId>, SafetyDeclineReason)>,
    active_callees: Vec<DefId>,
    under_branch_guard: bool,
}

impl<'a> SafetyAnalyzer<'a> {
    fn record_expr(&mut self, id: HirId, safety: ExprSafetyClass) {
        let merged = match self.expr_safety.get(&id) {
            Some(existing) => combine_safety_class(existing, &safety),
            None => safety,
        };
        if matches!(merged, ExprSafetyClass::TotalOnAdmittedMembers) && !self.guarded_exprs.contains(&id) {
            self.guarded_exprs.push(id);
        }
        if let ExprSafetyClass::PotentiallyTrapping(ref reason) = merged
            && self.first_decline.is_none()
        {
            self.first_decline = Some((Some(id), reason.clone()));
        }
        self.expr_safety.insert(id, merged);
    }

    fn record_decline(&mut self, id: Option<HirId>, reason: SafetyDeclineReason) -> SafetyEval {
        if let Some(expr_id) = id {
            self.record_expr(expr_id, ExprSafetyClass::PotentiallyTrapping(reason.clone()));
        } else if self.first_decline.is_none() {
            self.first_decline = Some((None, reason.clone()));
        }
        SafetyEval::decline(reason)
    }

    fn classify_captured_input(&mut self, def_id: DefId, ty: Option<TypeId>) -> InputStability {
        if self.input_facts.mutable_defs.contains(&def_id) {
            let stability = InputStability::UnknownOrMutableAlias;
            self.captured_inputs.insert(def_id, stability.clone());
            return stability;
        }
        if let Some(t) = ty
            && matches!(self.types.peel_access_marker(t).0, Some(AccessMarker::Mut))
        {
            let stability = InputStability::UnknownOrMutableAlias;
            self.captured_inputs.insert(def_id, stability.clone());
            return stability;
        }
        if let Some(explicit) = self.input_facts.input_stability.get(&def_id) {
            self.captured_inputs.insert(def_id, explicit.clone());
            return explicit.clone();
        }
        if let Some(t) = ty {
            if let Some(extents) = infer_container_extents(self.types, t) {
                let stability = InputStability::ProvenReadOnlyContainer { extents };
                self.captured_inputs.insert(def_id, stability.clone());
                return stability;
            }
            if is_immutable_value_scalar(self.types, t) {
                let stability = InputStability::ProvenReadOnlyScalar;
                self.captured_inputs.insert(def_id, stability.clone());
                return stability;
            }
        }
        let stability = InputStability::UnknownOrMutableAlias;
        self.captured_inputs.insert(def_id, stability.clone());
        stability
    }

    fn extract_refinement_target(&self, expr: &HirExpression, scope: &SafetyScope) -> Option<RefinementTarget> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => match scope.lookup(*def_id) {
                Some(ScopeEntry::Axis(axis_idx, _)) => Some(RefinementTarget::Axis(*axis_idx)),
                Some(ScopeEntry::Value(_)) => Some(RefinementTarget::Local(*def_id)),
                _ => None,
            },
            HirExpressionKind::Field(object, name) => {
                let HirExpressionKind::Path(obj_id) = object.kind else {
                    return None;
                };
                if !matches!(scope.lookup(obj_id), Some(ScopeEntry::Point)) {
                    return None;
                }
                let axis_def = self
                    .descriptor
                    .spec
                    .axes
                    .iter()
                    .find(|axis| axis.name == *name)
                    .map(|axis| axis.def_id)?;
                let axis_idx = self
                    .candidate
                    .axes
                    .iter()
                    .position(|axis| axis.def_id == axis_def)?;
                Some(RefinementTarget::Axis(axis_idx))
            }
            _ => None,
        }
    }

    fn collect_guard_predicates(
        &self,
        expr: &HirExpression,
        truth: bool,
        scope: &SafetyScope,
        out: &mut Vec<GuardPredicate>,
    ) {
        match &expr.kind {
            HirExpressionKind::Unary(HirUnOp::Not, inner) => {
                self.collect_guard_predicates(inner, !truth, scope, out);
            }
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) if truth => {
                self.collect_guard_predicates(lhs, true, scope, out);
                self.collect_guard_predicates(rhs, true, scope, out);
            }
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) if !truth => {
                self.collect_guard_predicates(lhs, false, scope, out);
                self.collect_guard_predicates(rhs, false, scope, out);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let effective_op = match (op, truth) {
                    (HirBinOp::Eq, true) | (HirBinOp::NotEq, false) => Some(HirBinOp::Eq),
                    (HirBinOp::NotEq, true) | (HirBinOp::Eq, false) => Some(HirBinOp::NotEq),
                    (HirBinOp::Gt, true) | (HirBinOp::LtEq, false) => Some(HirBinOp::Gt),
                    (HirBinOp::GtEq, true) | (HirBinOp::Lt, false) => Some(HirBinOp::GtEq),
                    (HirBinOp::Lt, true) | (HirBinOp::GtEq, false) => Some(HirBinOp::Lt),
                    (HirBinOp::LtEq, true) | (HirBinOp::Gt, false) => Some(HirBinOp::LtEq),
                    _ => None,
                };
                let Some(eff) = effective_op else {
                    return;
                };
                let (target, c, flipped) = if let (Some(t), Some(c)) =
                    (self.extract_refinement_target(lhs, scope), extract_const_int(rhs))
                {
                    (t, c, false)
                } else if let (Some(c), Some(t)) = (extract_const_int(lhs), self.extract_refinement_target(rhs, scope))
                {
                    (t, c, true)
                } else {
                    return;
                };
                let oriented = if flipped {
                    match eff {
                        HirBinOp::Gt => HirBinOp::Lt,
                        HirBinOp::GtEq => HirBinOp::LtEq,
                        HirBinOp::Lt => HirBinOp::Gt,
                        HirBinOp::LtEq => HirBinOp::GtEq,
                        other => other,
                    }
                } else {
                    eff
                };
                match oriented {
                    HirBinOp::NotEq if c == 0 => out.push(GuardPredicate::NeZero(target)),
                    HirBinOp::Eq => out.push(GuardPredicate::EqConst(target, c)),
                    HirBinOp::Gt => {
                        if let Some(c1) = c.checked_add(1) {
                            out.push(GuardPredicate::GeConst(target, c1));
                        }
                    }
                    HirBinOp::GtEq => out.push(GuardPredicate::GeConst(target, c)),
                    HirBinOp::Lt => {
                        if let Some(c1) = c.checked_sub(1) {
                            out.push(GuardPredicate::LeConst(target, c1));
                        }
                    }
                    HirBinOp::LtEq => out.push(GuardPredicate::LeConst(target, c)),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn apply_guard_refinements(
        &self,
        cond: &HirExpression,
        truth: bool,
        scope: &mut SafetyScope,
        axis_reached: &mut [RegionFact],
    ) {
        let mut preds = Vec::new();
        self.collect_guard_predicates(cond, truth, scope, &mut preds);
        for pred in preds {
            let apply_fact = |fact: RegionFact| -> RegionFact {
                match pred {
                    GuardPredicate::NeZero(_) => fact.refine_ne_zero(),
                    GuardPredicate::EqConst(_, c) => fact.refine_eq_const(c),
                    GuardPredicate::GeConst(_, c) => fact.refine_ge_const(c),
                    GuardPredicate::LeConst(_, c) => fact.refine_le_const(c),
                }
            };
            let target = match pred {
                GuardPredicate::NeZero(t)
                | GuardPredicate::EqConst(t, _)
                | GuardPredicate::GeConst(t, _)
                | GuardPredicate::LeConst(t, _) => t,
            };
            match target {
                RefinementTarget::Axis(idx) => {
                    if let Some(slot) = axis_reached.get_mut(idx) {
                        *slot = apply_fact(*slot);
                    }
                }
                RefinementTarget::Local(def_id) => {
                    if let Some(ScopeEntry::Value(bounds)) = scope.lookup(def_id).cloned() {
                        let refined = TripleBounds {
                            dense: bounds.dense,
                            admitted: bounds.admitted,
                            reached: apply_fact(bounds.reached),
                        };
                        scope.bind(def_id, ScopeEntry::Value(refined));
                    }
                }
            }
        }
    }

    fn eval_body(
        &mut self,
        body: &HirBlock,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let mut returns: Option<SafetyEval> = None;
        let tail = self.eval_block_collecting(body, scope, axis_bounds, axis_reached, call_depth, &mut returns);
        match (returns, tail) {
            (Some(r), Some(t)) => {
                SafetyEval { safety: combine_safety_class(&r.safety, &t.safety), bounds: r.bounds.join(t.bounds) }
            }
            (Some(v), None) | (None, Some(v)) => v,
            (None, None) => self.record_decline(None, SafetyDeclineReason::UnsupportedExpression),
        }
    }

    fn eval_block_collecting(
        &mut self,
        block: &HirBlock,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
        returns: &mut Option<SafetyEval>,
    ) -> Option<SafetyEval> {
        scope.push();
        let mut acc_safety = ExprSafetyClass::Total;
        for stmt in &block.statements {
            let stmt_safety = self.eval_stmt(stmt, scope, axis_bounds, axis_reached, call_depth, returns);
            acc_safety = combine_safety_class(&acc_safety, &stmt_safety);
        }
        let tail = block.expr.as_ref().map(|tail_expr| {
            let eval = self.eval_expr(tail_expr, scope, axis_bounds, axis_reached, call_depth);
            SafetyEval { safety: combine_safety_class(&acc_safety, &eval.safety), bounds: eval.bounds }
        });
        scope.pop();
        if tail.is_none() && !matches!(acc_safety, ExprSafetyClass::Total) {
            *returns = Some(match returns.take() {
                Some(prev) => {
                    SafetyEval { safety: combine_safety_class(&prev.safety, &acc_safety), bounds: prev.bounds }
                }
                None => SafetyEval { safety: acc_safety, bounds: TripleBounds::default() },
            });
        }
        tail
    }

    fn eval_stmt(
        &mut self,
        stmt: &HirStatement,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
        returns: &mut Option<SafetyEval>,
    ) -> ExprSafetyClass {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if local.mutable || local.is_await || local.await_store.is_some() {
                    return self
                        .record_decline(local.init.as_ref().map(|e| e.id), SafetyDeclineReason::EffectfulOperation)
                        .safety;
                }
                let Some(init) = local.init.as_ref() else {
                    return self
                        .record_decline(None, SafetyDeclineReason::UnsupportedExpression)
                        .safety;
                };
                let eval = self.eval_expr(init, scope, axis_bounds, axis_reached, call_depth);
                scope.bind(local.def_id, ScopeEntry::Value(eval.bounds));
                eval.safety
            }
            HirStatementKind::Expr(expr) => {
                self.eval_expr(expr, scope, axis_bounds, axis_reached, call_depth)
                    .safety
            }
            HirStatementKind::Return(Some(expr)) => {
                let eval = self.eval_expr(expr, scope, axis_bounds, axis_reached, call_depth);
                let combined = match returns.take() {
                    Some(prev) => SafetyEval {
                        safety: combine_safety_class(&prev.safety, &eval.safety),
                        bounds: prev.bounds.join(eval.bounds),
                    },
                    None => eval.clone(),
                };
                *returns = Some(combined);
                eval.safety
            }
            HirStatementKind::Return(None) => {
                self.record_decline(None, SafetyDeclineReason::UnsupportedExpression)
                    .safety
            }
            HirStatementKind::Pass => ExprSafetyClass::Total,
            HirStatementKind::IncDec(inc) => {
                self.record_decline(Some(inc.target.id), SafetyDeclineReason::EffectfulOperation)
                    .safety
            }
            HirStatementKind::ReturnThread(expr_opt) => {
                self.record_decline(expr_opt.as_ref().map(|e| e.id), SafetyDeclineReason::EffectfulOperation)
                    .safety
            }
            HirStatementKind::ReduceNext(expr) => {
                self.record_decline(Some(expr.id), SafetyDeclineReason::EffectfulOperation)
                    .safety
            }
            HirStatementKind::ReduceStop | HirStatementKind::UnsupportedReduceStop | HirStatementKind::Guard(_) => {
                self.record_decline(None, SafetyDeclineReason::EffectfulOperation)
                    .safety
            }
            HirStatementKind::Break(_) | HirStatementKind::Continue(_) => {
                self.record_decline(None, SafetyDeclineReason::UnsupportedExpression)
                    .safety
            }
        }
    }

    fn eval_expr(
        &mut self,
        expr: &HirExpression,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let eval = match &expr.kind {
            HirExpressionKind::Literal(lit) => self.eval_literal(lit),
            HirExpressionKind::Empty => SafetyEval::total(TripleBounds::default()),
            HirExpressionKind::Path(def_id) => self.eval_path(*def_id, expr, scope, axis_bounds, axis_reached),
            HirExpressionKind::Field(object, name) => {
                self.eval_field(object, *name, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Unary(op, inner) => {
                self.eval_unary(expr, *op, inner, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.eval_binary(expr, *op, lhs, rhs, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Index(base, idx) => {
                self.eval_index(expr, base, idx, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Widen { operand, .. }
            | HirExpressionKind::Ascribe { source: operand, entries: None, .. } => {
                self.eval_expr(operand, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Conversion { source, target, recovery, route, .. } => self.eval_conversion(
                expr,
                source,
                target,
                recovery.as_deref(),
                route.as_ref(),
                scope,
                axis_bounds,
                axis_reached,
                call_depth,
            ),
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    SafetyEval::decline(SafetyDeclineReason::EffectfulOperation)
                } else {
                    self.eval_expr(inner, scope, axis_bounds, axis_reached, call_depth)
                }
            }
            HirExpressionKind::Tuple(elems, _) => {
                self.eval_expr_seq(elems.iter(), scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Array(elems) => {
                let mut safety = ExprSafetyClass::Total;
                for elem in elems {
                    match elem {
                        HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => {
                            let ev = self.eval_expr(e, scope, axis_bounds, axis_reached, call_depth);
                            safety = combine_safety_class(&safety, &ev.safety);
                        }
                        HirArrayElement::Infer(_) => {
                            safety = combine_safety_class(
                                &safety,
                                &ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::UnsupportedExpression),
                            );
                        }
                    }
                }
                SafetyEval { safety, bounds: TripleBounds::default() }
            }
            HirExpressionKind::Range { start, end, step, step_fact, .. } => {
                let start_ev = self.eval_expr(start, scope, axis_bounds, axis_reached, call_depth);
                let end_ev = self.eval_expr(end, scope, axis_bounds, axis_reached, call_depth);
                let mut safety = combine_safety_class(&start_ev.safety, &end_ev.safety);
                if let Some(step_expr) = step {
                    let step_ev = self.eval_expr(step_expr, scope, axis_bounds, axis_reached, call_depth);
                    safety = combine_safety_class(&safety, &step_ev.safety);
                    if !matches!(safety, ExprSafetyClass::PotentiallyTrapping(_)) {
                        match step_fact {
                            HirRangeStepFact::KnownNonpositive => {
                                safety = ExprSafetyClass::PotentiallyTrapping(
                                    SafetyDeclineReason::PotentialArithmeticOverflow,
                                );
                            }
                            HirRangeStepFact::KnownPositive => {}
                            HirRangeStepFact::Absent | HirRangeStepFact::Unknown => {
                                let dense_pos = step_ev.bounds.dense.interval.is_some_and(|iv| iv.lo > 0);
                                if !dense_pos {
                                    if self.domain_empty {
                                        safety =
                                            combine_safety_class(&safety, &ExprSafetyClass::TotalOnAdmittedMembers);
                                    } else {
                                        let active = if self.under_branch_guard {
                                            step_ev.bounds.reached
                                        } else {
                                            step_ev.bounds.admitted
                                        };
                                        if active.interval.is_some_and(|iv| iv.lo > 0) {
                                            safety =
                                                combine_safety_class(&safety, &ExprSafetyClass::TotalOnAdmittedMembers);
                                        } else {
                                            safety = ExprSafetyClass::PotentiallyTrapping(
                                                SafetyDeclineReason::PotentialArithmeticOverflow,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if *step_fact == HirRangeStepFact::KnownNonpositive {
                    safety = combine_safety_class(
                        &safety,
                        &ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::PotentialArithmeticOverflow),
                    );
                }
                SafetyEval { safety, bounds: TripleBounds::default() }
            }
            HirExpressionKind::Block(block) => {
                let mut returns = None;
                let tail =
                    self.eval_block_collecting(block, scope, axis_bounds, axis_reached, call_depth, &mut returns);
                match (returns, tail) {
                    (Some(r), Some(t)) => SafetyEval {
                        safety: combine_safety_class(&r.safety, &t.safety),
                        bounds: r.bounds.join(t.bounds),
                    },
                    (Some(v), None) | (None, Some(v)) => v,
                    (None, None) => SafetyEval::total(TripleBounds::default()),
                }
            }
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => {
                if then_catch.is_some() {
                    SafetyEval::decline(SafetyDeclineReason::EffectfulOperation)
                } else {
                    self.eval_if(
                        cond,
                        then_block,
                        else_block.as_ref(),
                        scope,
                        axis_bounds,
                        axis_reached,
                        call_depth,
                    )
                }
            }
            HirExpressionKind::Reduction { .. } => {
                self.eval_inner_reduction(expr, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::MethodCall(receiver, name, generics, args, err_conv) => self.eval_method_call(
                receiver,
                *name,
                generics,
                args,
                *err_conv,
                scope,
                axis_bounds,
                axis_reached,
                call_depth,
            ),
            HirExpressionKind::Call(callee, generics, args, err_conv) => {
                self.eval_call(callee, generics, args, *err_conv, scope, axis_bounds, axis_reached, call_depth)
            }
            HirExpressionKind::Deref(_) | HirExpressionKind::NonNull(..) | HirExpressionKind::OptionalChain(..) => {
                SafetyEval::decline(SafetyDeclineReason::PotentialNullDeref)
            }
            HirExpressionKind::Assign(..)
            | HirExpressionKind::ConversionAssign { .. }
            | HirExpressionKind::CopyInto { .. }
            | HirExpressionKind::SinkInto { .. }
            | HirExpressionKind::Assert(..)
            | HirExpressionKind::Panic(..)
            | HirExpressionKind::Throw(..)
            | HirExpressionKind::Await(..)
            | HirExpressionKind::ReturnAwait(..)
            | HirExpressionKind::Yield(..)
            | HirExpressionKind::LegacySuspend(..)
            | HirExpressionKind::Route { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(..)
            | HirExpressionKind::ReadLine => SafetyEval::decline(SafetyDeclineReason::EffectfulOperation),
            HirExpressionKind::Ref(radix_hir::HirRefKind::Mutable, _) => {
                SafetyEval::decline(SafetyDeclineReason::EffectfulOperation)
            }
            HirExpressionKind::Ref(radix_hir::HirRefKind::Shared, inner) => {
                self.eval_expr(inner, scope, axis_bounds, axis_reached, call_depth)
            }
            _ => SafetyEval::decline(SafetyDeclineReason::UnsupportedExpression),
        };
        self.record_expr(expr.id, eval.safety.clone());
        eval
    }

    fn eval_literal(&self, lit: &HirLiteral) -> SafetyEval {
        let bounds = match lit {
            HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => {
                i128::try_from(*v).map_or_else(|_| TripleBounds::default(), TripleBounds::constant)
            }
            HirLiteral::BigInt(digits) => digits
                .parse::<i128>()
                .map_or_else(|_| TripleBounds::default(), TripleBounds::constant),
            _ => TripleBounds::default(),
        };
        SafetyEval::total(bounds)
    }

    fn eval_path(
        &mut self,
        def_id: DefId,
        expr: &HirExpression,
        scope: &SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &[RegionFact],
    ) -> SafetyEval {
        match scope.lookup(def_id) {
            Some(ScopeEntry::Point) => SafetyEval::total(TripleBounds::default()),
            Some(ScopeEntry::Axis(idx, base)) => {
                let mut bounds = *axis_bounds.get(*idx).unwrap_or(base);
                if let Some(&reached) = axis_reached.get(*idx) {
                    bounds.reached = reached;
                }
                SafetyEval::total(bounds)
            }
            Some(ScopeEntry::Value(bounds)) => SafetyEval::total(*bounds),
            Some(ScopeEntry::CapturedTensor { root_def, ty }) => {
                let stability = self.classify_captured_input(*root_def, ty.or(expr.ty));
                match stability {
                    InputStability::UnknownOrMutableAlias => {
                        SafetyEval::decline(SafetyDeclineReason::MutableOrAliasedInput(*root_def))
                    }
                    InputStability::ProvenReadOnlyScalar | InputStability::ProvenReadOnlyContainer { .. } => {
                        SafetyEval::total(TripleBounds::default())
                    }
                }
            }
            None => {
                let stability = self.classify_captured_input(def_id, expr.ty);
                match stability {
                    InputStability::UnknownOrMutableAlias => {
                        SafetyEval::decline(SafetyDeclineReason::MutableOrAliasedInput(def_id))
                    }
                    InputStability::ProvenReadOnlyScalar | InputStability::ProvenReadOnlyContainer { .. } => {
                        SafetyEval::total(TripleBounds::default())
                    }
                }
            }
        }
    }

    fn eval_field(
        &mut self,
        object: &HirExpression,
        name: radix_lexer::Symbol,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        if let HirExpressionKind::Path(obj_id) = object.kind
            && matches!(scope.lookup(obj_id), Some(ScopeEntry::Point))
            && let Some(axis_def) = self
                .descriptor
                .spec
                .axes
                .iter()
                .find(|axis| axis.name == name)
                .map(|axis| axis.def_id)
            && let Some(axis_idx) = self
                .candidate
                .axes
                .iter()
                .position(|axis| axis.def_id == axis_def)
        {
            self.record_expr(object.id, ExprSafetyClass::Total);
            let mut bounds = axis_bounds.get(axis_idx).copied().unwrap_or_default();
            if let Some(&reached) = axis_reached.get(axis_idx) {
                bounds.reached = reached;
            }
            return SafetyEval::total(bounds);
        }
        let obj_eval = self.eval_expr(object, scope, axis_bounds, axis_reached, call_depth);
        SafetyEval { safety: obj_eval.safety, bounds: TripleBounds::default() }
    }

    fn finalize_arith(
        &self,
        expr: &HirExpression,
        operand_safety: ExprSafetyClass,
        bounds: TripleBounds,
        overflow_flags: [bool; 3],
    ) -> SafetyEval {
        if matches!(operand_safety, ExprSafetyClass::PotentiallyTrapping(_)) {
            return SafetyEval { safety: operand_safety, bounds: TripleBounds::default() };
        }
        let Some(ty) = expr.ty else {
            return SafetyEval { safety: operand_safety, bounds: TripleBounds::default() };
        };
        match classify_numeric_carrier(self.types, ty) {
            NumericCarrier::UnboundedInt => {
                let validated = TripleBounds {
                    dense: if overflow_flags[0] {
                        RegionFact::default()
                    } else {
                        bounds.dense
                    },
                    admitted: if overflow_flags[1] {
                        RegionFact::default()
                    } else {
                        bounds.admitted
                    },
                    reached: if overflow_flags[2] {
                        RegionFact::default()
                    } else {
                        bounds.reached
                    },
                };
                SafetyEval { safety: operand_safety, bounds: validated }
            }
            NumericCarrier::ExactInt { lo: c_lo, hi: c_hi, policy } => {
                let check_region = |fact: RegionFact, ov: bool| -> (RegionFact, bool) {
                    let fits = !ov && fact.interval.is_some_and(|iv| iv.is_subset_of(c_lo, c_hi));
                    let exceeded = ov || fact.interval.is_some_and(|iv| !iv.is_subset_of(c_lo, c_hi));
                    let safe_fact = if fits { fact } else { RegionFact::default() };
                    let traps = match policy {
                        None | Some(IntPolicy::Trapping) => exceeded || !fits,
                        Some(IntPolicy::Wrapping | IntPolicy::Saturating) => false,
                    };
                    (safe_fact, traps)
                };
                let (dense_safe, dense_traps) = check_region(bounds.dense, overflow_flags[0]);
                let (admitted_safe, admitted_traps) = check_region(bounds.admitted, overflow_flags[1]);
                let (reached_safe, reached_traps) = check_region(bounds.reached, overflow_flags[2]);
                let validated = TripleBounds { dense: dense_safe, admitted: admitted_safe, reached: reached_safe };
                let safety = if !dense_traps {
                    operand_safety
                } else if self.domain_empty {
                    combine_safety_class(&operand_safety, &ExprSafetyClass::TotalOnAdmittedMembers)
                } else {
                    let active_traps = if self.under_branch_guard {
                        reached_traps
                    } else {
                        admitted_traps
                    };
                    if !active_traps {
                        combine_safety_class(&operand_safety, &ExprSafetyClass::TotalOnAdmittedMembers)
                    } else {
                        ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::PotentialArithmeticOverflow)
                    }
                };
                SafetyEval { safety, bounds: validated }
            }
            NumericCarrier::Float { .. } | NumericCarrier::Other => {
                SafetyEval { safety: operand_safety, bounds: TripleBounds::default() }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_unary(
        &mut self,
        expr: &HirExpression,
        op: HirUnOp,
        inner: &HirExpression,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let ev = self.eval_expr(inner, scope, axis_bounds, axis_reached, call_depth);
        match op {
            HirUnOp::Neg => {
                let (bounds, overflow_flags) = ev.bounds.neg();
                self.finalize_arith(expr, ev.safety, bounds, overflow_flags)
            }
            HirUnOp::Not | HirUnOp::BitNot => SafetyEval { safety: ev.safety, bounds: TripleBounds::default() },
        }
    }

    fn eval_expr_seq<'e>(
        &mut self,
        exprs: impl IntoIterator<Item = &'e HirExpression>,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let mut safety = ExprSafetyClass::Total;
        for expr in exprs {
            let ev = self.eval_expr(expr, scope, axis_bounds, axis_reached, call_depth);
            safety = combine_safety_class(&safety, &ev.safety);
        }
        SafetyEval { safety, bounds: TripleBounds::default() }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_binary(
        &mut self,
        expr: &HirExpression,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        if matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce) {
            let lhs_ev = self.eval_expr(lhs, scope, axis_bounds, axis_reached, call_depth);
            let saved_guard = self.under_branch_guard;
            self.under_branch_guard = true;
            scope.push();
            let mut branch_axis_reached = axis_reached.to_vec();
            match op {
                HirBinOp::And => self.apply_guard_refinements(lhs, true, scope, &mut branch_axis_reached),
                HirBinOp::Or => self.apply_guard_refinements(lhs, false, scope, &mut branch_axis_reached),
                _ => {}
            }
            let rhs_ev = self.eval_expr(rhs, scope, axis_bounds, &mut branch_axis_reached, call_depth);
            scope.pop();
            self.under_branch_guard = saved_guard;
            return SafetyEval {
                safety: combine_safety_class(&lhs_ev.safety, &rhs_ev.safety),
                bounds: TripleBounds::default(),
            };
        }

        let lhs_ev = self.eval_expr(lhs, scope, axis_bounds, axis_reached, call_depth);
        let rhs_ev = self.eval_expr(rhs, scope, axis_bounds, axis_reached, call_depth);
        let operand_safety = combine_safety_class(&lhs_ev.safety, &rhs_ev.safety);

        if op.is_glyph_product() {
            let reason = if matches!(op, HirBinOp::HadamardDiv) {
                SafetyDeclineReason::PotentialDivisionOrModByZero
            } else {
                SafetyDeclineReason::UnsupportedExpression
            };
            return SafetyEval {
                safety: combine_safety_class(&operand_safety, &ExprSafetyClass::PotentiallyTrapping(reason)),
                bounds: TripleBounds::default(),
            };
        }

        match op {
            HirBinOp::Add => {
                let (bounds, overflow_flags) = lhs_ev.bounds.add(rhs_ev.bounds);
                self.finalize_arith(expr, operand_safety, bounds, overflow_flags)
            }
            HirBinOp::Sub => {
                let (bounds, overflow_flags) = lhs_ev.bounds.sub(rhs_ev.bounds);
                self.finalize_arith(expr, operand_safety, bounds, overflow_flags)
            }
            HirBinOp::Mul => {
                let (bounds, overflow_flags) = lhs_ev.bounds.mul(rhs_ev.bounds);
                self.finalize_arith(expr, operand_safety, bounds, overflow_flags)
            }
            HirBinOp::Div | HirBinOp::TrueDiv | HirBinOp::Mod => {
                if matches!(operand_safety, ExprSafetyClass::PotentiallyTrapping(_)) {
                    return SafetyEval { safety: operand_safety, bounds: TripleBounds::default() };
                }
                let min_bound = if matches!(op, HirBinOp::Div | HirBinOp::Mod) {
                    signed_carrier_min(self.types, expr.ty.or(lhs.ty))
                } else {
                    None
                };
                let check_region = |div_fact: RegionFact, num_fact: RegionFact| -> Result<(), SafetyDeclineReason> {
                    if !div_fact.is_nonzero() {
                        return Err(SafetyDeclineReason::PotentialDivisionOrModByZero);
                    }
                    if let Some(min_v) = min_bound
                        && div_fact.may_contain(-1)
                        && num_fact.may_contain(min_v)
                    {
                        return Err(SafetyDeclineReason::PotentialArithmeticOverflow);
                    }
                    Ok(())
                };
                let dense_ok = check_region(rhs_ev.bounds.dense, lhs_ev.bounds.dense).is_ok();
                let safety = if dense_ok {
                    operand_safety
                } else if self.domain_empty {
                    combine_safety_class(&operand_safety, &ExprSafetyClass::TotalOnAdmittedMembers)
                } else {
                    let active_rhs = if self.under_branch_guard {
                        rhs_ev.bounds.reached
                    } else {
                        rhs_ev.bounds.admitted
                    };
                    let active_lhs = if self.under_branch_guard {
                        lhs_ev.bounds.reached
                    } else {
                        lhs_ev.bounds.admitted
                    };
                    match check_region(active_rhs, active_lhs) {
                        Ok(()) => combine_safety_class(&operand_safety, &ExprSafetyClass::TotalOnAdmittedMembers),
                        Err(reason) => ExprSafetyClass::PotentiallyTrapping(reason),
                    }
                };
                let bounds = if matches!(op, HirBinOp::Div) {
                    lhs_ev.bounds.div_nonneg(rhs_ev.bounds)
                } else if matches!(op, HirBinOp::Mod) {
                    lhs_ev.bounds.mod_nonneg(rhs_ev.bounds)
                } else {
                    TripleBounds::default()
                };
                SafetyEval { safety, bounds }
            }
            _ => SafetyEval { safety: operand_safety, bounds: TripleBounds::default() },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_index(
        &mut self,
        expr: &HirExpression,
        base: &HirExpression,
        idx: &HirExpression,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let Some((root_def, mut_or_own, has_nested_index)) = inspect_index_root(base, self.types) else {
            return SafetyEval::decline(SafetyDeclineReason::UnprovenIndexBounds);
        };
        if mut_or_own {
            self.captured_inputs
                .insert(root_def, InputStability::UnknownOrMutableAlias);
            self.record_expr(
                base.id,
                ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::MutableOrAliasedInput(root_def)),
            );
            return SafetyEval::decline(SafetyDeclineReason::MutableOrAliasedInput(root_def));
        }
        if has_nested_index {
            let base_ev = self.eval_expr(base, scope, axis_bounds, axis_reached, call_depth);
            let idx_ev = self.eval_expr(idx, scope, axis_bounds, axis_reached, call_depth);
            let combined = combine_safety_class(&base_ev.safety, &idx_ev.safety);
            return SafetyEval {
                safety: combine_safety_class(
                    &combined,
                    &ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::UnprovenIndexBounds),
                ),
                bounds: TripleBounds::default(),
            };
        }
        let (effective_root, effective_ty) = match scope.lookup(root_def) {
            Some(ScopeEntry::CapturedTensor { root_def: caller_def, ty: caller_ty })
                if inspect_direct_tensor_path(base, self.types).is_some() =>
            {
                (*caller_def, caller_ty.or(base.ty))
            }
            Some(_) => {
                let base_ev = self.eval_expr(base, scope, axis_bounds, axis_reached, call_depth);
                let idx_ev = self.eval_expr(idx, scope, axis_bounds, axis_reached, call_depth);
                let combined = combine_safety_class(&base_ev.safety, &idx_ev.safety);
                return SafetyEval {
                    safety: combine_safety_class(
                        &combined,
                        &ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::UnprovenIndexBounds),
                    ),
                    bounds: TripleBounds::default(),
                };
            }
            None => (root_def, base.ty),
        };

        let stability = self.classify_captured_input(effective_root, effective_ty);
        match stability {
            InputStability::UnknownOrMutableAlias
                if self.input_facts.mutable_defs.contains(&effective_root)
                    || matches!(
                        self.input_facts.input_stability.get(&effective_root),
                        Some(InputStability::UnknownOrMutableAlias)
                    ) =>
            {
                self.record_expr(
                    base.id,
                    ExprSafetyClass::PotentiallyTrapping(SafetyDeclineReason::MutableOrAliasedInput(effective_root)),
                );
                SafetyEval::decline(SafetyDeclineReason::MutableOrAliasedInput(effective_root))
            }
            InputStability::ProvenReadOnlyContainer { extents } => {
                self.record_expr(base.id, ExprSafetyClass::Total);
                let Some(components) = extract_index_components(idx) else {
                    return SafetyEval::decline(SafetyDeclineReason::UnprovenIndexBounds);
                };
                let mut component_evals = Vec::with_capacity(components.len());
                let mut combined = ExprSafetyClass::Total;
                for comp in &components {
                    let ev = self.eval_expr(comp, scope, axis_bounds, axis_reached, call_depth);
                    combined = combine_safety_class(&combined, &ev.safety);
                    component_evals.push(ev);
                }
                self.record_expr(idx.id, combined.clone());
                if matches!(combined, ExprSafetyClass::PotentiallyTrapping(_)) {
                    return SafetyEval { safety: combined, bounds: TripleBounds::default() };
                }
                if component_evals.len() != extents.len() {
                    return SafetyEval::decline(SafetyDeclineReason::UnprovenIndexBounds);
                }
                let mut overall = combined;
                for (ev, &extent) in component_evals.iter().zip(extents.iter()) {
                    if ev.bounds.dense.is_within_extent(extent) {
                        continue;
                    }
                    if self.domain_empty {
                        overall = combine_safety_class(&overall, &ExprSafetyClass::TotalOnAdmittedMembers);
                        continue;
                    }
                    let active = if self.under_branch_guard {
                        ev.bounds.reached
                    } else {
                        ev.bounds.admitted
                    };
                    if active.is_within_extent(extent) {
                        overall = combine_safety_class(&overall, &ExprSafetyClass::TotalOnAdmittedMembers);
                    } else {
                        return SafetyEval::decline(SafetyDeclineReason::UnprovenIndexBounds);
                    }
                }
                let mut bounds = TripleBounds::default();
                if let Some(ty) = expr.ty
                    && let NumericCarrier::ExactInt { lo, hi, .. } = classify_numeric_carrier(self.types, ty)
                    && lo <= hi
                {
                    let fact = RegionFact::from_interval(IntInterval { lo, hi });
                    bounds = TripleBounds { dense: fact, admitted: fact, reached: fact };
                }
                SafetyEval { safety: overall, bounds }
            }
            _ => {
                let idx_ev = self.eval_expr(idx, scope, axis_bounds, axis_reached, call_depth);
                if matches!(idx_ev.safety, ExprSafetyClass::PotentiallyTrapping(_)) {
                    return SafetyEval { safety: idx_ev.safety, bounds: TripleBounds::default() };
                }
                SafetyEval::decline(SafetyDeclineReason::UnprovenIndexBounds)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_conversion(
        &mut self,
        _expr: &HirExpression,
        source: &HirExpression,
        target: &HirConversionTarget,
        recovery: Option<&HirExpression>,
        route: Option<&HirConversionRoute>,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let src_ev = self.eval_expr(source, scope, axis_bounds, axis_reached, call_depth);
        let rec_safety = recovery.map_or(ExprSafetyClass::Total, |r| {
            self.eval_expr(r, scope, axis_bounds, axis_reached, call_depth)
                .safety
        });
        let base_safety = combine_safety_class(&src_ev.safety, &rec_safety);
        if matches!(base_safety, ExprSafetyClass::PotentiallyTrapping(_)) {
            return SafetyEval { safety: base_safety, bounds: TripleBounds::default() };
        }
        if let Some(HirConversionRoute::Function { def_id, .. }) = route {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(*def_id)));
        }
        let HirConversionTarget::Type(dst_ty) = target;
        let Some(src_ty) = source.ty else {
            return SafetyEval::decline(SafetyDeclineReason::PotentialArithmeticOverflow);
        };
        let (_, peeled_src) = self.types.peel_access_marker(src_ty);
        let (_, peeled_dst) = self.types.peel_access_marker(*dst_ty);
        if peeled_src == peeled_dst {
            return SafetyEval { safety: base_safety, bounds: src_ev.bounds };
        }
        let src_carrier = classify_numeric_carrier(self.types, peeled_src);
        let dst_carrier = classify_numeric_carrier(self.types, peeled_dst);

        match (src_carrier, dst_carrier) {
            (NumericCarrier::ExactInt { .. } | NumericCarrier::UnboundedInt, NumericCarrier::UnboundedInt) => {
                SafetyEval { safety: base_safety, bounds: src_ev.bounds }
            }
            (
                NumericCarrier::ExactInt { lo: s_lo, hi: s_hi, .. },
                NumericCarrier::ExactInt { lo: d_lo, hi: d_hi, policy: None },
            ) if s_lo >= d_lo && s_hi <= d_hi => SafetyEval { safety: base_safety, bounds: src_ev.bounds },
            (
                NumericCarrier::ExactInt { .. } | NumericCarrier::UnboundedInt,
                NumericCarrier::ExactInt { lo: d_lo, hi: d_hi, .. },
            ) => {
                let active = if self.under_branch_guard {
                    src_ev.bounds.reached
                } else {
                    src_ev.bounds.admitted
                };
                if src_ev.bounds.dense.is_subset_of(d_lo, d_hi) {
                    SafetyEval { safety: base_safety, bounds: src_ev.bounds }
                } else if self.domain_empty || active.is_subset_of(d_lo, d_hi) {
                    SafetyEval {
                        safety: combine_safety_class(&base_safety, &ExprSafetyClass::TotalOnAdmittedMembers),
                        bounds: src_ev.bounds,
                    }
                } else {
                    SafetyEval::decline(SafetyDeclineReason::PotentialArithmeticOverflow)
                }
            }
            (
                NumericCarrier::Float { policy: None, ranged: false },
                NumericCarrier::Float { policy: None, ranged: false },
            ) => SafetyEval { safety: base_safety, bounds: TripleBounds::default() },
            (
                NumericCarrier::ExactInt { .. } | NumericCarrier::UnboundedInt,
                NumericCarrier::Float { policy: None, ranged: false },
            ) => SafetyEval { safety: base_safety, bounds: TripleBounds::default() },
            _ => SafetyEval::decline(SafetyDeclineReason::PotentialArithmeticOverflow),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_if(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let cond_ev = self.eval_expr(cond, scope, axis_bounds, axis_reached, call_depth);
        let saved_guard = self.under_branch_guard;
        self.under_branch_guard = true;

        scope.push();
        let mut then_axis_reached = axis_reached.to_vec();
        self.apply_guard_refinements(cond, true, scope, &mut then_axis_reached);
        let mut then_returns = None;
        let then_tail = self.eval_block_collecting(
            then_block,
            scope,
            axis_bounds,
            &mut then_axis_reached,
            call_depth,
            &mut then_returns,
        );
        scope.pop();
        let then_eval = match (then_returns, then_tail) {
            (Some(r), Some(t)) => {
                Some(SafetyEval { safety: combine_safety_class(&r.safety, &t.safety), bounds: r.bounds.join(t.bounds) })
            }
            (Some(v), None) | (None, Some(v)) => Some(v),
            (None, None) => None,
        };

        let else_eval = if let Some(eb) = else_block {
            scope.push();
            let mut else_axis_reached = axis_reached.to_vec();
            self.apply_guard_refinements(cond, false, scope, &mut else_axis_reached);
            let mut else_returns = None;
            let else_tail = self.eval_block_collecting(
                eb,
                scope,
                axis_bounds,
                &mut else_axis_reached,
                call_depth,
                &mut else_returns,
            );
            scope.pop();
            match (else_returns, else_tail) {
                (Some(r), Some(t)) => Some(SafetyEval {
                    safety: combine_safety_class(&r.safety, &t.safety),
                    bounds: r.bounds.join(t.bounds),
                }),
                (Some(v), None) | (None, Some(v)) => Some(v),
                (None, None) => None,
            }
        } else {
            None
        };

        self.under_branch_guard = saved_guard;

        let mut safety = cond_ev.safety;
        if let Some(ref t) = then_eval {
            safety = combine_safety_class(&safety, &t.safety);
        }
        if let Some(ref e) = else_eval {
            safety = combine_safety_class(&safety, &e.safety);
        }
        let bounds = match (then_eval, else_eval) {
            (Some(t), Some(e)) => t.bounds.join(e.bounds),
            _ => TripleBounds::default(),
        };
        SafetyEval { safety, bounds }
    }

    fn eval_inner_reduction(
        &mut self,
        expr: &HirExpression,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } = &expr.kind
        else {
            return SafetyEval::decline(SafetyDeclineReason::UnsupportedExpression);
        };
        if filum.is_some()
            || group.is_some()
            || !lockstep.is_empty()
            || *mutable
            || !prelude.is_empty()
            || raw_binding.is_some()
        {
            return SafetyEval::decline(SafetyDeclineReason::EffectfulOperation);
        }
        let src_ev = self.eval_expr(source, scope, axis_bounds, axis_reached, call_depth);
        let id_safety = identity.as_deref().map_or(ExprSafetyClass::Total, |id| {
            self.eval_expr(id, scope, axis_bounds, axis_reached, call_depth)
                .safety
        });
        let head_safety = combine_safety_class(&src_ev.safety, &id_safety);
        if matches!(head_safety, ExprSafetyClass::PotentiallyTrapping(_)) {
            return SafetyEval { safety: head_safety, bounds: TripleBounds::default() };
        }
        let Some(inner_body) = body else {
            return if filter.is_some() {
                SafetyEval::decline(SafetyDeclineReason::UnsupportedExpression)
            } else {
                SafetyEval { safety: head_safety, bounds: TripleBounds::default() }
            };
        };

        let (range_interval, range_empty) = extract_range_bounds(source).unwrap_or((None, false));
        scope.push();
        for (idx, (row_id, _)) in binding
            .iter()
            .chain(coordinates.iter())
            .chain(walk_coordinates.iter())
            .enumerate()
        {
            let fact = if idx == 0
                && let Some(iv) = range_interval
            {
                RegionFact::from_interval(iv)
            } else if let Some(&extent) = self.input_facts.row_var_extents.get(row_id)
                && extent > 0
                && let Ok(hi) = i128::try_from(extent - 1)
            {
                RegionFact::from_interval(IntInterval { lo: 0, hi })
            } else {
                RegionFact::default()
            };
            scope.bind(
                *row_id,
                ScopeEntry::Value(TripleBounds { dense: fact, admitted: fact, reached: fact }),
            );
        }

        let filter_safety = filter.as_deref().map_or(ExprSafetyClass::Total, |f_expr| {
            self.eval_expr(f_expr, scope, axis_bounds, axis_reached, call_depth)
                .safety
        });
        let saved_guard = self.under_branch_guard;
        if filter.is_some() || range_empty {
            self.under_branch_guard = true;
        }
        let mut inner_axis_reached = axis_reached.to_vec();
        let body_ev = self.eval_body(inner_body, scope, axis_bounds, &mut inner_axis_reached, call_depth);
        self.under_branch_guard = saved_guard;
        scope.pop();

        let mut combined = combine_safety_class(&head_safety, &filter_safety);
        combined = combine_safety_class(&combined, &body_ev.safety);
        if range_empty && !matches!(combined, ExprSafetyClass::PotentiallyTrapping(_)) {
            combined = combine_safety_class(&combined, &ExprSafetyClass::TotalOnAdmittedMembers);
        }
        SafetyEval { safety: combined, bounds: TripleBounds::default() }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_method_call(
        &mut self,
        receiver: &HirExpression,
        name: radix_lexer::Symbol,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        scope: &SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        if !generics.is_empty() || !args.is_empty() || err_conv.is_some() {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(None));
        }
        let HirExpressionKind::Path(recv_id) = receiver.kind else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(None));
        };
        if !matches!(scope.lookup(recv_id), Some(ScopeEntry::Point)) {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(None));
        }
        let Some(method_spec) = self.descriptor.spec.method(name) else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(None));
        };
        let Some(space_method) = self.frozen.space_method(method_spec.def_id) else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(method_spec.def_id)));
        };
        if self.active_callees.contains(&method_spec.def_id) || call_depth >= MAX_HELPER_CALL_DEPTH {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(method_spec.def_id)));
        }
        let mut method_root = FxHashMap::default();
        for (idx, axis) in self.candidate.axes.iter().enumerate() {
            if let Some(b) = axis_bounds.get(idx) {
                method_root.insert(axis.def_id, ScopeEntry::Axis(idx, *b));
            }
        }
        let mut method_scope = SafetyScope::new(method_root);
        let mut method_axis_reached = axis_reached.to_vec();
        self.active_callees.push(method_spec.def_id);
        let ev = self.eval_expr(
            &space_method.body,
            &mut method_scope,
            axis_bounds,
            &mut method_axis_reached,
            call_depth + 1,
        );
        self.active_callees.pop();
        self.record_expr(receiver.id, ExprSafetyClass::Total);
        ev
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_call(
        &mut self,
        callee: &HirExpression,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        scope: &mut SafetyScope,
        axis_bounds: &[TripleBounds],
        axis_reached: &mut [RegionFact],
        call_depth: usize,
    ) -> SafetyEval {
        let HirExpressionKind::Path(callee_def) = callee.kind else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(None));
        };
        if !generics.is_empty() || scope.lookup(callee_def).is_some() || err_conv.is_some() {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(callee_def)));
        }
        let Some(function) = self.frozen.local_function(callee_def) else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(callee_def)));
        };
        let Some(fn_body) = validate_pure_helper(function, args) else {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(callee_def)));
        };
        if self.active_callees.contains(&callee_def) || call_depth >= MAX_HELPER_CALL_DEPTH {
            return SafetyEval::decline(SafetyDeclineReason::OpaqueOrUnprovenCall(Some(callee_def)));
        }

        let mut arg_evals = Vec::with_capacity(args.len());
        let mut arg_safety = ExprSafetyClass::Total;
        for arg in args {
            let ev = self.eval_expr(&arg.expr, scope, axis_bounds, axis_reached, call_depth);
            arg_safety = combine_safety_class(&arg_safety, &ev.safety);
            arg_evals.push(ev);
        }
        if matches!(arg_safety, ExprSafetyClass::PotentiallyTrapping(_)) {
            return SafetyEval { safety: arg_safety, bounds: TripleBounds::default() };
        }

        let mut helper_root = FxHashMap::default();
        for ((param, arg), arg_ev) in function
            .params
            .iter()
            .zip(args.iter())
            .zip(arg_evals.iter())
        {
            let entry = if !matches!(param.mode, HirParamMode::Mut | HirParamMode::From)
                && let Some((arg_root, false)) = inspect_direct_tensor_path(&arg.expr, self.types)
            {
                if let Some(ScopeEntry::CapturedTensor { root_def, ty }) = scope.lookup(arg_root) {
                    ScopeEntry::CapturedTensor { root_def: *root_def, ty: *ty }
                } else if scope.lookup(arg_root).is_none()
                    && !self.input_facts.mutable_defs.contains(&arg_root)
                    && arg
                        .expr
                        .ty
                        .and_then(|t| infer_container_extents(self.types, t))
                        .is_some()
                {
                    self.classify_captured_input(arg_root, arg.expr.ty);
                    ScopeEntry::CapturedTensor { root_def: arg_root, ty: arg.expr.ty }
                } else {
                    ScopeEntry::Value(arg_ev.bounds)
                }
            } else {
                ScopeEntry::Value(arg_ev.bounds)
            };
            helper_root.insert(param.def_id, entry);
        }
        let mut helper_scope = SafetyScope::new(helper_root);
        let mut empty_axis_reached = Vec::new();
        self.active_callees.push(callee_def);
        let body_ev = self.eval_body(fn_body, &mut helper_scope, &[], &mut empty_axis_reached, call_depth + 1);
        self.active_callees.pop();
        SafetyEval { safety: combine_safety_class(&arg_safety, &body_ev.safety), bounds: body_ev.bounds }
    }
}

fn validate_pure_helper<'a>(function: &'a HirFunction, args: &[HirCallArg]) -> Option<&'a HirBlock> {
    let body = function.body.as_ref()?;
    if function.is_async
        || function.is_generator
        || function.is_kernel
        || function.is_capturing
        || function.err_ty.is_some()
        || !function.type_params.is_empty()
        || function.cli_args.is_some()
        || function.field_walk_template
        || function.field_walk_instance
        || function.params.len() != args.len()
        || function
            .params
            .iter()
            .any(|p| matches!(p.mode, HirParamMode::Mut | HirParamMode::From))
        || args
            .iter()
            .any(|a| a.spread || a.name.is_some() || matches!(a.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)))
    {
        return None;
    }
    Some(body)
}

/// Analyze legality and safety of a space-extremum reduction body and optional filter.
///
/// Strictly read-only: performs no MIR emission and reports no diagnostics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_reduction_safety(
    candidate: &SpaceExtremumCandidate,
    descriptor: &SpaceLoweringDescriptor,
    deps: &SpaceExprDependencies,
    body: &HirBlock,
    filter: Option<&HirExpression>,
    types: &TypeTable,
    frozen: &FrozenDeclarationMaps<'_>,
    input_facts: &SafetyInputFacts,
) -> SpaceSafetyReport {
    let domain = compute_domain_bounds(candidate, descriptor, types);

    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, ScopeEntry::Point);
    for (axis_index, coord) in candidate.binders.coordinate_bindings.iter().enumerate() {
        if let Some(coord_def) = coord
            && let Some(&bounds) = domain.coord_bounds.get(axis_index)
        {
            root.insert(*coord_def, ScopeEntry::Value(bounds));
        }
    }
    for binding in &candidate.binders.destructured_axes {
        if let Some(&bounds) = domain.axis_bounds.get(binding.axis_index) {
            root.insert(binding.local_def_id, ScopeEntry::Axis(binding.axis_index, bounds));
        }
    }

    let mut scope = SafetyScope::new(root);
    let mut axis_reached: Vec<RegionFact> = domain.axis_bounds.iter().map(|b| b.admitted).collect();
    let mut analyzer = SafetyAnalyzer {
        candidate,
        descriptor,
        types,
        frozen,
        input_facts,
        domain_empty: domain.domain_empty,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        guarded_exprs: Vec::new(),
        first_decline: None,
        active_callees: Vec::new(),
        under_branch_guard: false,
    };

    if let Some(filter_expr) = filter {
        analyzer.eval_expr(filter_expr, &mut scope, &domain.axis_bounds, &mut axis_reached, 0);
    }
    if analyzer.first_decline.is_none() {
        analyzer.eval_body(body, &mut scope, &domain.axis_bounds, &mut axis_reached, 0);
    }

    for &captured in deps.root_deps.captured_inputs.iter().chain(
        deps.filter_deps
            .iter()
            .flat_map(|d| d.captured_inputs.iter()),
    ) {
        if !analyzer.captured_inputs.contains_key(&captured) {
            let stability = analyzer.classify_captured_input(captured, None);
            if matches!(stability, InputStability::UnknownOrMutableAlias) && analyzer.first_decline.is_none() {
                analyzer.first_decline = Some((None, SafetyDeclineReason::MutableOrAliasedInput(captured)));
            }
        }
    }

    let legality = if let Some((failing_expr, reason)) = analyzer.first_decline {
        ReuseLegality::Declined { failing_expr, reason }
    } else if !analyzer.guarded_exprs.is_empty() || domain.domain_empty {
        ReuseLegality::GuardedByMaskOnly { guarded_exprs: analyzer.guarded_exprs }
    } else {
        ReuseLegality::SpeculatableUnconditionally
    };

    SpaceSafetyReport {
        legality,
        expr_safety: analyzer.expr_safety,
        captured_inputs: analyzer.captured_inputs,
        domain_empty: domain.domain_empty,
        admitted_member_count: domain.admitted_member_count,
    }
}

impl FunctionBuilder<'_> {
    /// Read-only legality and guard-propagation entry point for a discovered space extremum.
    ///
    /// Never mutates builder state or `self.errors`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub(in crate::lower) fn analyze_space_extremum_safety(
        &self,
        candidate: &SpaceExtremumCandidate,
        reduction: ReductionExpr<'_>,
        deps: &SpaceExprDependencies,
        input_facts: &SafetyInputFacts,
    ) -> SpaceSafetyReport {
        let Some(Ok(descriptor)) = SpaceLoweringDescriptor::from_space_def(candidate.space_def_id, self.types) else {
            return SpaceSafetyReport {
                legality: ReuseLegality::Declined {
                    failing_expr: None,
                    reason: SafetyDeclineReason::DependencyUnavailable(DependencyDecline::UnresolvedSpaceDomain),
                },
                expr_safety: FxHashMap::default(),
                captured_inputs: FxHashMap::default(),
                domain_empty: false,
                admitted_member_count: None,
            };
        };
        let Some(body) = reduction.body else {
            return SpaceSafetyReport {
                legality: ReuseLegality::Declined {
                    failing_expr: None,
                    reason: SafetyDeclineReason::DependencyUnavailable(DependencyDecline::MissingReturnTerm),
                },
                expr_safety: FxHashMap::default(),
                captured_inputs: FxHashMap::default(),
                domain_empty: descriptor.is_empty() || descriptor.is_constantly_false,
                admitted_member_count: None,
            };
        };
        analyze_reduction_safety(
            candidate,
            &descriptor,
            deps,
            body,
            reduction.filter,
            self.types,
            self.context.frozen.as_ref(),
            input_facts,
        )
    }
}
