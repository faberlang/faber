//! Read-only candidate discovery for whole-space extremum reductions.
//!
//! Classifies `min`/`max`/`argmin`/`argmax` reductions over concrete `Type::Space` sources into a
//! structural [`SpaceExtremumCandidate`] or [`SpaceExtremumDecline`] without emitting MIR or errors.

use super::super::ReductionExpr;
use crate::lower::FunctionBuilder;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    FloatPolicy, IntPolicy, NumericWidth, Primitive, SpaceDomainSpec, SpacePredicateExpr, Type, TypeId, TypeTable,
};

/// Extremum reduction operator admitted for whole-space optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceExtremumOp {
    Min,
    Max,
    ArgMin,
    ArgMax,
}

impl SpaceExtremumOp {
    const fn from_hir_op(op: HirReductionOp) -> Result<Self, SpaceExtremumDecline> {
        match op {
            HirReductionOp::Min => Ok(Self::Min),
            HirReductionOp::Max => Ok(Self::Max),
            HirReductionOp::ArgMin => Ok(Self::ArgMin),
            HirReductionOp::ArgMax => Ok(Self::ArgMax),
            other => Err(SpaceExtremumDecline::UnsupportedOperator(other)),
        }
    }

    /// Return `true` when this operator returns the winning coordinate point (`ArgMin`/`ArgMax`).
    #[allow(dead_code)] // Consumed by downstream optimization units.
    pub const fn is_arg_extremum(self) -> bool {
        matches!(self, Self::ArgMin | Self::ArgMax)
    }

    /// Return the ordering direction (`Min` or `Max`) for this operator.
    pub const fn direction(self) -> ExtremumDirection {
        match self {
            Self::Min | Self::ArgMin => ExtremumDirection::Min,
            Self::Max | Self::ArgMax => ExtremumDirection::Max,
        }
    }
}

/// Ordering direction of a whole-space extremum comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtremumDirection {
    Min,
    Max,
}

/// Deterministic tie-breaking rule matching `combine_reduction_bucket`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TieBreakPolicy {
    FirstByDeclarationOrdinal,
}

/// Floating-point NaN handling rule matching `combine_reduction_bucket`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NanOrderingPolicy {
    ReplaceNanWithNumeric,
}

/// Complete comparison semantics required of any optimized space extremum lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceComparisonPolicy {
    pub direction: ExtremumDirection,
    pub tie_break: TieBreakPolicy,
    pub nan_ordering: NanOrderingPolicy,
}

/// Numeric carrier and overflow/precision policy classified from [`TypeTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericArithmeticPolicy {
    ExactSignedInt {
        width_bits: Option<u16>,
        policy: Option<IntPolicy>,
        ranged: bool,
    },
    ExactUnsignedInt {
        width_bits: Option<u16>,
        policy: Option<IntPolicy>,
        ranged: bool,
    },
    UnboundedInt,
    ExactRational,
    Float {
        width: Option<NumericWidth>,
        policy: Option<FloatPolicy>,
        ranged: bool,
    },
    Other(TypeId),
}

/// Execution domain on which the space extremum reduction was discovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceExecutionDomain {
    Host,
    #[allow(dead_code)] // Consumed by downstream optimization units.
    Device,
}

/// Term and result arithmetic policies paired with the execution domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceArithmeticPolicy {
    pub execution_domain: SpaceExecutionDomain,
    pub term_policy: NumericArithmeticPolicy,
    pub result_policy: NumericArithmeticPolicy,
}

/// Declaration-ordered metadata for one rectangular space axis (omits local binder `Symbol` names).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpaceExtremumAxis {
    pub axis_index: usize,
    pub def_id: DefId,
    pub order: u32,
    pub ty: TypeId,
    pub extent: u64,
    pub stride: u128,
    pub requires_runtime_uniqueness_check: bool,
}

/// Static classification of the space's membership predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceMembershipPredicate {
    Unconstrained,
    ConstantlyFalse,
    Guarded(SpacePredicateExpr),
}

/// Space membership predicate plus optional reduction-level `if` filter clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceMembershipRef {
    pub predicate: SpaceMembershipPredicate,
    pub reduction_filter: Option<HirId>,
}

/// One destructured local binding (`let [a, b, c]`) mapped to its space axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceAxisBinding {
    pub local_def_id: DefId,
    pub axis_index: usize,
    pub axis_def_id: DefId,
}

/// Point, coordinate, and destructured axis binders without source `Symbol` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceExtremumBinders {
    pub point_binding: DefId,
    pub coordinate_bindings: Vec<Option<DefId>>,
    pub destructured_axes: Vec<SpaceAxisBinding>,
}

impl SpaceExtremumBinders {
    /// Resolve either `p.axis` field access or a destructured local `Path` to `(axis_index, axis_def_id)`.
    #[allow(dead_code)] // Consumed by downstream optimization units.
    pub fn resolve_axis_ref(&self, expr: &HirExpression, spec: &SpaceDomainSpec) -> Option<(usize, DefId)> {
        match &expr.kind {
            HirExpressionKind::Field(object, name) if matches!(object.kind, HirExpressionKind::Path(id) if id == self.point_binding) => {
                spec.axes
                    .iter()
                    .enumerate()
                    .find(|(_, axis)| axis.name == *name)
                    .map(|(axis_index, axis)| (axis_index, axis.def_id))
            }
            HirExpressionKind::Path(def_id) => self
                .destructured_axes
                .iter()
                .find(|binding| binding.local_def_id == *def_id)
                .map(|binding| (binding.axis_index, binding.axis_def_id)),
            _ => None,
        }
    }
}

/// Structural plan projection independent of expression IDs, spans, and local binder IDs/names.
#[allow(dead_code)] // Consumed by downstream optimization units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceExtremumPlanShape {
    pub op: SpaceExtremumOp,
    pub space_def_id: DefId,
    pub axes: Vec<SpaceExtremumAxis>,
    pub capacity: u128,
    pub predicate: SpaceMembershipPredicate,
    pub has_reduction_filter: bool,
    pub term_ty: TypeId,
    pub result_ty: TypeId,
    pub has_identity: bool,
    pub comparison_policy: SpaceComparisonPolicy,
    pub arithmetic_policy: SpaceArithmeticPolicy,
}

/// Validated whole-space extremum candidate discovered before lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceExtremumCandidate {
    pub span: Span,
    pub expr_id: HirId,
    pub op: SpaceExtremumOp,
    pub space_def_id: DefId,
    pub axes: Vec<SpaceExtremumAxis>,
    pub capacity: u128,
    pub binders: SpaceExtremumBinders,
    pub membership: SpaceMembershipRef,
    pub term_ty: TypeId,
    pub result_ty: TypeId,
    pub has_identity: bool,
    pub comparison_policy: SpaceComparisonPolicy,
    pub arithmetic_policy: SpaceArithmeticPolicy,
}

impl SpaceExtremumCandidate {
    /// Return concrete axis extents in declaration order.
    #[allow(dead_code)] // Consumed by downstream optimization units.
    pub fn extents(&self) -> Vec<u64> {
        self.axes.iter().map(|axis| axis.extent).collect()
    }

    /// Return resolved axis `DefId`s in declaration order.
    #[allow(dead_code)] // Consumed by downstream optimization units.
    pub fn axis_ids(&self) -> Vec<DefId> {
        self.axes.iter().map(|axis| axis.def_id).collect()
    }

    /// Project the binder- and span-independent structural plan shape.
    #[allow(dead_code)] // Consumed by downstream optimization units.
    pub fn plan_shape(&self) -> SpaceExtremumPlanShape {
        SpaceExtremumPlanShape {
            op: self.op,
            space_def_id: self.space_def_id,
            axes: self.axes.clone(),
            capacity: self.capacity,
            predicate: self.membership.predicate.clone(),
            has_reduction_filter: self.membership.reduction_filter.is_some(),
            term_ty: self.term_ty,
            result_ty: self.result_ty,
            has_identity: self.has_identity,
            comparison_policy: self.comparison_policy,
            arithmetic_policy: self.arithmetic_policy,
        }
    }
}

/// Structured reason a reduction was declined for whole-space extremum optimization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceExtremumDecline {
    NotSpaceSource,
    MappingSpace,
    DeviceLowering,
    ThreadDirective,
    LockstepSource,
    GroupedReduction,
    #[allow(dead_code)] // Consumed by carried-reduction boundary callers and tests.
    CarriedReduction,
    UnsupportedOperator(HirReductionOp),
    MutableBinder,
    EffectfulBody,
    MissingBinding,
    MissingBody,
    MissingTermType,
    MissingResultType,
    UnresolvedConcreteDomain,
    CapacityExceedsHostIndex,
    UnsupportedBinderConversion,
}

/// Classify a carried-state reduction at the carried-reduction boundary.
#[allow(dead_code)] // Consumed by carried-reduction boundary callers and tests.
pub(crate) const fn classify_carried_reduction() -> SpaceExtremumDecline {
    SpaceExtremumDecline::CarriedReduction
}

/// Read-only discovery entry point for carried-state reductions.
///
/// # Errors
/// Always returns [`SpaceExtremumDecline::CarriedReduction`].
#[allow(dead_code)] // Consumed by carried-reduction boundary callers and tests.
pub(crate) const fn discover_space_extremum_candidate_for_carried(
    _span: Span,
) -> Result<SpaceExtremumCandidate, SpaceExtremumDecline> {
    Err(classify_carried_reduction())
}

fn peel_optional_and_access(types: &TypeTable, ty: TypeId) -> TypeId {
    let mut current = types.peel_access_marker(ty).1;
    while let Some(inner) = types.nullable_inner(current) {
        current = types.peel_access_marker(inner).1;
    }
    current
}

fn classify_int(
    width: NumericWidth,
    policy: Option<IntPolicy>,
    ranged: bool,
    fallback: TypeId,
) -> NumericArithmeticPolicy {
    if width.is_signed_int() {
        NumericArithmeticPolicy::ExactSignedInt { width_bits: width.int_bit_width(), policy, ranged }
    } else if width.is_unsigned_int() {
        NumericArithmeticPolicy::ExactUnsignedInt { width_bits: width.int_bit_width(), policy, ranged }
    } else if width == NumericWidth::Inf {
        NumericArithmeticPolicy::UnboundedInt
    } else {
        NumericArithmeticPolicy::Other(fallback)
    }
}

fn classify_numeric_policy(types: &TypeTable, ty: TypeId) -> NumericArithmeticPolicy {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false }
        }
        Type::Primitive(Primitive::Unsigned) => {
            NumericArithmeticPolicy::ExactUnsignedInt { width_bits: Some(64), policy: None, ranged: false }
        }
        Type::Primitive(Primitive::Float) => {
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false }
        }
        Type::SizedNumeric(_, width) if width.is_float() => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: None, ranged: false }
        }
        Type::SizedNumeric(_, width) => classify_int(*width, None, false, peeled),
        Type::ModularWord(width) => classify_int(*width, Some(IntPolicy::Wrapping), false, peeled),
        Type::SaturatingWord(width) => classify_int(*width, Some(IntPolicy::Saturating), false, peeled),
        Type::RangedInt { policy, width, .. } | Type::WitnessRangedInt { policy, width, .. } => {
            classify_int(*width, Some(*policy), true, peeled)
        }
        Type::SymbolicSigned { .. } => {
            NumericArithmeticPolicy::ExactSignedInt { width_bits: None, policy: None, ranged: false }
        }
        Type::SymbolicUnsigned { .. } => {
            NumericArithmeticPolicy::ExactUnsignedInt { width_bits: None, policy: None, ranged: false }
        }
        Type::Rational => NumericArithmeticPolicy::ExactRational,
        Type::PolicyFloat(policy, width) => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: Some(*policy), ranged: false }
        }
        Type::RangedFloat { policy, width, .. } => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: Some(*policy), ranged: true }
        }
        Type::SymbolicFloat { .. } => NumericArithmeticPolicy::Float { width: None, policy: None, ranged: false },
        _ => NumericArithmeticPolicy::Other(peeled),
    }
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

fn extract_destructured_axes(
    conversion: Option<(&[HirStatement], Option<&(DefId, Symbol)>)>,
    point_binding: DefId,
    spec: &SpaceDomainSpec,
) -> Result<Vec<SpaceAxisBinding>, SpaceExtremumDecline> {
    let Some((prelude, raw_binding)) = conversion else {
        return Ok(Vec::new());
    };
    if raw_binding.is_some() {
        return Err(SpaceExtremumDecline::UnsupportedBinderConversion);
    }
    let mut bindings = Vec::new();
    for stmt in prelude {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                let Some(HirExpression { kind: HirExpressionKind::Field(object, axis_name), .. }) = local.init.as_ref()
                else {
                    return Err(SpaceExtremumDecline::UnsupportedBinderConversion);
                };
                if !matches!(object.kind, HirExpressionKind::Path(id) if id == point_binding) {
                    return Err(SpaceExtremumDecline::UnsupportedBinderConversion);
                }
                let Some((axis_index, axis)) = spec
                    .axes
                    .iter()
                    .enumerate()
                    .find(|(_, a)| a.name == *axis_name)
                else {
                    return Err(SpaceExtremumDecline::UnsupportedBinderConversion);
                };
                bindings.push(SpaceAxisBinding { local_def_id: local.def_id, axis_index, axis_def_id: axis.def_id });
            }
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Path(id) if id == point_binding) => {
            }
            _ => return Err(SpaceExtremumDecline::UnsupportedBinderConversion),
        }
    }
    Ok(bindings)
}

fn mutation_target_root(mut expr: &HirExpression) -> Option<DefId> {
    loop {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => return Some(*def_id),
            HirExpressionKind::Field(base, _)
            | HirExpressionKind::Index(base, _)
            | HirExpressionKind::Deref(base)
            | HirExpressionKind::Marked { expr: base, .. }
            | HirExpressionKind::OptionalChain(base, _)
            | HirExpressionKind::NonNull(base, _) => expr = base,
            _ => return None,
        }
    }
}

pub(super) fn body_has_effects(body: &HirBlock, filter: Option<&HirExpression>) -> bool {
    struct EffectScan {
        local_defs: FxHashSet<DefId>,
        loop_depth: usize,
        effectful: bool,
    }
    impl EffectScan {
        fn visit_loop<'a>(
            &mut self,
            sources: impl IntoIterator<Item = &'a HirExpression>,
            defs: impl IntoIterator<Item = (DefId, Symbol)>,
            guard: Option<&HirExpression>,
            filter: Option<&HirExpression>,
            blocks: impl IntoIterator<Item = &'a HirBlock>,
        ) {
            sources.into_iter().for_each(|s| self.visit_expr(s));
            defs.into_iter()
                .for_each(|(id, name)| self.visit_def(id, name));
            self.loop_depth += 1;
            if let Some(cond) = guard {
                self.visit_expr(cond);
            }
            if let Some(cond) = filter {
                self.visit_expr(cond);
            }
            blocks.into_iter().for_each(|b| self.visit_block(b));
            self.loop_depth -= 1;
        }
    }
    impl HirVisitor for EffectScan {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.local_defs.insert(def_id);
        }

        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.effectful {
                return;
            }
            match &stmt.kind {
                HirStatementKind::Break(t) | HirStatementKind::Continue(t) if t.is_some() || self.loop_depth == 0 => {
                    self.effectful = true;
                }
                HirStatementKind::ReturnThread(_)
                | HirStatementKind::ReduceNext(_)
                | HirStatementKind::ReduceStop
                | HirStatementKind::UnsupportedReduceStop => self.effectful = true,
                HirStatementKind::IncDec(d)
                    if !mutation_target_root(&d.target).is_some_and(|id| self.local_defs.contains(&id)) =>
                {
                    self.effectful = true;
                }
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.effectful {
                return;
            }
            match &expr.kind {
                HirExpressionKind::Assert(..)
                | HirExpressionKind::Panic(..)
                | HirExpressionKind::Throw(..)
                | HirExpressionKind::Await(..)
                | HirExpressionKind::ReturnAwait(..)
                | HirExpressionKind::Yield(..)
                | HirExpressionKind::LegacySuspend(..)
                | HirExpressionKind::Route { .. }
                | HirExpressionKind::ReadLine
                | HirExpressionKind::SinkInto { .. } => self.effectful = true,
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                | HirExpressionKind::CopyInto { target, .. } => {
                    if !mutation_target_root(target).is_some_and(|id| self.local_defs.contains(&id)) {
                        self.effectful = true;
                    } else {
                        walk_expr(self, expr);
                    }
                }
                HirExpressionKind::For { coordinates, binding, binding_name, iter, guard, filter, body, .. } => self
                    .visit_loop(
                        [iter.as_ref()],
                        coordinates
                            .iter()
                            .copied()
                            .chain([(*binding, *binding_name)]),
                        guard.as_ref().map(|g| &*g.cond),
                        filter.as_deref(),
                        [body],
                    ),
                HirExpressionKind::ForLockstep { sources, coordinates, bindings, guard, filter, body, .. } => self
                    .visit_loop(
                        sources,
                        coordinates.iter().chain(bindings).copied(),
                        guard.as_ref().map(|g| &*g.cond),
                        filter.as_deref(),
                        [body],
                    ),
                HirExpressionKind::ForRange { ranges, bindings, body, .. } => {
                    self.visit_loop(ranges, bindings.iter().copied(), None, None, [body]);
                }
                HirExpressionKind::ForFields {
                    source,
                    name_binding,
                    name_binding_name,
                    value_binding,
                    value_binding_name,
                    guard,
                    filter,
                    authored_body,
                    steps,
                } => self.visit_loop(
                    [source.as_ref()],
                    [
                        (*name_binding, *name_binding_name),
                        (*value_binding, *value_binding_name),
                    ],
                    guard.as_ref().map(|g| &*g.cond),
                    filter.as_deref(),
                    std::iter::once(authored_body.as_ref()).chain(steps.iter().map(|s| s.body.as_ref())),
                ),
                HirExpressionKind::MapFields {
                    source,
                    binder,
                    binder_name,
                    additional,
                    name_binding,
                    coordinates,
                    authored_body,
                    steps,
                    ..
                } => self.visit_loop(
                    std::iter::once(source.as_ref()).chain(additional.iter().map(|(s, _, _)| s)),
                    std::iter::once((*binder, *binder_name))
                        .chain(additional.iter().map(|(_, id, n)| (*id, *n)))
                        .chain(name_binding.iter().copied())
                        .chain(coordinates.iter().copied()),
                    None,
                    None,
                    std::iter::once(authored_body.as_ref()).chain(steps.iter().map(|s| s.body.as_ref())),
                ),
                HirExpressionKind::Closure(..) => {
                    let saved = self.loop_depth;
                    self.loop_depth = 0;
                    walk_expr(self, expr);
                    self.loop_depth = saved;
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut scan = EffectScan { local_defs: FxHashSet::default(), loop_depth: 0, effectful: false };
    if let Some(filter) = filter {
        scan.visit_expr(filter);
    }
    if !scan.effectful {
        scan.visit_block(body);
    }
    scan.effectful
}

impl FunctionBuilder<'_> {
    /// Passive read-only probe invoked at the MIR reduction lowering entry point.
    pub(in crate::lower) fn probe_space_extremum_candidate(&self, reduction: ReductionExpr<'_>) {
        match self.discover_space_extremum_candidate(reduction) {
            Ok(_candidate) => {}
            Err(_decline) => {}
        }
    }

    /// Inspect a reduction head and classify whether it is an eligible whole-space extremum.
    ///
    /// Strictly read-only: never mutates MIR blocks, temps, locals, bindings, queues, or errors.
    ///
    /// # Errors
    /// Returns a structured [`SpaceExtremumDecline`] when the reduction is outside the admitted
    /// host whole-space extremum subset.
    pub(in crate::lower) fn discover_space_extremum_candidate(
        &self,
        reduction: ReductionExpr<'_>,
    ) -> Result<SpaceExtremumCandidate, SpaceExtremumDecline> {
        let Some(source_ty) = reduction.source.ty else {
            return Err(SpaceExtremumDecline::NotSpaceSource);
        };
        let (_, peeled_source_ty) = self.types.peel_access_marker(source_ty);
        let Type::Space(space_def_id) = *self.normalized_type(peeled_source_ty) else {
            return Err(SpaceExtremumDecline::NotSpaceSource);
        };
        if self.types.space_mapping(space_def_id).is_some() {
            return Err(SpaceExtremumDecline::MappingSpace);
        }
        if self.is_device_lowering() {
            return Err(SpaceExtremumDecline::DeviceLowering);
        }
        if reduction.filum.is_some() {
            return Err(SpaceExtremumDecline::ThreadDirective);
        }
        if !reduction.lockstep.is_empty() {
            return Err(SpaceExtremumDecline::LockstepSource);
        }
        if reduction.group.is_some() {
            return Err(SpaceExtremumDecline::GroupedReduction);
        }
        let op = SpaceExtremumOp::from_hir_op(reduction.op)?;
        if matches!(reduction.expr.kind, HirExpressionKind::Reduction { mutable: true, .. }) {
            return Err(SpaceExtremumDecline::MutableBinder);
        }
        let Some((point_binding, _)) = reduction.binding else {
            return Err(SpaceExtremumDecline::MissingBinding);
        };
        let Some(body) = reduction.body else {
            return Err(SpaceExtremumDecline::MissingBody);
        };
        let Some(result_ty) = reduction.expr.ty else {
            return Err(SpaceExtremumDecline::MissingResultType);
        };
        let Some(term_ty) = extract_term_type(body) else {
            return Err(SpaceExtremumDecline::MissingTermType);
        };
        if body_has_effects(body, reduction.filter) {
            return Err(SpaceExtremumDecline::EffectfulBody);
        }
        let Some(Ok(descriptor)) = SpaceLoweringDescriptor::from_space_def(space_def_id, self.types) else {
            return Err(SpaceExtremumDecline::UnresolvedConcreteDomain);
        };
        if i64::try_from(descriptor.capacity()).is_err() {
            return Err(SpaceExtremumDecline::CapacityExceedsHostIndex);
        }
        let destructured_axes = extract_destructured_axes(reduction.conversion, *point_binding, &descriptor.spec)?;
        let axes = descriptor
            .spec
            .axes
            .iter()
            .enumerate()
            .map(|(axis_index, axis)| SpaceExtremumAxis {
                axis_index,
                def_id: axis.def_id,
                order: axis.order,
                ty: axis.ty,
                extent: descriptor.extents()[axis_index],
                stride: descriptor.dense_strides()[axis_index],
                requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
            })
            .collect();
        let coordinate_bindings = (0..descriptor.rank())
            .map(|axis_index| {
                reduction
                    .coordinates
                    .get(axis_index)
                    .map(|(def_id, _)| *def_id)
            })
            .collect();
        let predicate = if descriptor.is_unconstrained {
            SpaceMembershipPredicate::Unconstrained
        } else if descriptor.is_constantly_false {
            SpaceMembershipPredicate::ConstantlyFalse
        } else {
            SpaceMembershipPredicate::Guarded(descriptor.spec.predicate.clone())
        };
        let peeled_result_ty = peel_optional_and_access(self.types, result_ty);
        Ok(SpaceExtremumCandidate {
            span: reduction.expr.span,
            expr_id: reduction.expr.id,
            op,
            space_def_id: descriptor.space_def_id,
            axes,
            capacity: descriptor.capacity(),
            binders: SpaceExtremumBinders { point_binding: *point_binding, coordinate_bindings, destructured_axes },
            membership: SpaceMembershipRef { predicate, reduction_filter: reduction.filter.map(|filter| filter.id) },
            term_ty,
            result_ty,
            has_identity: reduction.identity.is_some(),
            comparison_policy: SpaceComparisonPolicy {
                direction: op.direction(),
                tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
                nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
            },
            arithmetic_policy: SpaceArithmeticPolicy {
                execution_domain: SpaceExecutionDomain::Host,
                term_policy: classify_numeric_policy(self.types, term_ty),
                result_policy: classify_numeric_policy(self.types, peeled_result_ty),
            },
        })
    }
}
