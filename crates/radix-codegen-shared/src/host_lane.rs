//! Conservative admission query for host `thread` (la `filum`) iteration.
//!
//! This is a pure structural check over one typed HIR loop and its matching type arena. It does
//! not rewrite the loop, prove runtime bounds, choose a worker count, or authorize an emitter.

use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirLiteral, HirStatement,
    HirStatementKind,
};
use radix_intrinsics::{IntrinsicMirKind, lookup_method_for_type_id};
use radix_lexer::Interner;
use radix_types::{MirCollectionOp, Primitive, Type, TypeId, TypeTable};

const GRAIN_NS: u64 = radix_runtime_contract::host_chunks::GRAIN;
const STATIC_OP_NS: u64 = 100;

/// A reason a host lane loop is not in the supported parallel subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLaneReason {
    /// The expression is not an authored `itera ex … thread lane` loop.
    NotHostLaneIteration,
    /// The lane input is not a list or dense tensor.
    UnsupportedIterationSource,
    /// Exactly one `apud` lane coordinate is required.
    InvalidLaneCoordinate,
    /// More than one distinct root is written.
    MultipleWrittenRoots,
    /// A root store does not use the lane coordinate as its sole index.
    NonLaneLinearStore,
    /// A loop-local value is not scalar.
    NonScalarLocal,
    /// A root store value is not scalar.
    NonScalarValue,
    /// An allocation-bearing expression is outside the subset.
    Allocation,
    /// Throwing or catching is outside the subset.
    ThrowOrCatch,
    /// A call is not one of the admitted scalar intrinsics.
    CallOutsideScalarAllowlist,
    /// Printing or another effectful operation is outside the subset.
    EffectfulOperation,
    /// The expression or statement shape is outside the subset.
    UnsupportedBody,
    /// A type needed for a positive proof is missing.
    MissingType,
}

/// Parallel admission result for one typed host lane loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLanePlan {
    /// The loop is lane-linear and may be considered for worker-pool execution.
    Parallel {
        /// The single list/tensor root written by the loop.
        written_root: DefId,
        /// Minimum lane count recommended before considering parallel dispatch.
        min_parallel_lanes: u64,
    },
    /// Keep this loop sequential for the named reason.
    Sequential(HostLaneReason),
}

/// Classify one typed `itera ex … thread lane` loop for host worker-pool execution.
///
/// `types` and `interner` must belong to the same successful analysis as `loop_expr`. Only an
/// `Ex` lane loop over a list or dense tensor, with one lane-indexed collection output, scalar
/// locals, counted inner loops, root reads, and the scalar intrinsic allowlist is admitted.
#[must_use]
pub fn host_lane_plan(
    loop_expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> HostLanePlan {
    let HirExpressionKind::For {
        mode: HirForMode::From,
        filum: Some(_),
        coordinates,
        binding,
        binding_ty,
        iter,
        guard,
        filter,
        body,
        ..
    } = &loop_expr.kind
    else {
        return HostLanePlan::Sequential(HostLaneReason::NotHostLaneIteration);
    };
    if guard.is_some() || filter.is_some() {
        return HostLanePlan::Sequential(HostLaneReason::UnsupportedBody);
    }
    if coordinates.len() != 1 {
        return HostLanePlan::Sequential(HostLaneReason::InvalidLaneCoordinate);
    }
    let Some(iter_type) = iter.ty else {
        return HostLanePlan::Sequential(HostLaneReason::MissingType);
    };
    if !is_lane_collection(Some(iter_type), types) {
        return HostLanePlan::Sequential(HostLaneReason::UnsupportedIterationSource);
    }
    if !is_scalar(*binding_ty, types) {
        return HostLanePlan::Sequential(if binding_ty.is_some() {
            HostLaneReason::NonScalarLocal
        } else {
            HostLaneReason::MissingType
        });
    }
    let lane_coordinate = coordinates[0].0;
    let mut state = ScanState {
        types,
        interner,
        lane_coordinate,
        locals: vec![*binding, lane_coordinate],
        written_root: None,
        root_reads: Vec::new(),
        operations: 0,
        has_inner_loop: false,
        refusal: None,
    };
    if !state.block(body) {
        return HostLanePlan::Sequential(state.refusal.unwrap_or(HostLaneReason::UnsupportedBody));
    }
    let Some(written_root) = state.written_root else {
        return HostLanePlan::Sequential(HostLaneReason::NonLaneLinearStore);
    };
    if state
        .root_reads
        .iter()
        .any(|(root, lane_linear)| *root == written_root && !lane_linear)
    {
        return HostLanePlan::Sequential(HostLaneReason::NonLaneLinearStore);
    }
    let min_parallel_lanes = if state.has_inner_loop {
        2
    } else {
        (GRAIN_NS / state.operations.max(1).saturating_mul(STATIC_OP_NS)).max(1)
    };
    HostLanePlan::Parallel {
        written_root,
        min_parallel_lanes,
    }
}

/// A structurally planned copy. Storage disjointness and destination bounds are not proved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLaneCopyPlan {
    /// The source and destination roots of the copy.
    pub copy: HostLaneCopy,
    /// Minimum lane count recommended by the host planner.
    pub min_parallel_lanes: u64,
}

/// Combine the broad host planner with the narrow non-trapping body proof.
///
/// This is not launch authorization: callers must still prove disjoint storage
/// and guard the destination length before dispatch.
#[must_use]
pub fn host_lane_copy_plan(
    loop_expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<HostLaneCopyPlan> {
    let HostLanePlan::Parallel {
        written_root,
        min_parallel_lanes,
    } = host_lane_plan(loop_expr, types, interner)
    else {
        return None;
    };
    let copy = host_lane_copy_candidate(loop_expr, types)?;
    if copy.destination != written_root {
        return None;
    }
    Some(HostLaneCopyPlan {
        copy,
        min_parallel_lanes,
    })
}

/// Structural candidate for a list-copy host lane lowering.
///
/// This does not establish disjointness, destination bounds, or authorize a launch.
/// The emitter must prove those separately and retain the sequential fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLaneCopy {
    /// Source list root.
    pub source: DefId,
    /// Destination list root.
    pub destination: DefId,
}

/// Recognize the trap-free body of a narrow scalar list-copy candidate.
///
/// Only the body is proved: the destination still needs a length guard, and
/// distinct root identities alone do not prove that their storage is disjoint.
#[must_use]
pub fn host_lane_copy_candidate(
    loop_expr: &HirExpression,
    types: &TypeTable,
) -> Option<HostLaneCopy> {
    let HirExpressionKind::For {
        mode: HirForMode::From,
        filum: Some(_),
        coordinates,
        binding,
        binding_ty: Some(binding_ty),
        mutable: false,
        iter,
        guard: None,
        filter: None,
        body,
        ..
    } = &loop_expr.kind
    else {
        return None;
    };
    let [(coordinate, _)] = coordinates.as_slice() else {
        return None;
    };
    let HirExpressionKind::Path(source) = iter.kind else {
        return None;
    };
    let Type::Array(element) = resolved_type(types, iter.ty?) else {
        return None;
    };
    if *element != *binding_ty
        || !matches!(
            resolved_type(types, *element),
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Float | Primitive::Bool
            )
        )
    {
        return None;
    }
    if body.expr.is_some() || body.breakable.is_some() {
        return None;
    }
    let [statement] = body.statements.as_slice() else {
        return None;
    };
    let HirStatementKind::Expr(assignment) = &statement.kind else {
        return None;
    };
    let HirExpressionKind::Assign(target, value) = &assignment.kind else {
        return None;
    };
    let HirExpressionKind::Path(value_id) = value.kind else {
        return None;
    };
    if value_id != *binding || value.ty != Some(*element) {
        return None;
    }
    let HirExpressionKind::Index(object, index) = &target.kind else {
        return None;
    };
    let HirExpressionKind::Path(destination) = object.kind else {
        return None;
    };
    if !matches!(index.kind, HirExpressionKind::Path(id) if id == *coordinate)
        || target.ty != Some(*element)
        || !matches!(object.ty.map(|ty| resolved_type(types, ty)), Some(Type::Array(dest_element)) if *dest_element == *element)
    {
        return None;
    }
    Some(HostLaneCopy {
        source,
        destination,
    })
}

struct ScanState<'a> {
    types: &'a TypeTable,
    interner: &'a Interner,
    lane_coordinate: DefId,
    locals: Vec<DefId>,
    written_root: Option<DefId>,
    root_reads: Vec<(DefId, bool)>,
    operations: u64,
    has_inner_loop: bool,
    refusal: Option<HostLaneReason>,
}

impl ScanState<'_> {
    fn block(&mut self, block: &HirBlock) -> bool {
        for statement in &block.statements {
            if !self.statement(statement) {
                return false;
            }
        }
        block
            .expr
            .as_deref()
            .is_none_or(|expr| self.expression(expr))
    }

    fn statement(&mut self, statement: &HirStatement) -> bool {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                if local.runtime_provided
                    || local.is_await
                    || !is_scalar(
                        local
                            .ty
                            .or_else(|| local.init.as_ref().and_then(|expr| expr.ty)),
                        self.types,
                    )
                {
                    return self.refuse(HostLaneReason::NonScalarLocal);
                }
                self.locals.push(local.def_id);
                if let Some(init) = &local.init {
                    if !self.expression(init) {
                        return false;
                    }
                    if !is_scalar(init.ty, self.types) {
                        return self.refuse(HostLaneReason::NonScalarLocal);
                    }
                }
                true
            }
            HirStatementKind::Expr(expr) => self.expression(expr),
            HirStatementKind::Pass => true,
            // A carried reduction's Siste marker is never host-lane body material: the
            // walk has no per-statement admission yet.
            HirStatementKind::ReturnThread(_)
            | HirStatementKind::Return(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::IncDec(_)
            | HirStatementKind::Guard(_) => self.refuse(HostLaneReason::UnsupportedBody),
        }
    }

    fn expression(&mut self, expr: &HirExpression) -> bool {
        self.operations = self.operations.saturating_add(1);
        match &expr.kind {
            HirExpressionKind::Literal(
                HirLiteral::Int(_)
                | HirLiteral::IntText { .. }
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. }
                | HirLiteral::Ascii(_)
                | HirLiteral::Bool(_)
                | HirLiteral::Nil,
            )
            | HirExpressionKind::Empty => true,
            HirExpressionKind::Literal(
                HirLiteral::String(_)
                | HirLiteral::Bytes(_)
                | HirLiteral::JsonValue(_)
                | HirLiteral::Regex(..),
            ) => self.refuse(HostLaneReason::Allocation),
            HirExpressionKind::Literal(_) => self.refuse(HostLaneReason::UnsupportedBody),
            HirExpressionKind::Path(def_id) => {
                if expr.ty.is_none() {
                    return self.refuse(HostLaneReason::MissingType);
                }
                if self.written_root == Some(*def_id) {
                    self.refuse(HostLaneReason::NonLaneLinearStore)
                } else {
                    if expr
                        .ty
                        .is_some_and(|ty| is_collection(Some(ty), self.types))
                    {
                        self.root_reads.push((*def_id, false));
                    }
                    true
                }
            }
            HirExpressionKind::Binary(_, lhs, rhs) => {
                if !is_numeric_scalar(expr.ty, self.types)
                    || !is_numeric_scalar(lhs.ty, self.types)
                    || !is_numeric_scalar(rhs.ty, self.types)
                {
                    return self.refuse(HostLaneReason::UnsupportedBody);
                }
                self.expression(lhs) && self.expression(rhs)
            }
            HirExpressionKind::Unary(_, operand) => {
                if !is_numeric_scalar(expr.ty, self.types)
                    || !is_numeric_scalar(operand.ty, self.types)
                {
                    return self.refuse(HostLaneReason::UnsupportedBody);
                }
                self.expression(operand)
            }
            HirExpressionKind::Conversion {
                source,
                params,
                recovery,
                implicit,
                ..
            } if implicit.is_some()
                && recovery.is_none()
                && params.is_empty()
                && is_scalar(expr.ty, self.types)
                && is_scalar(source.ty, self.types) =>
            {
                self.expression(source)
            }
            HirExpressionKind::Index(object, index) => {
                if let HirExpressionKind::Path(root) = object.kind {
                    let lane_linear = matches!(index.kind, HirExpressionKind::Path(id) if id == self.lane_coordinate);
                    self.root_reads.push((root, lane_linear));
                    if self.written_root == Some(root) {
                        return self.lane_index(root, index);
                    }
                    return self.expression(index);
                }
                self.expression(object) && self.expression(index)
            }
            HirExpressionKind::Assign(target, value) => {
                if let HirExpressionKind::Index(object, index) = &target.kind
                    && let HirExpressionKind::Path(root) = object.kind
                {
                    if !self.lane_index(root, index) {
                        return false;
                    }
                    if self.written_root.is_some_and(|written| written != root) {
                        return self.refuse(HostLaneReason::MultipleWrittenRoots);
                    }
                    let Some(root_type) = object.ty else {
                        return self.refuse(HostLaneReason::MissingType);
                    };
                    if !is_lane_collection(Some(root_type), self.types) {
                        return self.refuse(HostLaneReason::NonLaneLinearStore);
                    }
                    self.written_root = Some(root);
                    if !self.expression(value) {
                        return false;
                    }
                    if !is_scalar(value.ty, self.types) {
                        return self.refuse(HostLaneReason::NonScalarValue);
                    }
                    return true;
                }
                if matches!(target.kind, HirExpressionKind::Path(def_id) if self.locals.contains(&def_id))
                {
                    if !self.expression(value) {
                        return false;
                    }
                    if !is_scalar(value.ty, self.types) {
                        return self.refuse(HostLaneReason::NonScalarValue);
                    }
                    true
                } else {
                    self.refuse(HostLaneReason::NonLaneLinearStore)
                }
            }
            HirExpressionKind::For {
                mode: HirForMode::Range,
                filum: None,
                coordinates,
                binding,
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                if !self.counted_source(iter) {
                    return false;
                }
                self.has_inner_loop = true;
                self.locals.push(*binding);
                self.locals.extend(coordinates.iter().map(|(id, _)| *id));
                if let Some(guard) = guard
                    && !self.expression(&guard.cond)
                {
                    return false;
                }
                if let Some(filter) = filter
                    && !self.expression(filter)
                {
                    return false;
                }
                self.block(body)
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                ..
            } => {
                if !ranges.iter().all(|range| self.counted_source(range)) {
                    return false;
                }
                self.has_inner_loop = true;
                self.locals.extend(bindings.iter().map(|(id, _)| *id));
                self.block(body)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, error_conversion) => {
                let name = self.interner.resolve(*name);
                let Some(receiver_type) = receiver.ty else {
                    return self.refuse(HostLaneReason::MissingType);
                };
                let intrinsic =
                    lookup_method_for_type_id(receiver_type, self.types, name, args.len());
                if !type_args.is_empty()
                    || error_conversion.is_some()
                    || args.iter().any(|arg| arg.spread)
                    || !is_numeric_scalar(Some(receiver_type), self.types)
                    || !is_numeric_scalar(expr.ty, self.types)
                    || args
                        .iter()
                        .any(|arg| !is_numeric_scalar(arg.expr.ty, self.types))
                    || !intrinsic.is_some_and(|row| {
                        !row.failable
                            && matches!(
                                row.mir_kind,
                                IntrinsicMirKind::Collection(
                                    MirCollectionOp::Absolute | MirCollectionOp::ScalarMath(_)
                                )
                            )
                    })
                {
                    return self.refuse(HostLaneReason::CallOutsideScalarAllowlist);
                }
                self.expression(receiver) && args.iter().all(|arg| self.expression(&arg.expr))
            }
            HirExpressionKind::Call(..) => self.refuse(HostLaneReason::CallOutsideScalarAllowlist),
            HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Tuple(..)
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Route { .. }
            | HirExpressionKind::Closure(..)
            | HirExpressionKind::FormatCall(..) => self.refuse(HostLaneReason::Allocation),
            HirExpressionKind::Throw(_)
            | HirExpressionKind::Panic(_)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::CallDefault { .. } => self.refuse(HostLaneReason::ThrowOrCatch),
            HirExpressionKind::ReadLine
            | HirExpressionKind::Embed(_)
            | HirExpressionKind::SinkInto { .. }
            | HirExpressionKind::CopyInto { .. } => self.refuse(HostLaneReason::EffectfulOperation),
            // A carried reduction is a pending form with no host-lane walk yet; refuse it by
            // name so a future wildcard cannot quietly admit it.
            HirExpressionKind::CarriedReduction { .. } => {
                self.refuse(HostLaneReason::UnsupportedBody)
            }
            _ => self.refuse(HostLaneReason::UnsupportedBody),
        }
    }

    fn counted_source(&mut self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                self.expression(start)
                    && self.expression(end)
                    && step.as_deref().is_none_or(|step| self.expression(step))
            }
            _ if is_numeric_scalar(expr.ty, self.types) => self.expression(expr),
            _ => self.refuse(HostLaneReason::UnsupportedBody),
        }
    }

    fn lane_index(&mut self, root: DefId, index: &HirExpression) -> bool {
        if !matches!(index.kind, HirExpressionKind::Path(id) if id == self.lane_coordinate) {
            return self.refuse(HostLaneReason::NonLaneLinearStore);
        }
        if self.written_root.is_some_and(|written| written != root) {
            return self.refuse(HostLaneReason::MultipleWrittenRoots);
        }
        true
    }

    fn refuse(&mut self, reason: HostLaneReason) -> bool {
        self.refusal = Some(reason);
        false
    }
}

fn resolved_type(types: &TypeTable, mut ty: TypeId) -> &Type {
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    types.get(ty)
}

fn is_collection(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|id| {
        matches!(
            resolved_type(types, id),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Tensor(..)
        )
    })
}

fn is_lane_collection(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|id| match resolved_type(types, id) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Tensor(element, _) => is_scalar(Some(*element), types),
        _ => false,
    })
}

fn is_scalar(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|id| {
        matches!(
            resolved_type(types, id),
            Type::Primitive(
                Primitive::Ascii
                    | Primitive::String
                    | Primitive::Int
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::None
                    | Primitive::Instant,
            )
        )
    })
}

fn is_numeric_scalar(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|id| {
        matches!(
            resolved_type(types, id),
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Float | Primitive::Bool
            )
        )
    })
}

#[cfg(test)]
#[path = "host_lane_test.rs"]
mod tests;
