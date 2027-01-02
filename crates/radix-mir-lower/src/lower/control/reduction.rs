//! Reductions: reduction expressions and axes, empty identities, folding values, and
//! combining reduction buckets.

use super::{
    BreakableContext, DefId, DivergenceMark, FilumReduceLowering, FunctionBuilder, HirBlock, HirExpression,
    HirExpressionLoweringVisitor, HirReductionLockstep, HirStatement, HirStatementKind, HirVisitor, LocalBinding,
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirCollectionOp, MirConstant,
    MirError, MirFilumForm, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode,
    MirPlace, MirProjection, MirStatement, MirStatementKind, MirSwitchCase, MirTerminatorKind, MirType, MirValueKind,
    Primitive, RangeIteraLowering, RangeLockstepExtra, RangeLockstepExtraKind, ReductionBucket, ReductionFoldContext,
    Span, Symbol, Type, TypeId, i64s_from_literal_index, reduction_coordinate_type,
};

use crate::lower::ordered_reduction::{DynamicPartials, HostFoldPlan, HostPartials};
use std::sync::Arc;

mod space;
mod space_arg_extrema;
pub(crate) mod space_opt;

/// Issue id for a joined reduction head the MIR range walk cannot align.
const REDUCTA_LOCKSTEP_UNSUPPORTED: &str = "reducta_lockstep_unsupported";
const REDUCTION_RANK_ZERO_UNSUPPORTED: &str = "reducta_rank_zero_not_lowered";
const REDUCTION_BLOCK_CLOSED_UNSUPPORTED: &str = "reduction_walk_body_block_closed";

/// Return the source axis named by a grouped arg-extremum's scalar result.
///
/// A rank-one source always has one coordinate. At higher rank, every other source coordinate
/// must be present exactly once as a grouping key; arbitrary data keys cannot identify a winner
/// axis and stay closed in semantic analysis.
fn grouped_arg_axis(group: &HirExpression, coordinates: &[(DefId, Symbol)]) -> Option<usize> {
    if coordinates.len() == 1 {
        return Some(0);
    }
    let keys = radix_hir::reduction_group_keys(group);
    if keys.len() + 1 != coordinates.len() {
        return None;
    }
    let mut keyed = vec![false; coordinates.len()];
    for key in keys {
        let radix_hir::HirExpressionKind::Path(id) = &key.kind else {
            return None;
        };
        let axis = coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == id)?;
        if std::mem::replace(&mut keyed[axis], true) {
            return None;
        }
    }
    keyed.iter().position(|present| !present)
}

/// Typed clauses shared by the tensor and range reduction entry point.
#[derive(Clone, Copy)]
pub(in crate::lower) struct ReductionExpr<'a> {
    pub op: radix_hir::HirReductionOp,
    pub source: &'a HirExpression,
    pub lockstep: &'a [HirReductionLockstep],
    pub coordinates: &'a [(DefId, Symbol)],
    pub group: Option<&'a HirExpression>,
    pub filum: Option<radix_hir::HirFilumDirective>,
    pub binding: Option<&'a (DefId, Symbol)>,
    pub filter: Option<&'a HirExpression>,
    pub body: Option<&'a HirBlock>,
    pub identity: Option<&'a HirExpression>,
    pub conversion: Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>,
    pub expr: &'a HirExpression,
}

/// A staged frame either publishes all of its state or returns it for diagnostics only.
/// Divergence is published only with authored evidence: an outward exit recorded at the
/// terminator during staging whose mark still matches the frame, proving nothing was emitted
/// or allocated after it. A sealed frontier alone is not evidence of divergence: partial CFG
/// can seal it too, and state mutated after the last authored exit is a silent failure.
enum ReductionOutcome<T> {
    Value(T),
    Diverged(T),
    Abort(T),
}

fn finish_reduction_frame<T>(staged: T, has_value: bool, new_errors: bool, diverged: bool) -> ReductionOutcome<T> {
    if new_errors {
        ReductionOutcome::Abort(staged)
    } else if has_value {
        ReductionOutcome::Value(staged)
    } else if diverged {
        ReductionOutcome::Diverged(staged)
    } else {
        ReductionOutcome::Abort(staged)
    }
}

/// Whether a frame that stopped without a value on a closed frontier carries authored
/// divergence evidence: an outward exit was recorded during staging and the frame is frozen
/// at its mark, so the exit — not a later silent failure — explains the missing value.
/// Pure over the mark, so the bounded proof test explores every publication decision.
fn frame_diverged_explicitly(
    mark: Option<&DivergenceMark>,
    now: &DivergenceMark,
    was_open: bool,
    closed: bool,
) -> bool {
    was_open && closed && matches!(mark, Some(recorded) if recorded == now)
}

enum ReductionRoute {
    Sequential,
    Lowered(MirOperand),
}

#[derive(Clone, Copy)]
struct ReductionAxis<'a> {
    source: &'a MirPlace,
    bounds: &'a [MirOperand],
    coordinates: &'a [MirLocalId],
    element_local: MirLocalId,
    element: TypeId,
    matrix: bool,
    dimensions: Option<&'a [i64]>,
    filter: Option<&'a HirExpression>,
    body: Option<&'a HirBlock>,
    prelude: Option<&'a [HirStatement]>,
    axis: usize,
    continuation: MirBlockId,
    span: Span,
}

struct TensorReductionTypes {
    rank: usize,
    matrix: bool,
    accumulator_ty: MirType,
    integer: MirType,
    element: TypeId,
}

struct TensorGroupPlan {
    dynamic: bool,
    dimensions: Vec<usize>,
    axes: Vec<usize>,
}

struct ReductionBucketSetup {
    op: radix_hir::HirReductionOp,
    count: usize,
    initial: MirConstant,
    term: TypeId,
    term_ty: MirType,
    accumulator_ty: MirType,
    boolean: MirType,
    integer: MirType,
    grouped_arg: bool,
    rank: usize,
    span: Span,
}

struct TensorReductionWalk<'a> {
    ordered: Option<HostFoldPlan>,
    op: radix_hir::HirReductionOp,
    source_place: &'a MirPlace,
    bounds: &'a [MirOperand],
    coordinates: &'a [(DefId, Symbol)],
    binding: Option<&'a (DefId, Symbol)>,
    conversion: Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>,
    filter: Option<&'a HirExpression>,
    body: Option<&'a HirBlock>,
    group: Option<&'a HirExpression>,
    buckets: &'a [ReductionBucket],
    group_dims: &'a [usize],
    error_tensor: Option<MirOperand>,
    dynamic_output: Option<MirOperand>,
    grouped_arg_axis: Option<usize>,
    term_ty: MirType,
    accumulator_ty: MirType,
    integer: MirType,
    element: TypeId,
    matrix: bool,
    dimensions: Option<&'a [i64]>,
    rank: usize,
    after: MirBlockId,
    span: Span,
}

struct TensorReductionResult<'a> {
    op: radix_hir::HirReductionOp,
    grouped: bool,
    dynamic_output: Option<MirOperand>,
    identity: Option<MirOperand>,
    buckets: &'a [ReductionBucket],
    result_ty: MirType,
    accumulator_ty: MirType,
    group_dims: &'a [usize],
    rank: usize,
    unfiltered: bool,
    dimensions: Option<&'a [i64]>,
    span: Span,
}

impl<'a> FunctionBuilder<'a> {
    /// Copy the complete function-local construction state. Deferred queues are replaced
    /// before lowering because the context's queue handles are shared across builders.
    fn reduction_snapshot(&self) -> Self {
        Self {
            space_projection_caches: self.space_projection_caches.clone(),
            captured_head_values: self.captured_head_values.clone(),
            lazy_cursor_bindings: self.lazy_cursor_bindings.clone(),
            lazy_cursor_temps: self.lazy_cursor_temps.clone(),
            carried_hir_ids: self.carried_hir_ids.clone(),
            carried_seeds: self.carried_seeds.clone(),
            awaited_operand: self.awaited_operand,
            stored_async: self.stored_async.clone(),
            stored_async_args: self.stored_async_args.clone(),
            active_async_args: self.active_async_args.clone(),
            allowed_stored_async: self.allowed_stored_async.clone(),
            types: self.types,
            context: self.context.clone(),
            bindings: self.bindings.clone(),
            temps: self.temps.clone(),
            blocks: self.blocks.clone(),
            errors: self.errors.clone(),
            storage: self.storage.clone(),
            signature: self.signature.clone(),
            scopes: self.scopes.clone(),
            device: self.device.clone(),
            closures: self.closures.clone(),
            synthetics: self.synthetics.clone(),
            aux: self.aux.clone(),
            divergence_mark: self.divergence_mark,
        }
    }

    /// An outward edge is not sufficient if another newly created, reachable branch is
    /// unfinished. Original blocks other than the entry belong to the enclosing context.
    /// The transaction pairs this completeness walk with the explicit [`DivergenceMark`]
    /// recorded at `terminate_current`: the walk proves the staged CFG is closed, the mark
    /// proves the outward exit was authored and nothing followed it.
    fn reduction_outward_terminator(&self, enclosing: &Self) -> bool {
        let Some(entry) = enclosing.storage.frontier.current() else {
            return false;
        };
        let Some(last) = self.storage.frontier.last_terminated() else {
            return false;
        };
        let block = &self.blocks[last.0 as usize];
        let Some(terminator) = &block.terminator else {
            return false;
        };
        let outward = match &terminator.kind {
            MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_) => true,
            MirTerminatorKind::Goto(target) => {
                enclosing
                    .scopes
                    .breakables
                    .iter()
                    .any(|scope| scope.perge_target == Some(*target) || scope.rumpe_target == *target)
                    || enclosing
                        .scopes
                        .handlers
                        .iter()
                        .any(|scope| scope.error_block == *target)
                    || enclosing
                        .scopes
                        .traps
                        .iter()
                        .any(|scope| scope.join_block == *target)
            }
            MirTerminatorKind::Unreachable => block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Abort
                )
            }),
            MirTerminatorKind::TryCall { .. } | MirTerminatorKind::Branch { .. } | MirTerminatorKind::Switch { .. } => {
                false
            }
        };
        if !outward {
            return false;
        }
        let mut pending = vec![entry];
        let mut seen = vec![false; self.blocks.len()];
        while let Some(id) = pending.pop() {
            let index = id.0 as usize;
            if index >= self.blocks.len() {
                return false;
            }
            if std::mem::replace(&mut seen[index], true) {
                continue;
            }
            if id != entry && index < enclosing.blocks.len() {
                continue;
            }
            let Some(terminator) = &self.blocks[index].terminator else {
                return false;
            };
            pending.extend(radix_mir::visit::terminator_successors(&terminator.kind));
        }
        true
    }

    /// Lower a host named record/class member grouped reduction (`#4948`, `#4949`)
    /// into a fresh `map<MapKeyTy, ValueTy>` over observed keys only.
    ///
    /// Evaluates `source` once and each row element once, reads every resolved member
    /// key from that evaluated row, binds each candidate `DefId` for `filter` and
    /// `body`, skips filtered-out rows without interning their key, and accumulates
    /// into the fresh map using `Contains` / `Index` / `Put`. Single-key reductions
    /// key directly by `K`; multi-key reductions key by `tuple<K1, K2, ...>` in
    /// authored `per [...]` slot order.
    fn lower_named_record_group_reduction(
        &mut self,
        reduction: ReductionExpr<'_>,
        plan: radix_types::NamedGroupReductionPlan,
    ) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr { op, source, coordinates, group, binding, filter, body, expr, .. } = reduction;
        let span = expr.span;
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(span, "device named-key grouped reduction pending #4955"));
            return None;
        }
        let bin_op = match op {
            Op::Sum => MirBinOp::Add,
            Op::Product => MirBinOp::Mul,
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "named-key grouped reduction operator pending #4976"));
                return None;
            }
        };
        let Some(group) = group else {
            self.errors.push(MirError::unsupported(
                span,
                "named-key grouped reduction missing group expression",
            ));
            return None;
        };
        let group_keys = radix_hir::reduction_group_keys(group);
        if group_keys.is_empty() || group_keys.len() != plan.slot_key_tys.len() {
            self.errors
                .push(MirError::unsupported(span, "named-key grouped reduction key arity mismatch"));
            return None;
        }
        for &slot_ty in &plan.slot_key_tys {
            if let Err(err) = radix_types::classify_observed_group_key_type(self.types, slot_ty) {
                self.errors.push(MirError::unsupported(
                    span,
                    format!("unsupported observed-group key type: {err:?}"),
                ));
                return None;
            }
        }
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        enum SourceKind {
            List {
                element: TypeId,
            },
            Tensor {
                element: TypeId,
                dimensions: Option<Vec<i64>>,
                rank: usize,
            },
        }
        let kind = match self.normalized_type(source_ty) {
            Type::Array(element) | Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                SourceKind::List { element: *element }
            }
            Type::Tensor(element, shape) => {
                let dimensions = i64s_from_literal_index(*shape, self.types);
                let rank = match self.types.get_index(*shape) {
                    radix_types::IndexExpr::Tuple(dims) => dims.len(),
                    radix_types::IndexExpr::Literal(_)
                    | radix_types::IndexExpr::Param(_)
                    | radix_types::IndexExpr::Runtime(_)
                    | radix_types::IndexExpr::Affine { .. }
                    | radix_types::IndexExpr::Divide { .. } => 1,
                    _ => {
                        self.errors
                            .push(MirError::unsupported(span, "reducta_source_rank_unknown"));
                        return None;
                    }
                };
                if rank == 0 {
                    self.errors
                        .push(MirError::not_yet(span, REDUCTION_RANK_ZERO_UNSUPPORTED));
                    return None;
                }
                SourceKind::Tensor { element: *element, dimensions, rank }
            }
            _ => {
                self.errors.push(MirError::unsupported(
                    source.span,
                    "named-key record-field grouped reduction requires list or tensor source",
                ));
                return None;
            }
        };
        let element = match &kind {
            SourceKind::List { element } | SourceKind::Tensor { element, .. } => *element,
        };
        let Some(map_ty_id) = self
            .types
            .find_equal(&Type::Map(plan.map_key_ty, plan.value_ty))
        else {
            self.errors
                .push(MirError::missing_type(span, "named-key grouped reduction result map"));
            return None;
        };
        let map_ty = MirType::semantic(map_ty_id);
        let value_ty = MirType::semantic(plan.value_ty);
        let element_ty = MirType::semantic(element);
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let void_ty = MirType::semantic(self.types.primitive(Primitive::Void));

        let term = if let Some(body) = body {
            struct TermType(Option<TypeId>);
            impl HirVisitor for TermType {
                fn visit_stmt(&mut self, stmt: &HirStatement) {
                    if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                        self.0 = value.ty;
                    }
                    radix_hir::visit::walk_stmt(self, stmt);
                }
            }
            let mut term = TermType(None);
            term.visit_block(body);
            term.0?
        } else {
            element
        };
        let term_ty = MirType::semantic(term);

        // Fresh empty observation-local result map (`map<MapKeyTy, ValueTy>`).
        let map = self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(Vec::new()), map_ty, span);
        // Evaluate source exactly once before walking rows.
        let source_val = self.lower_expr_value(source)?;
        let source_place = self.materialize_operand_place(source_val, MirType::semantic(source_ty), span);

        let row_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: row_local,
            name: binding.map(|(_, name)| *name),
            ty: element_ty,
            mutable: true,
            span,
        });
        let mut member_key_locals: Vec<(MirLocalId, radix_types::NamedGroupKeySpec)> =
            Vec::with_capacity(plan.member_keys.len());
        let mut prev_keys: Vec<(DefId, Option<LocalBinding>)> = Vec::with_capacity(plan.member_keys.len());
        for spec in &plan.member_keys {
            let key_local = self.next_local_id();
            let key_ty = MirType::semantic(spec.key_ty);
            self.storage.locals.push(MirLocalDecl {
                id: key_local,
                name: Some(spec.field_name),
                ty: key_ty,
                mutable: true,
                span,
            });
            let prev = self
                .bindings
                .insert(spec.key_def_id, LocalBinding { local: key_local, ty: key_ty });
            prev_keys.push((spec.key_def_id, prev));
            member_key_locals.push((key_local, *spec));
        }
        let term_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: term_local, name: None, ty: term_ty, mutable: true, span });

        let prev_row = binding.and_then(|(def, _)| {
            self.bindings
                .insert(*def, LocalBinding { local: row_local, ty: element_ty })
                .map(|old| (*def, old))
        });

        let after_block = self.fresh_block(span);

        // Shared leaf body: row_local is already assigned once for this row.
        let emit_leaf = |builder: &mut Self, next_iter: MirBlockId, row_val: MirOperand| -> Option<()> {
            builder.assign(MirPlace::local(row_local), row_val, element_ty, span);
            for &(key_local, spec) in &member_key_locals {
                let mut key_place = MirPlace::local(row_local);
                key_place
                    .projections
                    .push(MirProjection::Field(spec.field_name));
                builder.assign(
                    MirPlace::local(key_local),
                    MirOperand::Place(key_place),
                    MirType::semantic(spec.key_ty),
                    span,
                );
            }
            if let Some(filter) = filter {
                let cond = builder.lower_expr_value(filter)?;
                let passed = builder.fresh_block(span);
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition: cond, then_block: passed, else_block: next_iter },
                    span,
                );
                builder.switch_to(passed);
            }
            let update_block = builder.fresh_block(span);
            if let Some(body) = body {
                builder.scopes.breakables.push(BreakableContext {
                    lane_exit: None,
                    perge_target: Some(update_block),
                    rumpe_target: after_block,
                    rumpe_used: false,
                    resource_depth: builder.scopes.resource_scopes.len(),
                    hir_id: None,
                    target_id: None,
                });
                let captured = builder.with_return_target(
                    super::super::ReturnTarget::ThreadCapture(super::super::FilumCapture {
                        term_result: term_local,
                        ty: term_ty,
                    }),
                    |b| {
                        b.visit_block(body);
                        Some(())
                    },
                );
                builder.scopes.breakables.pop();
                captured?;
                builder.terminate_open_current(MirTerminatorKind::Goto(update_block), span);
            } else {
                builder.assign(
                    MirPlace::local(term_local),
                    MirOperand::Place(MirPlace::local(row_local)),
                    term_ty,
                    span,
                );
                builder.terminate_open_current(MirTerminatorKind::Goto(update_block), span);
            }
            builder.switch_to(update_block);
            let raw_term = MirOperand::Place(MirPlace::local(term_local));
            let term_val = if builder.types.equals(term_ty.semantic_id(), plan.value_ty) {
                raw_term
            } else {
                builder.runtime_call_value(
                    MirIntrinsic::Convert(super::super::MirConversion {
                        store: None,
                        flavor: super::super::MirConversionFlavor::Runtime,
                        source_ty: term_ty,
                        target_ty: value_ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![raw_term],
                    value_ty,
                    span,
                )
            };
            let key_op = builder.lower_observed_group_key_operand(group, plan.map_key_ty, span)?;
            let found = builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![map.clone(), key_op.clone()],
                bool_ty,
                span,
            );
            let existing_block = builder.fresh_block(span);
            let insert_block = builder.fresh_block(span);
            builder.terminate_current(
                MirTerminatorKind::Branch { condition: found, then_block: existing_block, else_block: insert_block },
                span,
            );
            builder.switch_to(existing_block);
            let previous = builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![map.clone(), key_op.clone()],
                value_ty,
                span,
            );
            let combined = builder.binary_temp(bin_op, previous, term_val.clone(), value_ty, span);
            builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map.clone(), key_op.clone(), combined],
                void_ty,
                span,
            );
            builder.terminate_current(MirTerminatorKind::Goto(next_iter), span);

            builder.switch_to(insert_block);
            builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map.clone(), key_op, term_val],
                void_ty,
                span,
            );
            builder.terminate_current(MirTerminatorKind::Goto(next_iter), span);
            Some(())
        };

        let walk_result = match kind {
            SourceKind::List { .. } => {
                let len = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![MirOperand::Place(source_place.clone())],
                    int_ty,
                    span,
                );
                let index_local = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: index_local, name: None, ty: int_ty, mutable: true, span });
                self.assign(
                    MirPlace::local(index_local),
                    MirOperand::Constant(MirConstant::Int(0)),
                    int_ty,
                    span,
                );
                let cond_block = self.fresh_block(span);
                let body_block = self.fresh_block(span);
                let step_block = self.fresh_block(span);
                self.terminate_current(MirTerminatorKind::Goto(cond_block), span);
                self.switch_to(cond_block);
                let cond = self.binary_temp(
                    MirBinOp::Lt,
                    MirOperand::Place(MirPlace::local(index_local)),
                    len,
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: cond, then_block: body_block, else_block: after_block },
                    span,
                );
                self.switch_to(body_block);
                let mut indexed = source_place.clone();
                indexed
                    .projections
                    .push(MirProjection::Index(MirOperand::Place(MirPlace::local(index_local))));
                let leaf = emit_leaf(self, step_block, MirOperand::Place(indexed));
                if leaf.is_some() {
                    self.switch_to(step_block);
                    let next_idx = self.binary_temp(
                        MirBinOp::Add,
                        MirOperand::Place(MirPlace::local(index_local)),
                        MirOperand::Constant(MirConstant::Int(1)),
                        int_ty,
                        span,
                    );
                    self.assign(MirPlace::local(index_local), next_idx, int_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(cond_block), span);
                }
                leaf
            }
            SourceKind::Tensor { element, dimensions, rank } => {
                let bounds = self.tensor_axis_bounds(&source_place, dimensions.as_deref(), rank, span)?;
                let mut coord_locals = Vec::with_capacity(rank);
                let mut prev_coords = Vec::new();
                for axis in 0..rank {
                    let coord_local = self.next_local_id();
                    self.storage.locals.push(MirLocalDecl {
                        id: coord_local,
                        name: coordinates.get(axis).map(|(_, name)| *name),
                        ty: int_ty,
                        mutable: true,
                        span,
                    });
                    if let Some((def, _)) = coordinates.get(axis)
                        && let Some(old) = self
                            .bindings
                            .insert(*def, LocalBinding { local: coord_local, ty: int_ty })
                    {
                        prev_coords.push((*def, old));
                    }
                    coord_locals.push(coord_local);
                }
                let mut cond_blocks = Vec::with_capacity(rank);
                let mut step_blocks = Vec::with_capacity(rank);
                for axis in 0..rank {
                    let coord_local = coord_locals[axis];
                    self.assign(
                        MirPlace::local(coord_local),
                        MirOperand::Constant(MirConstant::Int(0)),
                        int_ty,
                        span,
                    );
                    let cond_block = self.fresh_block(span);
                    let body_block = self.fresh_block(span);
                    let step_block = self.fresh_block(span);
                    let exit_block = if axis == 0 { after_block } else { step_blocks[axis - 1] };
                    self.terminate_current(MirTerminatorKind::Goto(cond_block), span);
                    self.switch_to(cond_block);
                    let cond = self.binary_temp(
                        MirBinOp::Lt,
                        MirOperand::Place(MirPlace::local(coord_local)),
                        bounds[axis].clone(),
                        bool_ty,
                        span,
                    );
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: cond, then_block: body_block, else_block: exit_block },
                        span,
                    );
                    self.switch_to(body_block);
                    cond_blocks.push(cond_block);
                    step_blocks.push(step_block);
                }
                let leaf = (|| -> Option<()> {
                    let indices = self.reduction_indices(
                        coord_locals
                            .iter()
                            .map(|c| MirOperand::Place(MirPlace::local(*c)))
                            .collect(),
                        int_ty.semantic_id(),
                        span,
                    )?;
                    let option_ty = MirType::semantic(self.types.find_equal(&Type::Option(element))?);
                    let raw = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                        vec![MirOperand::Place(source_place.clone()), indices],
                        option_ty,
                        span,
                    );
                    let row_val = self.assign_temp(
                        MirValueKind::Option(MirOptionOp::Unwrap { value: raw, mode: MirOptionUnwrapMode::Assume }),
                        element_ty,
                        span,
                    );
                    emit_leaf(self, step_blocks[rank - 1], row_val)
                })();
                if leaf.is_some() {
                    for axis in (0..rank).rev() {
                        self.switch_to(step_blocks[axis]);
                        let coord_local = coord_locals[axis];
                        let next_idx = self.binary_temp(
                            MirBinOp::Add,
                            MirOperand::Place(MirPlace::local(coord_local)),
                            MirOperand::Constant(MirConstant::Int(1)),
                            int_ty,
                            span,
                        );
                        self.assign(MirPlace::local(coord_local), next_idx, int_ty, span);
                        self.terminate_current(MirTerminatorKind::Goto(cond_blocks[axis]), span);
                    }
                }
                for axis in 0..rank {
                    if let Some((def, _)) = coordinates.get(axis) {
                        self.bindings.remove(def);
                    }
                }
                for (def, old) in prev_coords {
                    self.bindings.insert(def, old);
                }
                leaf
            }
        };

        if let Some((def, _)) = binding {
            self.bindings.remove(def);
        }
        if let Some((def, old)) = prev_row {
            self.bindings.insert(def, old);
        }
        for (def_id, prev) in prev_keys {
            match prev {
                Some(old) => {
                    self.bindings.insert(def_id, old);
                }
                None => {
                    self.bindings.remove(&def_id);
                }
            }
        }
        walk_result?;
        self.switch_to(after_block);
        Some(map)
    }

    /// Lower a typed tensor/matrix reduction, choosing sequential or `filum` form.
    ///
    /// Absent `body` folds source elements; a body yields terms through valued
    /// `redde`, intercepted by `stmt.rs` rather than returning from the function.
    /// Absent `group` uses one bucket; a dynamic grouped sum allocates and updates its tensor
    /// directly, while other grouped reductions require literal result dimensions.
    /// Absent `identity` uses operator-specific initial/optional-result behavior.
    /// Sequential traversal is row-major. Device lane regions build grid reductions;
    /// ungrouped non-host-kernel `filum` sums use the declared form instead.
    ///
    /// Joined range heads use the aligned range walk; unsupported joined heads
    /// are refused by name before evaluating their sources.
    ///
    /// # Errors
    /// Unsupported source/rank/device placement records errors. Missing metadata,
    /// unsupported result shapes, or failed nested lowering can return `None`.
    /// Diagnosed failures and silent failures discard staged state unless the frame carries
    /// an authored outward exit — recorded at the terminator — that is unchanged since the
    /// exit and whose CFG is complete. Such an intentional divergence commits its terminating
    /// control flow. Bindings and fold state are restored even when nested lowering returns
    /// `None`.
    /// A walk whose block closes mid-body (control leaving through an enclosing
    /// `perge`/`redde` edge) refuses by `reduction_walk_body_block_closed` so a
    /// half-emitted loop body is always discarded with the lowering errors.
    pub(in crate::lower) fn lower_reduction_expr(&mut self, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        self.with_reduction_transaction(reduction.expr.span, |staged| staged.lower_reduction_expr_staged(reduction))
    }

    fn with_reduction_transaction<T>(&mut self, span: Span, lower: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        // Nested lowering may change existing blocks, scopes, and auxiliary tables, not just
        // append storage. Stage the entire builder and publish only a completed reduction.
        // Deferred-policy queues are shared across builders, so stage those separately too.
        let mut staged = self.reduction_snapshot();
        // Exits recorded before this staging started belong to the enclosing frame; only an
        // authored exit emitted while staging counts as this frame's divergence evidence.
        staged.divergence_mark = None;
        let queues = self.context.tensor_edges.clone();
        staged.context.tensor_edges.pending_limes = Default::default();
        staged.context.tensor_edges.pending_sort_directions = Default::default();
        staged.context.tensor_edges.pending_tensor_policies = Default::default();
        let error_count = self.errors.len();
        let was_open = self.storage.frontier.current().is_some();
        let result = lower(&mut staged);
        let new_errors = staged.errors.len() != error_count;
        let closed = staged.storage.frontier.current().is_none();
        let frozen = staged.divergence_freeze_fingerprint();
        let diverged = frame_diverged_explicitly(staged.divergence_mark.as_ref(), &frozen, was_open, closed)
            && staged.reduction_outward_terminator(self);
        let mut staged = match finish_reduction_frame(staged, result.is_some(), new_errors, diverged) {
            ReductionOutcome::Value(staged) | ReductionOutcome::Diverged(staged) => staged,
            ReductionOutcome::Abort(mut staged) => {
                if staged.errors.len() == error_count {
                    self.errors
                        .push(MirError::validation(span, "reduction lowering failed without a diagnostic"));
                } else {
                    self.errors.extend(staged.errors.drain(error_count..));
                }
                return None;
            }
        };
        // Take all locks before publishing any queue entries or builder state.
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
            self.errors
                .push(MirError::validation(span, "reduction deferred policy queue was poisoned"));
            return None;
        };
        limes.extend(new_limes.drain(..));
        sorts.extend(new_sorts.drain(..));
        policies.extend(new_policies.drain(..));
        staged.context.tensor_edges = queues.clone();
        *self = staged;
        result
    }

    fn lower_reduction_expr_staged(&mut self, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        self.probe_space_extremum_candidate(reduction);
        if reduction
            .source
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
        {
            if self.is_device_lowering() {
                return self.lower_virtual_space_reduction(reduction, false);
            }
            return self.lower_space_reduction(reduction);
        }
        if reduction.group.is_some()
            && reduction.source.ty.is_some_and(|ty| {
                let (_, peeled) = self.types.peel_access_marker(ty);
                matches!(self.normalized_type(peeled), Type::Field { .. })
            })
            && reduction.expr.ty.is_some_and(|ty| {
                matches!(self.normalized_type(ty), Type::Map(_, _) | Type::Primitive(Primitive::Unknown))
            })
            && !self.is_device_lowering()
        {
            return self.lower_field_reduction(reduction);
        }
        let ReductionExpr {
            op,
            source,
            lockstep: _,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            conversion,
            expr,
        } = reduction;
        use radix_hir::HirReductionOp as Op;
        // Supported binder conversions lower on the sequential tensor fold, range walk,
        // and filum/lane nodes. Device nodes require a recognized plain conversion.
        // The checker pairs a nonempty prelude
        // with a term body; a shaped conversion without one is malformed metadata.
        let conversion = match conversion {
            None => None,
            Some((prelude, raw)) if !prelude.is_empty() && body.is_some() => Some((prelude, raw)),
            Some(_) => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "reduction binder conversion without a term body",
                ));
                return None;
            }
        };
        if conversion.is_none()
            && !self.is_device_lowering()
            && let Some(plan) = self.types.named_group_reductions.get(&expr.id.0).cloned()
        {
            return self.lower_named_record_group_reduction(reduction, plan);
        }
        if group.is_some()
            && expr
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Primitive(Primitive::Unknown)))
        {
            self.errors
                .push(MirError::not_yet(expr.span, "named-key grouped reduction pending #4947/#4949"));
            return None;
        }
        match self.route_reduction(reduction)? {
            ReductionRoute::Lowered(value) => return Some(value),
            ReductionRoute::Sequential => {}
        }
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        let (element, shape, matrix) = match self.normalized_type(source_ty) {
            Type::Tensor(element, shape) => (*element, *shape, false),
            Type::Matrix(element, shape) => (*element, *shape, true),
            _ => {
                self.errors.push(MirError::not_yet(
                    source.span,
                    "reduction source before tensor or matrix MIR lowering",
                ));
                return None;
            }
        };
        let dimensions = i64s_from_literal_index(shape, self.types);
        let rank = match self.types.get_index(shape) {
            radix_types::IndexExpr::Tuple(dims) => dims.len(),
            radix_types::IndexExpr::Literal(_)
            | radix_types::IndexExpr::Param(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Divide { .. } => 1,
            _ => {
                self.errors
                    .push(MirError::unsupported(expr.span, "reducta_source_rank_unknown"));
                return None;
            }
        };
        let grouped_arg_axis = if group.is_some() && matches!(op, Op::ArgMax | Op::ArgMin) {
            let axis = if rank == 1 {
                Some(0)
            } else {
                group.and_then(|group| grouped_arg_axis(group, coordinates))
            };
            if axis.is_none() {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "grouped_arg_extremum_requires_one_reduced_axis",
                ));
                return None;
            }
            axis
        } else {
            None
        };
        // The whole-tensor extremum shortcut yields a plain value. An optional result (a source
        // not proven non-empty, no identity) takes the sequential fold below, which keeps the
        // `seen` flag and yields `none` for an empty source.
        let ordered = filum == Some(radix_hir::HirFilumDirective::Ordered);
        let optional_result = matches!(self.types.get(expr.ty?), Type::Option(_)) && identity.is_none();
        if !ordered && group.is_none() && body.is_none() && !optional_result {
            let collection = match op {
                Op::Max => Some(MirCollectionOp::TensorMax),
                Op::Min => Some(MirCollectionOp::TensorMin),
                Op::Sum
                | Op::Product
                | Op::ArgMax
                | Op::ArgMin
                | Op::All
                | Op::Any
                | Op::Count
                | Op::First
                | Op::Param(_) => None,
            };
            if let Some(collection) = collection {
                let mut args = vec![self.lower_expr_value(source)?];
                if let Some(identity) = identity {
                    args.push(self.lower_expr_value(identity)?);
                }
                return Some(self.runtime_call_value(
                    MirIntrinsic::Collection(collection),
                    args,
                    MirType::semantic(expr.ty?),
                    expr.span,
                ));
            }
        }
        // The sequential axis emitter cannot represent a scalar tensor walk. Reject it
        // before lowering the source or allocating any fold temporaries.
        if rank == 0 {
            self.errors
                .push(MirError::not_yet(expr.span, REDUCTION_RANK_ZERO_UNSUPPORTED));
            return None;
        }
        // Matrix projection lowering requires a two-axis, byte-sized literal shape.
        if matrix {
            let dims = dimensions.as_deref()?;
            if rank != 2 || dims.len() != 2 || u8::try_from(dims[0]).is_err() || u8::try_from(dims[1]).is_err() {
                return None;
            }
        }
        let result_ty = MirType::semantic(expr.ty?);
        let term = if let Some(body) = body {
            struct TermType(Option<TypeId>);
            impl HirVisitor for TermType {
                fn visit_stmt(&mut self, stmt: &HirStatement) {
                    if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                        self.0 = value.ty;
                    }
                    radix_hir::visit::walk_stmt(self, stmt);
                }
            }
            let mut term = TermType(None);
            term.visit_block(body);
            term.0?
        } else {
            element
        };
        let term_ty = MirType::semantic(term);
        // Count/arg-extrema need the checked result width, not a default counter width.
        let mut payload = expr.ty?;
        loop {
            payload = match self.types.get(payload) {
                Type::Option(inner) | Type::Tensor(inner, _) => *inner,
                Type::Tuple(elements) if !elements.is_empty() => elements[0],
                _ => break,
            };
        }
        let result_integer = matches!(op, Op::Count | Op::ArgMax | Op::ArgMin).then_some(payload);
        let integer = MirType::semantic(
            self.unwrap_ranged_int_carrier(
                result_integer
                    .or_else(|| {
                        coordinates
                            .iter()
                            .find_map(|(id, _)| reduction_coordinate_type(body, group, *id))
                    })
                    .unwrap_or_else(|| self.types.primitive(Primitive::Int)),
            ),
        );
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let accumulator_ty = match op {
            Op::Sum | Op::Product if group.is_some() => match self.normalized_type(expr.ty?) {
                Type::Tensor(element, _) => MirType::semantic(*element),
                _ => return None,
            },
            Op::Sum | Op::Product => result_ty,
            Op::ArgMax | Op::ArgMin if group.is_some() => integer,
            Op::Count => integer,
            Op::All | Op::Any => boolean,
            Op::First => MirType::semantic(element),
            Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::Param(_) => term_ty,
        };
        let needs_tree = ordered && matches!(op, Op::Sum | Op::Product);
        if needs_tree && identity.is_some() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "ordered thread reduction with an explicit identity",
            ));
            return None;
        }
        // These operators already combine by an order-independent law (extrema
        // retain the lowest source ordinal on ties). Only arithmetic needs partials.
        if ordered
            && (matches!(op, Op::First | Op::Param(_))
                || needs_tree
                    && (term_ty != accumulator_ty
                        || !matches!(
                            self.normalized_type(accumulator_ty.semantic_id()),
                            Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed)
                                | Type::SizedNumeric(
                                    Primitive::Float,
                                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                                )
                                | Type::SizedNumeric(
                                    Primitive::Int,
                                    radix_types::NumericWidth::I8
                                        | radix_types::NumericWidth::I16
                                        | radix_types::NumericWidth::I32
                                        | radix_types::NumericWidth::I64
                                        | radix_types::NumericWidth::U8
                                        | radix_types::NumericWidth::U16
                                        | radix_types::NumericWidth::U32
                                        | radix_types::NumericWidth::U64
                                )
                        )))
        {
            self.errors.push(MirError::not_yet(
                expr.span,
                "ordered thread reduction with another host fold shape",
            ));
            return None;
        }
        let TensorGroupPlan { dynamic: dynamic_group, dimensions: group_dims, axes: dynamic_axes } = self
            .plan_tensor_reduction(
                reduction,
                TensorReductionTypes { rank, matrix, accumulator_ty, integer, element },
            )?;
        let source_value = self.lower_expr_value(source)?;
        let source_place = self.materialize_operand_place(source_value, MirType::semantic(source_ty), expr.span);
        let bounds = self.tensor_axis_bounds(&source_place, dimensions.as_deref(), rank, expr.span)?;
        let identity = match identity {
            Some(identity) => Some(self.lower_expr_value(identity)?),
            None => None,
        };
        let zero = match self.types.get(accumulator_ty.semantic_id()) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
            _ => MirConstant::Int(0),
        };
        let dynamic_output = if dynamic_group {
            let result_bounds = dynamic_axes
                .iter()
                .map(|axis| bounds[*axis].clone())
                .collect();
            let dims = self.reduction_indices(result_bounds, integer.semantic_id(), expr.span)?;
            let seed = self.construct_temp(
                MirAggregateKind::Tensor,
                MirAggregateFields::Ordered(Vec::new()),
                result_ty,
                expr.span,
            );
            Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![seed, MirOperand::Constant(zero.clone()), dims],
                result_ty,
                expr.span,
            ))
        } else {
            None
        };
        let bucket_count = if dynamic_group {
            0
        } else if group.is_some() {
            group_dims.iter().product()
        } else {
            1
        };
        let initial = match op {
            Op::Product => match zero {
                MirConstant::Float(_) => MirConstant::Float(1.0),
                _ => MirConstant::Int(1),
            },
            Op::All => MirConstant::Bool(true),
            Op::Sum | Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::Any | Op::Count | Op::First | Op::Param(_) => {
                zero.clone()
            }
        };
        let partials = if !needs_tree {
            None
        } else if let Some(output) = &dynamic_output {
            let group_bounds = dynamic_axes
                .iter()
                .map(|axis| bounds[*axis].clone())
                .collect();
            Some(HostFoldPlan::Dynamic(Arc::new(DynamicPartials::new(
                self,
                result_ty,
                accumulator_ty,
                output.clone(),
                group_bounds,
                bounds.clone(),
                initial.clone(),
                if op == Op::Product {
                    MirBinOp::Mul
                } else {
                    MirBinOp::Add
                },
                expr.span,
            )?)))
        } else {
            Some(HostFoldPlan::Static(
                (0..bucket_count)
                    .map(|_| HostPartials::new(self, initial.clone(), accumulator_ty, op, bounds.clone(), expr.span))
                    .collect::<Option<Arc<[_]>>>()?,
            ))
        };
        let buckets = self.initialize_reduction_buckets(ReductionBucketSetup {
            op,
            count: bucket_count,
            initial,
            term,
            term_ty,
            accumulator_ty,
            boolean,
            integer,
            grouped_arg: grouped_arg_axis.is_some(),
            rank,
            span: expr.span,
        });
        let error_tensor = if group.is_some() && !dynamic_group {
            Some(self.reduction_tensor(&buckets, result_ty, accumulator_ty, &group_dims, expr.span)?)
        } else {
            None
        };
        let after = self.fresh_block(expr.span);
        self.emit_tensor_reduction_walk(TensorReductionWalk {
            ordered: partials.clone(),
            op,
            source_place: &source_place,
            bounds: &bounds,
            coordinates,
            binding,
            conversion,
            filter,
            body,
            group,
            buckets: &buckets,
            group_dims: &group_dims,
            error_tensor,
            dynamic_output: dynamic_output.clone(),
            grouped_arg_axis,
            term_ty,
            accumulator_ty,
            integer,
            element,
            matrix,
            dimensions: dimensions.as_deref(),
            rank,
            after,
            span: expr.span,
        })?;
        self.switch_to(after);
        match partials {
            Some(HostFoldPlan::Static(partials)) if group.is_none() => {
                return Some(partials[0].finish(self, expr.span));
            }
            Some(HostFoldPlan::Static(partials)) => {
                for (partial, bucket) in partials.iter().zip(&buckets) {
                    let value = partial.finish(self, expr.span);
                    self.assign(MirPlace::temp(bucket.accumulator), value, accumulator_ty, expr.span);
                }
            }
            Some(HostFoldPlan::Dynamic(partials)) => {
                partials.finish(self, expr.span)?;
            }
            None => {}
        }
        self.finish_tensor_reduction(TensorReductionResult {
            op,
            grouped: group.is_some(),
            dynamic_output,
            identity,
            buckets: &buckets,
            result_ty,
            accumulator_ty,
            group_dims: &group_dims,
            rank,
            unfiltered: filter.is_none(),
            dimensions: dimensions.as_deref(),
            span: expr.span,
        })
    }

    /// Validate group shape, keys and required type rows before emitting authored expressions.
    fn plan_tensor_reduction(
        &mut self,
        reduction: ReductionExpr<'_>,
        facts: TensorReductionTypes,
    ) -> Option<TensorGroupPlan> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr { op, group, identity, coordinates, expr, filum, .. } = reduction;
        let TensorReductionTypes { rank, matrix, accumulator_ty, integer, element } = facts;
        let literal_group_dims: Option<Vec<usize>> = if group.is_some() {
            let Type::Tensor(_, shape) = self.normalized_type(expr.ty?) else {
                return None;
            };
            i64s_from_literal_index(*shape, self.types).and_then(|dims| {
                dims.into_iter()
                    .map(|dim| usize::try_from(dim).ok())
                    .collect()
            })
        } else {
            Some(Vec::new())
        };
        let dynamic_group = group.is_some() && literal_group_dims.is_none();
        let ordered_product = op == Op::Product && filum == Some(radix_hir::HirFilumDirective::Ordered);
        if dynamic_group && op != Op::Sum && !ordered_product {
            self.errors
                .push(MirError::not_yet(expr.span, "dynamic grouped reduction currently supports sum"));
            return None;
        }
        let group_dims = literal_group_dims.unwrap_or_default();
        // Resolve dynamic grouping keys before emitting the source or identity. A malformed
        // key must not leave a partially emitted fold behind.
        let dynamic_axes = if dynamic_group {
            let keys = radix_hir::reduction_group_keys(group?);
            let mut axes = Vec::with_capacity(keys.len());
            for key in keys {
                let radix_hir::HirExpressionKind::Path(id) = &key.kind else {
                    self.errors
                        .push(MirError::not_yet(key.span, "dynamic reduction key must be a coordinate"));
                    return None;
                };
                let Some(axis) = coordinates
                    .iter()
                    .position(|(coordinate, _)| *coordinate == *id)
                    .filter(|axis| *axis < rank)
                else {
                    self.errors
                        .push(MirError::not_yet(key.span, "dynamic reduction key is not a source coordinate"));
                    return None;
                };
                axes.push(axis);
            }
            axes
        } else {
            Vec::new()
        };
        // These type rows are required by the later bucket and axis emitters. Check them
        // before lowering either authored expression, so missing analysis metadata cannot
        // strand a partially constructed reduction.
        if group.is_some() && !dynamic_group {
            self.require_array(accumulator_ty.semantic_id(), expr.span, "reduction tensor element list")?;
            self.require_array(
                self.types.primitive(Primitive::Int),
                expr.span,
                "reduction tensor dimension list",
            )?;
            if matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin) && identity.is_none() {
                self.types
                    .find_equal(&Type::Option(accumulator_ty.semantic_id()))?;
            }
        }
        if dynamic_group || (!matrix && !self.is_device_lowering()) {
            self.require_array(integer.semantic_id(), expr.span, "reduction index list")?;
        }
        if !matrix && !self.is_device_lowering() {
            self.types.find_equal(&Type::Option(element))?;
        }
        Some(TensorGroupPlan { dynamic: dynamic_group, dimensions: group_dims, axes: dynamic_axes })
    }

    /// Choose a range or device lowering before starting the sequential tensor fold.
    fn route_reduction(&mut self, reduction: ReductionExpr<'_>) -> Option<ReductionRoute> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr {
            op,
            source,
            lockstep,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            conversion,
            expr,
        } = reduction;
        let ordered = filum == Some(radix_hir::HirFilumDirective::Ordered);
        if ordered {
            if !self.is_device_lowering()
                && !matches!(source.kind, radix_hir::HirExpressionKind::Range { .. })
                && lockstep.is_empty()
            {
                return Some(ReductionRoute::Sequential); // The host walk feeds defined partials.
            }
            if !self.is_device_lowering() || self.device.lane.is_none() {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "ordered thread reduction outside a supported fold region",
                ));
                return None;
            }
        }
        // A written range is walked by the range loop; the checker refused every clause a
        // range cannot carry (coordinates, groups, lanes, positional operators).
        if matches!(source.kind, radix_hir::HirExpressionKind::Range { .. }) {
            let has_walk_coordinates = matches!(
                &expr.kind,
                radix_hir::HirExpressionKind::Reduction { walk_coordinates, .. } if !walk_coordinates.is_empty()
            );
            if !lockstep.is_empty()
                && (!coordinates.is_empty()
                    || has_walk_coordinates
                    || group.is_some()
                    || filum.is_some()
                    || (conversion.is_none() && lockstep.iter().any(|extra| extra.raw_binding.is_some())))
            {
                self.errors.push(MirError {
                    message: "unsupported MIR lowering: joined range reduction clauses".into(),
                    issue: REDUCTA_LOCKSTEP_UNSUPPORTED.into(),
                    span: expr.span,
                    definition_span: None,
                });
                return None;
            }
            return self
                .lower_range_reduction_expr(
                    op, source, lockstep, binding, filter, body, identity, conversion, expr, None,
                )
                .map(ReductionRoute::Lowered);
        }
        // A tensor-first head uses a written companion as its walk driver, but
        // evaluates and binds every source in authored order.
        if !self.is_device_lowering()
            && !lockstep.is_empty()
            && source
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Tensor(_, _) | Type::Matrix(_, _)))
            && let Some(driver) = lockstep
                .iter()
                .position(|axis| matches!(axis.source.kind, radix_hir::HirExpressionKind::Range { .. }))
        {
            // Tensor heads have synthetic walk coordinates even without an
            // authored coordinate clause; they are not exposed to the body.
            if !coordinates.is_empty()
                || group.is_some()
                || filum.is_some()
                || (conversion.is_none() && lockstep.iter().any(|extra| extra.raw_binding.is_some()))
            {
                self.errors.push(MirError {
                    message: "unsupported MIR lowering: joined range reduction clauses".into(),
                    issue: REDUCTA_LOCKSTEP_UNSUPPORTED.into(),
                    span: expr.span,
                    definition_span: None,
                });
                return None;
            }
            let axis = &lockstep[driver];
            // The parser requires a binder/body pair for every lockstep head.
            let Some(primary_binding) = binding.copied().filter(|_| body.is_some()) else {
                self.errors
                    .push(MirError::unsupported(expr.span, "joined reduction without a body"));
                return None;
            };
            let primary = HirReductionLockstep {
                source: source.clone(),
                binding: primary_binding,
                raw_binding: conversion.and_then(|(_, raw)| raw.copied()),
            };
            let mut extras = Vec::with_capacity(lockstep.len());
            extras.push(primary);
            extras.extend(lockstep[..driver].iter().cloned());
            extras.extend(lockstep[driver + 1..].iter().cloned());
            let driver_binding = axis.raw_binding.unwrap_or(axis.binding);
            return self
                .lower_range_reduction_expr(
                    op,
                    &axis.source,
                    &extras,
                    Some(&driver_binding),
                    filter,
                    body,
                    identity,
                    conversion,
                    expr,
                    Some((source, driver + 1)),
                )
                .map(ReductionRoute::Lowered);
        }
        // Statically sized tensor-only heads share an ordinal range; all tensor
        // sources are captured before the synthetic walk starts.
        if !self.is_device_lowering()
            && !lockstep.is_empty()
            && coordinates.is_empty()
            && group.is_none()
            && filum.is_none()
            && conversion.is_none()
            && lockstep.iter().all(|axis| axis.raw_binding.is_none())
            && let Some((primary_binding, primary_name)) = binding.filter(|_| body.is_some())
            && let Some(Type::Tensor(_, shape) | Type::Matrix(_, shape)) = source.ty.map(|ty| self.normalized_type(ty))
            && let Some(dims) = i64s_from_literal_index(*shape, self.types)
            && let Some(count) = dims
                .into_iter()
                .try_fold(1_i64, |n, dim| n.checked_mul(dim))
            && count >= 0
            && lockstep.iter().all(|axis| {
                axis.source
                    .ty
                    .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Tensor(..) | Type::Matrix(..)))
            })
        {
            let int = self.types.primitive(Primitive::Int);
            let literal = |value, id| HirExpression {
                id: radix_hir::HirId(id),
                kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)),
                ty: Some(int),
                span: source.span,
            };
            let driver = HirExpression {
                id: source.id,
                ty: source.ty,
                span: source.span,
                kind: radix_hir::HirExpressionKind::Range {
                    start: Box::new(literal(0, u32::MAX)),
                    end: Box::new(literal(count as u64, u32::MAX - 1)),
                    step: None,
                    implied_start: true,
                    descending: false,
                    kind: radix_hir::HirRangeKind::Exclusive,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                },
            };
            let mut extras = vec![HirReductionLockstep {
                source: source.clone(),
                binding: (*primary_binding, *primary_name),
                raw_binding: None,
            }];
            extras.extend_from_slice(lockstep);
            // The synthetic endpoints are not authored expressions and must not
            // alias a captured HIR id from an enclosing comma head.
            let saved = std::mem::take(&mut self.captured_head_values);
            let result = self.lower_range_reduction_expr(
                op,
                &driver,
                &extras,
                binding,
                filter,
                body,
                identity,
                None,
                expr,
                Some((source, extras.len())),
            );
            self.captured_head_values = saved;
            return result.map(ReductionRoute::Lowered);
        }
        // A joined head whose primary source is not a written range has no native
        // walk to align its extra members with.
        if !lockstep.is_empty() {
            self.errors.push(MirError {
                message: "unsupported MIR lowering: lockstep reduction sources have no lowering".into(),
                issue: REDUCTA_LOCKSTEP_UNSUPPORTED.into(),
                span: expr.span,
                definition_span: None,
            });
            return None;
        }
        // A grouped reduction a device runs as a whole-grid collective.
        let grouped_grid_op = matches!(op, Op::Sum | Op::Count | Op::Max | Op::Min) || (ordered && op == Op::Product);
        // A grouped reduction selected as the kernel's lane region takes the grid form even
        // without a `thread lane` term: its term is then the element itself.
        if group.is_some()
            && filum.is_none()
            && grouped_grid_op
            && self.is_device_lowering()
            && self.is_lane_region(expr)
        {
            return self
                .lower_filum_reduce_expr(
                    &FilumReduceLowering {
                        op,
                        form: MirFilumForm::Grid,
                        source,
                        group,
                        coordinates,
                        filum: None,
                        binding,
                        filter,
                        body,
                        identity,
                        conversion,
                    },
                    expr,
                )
                .map(ReductionRoute::Lowered);
        }
        // Device lane regions need reduction nodes; host kernels keep sequential folds.
        // Outside grid regions, only ungrouped sums select the declared recipe.
        if filum.is_some() && self.is_device_lowering() && (group.is_none() || grouped_grid_op) {
            let form = if self.is_lane_region(expr) {
                MirFilumForm::Grid
            } else if self.device.lane.is_some() {
                MirFilumForm::Nested
            } else {
                MirFilumForm::Declared
            };
            if form != MirFilumForm::Declared {
                return self
                    .lower_filum_reduce_expr(
                        &FilumReduceLowering {
                            op,
                            form,
                            source,
                            group,
                            coordinates,
                            filum,
                            binding,
                            filter,
                            body,
                            identity,
                            conversion,
                        },
                        expr,
                    )
                    .map(ReductionRoute::Lowered);
            }
        }
        if self.is_device_lowering() && filum.is_some() && group.is_some() {
            self.errors.push(MirError::not_yet(
                expr.span,
                if grouped_grid_op {
                    "grouped grid reduction must be the top-level lane region"
                } else {
                    "a grouped `thread` reduction on the device supports sum, count, max and min"
                },
            ));
            return None;
        }
        if op == Op::Sum
            && group.is_none()
            && matches!(
                self.normalized_type(self.types.peel_access_marker(source.ty?).1),
                Type::Tensor(..)
            )
            && ((self.is_host_kernel_lowering() && conversion.is_none())
                || (self.is_device_lowering() && conversion.is_some()))
            && matches!(
                self.normalized_type(expr.ty?),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
            )
        {
            // Host kernels have a runtime reduction consumer. Converted device binders
            // retain their declared node; other device sums use the sequential walk.
            let form = if self.is_device_lowering() {
                MirFilumForm::Declared
            } else {
                MirFilumForm::Nested
            };
            return self
                .lower_filum_reduce_expr(
                    &FilumReduceLowering {
                        op,
                        form,
                        source,
                        group: None,
                        coordinates,
                        filum,
                        binding,
                        filter,
                        body,
                        identity: None,
                        conversion,
                    },
                    expr,
                )
                .map(ReductionRoute::Lowered);
        }
        if ordered {
            self.errors
                .push(MirError::not_yet(expr.span, "ordered thread reduction"));
            return None;
        }
        Some(ReductionRoute::Sequential)
    }

    fn emit_tensor_reduction_walk(&mut self, walk: TensorReductionWalk<'_>) -> Option<()> {
        let TensorReductionWalk {
            ordered,
            op,
            source_place,
            bounds,
            coordinates,
            binding,
            conversion,
            filter,
            body,
            group,
            buckets,
            group_dims,
            error_tensor,
            dynamic_output,
            grouped_arg_axis,
            term_ty,
            accumulator_ty,
            integer,
            element,
            matrix,
            dimensions,
            rank,
            after,
            span,
        } = walk;
        self.with_bindings_snapshot(|builder| {
            let mut coordinate_locals = Vec::new();
            for axis in 0..rank {
                let local = builder.next_local_id();
                builder.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: coordinates.get(axis).map(|(_, name)| *name),
                    ty: integer,
                    mutable: true,
                    span,
                });
                if let Some((id, _)) = coordinates.get(axis) {
                    builder
                        .bindings
                        .insert(*id, LocalBinding { local, ty: integer });
                }
                coordinate_locals.push(local);
            }
            let element_local = builder.next_local_id();
            // With a binder conversion the raw element local carries the raw binder's
            // definition; the prelude locals installed at the walk's leaf rebind the
            // authored binder to the converted value before the filter and body run.
            let (raw_id, raw_name) = match conversion {
                Some((_, Some((raw_id, raw_name)))) => (Some(*raw_id), Some(*raw_name)),
                // An extras-only prelude converts lockstep members that index their
                // own sources; the unconverted primary binder binds the raw element
                // so a term or filter read of it resolves this local.
                Some((_, None)) | None => (binding.map(|(id, _)| *id), binding.map(|(_, name)| *name)),
            };
            builder.storage.locals.push(MirLocalDecl {
                id: element_local,
                name: raw_name,
                ty: MirType::semantic(element),
                mutable: true,
                span,
            });
            if let Some(id) = raw_id {
                builder
                    .bindings
                    .insert(id, LocalBinding { local: element_local, ty: MirType::semantic(element) });
            }
            let fold = ReductionFoldContext {
                ordered,
                op,
                term_ty,
                accumulator_ty,
                buckets: buckets.to_vec(),
                coordinates: grouped_arg_axis
                    .and_then(|axis| coordinate_locals.get(axis).copied())
                    .map_or_else(|| coordinate_locals.clone(), |coordinate| vec![coordinate]),
                coordinate_ty: integer,
                group: group.cloned(),
                group_dims: group_dims.to_vec(),
                error_tensor,
                dynamic_output,
                element: Some(element_local),
            };
            builder.with_return_target(super::super::ReturnTarget::ReductionFold(Box::new(fold)), |builder| {
                builder.lower_reduction_axis(ReductionAxis {
                    source: source_place,
                    bounds,
                    coordinates: &coordinate_locals,
                    element_local,
                    element,
                    matrix,
                    dimensions,
                    filter,
                    body,
                    prelude: conversion.map(|(prelude, _)| prelude),
                    axis: 0,
                    continuation: after,
                    span,
                })
            })
        })
    }

    fn initialize_reduction_buckets(&mut self, setup: ReductionBucketSetup) -> Vec<ReductionBucket> {
        use radix_hir::HirReductionOp as Op;
        let ReductionBucketSetup {
            op,
            count,
            initial,
            term,
            term_ty,
            accumulator_ty,
            boolean,
            integer,
            grouped_arg,
            rank,
            span,
        } = setup;
        let mut buckets = Vec::with_capacity(count);
        for _ in 0..count {
            let accumulator = self.push_temp(accumulator_ty, span);
            self.assign(
                MirPlace::temp(accumulator),
                MirOperand::Constant(initial.clone()),
                accumulator_ty,
                span,
            );
            let score = self.push_temp(term_ty, span);
            let score_zero = match self.types.get(term) {
                Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
                _ => MirConstant::Int(0),
            };
            self.assign(MirPlace::temp(score), MirOperand::Constant(score_zero), term_ty, span);
            let seen = self.push_temp(boolean, span);
            self.assign(
                MirPlace::temp(seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                span,
            );
            let mut winner = Vec::new();
            if matches!(op, Op::ArgMax | Op::ArgMin) {
                let coordinate_count = if grouped_arg { 1 } else { rank };
                for _ in 0..coordinate_count {
                    let temp = self.push_temp(integer, span);
                    self.assign(MirPlace::temp(temp), MirOperand::Constant(MirConstant::Int(0)), integer, span);
                    winner.push(temp);
                }
            }
            buckets.push(ReductionBucket { accumulator, score, seen, coordinates: winner });
        }
        buckets
    }

    fn finish_tensor_reduction(&mut self, result: TensorReductionResult<'_>) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let TensorReductionResult {
            op,
            grouped,
            dynamic_output,
            identity,
            buckets,
            result_ty,
            accumulator_ty,
            group_dims,
            rank,
            unfiltered,
            dimensions,
            span,
        } = result;
        if grouped {
            if let Some(output) = dynamic_output {
                return Some(output);
            }
            if matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin) {
                let Some(identity) = identity.clone() else {
                    return self.reduction_optional_buckets(buckets, result_ty, accumulator_ty, group_dims, span);
                };
                for bucket in buckets {
                    self.reduction_empty_identity(bucket, identity.clone(), accumulator_ty, span);
                }
            }
            return self.reduction_tensor(buckets, result_ty, accumulator_ty, group_dims, span);
        }
        let bucket = &buckets[0];
        let result = if matches!(op, Op::ArgMax | Op::ArgMin) {
            if rank == 1 {
                MirOperand::Temp(bucket.coordinates[0])
            } else {
                let inner = match self.types.get(result_ty.semantic_id()) {
                    Type::Option(inner) => *inner,
                    _ => result_ty.semantic_id(),
                };
                self.construct_temp(
                    MirAggregateKind::Tuple,
                    MirAggregateFields::Ordered(
                        bucket
                            .coordinates
                            .iter()
                            .map(|t| MirAggregateItem::Operand(MirOperand::Temp(*t)))
                            .collect(),
                    ),
                    MirType::semantic(inner),
                    span,
                )
            }
        } else {
            MirOperand::Temp(bucket.accumulator)
        };
        if matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First) {
            if op != Op::First
                && identity.is_none()
                && unfiltered
                && dimensions.is_some_and(|d| !d.is_empty() && d.iter().all(|n| *n > 0))
            {
                return Some(result);
            }
            let destination = self.push_temp(result_ty, span);
            let nonempty = self.fresh_block(span);
            let empty = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(bucket.seen),
                    then_block: nonempty,
                    else_block: empty,
                },
                span,
            );
            self.switch_to(nonempty);
            let result = if matches!(self.types.get(result_ty.semantic_id()), Type::Option(_)) {
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(result)), result_ty, span)
            } else {
                result
            };
            self.assign(MirPlace::temp(destination), result, result_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(empty);
            let empty_result = identity.unwrap_or(MirOperand::Constant(MirConstant::Nil));
            self.assign(MirPlace::temp(destination), empty_result, result_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return Some(MirOperand::Temp(destination));
        }
        Some(result)
    }

    // Constant lengths prove admission, but do not replace evaluation of the
    // authored source expressions (including checked intermediate arithmetic).
    fn lower_joined_range_sources(
        &mut self,
        sources: &[HirReductionLockstep],
        extras: &[RangeLockstepExtra],
    ) -> Option<()> {
        for (source, extra) in sources.iter().zip(extras) {
            match (&source.source.kind, &extra.kind) {
                (
                    radix_hir::HirExpressionKind::Range { start, end, step, implied_start, .. },
                    RangeLockstepExtraKind::Range { start: start_local, end: end_local, stride: step_local, .. },
                ) => {
                    let ty = MirType::semantic(self.types.primitive(Primitive::Int));
                    self.lower_range_bound(start, MirPlace::local(*start_local), ty)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    self.lower_range_bound(end, MirPlace::local(*end_local), ty)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    let facts = self.range_facts(start, end, step.as_deref(), ty, *implied_start);
                    let facts = if *implied_start {
                        facts.with_ascending_only()
                    } else {
                        facts
                    };
                    let next = self.fresh_block(source.source.span);
                    let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
                    self.lower_range_step(
                        *start_local,
                        *end_local,
                        *step_local,
                        step.as_deref(),
                        facts,
                        next,
                        boolean,
                        ty,
                        source.source.span,
                    )?;
                    self.switch_to(next);
                }
                (_, RangeLockstepExtraKind::Tensor { base, element, flat }) => {
                    let value = self.lower_expr_value(&source.source)?;
                    if !self.current_is_open() {
                        return None;
                    }
                    let ty = if *flat {
                        MirType::semantic(self.types.find_array(*element)?)
                    } else {
                        MirType::semantic(source.source.ty?)
                    };
                    let value = if *flat {
                        self.runtime_call_value(
                            MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                            vec![value],
                            ty,
                            source.source.span,
                        )
                    } else {
                        value
                    };
                    self.assign(base.clone(), value, ty, source.source.span);
                }
                _ => return None,
            }
        }
        Some(())
    }

    /// Lower a range reduction with one accumulator on the ordinary range loop. An authored
    /// body yields terms through `redde`; without one, numeric operators fold the counter value.
    /// The loop owns stride and direction, so it walks exactly what `for range` walks.
    /// Extrema without an identity are optional unless the checker proved the range nonempty,
    /// which shows as a non-optional result type.
    fn lower_range_reduction_expr(
        &mut self,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        lockstep: &[HirReductionLockstep],
        binding: Option<&(DefId, Symbol)>,
        filter: Option<&HirExpression>,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        conversion: Option<(&[HirStatement], Option<&(DefId, Symbol)>)>,
        expr: &HirExpression,
        tensor_primary: Option<(&HirExpression, usize)>,
    ) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let radix_hir::HirExpressionKind::Range { start, end, step, kind, implied_start, descending, .. } =
            &source.kind
        else {
            return None;
        };
        if !lockstep.is_empty() {
            // The walk binds each joined member at its own range's element type and
            // runs the hidden ordinal on the default integer carrier, so every
            // range carrier must be an integer and each member must fit its own
            // element type. Refuse anything else rather than silently retyping a
            // binder or trapping a narrowed member.
            let integer_element = |ty: TypeId| {
                matches!(
                    self.normalized_type(ty),
                    Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
                )
            };
            let compatible = (tensor_primary.is_some()
                || source.ty.is_some_and(
                    |ty| matches!(self.normalized_type(ty), Type::Range(element, _) if integer_element(*element)),
                ))
                && lockstep.iter().all(|extra| {
                    extra
                        .source
                        .ty
                        .is_some_and(|ty| match self.normalized_type(ty) {
                            Type::Range(element, _) => integer_element(*element),
                            Type::Tensor(element, _) | Type::Matrix(element, _) => {
                                !matches!(self.normalized_type(*element), Type::Option(_) | Type::Union(_))
                            }
                            _ => false,
                        })
                });
            if !compatible {
                self.errors.push(MirError {
                    message: "unsupported MIR lowering: joined reduction requires integer range carriers".into(),
                    issue: REDUCTA_LOCKSTEP_UNSUPPORTED.into(),
                    span: expr.span,
                    definition_span: None,
                });
                return None;
            }
            let safe_carrier = |axis: &HirExpression| match axis.ty.map(|ty| self.normalized_type(ty)) {
                Some(Type::Range(element, _)) => match self.normalized_type(*element) {
                    Type::Primitive(Primitive::Int | Primitive::Signed) => true,
                    Type::SizedNumeric(Primitive::Int, width) => width
                        .integer_range()
                        .is_some_and(|(min, max)| min >= i128::from(i64::MIN) && max <= i128::from(i64::MAX)),
                    _ => false,
                },
                _ => true,
            };
            if !std::iter::once(source)
                .chain(lockstep.iter().map(|axis| &axis.source))
                .all(safe_carrier)
            {
                self.errors
                    .push(MirError::not_yet(expr.span, "joined reduction wide range carrier"));
                return None;
            }
        }
        // Recheck the semantic length proof at the lowering boundary. In particular,
        // a count that does not fit the ordinal must never be truncated to fit it.
        // Leave invalid steps to the walk's unconditional trap, including empty walks.
        if !lockstep.is_empty()
            && tensor_primary.is_none()
            && lockstep
                .iter()
                .all(|axis| matches!(axis.source.kind, radix_hir::HirExpressionKind::Range { .. }))
        {
            let length = |source: &HirExpression| -> Option<u64> {
                match &source.kind {
                    radix_hir::HirExpressionKind::Range { start, end, step, kind, implied_start, .. } => {
                        let start = radix_semantic_core::passes::const_int_value(start)?;
                        let end = radix_semantic_core::passes::const_int_value(end)?;
                        // Zero or one member is independent of any valid step;
                        // the authored step is still checked at entry.
                        if end < start || (end == start && matches!(kind, radix_hir::HirRangeKind::Exclusive)) {
                            return Some(0);
                        }
                        if end == start && matches!(kind, radix_hir::HirRangeKind::Inclusive) {
                            return Some(1);
                        }
                        let stride = match step {
                            Some(step) => radix_semantic_core::passes::const_int_value(step)?,
                            None => 1,
                        };
                        super::collection_loop::lockstep_range_length(
                            start,
                            end,
                            stride,
                            matches!(kind, radix_hir::HirRangeKind::Inclusive),
                            *implied_start,
                        )
                    }
                    _ => {
                        let shape = match self.normalized_type(source.ty?) {
                            Type::Tensor(_, shape) | Type::Matrix(_, shape) => *shape,
                            _ => return None,
                        };
                        i64s_from_literal_index(shape, self.types)?
                            .into_iter()
                            .try_fold(1_u64, |n, dim| n.checked_mul(u64::try_from(dim).ok()?))
                    }
                }
            };
            let invalid_step = |source: &HirExpression| {
                matches!(
                    &source.kind,
                    radix_hir::HirExpressionKind::Range { step: Some(step), .. }
                        if radix_semantic_core::passes::const_int_value(step).is_some_and(|step| step <= 0)
                )
            };
            if !invalid_step(source) && !lockstep.iter().any(|extra| invalid_step(&extra.source)) {
                let primary = length(source);
                let lengths = lockstep
                    .iter()
                    .map(|extra| length(&extra.source))
                    .collect::<Vec<_>>();
                let dynamic_step = std::iter::once(source)
                    .chain(lockstep.iter().map(|extra| &extra.source))
                    .any(|axis| {
                        matches!(&axis.kind,
                        radix_hir::HirExpressionKind::Range { step: Some(step), .. }
                            if radix_semantic_core::passes::const_int_value(step).is_none())
                    });
                let known_length_mismatch = dynamic_step
                    && primary.is_some_and(|n| i64::try_from(n).is_ok())
                    && lengths
                        .iter()
                        .all(|n| n.is_some_and(|n| i64::try_from(n).is_ok()))
                    && lengths.iter().any(|n| *n != primary);
                if !known_length_mismatch
                    && (primary.is_none_or(|n| i64::try_from(n).is_err()) || lengths.iter().any(|n| *n != primary))
                {
                    self.errors.push(MirError {
                        message: "unsupported MIR lowering: joined reduction lengths are not aligned".into(),
                        issue: REDUCTA_LOCKSTEP_UNSUPPORTED.into(),
                        span: expr.span,
                        definition_span: None,
                    });
                    return None;
                }
            }
        }
        let mut extras = Vec::with_capacity(lockstep.len());
        for extra in lockstep {
            if !matches!(extra.source.kind, radix_hir::HirExpressionKind::Range { .. }) {
                let source_ty = extra.source.ty?;
                let (element, flat) = match self.normalized_type(source_ty) {
                    Type::Tensor(element, shape) => (
                        *element,
                        i64s_from_literal_index(*shape, self.types)
                            .as_ref()
                            .map(Vec::len)
                            .or_else(|| self.tensor_shape_rank(*shape))
                            != Some(1),
                    ),
                    Type::Matrix(element, _) => (*element, true),
                    _ => return None,
                };
                let storage_ty = if flat {
                    let Some(ty) = self.types.find_array(element) else {
                        self.errors.push(MirError::not_yet(
                            extra.source.span,
                            "iteration tensor flatten requires interned list element type",
                        ));
                        return None;
                    };
                    ty
                } else {
                    source_ty
                };
                // Allocate now, but capture the source at its authored position.
                let base = MirPlace::temp(self.push_temp(MirType::semantic(storage_ty), extra.source.span));
                extras.push(RangeLockstepExtra {
                    binding: extra.raw_binding.unwrap_or(extra.binding).0,
                    name: extra.binding.1,
                    kind: RangeLockstepExtraKind::Tensor { base, element, flat },
                });
                continue;
            }
            let radix_hir::HirExpressionKind::Range {
                start: range_start,
                end: range_end,
                step,
                kind,
                implied_start,
                descending,
                ..
            } = &extra.source.kind
            else {
                return None;
            };
            let element = match self.normalized_type(extra.source.ty?) {
                Type::Range(element, _) => *element,
                _ => return None,
            };
            // Preserve the named refusal for a statically known member outside
            // its binder carrier; dynamic members are converted at the walk.
            if let (Some(start), Some(end), Some(stride)) = (
                radix_semantic_core::passes::const_int_value(range_start),
                radix_semantic_core::passes::const_int_value(range_end),
                step.as_deref()
                    .map_or(Some(1), radix_semantic_core::passes::const_int_value),
            ) && stride > 0
                && let Some(length) = super::collection_loop::lockstep_range_length(
                    start,
                    end,
                    stride,
                    matches!(kind, radix_hir::HirRangeKind::Inclusive),
                    *implied_start,
                )
                && let Some((min, max)) = match self.normalized_type(element) {
                    Type::SizedNumeric(Primitive::Int, width) => width.integer_range(),
                    Type::Primitive(Primitive::Int | Primitive::Signed) => {
                        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
                    }
                    _ => None,
                }
            {
                let first = if *descending && length > 0 {
                    if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
                        end
                    } else {
                        end - 1
                    }
                } else {
                    start
                };
                let signed = if *descending { -stride } else { stride };
                let last = i128::from(if length == 0 { 0 } else { length - 1 })
                    .checked_mul(signed)
                    .and_then(|n| first.checked_add(n));
                if length > 0 && (first < min || first > max || last.is_none_or(|n| n < min || n > max)) {
                    self.errors
                        .push(MirError::not_yet(extra.source.span, "joined reduction extra range member"));
                    return None;
                }
            }
            let number = MirType::semantic(self.types.primitive(Primitive::Int));
            let mut local = || {
                let id = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id,
                    name: None,
                    ty: number,
                    mutable: true,
                    span: extra.source.span,
                });
                id
            };
            let start = local();
            let end = local();
            let stride = local();
            extras.push(RangeLockstepExtra {
                binding: extra.raw_binding.unwrap_or(extra.binding).0,
                name: extra.binding.1,
                kind: RangeLockstepExtraKind::Range {
                    start,
                    end,
                    stride,
                    kind: *kind,
                    implied: true,
                    descending: *descending,
                    ty: element,
                },
            });
        }
        let (binding, name) = match (binding, body) {
            (Some((binding, name)), Some(_)) => (Some(*binding), Some(*name)),
            (None, None) => (None, None),
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "range reduction with incomplete body metadata",
                ));
                return None;
            }
        };
        let result_ty = MirType::semantic(expr.ty?);
        // With a binder conversion the walk's binder copy names the raw element
        // the conversion converts from, like the sequential fold's element local.
        // An extras-only prelude keeps the primary binder on the counter copy.
        let name = match (tensor_primary, conversion) {
            (None, Some((_, Some((_, raw_name))))) => Some(*raw_name),
            _ => name,
        };
        let term = if matches!(op, Op::First | Op::Count) && body.is_none() {
            self.types.primitive(Primitive::Bool)
        } else if let Some(body) = body {
            struct TermType(Option<TypeId>);
            impl HirVisitor for TermType {
                fn visit_stmt(&mut self, stmt: &HirStatement) {
                    if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                        self.0 = value.ty;
                    }
                    radix_hir::visit::walk_stmt(self, stmt);
                }
            }
            let mut term = TermType(None);
            term.visit_block(body);
            term.0?
        } else {
            let source_ty = tensor_primary.map_or(source, |(primary, _)| primary).ty?;
            match self.normalized_type(source_ty) {
                Type::Range(element, _) | Type::Tensor(element, _) | Type::Matrix(element, _) => *element,
                _ => return None,
            }
        };
        let term_ty = MirType::semantic(term);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let optional = matches!(self.types.get(result_ty.semantic_id()), Type::Option(_));
        let value_ty = match self.types.get(result_ty.semantic_id()) {
            Type::Option(inner) => MirType::semantic(*inner),
            _ => result_ty,
        };
        let positional = tensor_primary.is_some() && matches!(op, Op::ArgMax | Op::ArgMin);
        let accumulator_ty = match op {
            Op::All | Op::Any => boolean,
            Op::Max | Op::Min => term_ty,
            Op::ArgMax | Op::ArgMin if positional => term_ty,
            Op::Sum | Op::Product | Op::ArgMax | Op::ArgMin | Op::Count | Op::First | Op::Param(_) => value_ty,
        };
        let zero = match self.types.get(accumulator_ty.semantic_id()) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
            _ => MirConstant::Int(0),
        };
        let initial = match op {
            Op::Product => match zero {
                MirConstant::Float(_) => MirConstant::Float(1.0),
                _ => MirConstant::Int(1),
            },
            Op::All => MirConstant::Bool(true),
            Op::Sum | Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::Any | Op::Count | Op::First | Op::Param(_) => {
                zero.clone()
            }
        };
        let accumulator = self.push_temp(accumulator_ty, expr.span);
        self.assign(
            MirPlace::temp(accumulator),
            MirOperand::Constant(initial),
            accumulator_ty,
            expr.span,
        );
        let score = self.push_temp(term_ty, expr.span);
        let score_zero = match self.types.get(term) {
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            _ => MirConstant::Int(0),
        };
        self.assign(MirPlace::temp(score), MirOperand::Constant(score_zero), term_ty, expr.span);
        let seen = self.push_temp(boolean, expr.span);
        self.assign(
            MirPlace::temp(seen),
            MirOperand::Constant(MirConstant::Bool(false)),
            boolean,
            expr.span,
        );
        let ordinal_binding = positional.then(|| {
            let id = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id,
                name: None,
                ty: MirType::semantic(self.types.primitive(Primitive::Int)),
                mutable: true,
                span: expr.span,
            });
            id
        });
        let winner = ordinal_binding.map(|_| self.push_temp(value_ty, expr.span));
        if let Some(winner) = winner {
            self.assign(
                MirPlace::temp(winner),
                MirOperand::Constant(MirConstant::Int(0)),
                value_ty,
                expr.span,
            );
        }
        let bucket = ReductionBucket { accumulator, score, seen, coordinates: winner.into_iter().collect() };
        let fold = ReductionFoldContext {
            ordered: None,
            op,
            term_ty,
            accumulator_ty,
            buckets: vec![bucket.clone()],
            coordinates: ordinal_binding.into_iter().collect(),
            coordinate_ty: value_ty,
            group: None,
            group_dims: Vec::new(),
            error_tensor: None,
            dynamic_output: None,
            element: None,
        };
        let prefix = tensor_primary.map_or(0, |(_, prefix)| prefix);
        self.lower_joined_range_sources(&lockstep[..prefix], &extras[..prefix])?;
        let lowered = self.with_return_target(super::super::ReturnTarget::ReductionFold(Box::new(fold)), |builder| {
            builder.lower_range_itera_with_setup(
                &RangeIteraLowering {
                    extras: &extras,
                    // With a binder conversion the counter copy carries the raw binder's
                    // definition; the prelude locals in the walk's leaf rebind the authored
                    // binder before the filter and term run. An extras-only prelude keeps
                    // the primary binder on the counter copy.
                    binding: match (tensor_primary, conversion) {
                        (None, Some((_, Some((raw, _))))) => Some(*raw),
                        _ => binding,
                    },
                    name,
                    mutable: false,
                    start,
                    end,
                    step: step.as_deref(),
                    identity,
                    implied_start: *implied_start,
                    descending: *descending,
                    kind: *kind,
                    guard_prelude_len: 0,
                    guard: None,
                    filter,
                    body,
                    prelude: conversion.map(|(prelude, _)| prelude),
                    fold_counter: body.is_none(),
                    hir_id: None,
                    target_id: None,
                    span: expr.span,
                },
                |builder, index, end, stride, index_ty| {
                    builder.lower_joined_range_sources(&lockstep[prefix..], &extras[prefix..])?;
                    let number = MirType::semantic(builder.types.primitive(Primitive::Int));
                    let mut wide = Vec::new();
                    for local in [index, end, stride] {
                        let id = builder.next_local_id();
                        builder.storage.locals.push(MirLocalDecl {
                            id,
                            name: None,
                            ty: number,
                            mutable: true,
                            span: expr.span,
                        });
                        let value = if index_ty == number {
                            MirOperand::Place(MirPlace::local(local))
                        } else {
                            builder.convert_operand_to(
                                MirOperand::Place(MirPlace::local(local)),
                                index_ty,
                                number.semantic_id(),
                                expr.span,
                            )
                        };
                        builder.assign(MirPlace::local(id), value, number, expr.span);
                        wide.push(id);
                    }
                    let mut keys = vec![builder.lockstep_extent_key(wide[0], wide[1], wide[2], *kind, true, expr.span)];
                    for extra in &extras {
                        let key = match &extra.kind {
                            RangeLockstepExtraKind::Range { start, end, stride, kind, implied, .. } => {
                                builder.lockstep_extent_key(*start, *end, *stride, *kind, *implied, expr.span)
                            }
                            RangeLockstepExtraKind::Tensor { base, .. } => {
                                let count = builder.runtime_call_value(
                                    MirIntrinsic::Collection(MirCollectionOp::Length),
                                    vec![MirOperand::Place(base.clone())],
                                    number,
                                    expr.span,
                                );
                                let mut local = || {
                                    let id = builder.next_local_id();
                                    builder.storage.locals.push(MirLocalDecl {
                                        id,
                                        name: None,
                                        ty: number,
                                        mutable: true,
                                        span: expr.span,
                                    });
                                    id
                                };
                                let start = local();
                                let end = local();
                                let stride = local();
                                builder.assign(
                                    MirPlace::local(start),
                                    MirOperand::Constant(MirConstant::Int(0)),
                                    number,
                                    expr.span,
                                );
                                builder.assign(MirPlace::local(end), count, number, expr.span);
                                builder.assign(
                                    MirPlace::local(stride),
                                    MirOperand::Constant(MirConstant::Int(1)),
                                    number,
                                    expr.span,
                                );
                                builder.lockstep_extent_key(
                                    start,
                                    end,
                                    stride,
                                    radix_hir::HirRangeKind::Exclusive,
                                    true,
                                    expr.span,
                                )
                            }
                        };
                        keys.push(key);
                    }
                    builder.guard_lockstep_extent_keys(&keys, expr.span);
                    Some(())
                },
                tensor_primary.map(|_| 0),
                ordinal_binding,
            )
        });
        let identity = lowered?.identity;
        if matches!(op, Op::Max | Op::Min | Op::First) || positional {
            if let Some(identity) = identity {
                if let Some(winner) = winner {
                    let winner_bucket = ReductionBucket { accumulator: winner, ..bucket.clone() };
                    self.reduction_empty_identity(&winner_bucket, identity, value_ty, expr.span);
                } else {
                    self.reduction_empty_identity(&bucket, identity, accumulator_ty, expr.span);
                }
            } else if optional {
                let destination = self.push_temp(result_ty, expr.span);
                let nonempty = self.fresh_block(expr.span);
                let empty = self.fresh_block(expr.span);
                let join = self.fresh_block(expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(seen),
                        then_block: nonempty,
                        else_block: empty,
                    },
                    expr.span,
                );
                self.switch_to(nonempty);
                let some = self.assign_temp(
                    MirValueKind::Option(MirOptionOp::Some(MirOperand::Temp(winner.unwrap_or(accumulator)))),
                    result_ty,
                    expr.span,
                );
                self.assign(MirPlace::temp(destination), some, result_ty, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(join), expr.span);
                self.switch_to(empty);
                self.assign(
                    MirPlace::temp(destination),
                    MirOperand::Constant(MirConstant::Nil),
                    result_ty,
                    expr.span,
                );
                self.terminate_current(MirTerminatorKind::Goto(join), expr.span);
                self.switch_to(join);
                return Some(MirOperand::Temp(destination));
            }
        }
        Some(MirOperand::Temp(winner.unwrap_or(accumulator)))
    }

    /// Materialize bucket accumulators in row-major order with `TensorFromFlat`.
    /// `dims` describes `result_ty`; missing element/dimension list types are errors.
    pub(super) fn reduction_tensor(
        &mut self,
        buckets: &[ReductionBucket],
        result_ty: MirType,
        element_ty: MirType,
        dims: &[usize],
        span: Span,
    ) -> Option<MirOperand> {
        let dimensions = dims
            .iter()
            .map(|dim| i64::try_from(*dim).ok())
            .collect::<Option<Vec<_>>>()?;
        let flat_ty =
            MirType::semantic(self.require_array(element_ty.semantic_id(), span, "reduction tensor element list")?);
        let integer = self.types.primitive(Primitive::Int);
        let dimensions_ty = MirType::semantic(self.require_array(integer, span, "reduction tensor dimension list")?);
        let flat = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                buckets
                    .iter()
                    .map(|b| MirAggregateItem::Operand(MirOperand::Temp(b.accumulator)))
                    .collect(),
            ),
            flat_ty,
            span,
        );
        let dimensions = self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                dimensions
                    .into_iter()
                    .map(|dim| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(dim))))
                    .collect(),
            ),
            dimensions_ty,
            span,
        );
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            result_ty,
            span,
        );
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![seed, flat, dimensions],
            result_ty,
            span,
        ))
    }

    /// Build a grouped max/min result whose cells are optional: `Some(accumulator)` for a bucket
    /// an element reached, `none` for one no element reached (ruling 2026-11-16).
    ///
    /// `result_ty` must be the bucket tensor with `Option<accumulator_ty>` cells, as the checker
    /// types a grouped extremum with no empty-bucket fill.
    fn reduction_optional_buckets(
        &mut self,
        buckets: &[ReductionBucket],
        result_ty: MirType,
        accumulator_ty: MirType,
        dims: &[usize],
        span: Span,
    ) -> Option<MirOperand> {
        let cell_ty = MirType::semantic(
            self.types
                .find_equal(&Type::Option(accumulator_ty.semantic_id()))?,
        );
        let mut cells = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            let cell = self.push_temp(cell_ty, span);
            let seen = self.fresh_block(span);
            let empty = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(bucket.seen),
                    then_block: seen,
                    else_block: empty,
                },
                span,
            );
            self.switch_to(seen);
            let some = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Some(MirOperand::Temp(bucket.accumulator))),
                cell_ty,
                span,
            );
            self.assign(MirPlace::temp(cell), some, cell_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(empty);
            self.assign(MirPlace::temp(cell), MirOperand::Constant(MirConstant::Nil), cell_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            cells.push(ReductionBucket { accumulator: cell, ..bucket.clone() });
        }
        self.reduction_tensor(&cells, result_ty, cell_ty, dims, span)
    }

    /// Replace an unseen bucket's accumulator with the already-evaluated identity.
    /// The `seen` guard preserves a real extremum even when it equals the initial zero.
    pub(super) fn reduction_empty_identity(
        &mut self,
        bucket: &ReductionBucket,
        identity: MirOperand,
        ty: MirType,
        span: Span,
    ) {
        let empty = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: MirOperand::Temp(bucket.seen), then_block: join, else_block: empty },
            span,
        );
        self.switch_to(empty);
        self.assign(MirPlace::temp(bucket.accumulator), identity, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
    }

    /// Build one row-major loop axis, ending at `continuation` when exhausted.
    /// Requires matching nonzero-rank bounds/coordinate slices and an active fold.
    /// The innermost axis reads an element, runs/folds its term, and owns break/continue.
    /// Matrices require two literal dimensions fitting `u8`; tensor reads unwrap only
    /// after loop bounds establish valid coordinates. Missing facts return `None`.
    fn lower_reduction_axis(&mut self, walk: ReductionAxis<'_>) -> Option<()> {
        let ReductionAxis {
            source,
            bounds,
            coordinates,
            element_local,
            element,
            matrix,
            dimensions,
            filter,
            body,
            prelude,
            axis,
            continuation,
            span,
        } = walk;
        if axis >= coordinates.len() {
            self.errors
                .push(MirError::not_yet(span, REDUCTION_RANK_ZERO_UNSUPPORTED));
            return None;
        }
        let coordinate = coordinates[axis];
        let integer = self
            .storage
            .locals
            .iter()
            .find(|local| local.id == coordinate)?
            .ty;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        self.assign(
            MirPlace::local(coordinate),
            MirOperand::Constant(MirConstant::Int(0)),
            integer,
            span,
        );
        let condition_block = self.fresh_block(span);
        let body_block = self.fresh_block(span);
        let increment = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition_block), span);
        self.switch_to(condition_block);
        let condition = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(coordinate)),
            bounds[axis].clone(),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: body_block, else_block: after },
            span,
        );
        self.switch_to(body_block);
        if axis + 1 < coordinates.len() {
            self.lower_reduction_axis(ReductionAxis { axis: axis + 1, continuation: increment, ..walk })?;
        } else {
            let element_ty = MirType::semantic(element);
            if matrix {
                let dimensions = dimensions?;
                let columns = u8::try_from(dimensions[1]).ok()?;
                let rows = u8::try_from(dimensions[0]).ok()?;
                let offset = self.binary_temp(
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(coordinates[0])),
                    MirOperand::Constant(MirConstant::Int(i64::from(columns))),
                    integer,
                    span,
                );
                let offset = self.binary_temp(
                    MirBinOp::Add,
                    offset,
                    MirOperand::Place(MirPlace::local(coordinates[1])),
                    integer,
                    span,
                );
                let ready = self.fresh_block(span);
                let cases = (0..u16::from(rows) * u16::from(columns))
                    .map(|offset| MirSwitchCase {
                        value: MirConstant::Int(i64::from(offset)),
                        target: self.fresh_block(span),
                    })
                    .collect::<Vec<_>>();
                let blocks = cases.iter().map(|c| c.target).collect::<Vec<_>>();
                self.terminate_current(MirTerminatorKind::Switch { value: offset, cases, default: increment }, span);
                for (offset, block) in blocks.into_iter().enumerate() {
                    self.switch_to(block);
                    let mut cell = source.clone();
                    cell.projections.push(MirProjection::MatrixCell {
                        row: u8::try_from(offset / usize::from(columns)).ok()?,
                        column: u8::try_from(offset % usize::from(columns)).ok()?,
                    });
                    self.assign(MirPlace::local(element_local), MirOperand::Place(cell), element_ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(ready), span);
                }
                self.switch_to(ready);
            } else if self.is_device_lowering() {
                // A device body reads its element through one linear place projection; the host
                // index list (`TensorGet`) has no device form.
                let mut linear = MirOperand::Place(MirPlace::local(coordinates[0]));
                for axis in 1..coordinates.len() {
                    let scaled = self.assign_temp(
                        MirValueKind::Binary { op: MirBinOp::Mul, lhs: linear, rhs: bounds[axis].clone() },
                        integer,
                        span,
                    );
                    linear = self.assign_temp(
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: scaled,
                            rhs: MirOperand::Place(MirPlace::local(coordinates[axis])),
                        },
                        integer,
                        span,
                    );
                }
                let mut cell = source.clone();
                cell.projections.push(MirProjection::Index(linear));
                self.assign(MirPlace::local(element_local), MirOperand::Place(cell), element_ty, span);
            } else {
                let indices = self.reduction_indices(
                    coordinates
                        .iter()
                        .map(|c| MirOperand::Place(MirPlace::local(*c)))
                        .collect(),
                    integer.semantic_id(),
                    span,
                )?;
                let option_ty = MirType::semantic(self.types.find_equal(&Type::Option(element))?);
                let value = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![MirOperand::Place(source.clone()), indices],
                    option_ty,
                    span,
                );
                let value = self.assign_temp(
                    MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
                    element_ty,
                    span,
                );
                self.assign(MirPlace::local(element_local), value, element_ty, span);
            }
            // The binder-conversion prelude runs once per iteration, after the raw
            // element lands in its local and before the filter reads the converted
            // binder: each statement initializes one local, and the last local is the
            // authored binder the filter and term see. A prelude that closed the block
            // (control left through an enclosing `perge`/`redde` edge) refuses by name:
            // the half-emitted loop body must never be consumed without an error.
            if let Some(prelude) = prelude {
                for stmt in prelude {
                    self.visit_stmt(stmt);
                }
                if !self.current_is_open() {
                    self.errors
                        .push(MirError::not_yet(span, REDUCTION_BLOCK_CLOSED_UNSUPPORTED));
                    return None;
                }
            }
            if let Some(filter) = filter {
                let cond = self.lower_expr_value(filter)?;
                let body_eval = self.fresh_block(filter.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: cond, then_block: body_eval, else_block: increment },
                    filter.span,
                );
                self.switch_to(body_eval);
            }
            self.scopes.breakables.push(BreakableContext {
                lane_exit: None,
                perge_target: Some(increment),
                rumpe_target: after,
                rumpe_used: false,
                resource_depth: self.scopes.resource_scopes.len(),
                hir_id: None,
                target_id: None,
            });
            if let Some(body) = body {
                self.visit_block(body);
            } else {
                self.fold_reduction_value(MirOperand::Place(MirPlace::local(element_local)), span);
            }
            self.scopes.breakables.pop();
            self.terminate_open_current(MirTerminatorKind::Goto(increment), span);
        }
        self.switch_to(increment);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(coordinate)),
            MirOperand::Constant(MirConstant::Int(1)),
            integer,
            span,
        );
        self.assign(MirPlace::local(coordinate), next, integer, span);
        self.terminate_current(MirTerminatorKind::Goto(condition_block), span);
        self.switch_to(after);
        self.terminate_current(MirTerminatorKind::Goto(continuation), span);
        Some(())
    }

    /// Find the existing list type for `element` in this builder's arena.
    /// This does not intern a type: analysis must already have supplied the row.
    ///
    /// # Errors
    /// Returns `None` and appends `MirError::missing_type` at `span`, using `what`
    /// to identify the missing lowering fact instead of silently dropping the caller.
    pub fn require_array(&mut self, element: TypeId, span: Span, what: &str) -> Option<TypeId> {
        let found = self.types.find_array(element);
        if found.is_none() {
            self.errors.push(MirError::missing_type(span, what));
        }
        found
    }

    /// Construct an ordered index list using the existing list-of-`integer` type.
    pub(super) fn reduction_indices(
        &mut self,
        indices: Vec<MirOperand>,
        integer: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        let ty = MirType::semantic(self.require_array(integer, span, "reduction index list")?);
        Some(self.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(indices.into_iter().map(MirAggregateItem::Operand).collect()),
            ty,
            span,
        ))
    }

    /// Fold a yielded term into the active reduction; no active fold is a no-op.
    /// Grouped keys are evaluated here and select exactly one row-major bucket.
    /// Invalid keys use a tensor write to preserve runtime failure, then seal the path.
    /// Does not emit the iteration continuation; `stmt.rs` supplies that edge.
    /// Failures accumulate or return early without rolling back emitted key probes.
    pub(in crate::lower) fn fold_reduction_value(&mut self, value: MirOperand, span: Span) {
        let Some(fold) = self.scopes.return_target.reduction_fold().cloned() else {
            return;
        };
        if let Some(group) = &fold.group {
            // Compare keys per axis: flattening unchecked keys could alias a valid bucket.
            let mut keys = Vec::new();
            for key_expr in radix_hir::reduction_group_keys(group) {
                let Some(key) = self.lower_expr_value(key_expr) else {
                    return;
                };
                keys.push(key);
            }
            let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
            if let Some(HostFoldPlan::Dynamic(partials)) = &fold.ordered {
                partials.fold(self, keys, &fold.coordinates, fold.coordinate_ty, value, span);
                return;
            }
            if let Some(output) = &fold.dynamic_output {
                let Some(key_ty) = radix_hir::reduction_group_keys(group)
                    .first()
                    .and_then(|key| key.ty)
                    .map(|ty| self.unwrap_ranged_int_carrier(ty))
                else {
                    return;
                };
                let Some(indices) = self.reduction_indices(keys, key_ty, span) else {
                    return;
                };
                let Some(option_ty) = self
                    .types
                    .find_equal(&Type::Option(fold.accumulator_ty.semantic_id()))
                else {
                    self.errors
                        .push(MirError::missing_type(span, "dynamic reduction bucket option"));
                    return;
                };
                let previous = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                    vec![output.clone(), indices.clone()],
                    MirType::semantic(option_ty),
                    span,
                );
                let previous = self.assign_temp(
                    MirValueKind::Option(MirOptionOp::Unwrap { value: previous, mode: MirOptionUnwrapMode::Assume }),
                    fold.accumulator_ty,
                    span,
                );
                let next = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: previous, rhs: value },
                    fold.accumulator_ty,
                    span,
                );
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![output.clone(), indices, next],
                    MirType::semantic(self.types.primitive(Primitive::Void)),
                    span,
                );
                return;
            }
            let join = self.fresh_block(span);
            for (index, bucket) in fold.buckets.iter().enumerate() {
                let selected = self.fresh_block(span);
                let next = self.fresh_block(span);
                let mut remainder = index;
                let mut coordinates = vec![0usize; keys.len()];
                for (axis, key_dim) in fold.group_dims.iter().enumerate().take(keys.len()).rev() {
                    coordinates[axis] = remainder % (*key_dim).max(1);
                    remainder /= (*key_dim).max(1);
                }
                let mut condition: Option<MirOperand> = None;
                for (key, coordinate) in keys.iter().zip(coordinates) {
                    let Ok(coordinate) = i64::try_from(coordinate) else {
                        self.errors
                            .push(MirError::not_yet(span, "reduction coordinate exceeds integer range"));
                        return;
                    };
                    let matches = self.binary_temp(
                        MirBinOp::Eq,
                        key.clone(),
                        MirOperand::Constant(MirConstant::Int(coordinate)),
                        boolean,
                        span,
                    );
                    condition = Some(match condition {
                        Some(previous) => self.binary_temp(MirBinOp::And, previous, matches, boolean, span),
                        None => matches,
                    });
                }
                let Some(condition) = condition else {
                    return;
                };
                self.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: selected, else_block: next },
                    span,
                );
                self.switch_to(selected);
                if let Some(HostFoldPlan::Static(partials)) = &fold.ordered {
                    partials[index].fold(self, &fold.coordinates, fold.coordinate_ty, value.clone(), span);
                } else {
                    self.combine_reduction_bucket(&fold, bucket, value.clone(), span);
                }
                self.terminate_open_current(MirTerminatorKind::Goto(join), span);
                self.switch_to(next);
            }
            let Some(key_ty) = radix_hir::reduction_group_keys(group)
                .first()
                .and_then(|key| key.ty)
                .map(|ty| self.unwrap_ranged_int_carrier(ty))
            else {
                return;
            };
            if let (Some(tensor), Some(indices)) =
                (fold.error_tensor.clone(), self.reduction_indices(keys, key_ty, span))
            {
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![tensor, indices, MirOperand::Constant(MirConstant::Int(0))],
                    MirType::semantic(self.types.primitive(Primitive::Void)),
                    span,
                );
            }
            self.terminate_open_current(MirTerminatorKind::Unreachable, span);
            self.switch_to(join);
        } else if let Some(HostFoldPlan::Static(partials)) = &fold.ordered {
            partials[0].fold(self, &fold.coordinates, fold.coordinate_ty, value, span);
        } else if let Some(bucket) = fold.buckets.first() {
            self.combine_reduction_bucket(&fold, bucket, value, span);
        }
    }

    /// Update one bucket using the fold's term, accumulator, and coordinate types.
    ///
    /// Caller supplies an open frontier, a term operand of `fold.term_ty`, and a
    /// bucket whose storage belongs to this fold and function. Extrema retain the
    /// first tie and replace a NaN score with a numeric score. `First` stores the
    /// source element at the first true predicate, while `Count` increments for
    /// true terms. Logical folds do not skip term evaluation. The caller owns
    /// iteration continuation; this helper may add internal branch joins. It does
    /// not validate types or return a status; construction errors stay on the builder.
    pub(in crate::lower) fn combine_reduction_bucket(
        &mut self,
        fold: &ReductionFoldContext,
        bucket: &ReductionBucket,
        value: MirOperand,
        span: Span,
    ) {
        use radix_hir::HirReductionOp as Op;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        if matches!(fold.op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin) {
            let absent = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                span,
            );
            let comparison = if matches!(fold.op, Op::Max | Op::ArgMax) {
                MirBinOp::Gt
            } else {
                MirBinOp::Lt
            };
            let better = self.binary_temp(comparison, value.clone(), MirOperand::Temp(bucket.score), boolean, span);
            let score_nan = self.binary_temp(
                MirBinOp::NotEq,
                MirOperand::Temp(bucket.score),
                MirOperand::Temp(bucket.score),
                boolean,
                span,
            );
            let value_number = self.binary_temp(MirBinOp::Eq, value.clone(), value.clone(), boolean, span);
            let replaces_nan = self.binary_temp(MirBinOp::And, score_nan, value_number, boolean, span);
            let better = self.binary_temp(MirBinOp::Or, better, replaces_nan, boolean, span);
            let take = self.binary_temp(MirBinOp::Or, absent, better, boolean, span);
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: take, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            self.assign(MirPlace::temp(bucket.score), value.clone(), fold.term_ty, span);
            let grouped_arg = fold.group.is_some() && matches!(fold.op, Op::ArgMax | Op::ArgMin);
            let accumulator_value = if grouped_arg {
                fold.coordinates
                    .first()
                    .copied()
                    .map_or(value.clone(), |coordinate| MirOperand::Place(MirPlace::local(coordinate)))
            } else {
                value
            };
            self.assign(MirPlace::temp(bucket.accumulator), accumulator_value, fold.accumulator_ty, span);
            for (winner, coordinate) in bucket.coordinates.iter().zip(&fold.coordinates) {
                let integer = fold.coordinate_ty;
                self.assign(
                    MirPlace::temp(*winner),
                    MirOperand::Place(MirPlace::local(*coordinate)),
                    integer,
                    span,
                );
            }
            self.assign(
                MirPlace::temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(true)),
                boolean,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        if fold.op == Op::First {
            let unseen = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(false)),
                boolean,
                span,
            );
            let take = self.binary_temp(MirBinOp::And, value, unseen, boolean, span);
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: take, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            if let Some(element) = fold.element {
                let element_value = MirOperand::Place(MirPlace::local(element));
                let element_ty = self
                    .storage
                    .locals
                    .iter()
                    .find(|local| local.id == element)
                    .map(|local| local.ty);
                let value = if let Type::Option(inner) = self.types.get(fold.accumulator_ty.semantic_id())
                    && element_ty.is_some_and(|ty| self.types.equals(*inner, ty.semantic_id()))
                {
                    self.assign_temp(
                        MirValueKind::Option(MirOptionOp::Some(element_value)),
                        fold.accumulator_ty,
                        span,
                    )
                } else {
                    element_value
                };
                self.assign(MirPlace::temp(bucket.accumulator), value, fold.accumulator_ty, span);
            }
            self.assign(
                MirPlace::temp(bucket.seen),
                MirOperand::Constant(MirConstant::Bool(true)),
                boolean,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        if fold.op == Op::Count {
            let selected = self.fresh_block(span);
            let join = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: value, then_block: selected, else_block: join },
                span,
            );
            self.switch_to(selected);
            let next = self.new_value(
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Temp(bucket.accumulator),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                fold.accumulator_ty,
                span,
            );
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(bucket.accumulator), value: next },
                span,
            });
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(join);
            return;
        }
        let op = match fold.op {
            Op::Sum => MirBinOp::Add,
            Op::Product => MirBinOp::Mul,
            Op::All => MirBinOp::And,
            Op::Any => MirBinOp::Or,
            Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::Count | Op::First | Op::Param(_) => return,
        };
        let next = self.new_value(
            MirValueKind::Binary { op, lhs: MirOperand::Temp(bucket.accumulator), rhs: value },
            fold.accumulator_ty,
            span,
        );
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Assign { place: MirPlace::temp(bucket.accumulator), value: next },
            span,
        });
    }
}

#[cfg(test)]
#[path = "reduction_test.rs"]
mod reduction_test;

#[cfg(test)]
#[path = "reduction_proof_test.rs"]
mod reduction_proof_test;
