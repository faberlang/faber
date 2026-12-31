//! Host MIR lowering for bounded dependent sums (`∑ t ∈ B { F(t) }`) (`#4426`).
//!
//! Uses bounded streaming in base-then-local compact-ordinal order with explicit
//! prefix-storage budget enforcement ([`DEPENDENT_SUM_PREFIX_BUDGET`]) and checked
//! `i64` prefix addition to detect overflow cleanly. Tagged points are represented
//! as 2-element `MirAggregateKind::Point` values `[base, member]`, retaining the
//! originating base tag for identity, lookup, inverse ordinal recovery, and
//! `.base` / `.member` projection.
//!
//! Device/kernel lowering and dependent products (`∏`, owned by `#4427`) refuse cleanly.

use super::expr::HirExpressionLoweringVisitor;
use super::space::SpaceLoweringDescriptor;
use super::space_dependent::DependentVisitAction;
use super::{
    BreakableContext, FunctionBuilder, HirBlock, HirExpression, HirExpressionKind, LocalBinding, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirConstant, MirError, MirLocalDecl, MirLocalId,
    MirOperand, MirPlace, MirProjection, MirTerminatorKind, MirType, MirValueKind, Primitive, Span, Type, TypeId,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_syntax::SpaceBinderOp;
use radix_types::{
    DEPENDENT_SUM_PREFIX_BUDGET, DependentSpaceSpec, SpaceBinderFiber, SpaceBinderSpec, SpaceDomainSpec, SpaceRef,
};

enum ResolvedSumFiber {
    Constant(SpaceDomainSpec),
    Family {
        spec: DependentSpaceSpec,
        binder_param_def_id: DefId,
    },
}

impl ResolvedSumFiber {
    fn axes(&self) -> Vec<(radix_lexer::Symbol, TypeId)> {
        match self {
            Self::Constant(dom) => dom.axes.iter().map(|a| (a.name, a.ty)).collect(),
            Self::Family { spec, .. } => spec.axes.iter().map(|a| (a.name, a.ty)).collect(),
        }
    }
}

impl FunctionBuilder<'_> {
    /// Return `true` when `expr` has type `Type::Space(def_id)` referring to a
    /// dependent sum (`∑`) binder declaration.
    pub(super) fn is_dependent_sum_expr(&self, expr: &HirExpression) -> bool {
        let Some(ty) = expr.ty else {
            return false;
        };
        if let Type::Space(def_id) = self.normalized_type(ty) {
            self.types
                .space_binder(*def_id)
                .is_some_and(|spec| spec.op == SpaceBinderOp::Sum)
        } else {
            false
        }
    }

    fn resolve_sum_lowering(
        &mut self,
        space_ref: &SpaceRef,
        span: Span,
    ) -> Option<(
        SpaceBinderSpec,
        SpaceDomainSpec,
        SpaceLoweringDescriptor,
        ResolvedSumFiber,
        [TypeId; 2],
    )> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(span, "device dependent sum operation"));
            return None;
        }
        let Some(spec) = self.types.resolve_space_binder_spec(space_ref).cloned() else {
            self.errors
                .push(MirError::not_yet(span, "dependent sum missing binder metadata"));
            return None;
        };
        if spec.op != SpaceBinderOp::Sum {
            self.errors
                .push(MirError::not_yet(span, "dependent product lowering"));
            return None;
        }
        let Some(fields) = self.types.dependent_sum_point_fields(space_ref) else {
            self.errors
                .push(MirError::not_yet(span, "dependent sum point fields missing"));
            return None;
        };
        let base_spec = match self.types.resolve_space_ref_domain_readonly(&spec.domain) {
            Ok(Some(dom)) => dom,
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "dependent sum base requires a concrete domain"));
                return None;
            }
        };
        let base_desc = match SpaceLoweringDescriptor::from_spec(&base_spec, self.types) {
            Ok(desc) => desc,
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(span, "dependent sum base requires a concrete dense layout"));
                return None;
            }
        };
        let base_cap = base_desc.capacity();
        if base_cap > DEPENDENT_SUM_PREFIX_BUDGET as u128 {
            self.errors
                .push(MirError::not_yet(span, "dependent sum prefix budget exceeded"));
            return None;
        }
        let fiber = match spec.body_fiber.as_ref() {
            Some(SpaceBinderFiber::Constant(fiber_ref)) => {
                let dom = match self.types.resolve_space_ref_domain_readonly(fiber_ref) {
                    Ok(Some(dom)) => dom,
                    _ => {
                        self.errors
                            .push(MirError::not_yet(span, "dependent sum fiber requires a concrete domain"));
                        return None;
                    }
                };
                if SpaceLoweringDescriptor::from_spec(&dom, self.types).is_err() {
                    self.errors
                        .push(MirError::not_yet(span, "dependent sum fiber requires a concrete dense layout"));
                    return None;
                }
                self.emit_space_axis_uniqueness_checks(&dom.axes, span)?;
                ResolvedSumFiber::Constant(dom)
            }
            Some(SpaceBinderFiber::ConstantDomain { domain, .. }) => {
                if SpaceLoweringDescriptor::from_spec(domain, self.types).is_err() {
                    self.errors
                        .push(MirError::not_yet(span, "dependent sum fiber requires a concrete dense layout"));
                    return None;
                }
                self.emit_space_axis_uniqueness_checks(&domain.axes, span)?;
                ResolvedSumFiber::Constant(domain.clone())
            }
            Some(SpaceBinderFiber::Family {
                dependent_domain: Some(dep_spec),
                binder_param_def_id: Some(binder_param_def_id),
                ..
            }) => ResolvedSumFiber::Family { spec: dep_spec.clone(), binder_param_def_id: *binder_param_def_id },
            Some(SpaceBinderFiber::Nested) => {
                self.errors
                    .push(MirError::not_yet(span, "nested dependent sum binder"));
                return None;
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "dependent sum fiber missing normalized domain"));
                return None;
            }
        };
        self.emit_space_axis_uniqueness_checks(&base_spec.axes, span)?;
        Some((spec, base_spec, base_desc, fiber, fields))
    }

    /// Lower `S.length()` for a dependent sum `∑ t ∈ B { F(t) }`.
    pub(super) fn lower_dependent_sum_length(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        let space_ref = SpaceRef::Named(def_id);
        let (_, _, _, _, _) = self.resolve_sum_lowering(&space_ref, expr.span)?;
        let mut scratch = self.types.clone();
        let count = match radix_types::space_mapping::numeric_count(&space_ref, &mut scratch) {
            Ok(count) => count,
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "dependent sum count is unavailable within budget"));
                return None;
            }
        };
        let ty = self.expr_ty(expr)?;
        Some(self.lower_space_count_constant(&count, ty, expr.span))
    }

    /// Lower `for from S let p { ... }` for a dependent sum `∑ t ∈ B { F(t) }`
    /// in base-then-local compact-ordinal order.
    pub(super) fn lower_dependent_sum_itera(
        &mut self,
        coordinates: &[(DefId, radix_lexer::Symbol)],
        binding: DefId,
        name: radix_lexer::Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
    ) -> Option<()> {
        if !coordinates.is_empty() {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum coordinate binders"));
            return None;
        }
        let Type::Space(def_id) = self.normalized_type(iter.ty?).clone() else {
            return None;
        };
        let space_ref = SpaceRef::Named(def_id);
        let (_, base_spec, base_desc, fiber, [base_ty_id, member_ty_id]) =
            self.resolve_sum_lowering(&space_ref, expr.span)?;
        let base_ty = MirType::semantic(base_ty_id);
        let member_ty = MirType::semantic(member_ty_id);
        let point_ty = match &expr.kind {
            HirExpressionKind::For { binding_ty: Some(ty), .. } => MirType::semantic(*ty),
            _ => {
                self.errors
                    .push(MirError::missing_type(expr.span, "dependent sum iteration point binder"));
                return None;
            }
        };
        let (guard_prelude_len, guard, filter) = super::control::loop_guards(expr);
        let point_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: point_local,
            name: Some(name),
            ty: point_ty,
            mutable: true,
            span: expr.span,
        });
        let prev_binding = self
            .bindings
            .insert(binding, LocalBinding { local: point_local, ty: point_ty });

        let after = self.fresh_block(expr.span);
        let ok = self.emit_sum_base_loop(
            &base_spec,
            &base_desc,
            base_ty,
            after,
            expr.span,
            |builder, base_local, _base_ord_local, base_skip| {
                let action = DependentVisitAction::SumLoop {
                    base_local,
                    member_ty,
                    point_ty,
                    point_local,
                    body,
                    guard_prelude_len,
                    guard,
                    filter,
                    loop_expr_id: expr.id,
                    target_id,
                };
                builder.emit_sum_fiber_visit(&fiber, base_local, base_ty, &action, after, expr.span)?;
                builder.terminate_open_current(MirTerminatorKind::Goto(base_skip), expr.span);
                Some(())
            },
        );
        if let Some(prev) = prev_binding {
            self.bindings.insert(binding, prev);
        } else {
            self.bindings.remove(&binding);
        }
        ok?;
        self.terminate_open_current(MirTerminatorKind::Goto(after), expr.span);
        self.switch_to(after);
        Some(())
    }

    /// Lower `S[index]` for a dependent sum `∑ t ∈ B { F(t) }`.
    /// Traps on negative or past-end ordinals and on prefix overflow.
    pub(super) fn lower_dependent_sum_lookup(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::Space(def_id) = self.normalized_type(object.ty?).clone() else {
            return None;
        };
        let space_ref = SpaceRef::Named(def_id);
        let (_, base_spec, base_desc, fiber, [base_ty_id, member_ty_id]) =
            self.resolve_sum_lowering(&space_ref, expr.span)?;
        let base_ty = MirType::semantic(base_ty_id);
        let member_ty = MirType::semantic(member_ty_id);
        let point_ty = self.expr_ty(expr)?;
        let index_ty = self.expr_ty(index)?;
        let index_val = self.lower_expr_value(index)?;
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let idx_i64 = self.convert_space_operand(index_val, index_ty.semantic_id(), int_ty, expr.span)?;
        let remaining_local = self.alloc_point_coord_local(int_ty, idx_i64, expr.span);
        let running_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
        let result_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: result_local,
            name: None,
            ty: point_ty,
            mutable: true,
            span: expr.span,
        });

        let mut trap_block = None;
        let nonneg = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(remaining_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            expr.span,
        );
        self.emit_branch_or_trap(nonneg, &mut trap_block, expr.span);

        let not_found = self.fresh_block(expr.span);
        let found = self.fresh_block(expr.span);
        self.emit_sum_base_loop(
            &base_spec,
            &base_desc,
            base_ty,
            not_found,
            expr.span,
            |builder, base_local, _base_ord_local, base_skip| {
                let action = DependentVisitAction::SumLookup {
                    base_local,
                    member_ty,
                    remaining_local,
                    running_local,
                    result_local,
                    point_ty,
                    found_block: found,
                };
                builder.emit_sum_fiber_visit(&fiber, base_local, base_ty, &action, not_found, expr.span)?;
                builder.terminate_open_current(MirTerminatorKind::Goto(base_skip), expr.span);
                Some(())
            },
        )?;
        self.terminate_open_current(MirTerminatorKind::Goto(not_found), expr.span);
        self.switch_to(not_found);
        self.emit_space_trap(self.context.diagnostics.point_membership_failed, expr.span);
        self.terminate_current(MirTerminatorKind::Unreachable, expr.span);
        if let Some(trap) = trap_block {
            self.switch_to(trap);
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, expr.span);
            self.terminate_current(MirTerminatorKind::Unreachable, expr.span);
        }
        self.switch_to(found);
        Some(MirOperand::Place(MirPlace::local(result_local)))
    }

    /// Lower `S.ordinal(p)` or `p.ordinal()` for a dependent sum `∑ t ∈ B { F(t) }`.
    /// Validates base membership and base/member pairing, trapping on invalid pairs,
    /// empty fibers, or prefix overflow.
    pub(super) fn lower_dependent_sum_ordinal(
        &mut self,
        space_ref: &SpaceRef,
        point_expr: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (_, base_spec, base_desc, fiber, [base_ty_id, member_ty_id]) =
            self.resolve_sum_lowering(space_ref, expr.span)?;
        let base_ty = MirType::semantic(base_ty_id);
        let member_ty = MirType::semantic(member_ty_id);
        let point_ty = self.expr_ty(point_expr)?;
        let point_val = self.lower_expr_value(point_expr)?;
        let point_place = match point_val {
            MirOperand::Place(place) => place,
            other => self.assign_temp_place(MirValueKind::Operand(other), point_ty, point_expr.span),
        };
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let result_ty = self.expr_ty(expr)?;

        let mut base_field = point_place.clone();
        base_field
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let base_target_local = self.alloc_point_coord_local(base_ty, MirOperand::Place(base_field), expr.span);

        let mut member_field = point_place;
        member_field
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let member_target_local = self.alloc_point_coord_local(member_ty, MirOperand::Place(member_field), expr.span);

        if base_desc.is_empty() {
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, expr.span);
            let dummy = self.alloc_point_coord_local(result_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
            return Some(MirOperand::Place(MirPlace::local(dummy)));
        }

        // Validate base tag membership in B and recover its compact base ordinal.
        self.emit_space_membership_check_with_trap(&base_spec, &MirPlace::local(base_target_local), expr.span, 0)?;
        let target_base_ord = self.lower_space_point_query_operand(
            &base_desc,
            MirOperand::Place(MirPlace::local(base_target_local)),
            base_ty,
            int_ty,
            expr.span,
            false,
        )?;
        let target_base_ord_local = self.alloc_point_coord_local(int_ty, target_base_ord, expr.span);

        let offset_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
        let local_ord_local =
            self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
        let result_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), expr.span);
        let fiber_axes = fiber.axes();

        let not_found = self.fresh_block(expr.span);
        let found = self.fresh_block(expr.span);
        self.emit_sum_base_loop(
            &base_spec,
            &base_desc,
            base_ty,
            not_found,
            expr.span,
            |builder, base_local, base_ord_local, base_skip| {
                let is_target = builder.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(base_ord_local)),
                    MirOperand::Place(MirPlace::local(target_base_ord_local)),
                    bool_ty,
                    expr.span,
                );
                let match_blk = builder.fresh_block(expr.span);
                let count_blk = builder.fresh_block(expr.span);
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition: is_target, then_block: match_blk, else_block: count_blk },
                    expr.span,
                );

                // Matched base fiber: verify member belongs to F(base) and recover local ordinal.
                builder.switch_to(match_blk);
                builder.assign(
                    MirPlace::local(local_ord_local),
                    MirOperand::Constant(MirConstant::Int(0)),
                    int_ty,
                    expr.span,
                );
                let find_action = DependentVisitAction::SumOrdinalFind {
                    member_place: MirPlace::local(member_target_local),
                    fiber_axes: fiber_axes.clone(),
                    offset_local,
                    local_ord_local,
                    result_local,
                    found_block: found,
                };
                builder.emit_sum_fiber_visit(&fiber, base_local, base_ty, &find_action, not_found, expr.span)?;
                builder.terminate_open_current(MirTerminatorKind::Goto(not_found), expr.span);

                // Preceding base fiber: add its admitted member count to the running prefix offset.
                builder.switch_to(count_blk);
                let count_action = DependentVisitAction::SumOrdinalCount { offset_local };
                builder.emit_sum_fiber_visit(&fiber, base_local, base_ty, &count_action, not_found, expr.span)?;
                builder.terminate_open_current(MirTerminatorKind::Goto(base_skip), expr.span);
                Some(())
            },
        )?;
        self.terminate_open_current(MirTerminatorKind::Goto(not_found), expr.span);
        self.switch_to(not_found);
        self.emit_space_trap(self.context.diagnostics.point_membership_failed, expr.span);
        self.terminate_current(MirTerminatorKind::Unreachable, expr.span);
        self.switch_to(found);
        self.convert_space_operand(
            MirOperand::Place(MirPlace::local(result_local)),
            int_ty.semantic_id(),
            result_ty,
            expr.span,
        )
    }

    /// Lower `.base` or `.member` projection on a tagged dependent sum point.
    pub(super) fn lower_dependent_sum_field_read(
        &mut self,
        object: &HirExpression,
        name: radix_lexer::Symbol,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let obj_ty = object.ty?;
        let Type::Point(space_ref) = self.normalized_type(obj_ty).clone() else {
            return None;
        };
        let Some(spec) = self.types.resolve_space_binder_spec(&space_ref).cloned() else {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum projection"));
            return None;
        };
        if spec.op != SpaceBinderOp::Sum {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum projection"));
            return None;
        }
        let field_name = self.resolve_method_name(name)?.to_owned();
        let slot_index = match field_name.as_str() {
            "base" => 0i64,
            "member" => 1i64,
            _ => {
                self.errors
                    .push(MirError::not_yet(expr.span, "dependent sum projection"));
                return None;
            }
        };
        let mut place = if matches!(object.kind, HirExpressionKind::Index(..)) {
            let ty = self.expr_ty(object)?;
            let value = self.lower_expr_value(object)?;
            self.assign_temp_place(MirValueKind::Operand(value), ty, object.span)
        } else {
            self.lower_projectable_place(object)?
        };
        place
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(slot_index))));
        if slot_index == 0 {
            return Some(MirOperand::Place(place));
        }
        let result_ty = self.expr_ty(expr)?;
        let Some(member_space) = spec.sum_point_member_space() else {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum projection"));
            return None;
        };
        let Some([_, member_storage_ty]) = self.types.dependent_sum_point_fields(&space_ref) else {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum point fields missing"));
            return None;
        };
        if self
            .types
            .equals(member_storage_ty, result_ty.semantic_id())
        {
            return Some(MirOperand::Place(place));
        }
        // Re-wrap fiber coordinates under the witness-carrying `point<Apply(F, p)>` type
        // so MIR validation retains the exact base witness relation without unsafe casts.
        let Some(axes) = self.types.space_ref_axes(member_space) else {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum member axis metadata missing"));
            return None;
        };
        let items = axes
            .into_iter()
            .map(|(axis_name, _)| {
                let mut coord = place.clone();
                coord.projections.push(MirProjection::Field(axis_name));
                MirAggregateItem::Operand(MirOperand::Place(coord))
            })
            .collect();
        Some(self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(items),
            result_ty,
            expr.span,
        ))
    }

    /// Lower `.base` or `.member` as a raw projectable place (for chained reads like
    /// `p.base.id` and `p.member.slot` without copying).
    pub(super) fn lower_dependent_sum_field_place(
        &mut self,
        object: &HirExpression,
        name: radix_lexer::Symbol,
        expr: &HirExpression,
    ) -> Option<MirPlace> {
        let obj_ty = object.ty?;
        let Type::Point(space_ref) = self.normalized_type(obj_ty).clone() else {
            return None;
        };
        let spec = self.types.resolve_space_binder_spec(&space_ref)?;
        if spec.op != SpaceBinderOp::Sum {
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum projection"));
            return None;
        }
        let field_name = self.resolve_method_name(name)?.to_owned();
        let slot_index = match field_name.as_str() {
            "base" => 0i64,
            "member" => 1i64,
            _ => {
                self.errors
                    .push(MirError::not_yet(expr.span, "dependent sum projection"));
                return None;
            }
        };
        let mut place = self.lower_projectable_place(object)?;
        place
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(slot_index))));
        Some(place)
    }

    fn emit_sum_base_loop<F>(
        &mut self,
        base_spec: &SpaceDomainSpec,
        base_desc: &SpaceLoweringDescriptor,
        base_ty: MirType,
        _outer_after: MirBlockId,
        span: Span,
        mut on_admitted: F,
    ) -> Option<()>
    where
        F: FnMut(&mut Self, MirLocalId, MirLocalId, MirBlockId) -> Option<()>,
    {
        if base_desc.is_empty() || base_desc.is_constantly_false {
            return Some(());
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let base_cap = i64::try_from(base_desc.capacity()).ok()?;
        let dense_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        let base_ord_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        let cond_blk = self.fresh_block(span);
        let decode_blk = self.fresh_block(span);
        let skip_blk = self.fresh_block(span);
        let exit_blk = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(cond_blk), span);
        self.switch_to(cond_blk);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(dense_local)),
            MirOperand::Constant(MirConstant::Int(base_cap)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode_blk, else_block: exit_blk },
            span,
        );
        self.switch_to(decode_blk);
        let mut axis_places = Vec::with_capacity(base_desc.rank());
        for (axis_idx, axis) in base_spec.axes.iter().enumerate() {
            let stride = i64::try_from(base_desc.dense_strides()[axis_idx]).ok()?;
            let extent = i64::try_from(base_desc.extents()[axis_idx]).ok()?;
            let mut pos = MirOperand::Place(MirPlace::local(dense_local));
            if stride != 1 {
                pos =
                    self.binary_temp(MirBinOp::Div, pos, MirOperand::Constant(MirConstant::Int(stride)), int_ty, span);
            }
            if axis_idx != 0 {
                pos =
                    self.binary_temp(MirBinOp::Mod, pos, MirOperand::Constant(MirConstant::Int(extent)), int_ty, span);
            }
            let val = self.lower_space_axis_nested_at(axis, pos, extent, span)?;
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), val, span);
            axis_places.push(MirPlace::local(local));
        }
        if !base_desc.is_unconstrained {
            let member = self.lower_space_predicate_bool(&base_spec.predicate, base_spec, &axis_places, span)?;
            let admitted = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: skip_blk },
                span,
            );
            self.switch_to(admitted);
        }
        let fields = axis_places
            .into_iter()
            .map(|p| MirAggregateItem::Operand(MirOperand::Place(p)))
            .collect();
        let base_pt = self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), base_ty, span);
        let base_local = self.alloc_point_coord_local(base_ty, base_pt, span);
        let base_step_done = self.fresh_block(span);
        on_admitted(self, base_local, base_ord_local, base_step_done)?;
        self.terminate_open_current(MirTerminatorKind::Goto(base_step_done), span);
        self.switch_to(base_step_done);
        let next_ord = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(base_ord_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(base_ord_local), next_ord, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(skip_blk), span);
        self.switch_to(skip_blk);
        let next_dense = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(dense_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(dense_local), next_dense, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_blk), span);
        self.switch_to(exit_blk);
        Some(())
    }

    fn emit_sum_fiber_visit(
        &mut self,
        fiber: &ResolvedSumFiber,
        base_local: MirLocalId,
        base_ty: MirType,
        action: &DependentVisitAction<'_>,
        outer_after: MirBlockId,
        span: Span,
    ) -> Option<()> {
        match fiber {
            ResolvedSumFiber::Family { spec, binder_param_def_id } => {
                let mut env = FxHashMap::default();
                env.insert(*binder_param_def_id, (base_local, base_ty.semantic_id()));
                let mut pre_eval = self.pre_evaluate_non_ragged_values_axes(spec, &env, span)?;
                let mut axis_locals = vec![None; spec.axes.len()];
                self.lower_dependent_axis_level(
                    spec,
                    0,
                    &mut env,
                    &mut pre_eval,
                    &mut axis_locals,
                    action,
                    outer_after,
                    span,
                )
            }
            ResolvedSumFiber::Constant(dom) => self.emit_constant_sum_fiber_visit(dom, action, outer_after, span),
        }
    }

    fn emit_constant_sum_fiber_visit(
        &mut self,
        dom: &SpaceDomainSpec,
        action: &DependentVisitAction<'_>,
        outer_after: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let Ok(desc) = SpaceLoweringDescriptor::from_spec(dom, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "dependent sum fiber requires a concrete dense layout"));
            return None;
        };
        if desc.is_empty() || desc.is_constantly_false {
            return Some(());
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let cap = i64::try_from(desc.capacity()).ok()?;
        let dense_local = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        let cond_blk = self.fresh_block(span);
        let decode_blk = self.fresh_block(span);
        let skip_blk = self.fresh_block(span);
        let exit_blk = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond_blk), span);
        self.switch_to(cond_blk);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(dense_local)),
            MirOperand::Constant(MirConstant::Int(cap)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode_blk, else_block: exit_blk },
            span,
        );
        self.switch_to(decode_blk);
        let mut axis_locals = Vec::with_capacity(desc.rank());
        let mut axis_places = Vec::with_capacity(desc.rank());
        for (axis_idx, axis) in dom.axes.iter().enumerate() {
            let stride = i64::try_from(desc.dense_strides()[axis_idx]).ok()?;
            let extent = i64::try_from(desc.extents()[axis_idx]).ok()?;
            let mut pos = MirOperand::Place(MirPlace::local(dense_local));
            if stride != 1 {
                pos =
                    self.binary_temp(MirBinOp::Div, pos, MirOperand::Constant(MirConstant::Int(stride)), int_ty, span);
            }
            if axis_idx != 0 {
                pos =
                    self.binary_temp(MirBinOp::Mod, pos, MirOperand::Constant(MirConstant::Int(extent)), int_ty, span);
            }
            let val = self.lower_space_axis_nested_at(axis, pos, extent, span)?;
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), val, span);
            axis_locals.push(Some(local));
            axis_places.push(MirPlace::local(local));
        }
        if !desc.is_unconstrained {
            let member = self.lower_space_predicate_bool(&dom.predicate, dom, &axis_places, span)?;
            let admitted = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: skip_blk },
                span,
            );
            self.switch_to(admitted);
        }
        match action {
            DependentVisitAction::SumLoop {
                base_local,
                member_ty,
                point_ty,
                point_local,
                body,
                guard_prelude_len,
                guard,
                filter,
                loop_expr_id,
                target_id,
            } => {
                let fields = axis_places
                    .into_iter()
                    .map(|p| MirAggregateItem::Operand(MirOperand::Place(p)))
                    .collect();
                let member_val =
                    self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), *member_ty, span);
                let sum_val = self.construct_temp(
                    MirAggregateKind::Point,
                    MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(*base_local))),
                        MirAggregateItem::Operand(member_val),
                    ]),
                    *point_ty,
                    span,
                );
                self.assign(MirPlace::local(*point_local), sum_val, *point_ty, span);
                self.scopes.breakables.push(BreakableContext {
                    lane_exit: None,
                    perge_target: Some(skip_blk),
                    rumpe_target: outer_after,
                    rumpe_used: false,
                    resource_depth: self.scopes.resource_scopes.len(),
                    hir_id: Some(*loop_expr_id),
                    target_id: *target_id,
                });
                let res = self.lower_guarded_loop_body(body, *guard_prelude_len, *guard, *filter);
                self.scopes.breakables.pop();
                res?;
                self.terminate_open_current(MirTerminatorKind::Goto(skip_blk), span);
            }
            DependentVisitAction::SumLookup {
                base_local,
                member_ty,
                remaining_local,
                running_local,
                result_local,
                point_ty,
                found_block,
            } => {
                let fields = axis_places
                    .into_iter()
                    .map(|p| MirAggregateItem::Operand(MirOperand::Place(p)))
                    .collect();
                self.emit_sum_lookup_step(
                    *base_local,
                    fields,
                    *member_ty,
                    *remaining_local,
                    *running_local,
                    *result_local,
                    *point_ty,
                    *found_block,
                    skip_blk,
                    span,
                )?;
            }
            DependentVisitAction::SumOrdinalCount { offset_local } => {
                self.emit_sum_checked_inc_or_trap(*offset_local, span);
                self.terminate_current(MirTerminatorKind::Goto(skip_blk), span);
            }
            DependentVisitAction::SumOrdinalFind {
                member_place,
                fiber_axes,
                offset_local,
                local_ord_local,
                result_local,
                found_block,
            } => {
                self.emit_sum_ordinal_find_step(
                    &axis_locals,
                    member_place,
                    fiber_axes,
                    *offset_local,
                    *local_ord_local,
                    *result_local,
                    *found_block,
                    skip_blk,
                    span,
                )?;
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "unsupported dependent sum visit action"));
                return None;
            }
        }
        self.switch_to(skip_blk);
        let next_dense = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(dense_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(dense_local), next_dense, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(cond_blk), span);
        self.switch_to(exit_blk);
        Some(())
    }

    pub(super) fn emit_sum_checked_inc_or_trap(&mut self, counter_local: MirLocalId, span: Span) {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let ok = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(counter_local)),
            MirOperand::Constant(MirConstant::Int(i64::MAX)),
            bool_ty,
            span,
        );
        let mut trap_block = None;
        self.emit_branch_or_trap(ok, &mut trap_block, span);
        if let Some(trap) = trap_block {
            let resume = self.storage.frontier.current();
            self.switch_to(trap);
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            if let Some(r) = resume {
                self.switch_to(r);
            }
        }
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(counter_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(counter_local), next, int_ty, span);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sum_lookup_step(
        &mut self,
        base_local: MirLocalId,
        member_fields: Vec<MirAggregateItem>,
        member_ty: MirType,
        remaining_local: MirLocalId,
        running_local: MirLocalId,
        result_local: MirLocalId,
        point_ty: MirType,
        found_block: MirBlockId,
        skip_block: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_zero = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(remaining_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        let hit = self.fresh_block(span);
        let dec = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_zero, then_block: hit, else_block: dec },
            span,
        );
        self.switch_to(hit);
        let member_val = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(member_fields),
            member_ty,
            span,
        );
        let sum_val = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(base_local))),
                MirAggregateItem::Operand(member_val),
            ]),
            point_ty,
            span,
        );
        self.assign(MirPlace::local(result_local), sum_val, point_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(found_block), span);
        self.switch_to(dec);
        self.emit_sum_checked_inc_or_trap(running_local, span);
        let next = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(remaining_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(remaining_local), next, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(skip_block), span);
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_sum_ordinal_find_step(
        &mut self,
        axis_locals: &[Option<MirLocalId>],
        member_place: &MirPlace,
        fiber_axes: &[(radix_lexer::Symbol, TypeId)],
        offset_local: MirLocalId,
        local_ord_local: MirLocalId,
        result_local: MirLocalId,
        found_block: MirBlockId,
        skip_block: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let inc_blk = self.fresh_block(span);
        for (idx, (axis_name, axis_ty)) in fiber_axes.iter().enumerate() {
            let cand_local = axis_locals.get(idx).copied().flatten()?;
            let mut target_coord = member_place.clone();
            target_coord
                .projections
                .push(MirProjection::Field(*axis_name));
            let eq = self.emit_sum_coord_eq(
                MirOperand::Place(MirPlace::local(cand_local)),
                MirOperand::Place(target_coord),
                *axis_ty,
                span,
            )?;
            let next_check = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: eq, then_block: next_check, else_block: inc_blk },
                span,
            );
            self.switch_to(next_check);
        }
        // All coordinates matched: compute offset + local_ord with checked i64 overflow.
        let room = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Constant(MirConstant::Int(i64::MAX)),
            MirOperand::Place(MirPlace::local(offset_local)),
            int_ty,
            span,
        );
        let fits = self.binary_temp(
            MirBinOp::LtEq,
            MirOperand::Place(MirPlace::local(local_ord_local)),
            room,
            bool_ty,
            span,
        );
        let mut trap_block = None;
        self.emit_branch_or_trap(fits, &mut trap_block, span);
        if let Some(trap) = trap_block {
            let resume = self.storage.frontier.current();
            self.switch_to(trap);
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            if let Some(r) = resume {
                self.switch_to(r);
            }
        }
        let total = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(offset_local)),
            MirOperand::Place(MirPlace::local(local_ord_local)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(result_local), total, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(found_block), span);

        self.switch_to(inc_blk);
        self.emit_sum_checked_inc_or_trap(local_ord_local, span);
        self.terminate_current(MirTerminatorKind::Goto(skip_block), span);
        Some(())
    }

    fn emit_sum_coord_eq(&mut self, lhs: MirOperand, rhs: MirOperand, ty: TypeId, span: Span) -> Option<MirOperand> {
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        if let Type::Point(space_ref) = self.normalized_type(ty).clone() {
            let Some(axes) = self.types.space_ref_axes(&space_ref) else {
                self.errors
                    .push(MirError::not_yet(span, "dependent sum nested point equality"));
                return None;
            };
            let mir_ty = MirType::semantic(ty);
            let lhs_place = self.assign_temp_place(super::MirValueKind::Operand(lhs), mir_ty, span);
            let rhs_place = self.assign_temp_place(super::MirValueKind::Operand(rhs), mir_ty, span);
            let out = self.alloc_point_coord_local(bool_ty, MirOperand::Constant(MirConstant::Bool(true)), span);
            let fail = self.fresh_block(span);
            let done = self.fresh_block(span);
            for (axis_name, axis_ty) in axes {
                let mut lp = lhs_place.clone();
                lp.projections.push(MirProjection::Field(axis_name));
                let mut rp = rhs_place.clone();
                rp.projections.push(MirProjection::Field(axis_name));
                let eq = self.emit_sum_coord_eq(MirOperand::Place(lp), MirOperand::Place(rp), axis_ty, span)?;
                let cont = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: eq, then_block: cont, else_block: fail },
                    span,
                );
                self.switch_to(cont);
            }
            self.terminate_current(MirTerminatorKind::Goto(done), span);
            self.switch_to(fail);
            self.assign(
                MirPlace::local(out),
                MirOperand::Constant(MirConstant::Bool(false)),
                bool_ty,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done), span);
            self.switch_to(done);
            return Some(MirOperand::Place(MirPlace::local(out)));
        }
        Some(self.binary_temp(MirBinOp::Eq, lhs, rhs, bool_ty, span))
    }
}

#[cfg(test)]
#[path = "space_sum_test.rs"]
mod tests;
