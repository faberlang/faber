//! Host traversal of a concrete rectangular space without a product allocation.

use super::*;
use crate::lower::aggregate::NamedAggregateKind;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_types::space::MAX_NESTED_SPACE_DEPTH;
use radix_types::{SpaceAxisDomain, SpaceAxisValue, SpaceRef};

#[derive(Clone, Copy)]
enum AxisDecodeMode {
    /// Reject nested point axes (keeps device lanes declining).
    FlatOnly,
    /// Decode nested point axes as compact inner member lookups up to `MAX_NESTED_SPACE_DEPTH`.
    AllowNested { depth: usize },
}

pub(in crate::lower) struct SpaceMapOutput {
    values: MirOperand,
    valid: MirOperand,
    element: MirType,
}

/// Match the compiler-generated destructuring prelude (`let <axis> = <binding>.<field>`).
/// Returns `(local_def, local_name, local_ty, axis_index, span)` when every prelude
/// statement is a plain axis projection of `binding`.
fn destructured_point_prelude(
    body: &HirBlock,
    guard_prelude_len: usize,
    binding: DefId,
    domain: &radix_types::SpaceDomainSpec,
    require_exact_axis_ty: bool,
) -> Option<Vec<(DefId, Symbol, TypeId, usize, Span)>> {
    let prelude = body.statements.get(..guard_prelude_len)?;
    let mut entries = Vec::with_capacity(prelude.len());
    for statement in prelude {
        let HirStatementKind::Local(local) = &statement.kind else {
            return None;
        };
        let Some(HirExpression { kind: HirExpressionKind::Field(subject, field), .. }) = &local.init else {
            return None;
        };
        if !matches!(subject.kind, HirExpressionKind::Path(id) if id == binding) {
            return None;
        }
        let axis = domain.axes.iter().position(|axis| axis.name == *field)?;
        let ty = local.ty?;
        if require_exact_axis_ty && ty != domain.axes[axis].ty {
            return None;
        }
        entries.push((local.def_id, local.name, ty, axis, statement.span));
    }
    Some(entries)
}

/// Check whether a space-loop body and its guards only read individual axes or
/// zero-argument domain methods of `binding` without needing the whole `Point`.
fn point_binder_is_scalar(
    remainder: &HirBlock,
    guard: Option<&radix_hir::HirLoopGuard>,
    filter: Option<&HirExpression>,
    binding: DefId,
    domain: &radix_types::SpaceDomainSpec,
) -> bool {
    struct PointUse<'a> {
        binding: DefId,
        domain: &'a radix_types::SpaceDomainSpec,
        in_closure: bool,
        found: bool,
    }
    impl PointUse<'_> {
        fn is_binding(&self, expr: &HirExpression) -> bool {
            matches!(expr.kind, HirExpressionKind::Path(id) if id == self.binding)
        }

        fn is_axis_field(&self, expr: &HirExpression) -> bool {
            !self.in_closure
                && matches!(
                    &expr.kind,
                    HirExpressionKind::Field(subject, field)
                        if self.is_binding(subject)
                            && self.domain.axes.iter().any(|axis| axis.name == *field)
                )
        }
    }
    impl radix_hir::visit::HirVisitor for PointUse<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            match &expr.kind {
                HirExpressionKind::Closure(..) => {
                    let previous = self.in_closure;
                    self.in_closure = true;
                    radix_hir::visit::walk_expr(self, expr);
                    self.in_closure = previous;
                    return;
                }
                HirExpressionKind::Assign(target, value) | HirExpressionKind::CopyInto { target, value } => {
                    if self.is_axis_field(target) {
                        self.found = true;
                        return;
                    }
                    self.visit_expr(target);
                    self.visit_expr(value);
                    return;
                }
                HirExpressionKind::ConversionAssign { target, source, recovery, .. } => {
                    if self.is_axis_field(target) {
                        self.found = true;
                        return;
                    }
                    self.visit_expr(target);
                    self.visit_expr(source);
                    if let Some(recovery) = recovery {
                        self.visit_expr(recovery);
                    }
                    return;
                }
                HirExpressionKind::Ref(_, inner) if self.is_axis_field(inner) => {
                    self.found = true;
                    return;
                }
                HirExpressionKind::Field(_, _) if self.is_axis_field(expr) => {
                    return;
                }
                HirExpressionKind::MethodCall(subject, method, _, args, _)
                    if !self.in_closure
                        && args.is_empty()
                        && self.is_binding(subject)
                        && self.domain.method(*method).is_some() =>
                {
                    return;
                }
                HirExpressionKind::Path(id) if *id == self.binding => {
                    self.found = true;
                    return;
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    use radix_hir::visit::HirVisitor as _;
    let mut point_use = PointUse { binding, domain, in_closure: false, found: false };
    point_use.visit_block(remainder);
    if let Some(guard) = guard {
        point_use.visit_expr(&guard.cond);
    }
    if let Some(filter) = filter {
        point_use.visit_expr(filter);
    }
    !point_use.found
}

impl FunctionBuilder<'_> {
    pub(in crate::lower) fn mapping_traversal_count(&mut self, space: DefId, span: Span) -> Option<i64> {
        if self
            .types
            .space_binder(space)
            .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
        {
            let layout = self.section_layout_checked(&radix_types::SpaceRef::Named(space), span)?;
            return match layout
                .total_count
                .as_ref()
                .and_then(radix_types::space_count::SpaceCount::to_u128)
                .and_then(|count| i64::try_from(count).ok())
            {
                Some(count) => Some(count),
                None => {
                    self.errors
                        .push(MirError::not_yet(span, "section cardinality exceeds host u64 limit"));
                    None
                }
            };
        }
        let mut types = self.types.clone();
        let count = radix_types::space_mapping::numeric_count(&radix_types::SpaceRef::Named(space), &mut types);
        match count
            .ok()
            .and_then(|count| count.to_u128())
            .and_then(|count| i64::try_from(count).ok())
        {
            Some(count) => Some(count),
            None => {
                self.errors.push(MirError::not_yet(
                    span,
                    "mapping traversal requires an exact count within the host index limit",
                ));
                None
            }
        }
    }

    fn lower_mapping_itera(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        space: DefId,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
        map_output: Option<&SpaceMapOutput>,
    ) -> Option<()> {
        let (prelude_len, guard, filter) = loop_guards(expr);
        if self.is_device_lowering() || !coordinates.is_empty() || prelude_len != 0 || map_output.is_some() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "mapping traversal requires a whole-point host binder",
            ));
            return None;
        }
        let count = self.mapping_traversal_count(space, expr.span)?;
        if count == 0 {
            return Some(());
        }
        let HirExpressionKind::For { binding_ty: Some(point), .. } = &expr.kind else {
            self.errors
                .push(MirError::missing_type(expr.span, "mapping iteration point binder"));
            return None;
        };
        let point = MirType::semantic(*point);
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: integer, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            MirOperand::Constant(MirConstant::Int(0)),
            integer,
            expr.span,
        );
        let local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: local,
            name: Some(name),
            ty: point,
            mutable: true,
            span: expr.span,
        });
        self.bindings
            .insert(binding, LocalBinding { local, ty: point });
        let condition = self.fresh_block(expr.span);
        let visit = self.fresh_block(expr.span);
        let increment = self.fresh_block(expr.span);
        let after = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        self.switch_to(condition);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(count)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: visit, else_block: after },
            expr.span,
        );
        self.switch_to(visit);
        let ordinal = self.convert_space_operand(
            MirOperand::Place(MirPlace::local(index)),
            integer.semantic_id(),
            inf,
            expr.span,
        )?;
        let value = self.mapping_construct(ordinal, point, expr.span);
        self.assign(MirPlace::local(local), value, point, expr.span);
        self.scopes.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target: Some(increment),
            rumpe_target: after,
            rumpe_used: false,
            resource_depth: self.scopes.resource_scopes.len(),
            hir_id: Some(expr.id),
            target_id,
        });
        let result = self.lower_guarded_loop_body(body, 0, guard, filter);
        self.scopes.breakables.pop();
        result?;
        self.terminate_open_current(MirTerminatorKind::Goto(increment), expr.span);
        self.switch_to(increment);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            MirOperand::Constant(MirConstant::Int(1)),
            integer,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, integer, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        self.switch_to(after);
        Some(())
    }

    pub(in crate::lower) fn lower_space_cardinality(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device space cardinality scan"));
            return None;
        }
        let capacity = match i64::try_from(descriptor.capacity()) {
            Ok(value) => value,
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "space cardinality exceeds host index range"));
                return None;
            }
        };
        if capacity == 0 {
            return Some(MirOperand::Constant(MirConstant::Int(0)));
        }
        self.lower_space_count_before(descriptor, MirOperand::Constant(MirConstant::Int(capacity)), expr.span)
    }

    fn space_prefers_unsigned_index(&self, descriptor: &SpaceLoweringDescriptor) -> bool {
        let unsigned = self.types.primitive(Primitive::Unsigned);
        let mut unsigned_axes = 0usize;
        let mut signed_axes = 0usize;
        for (axis, &extent) in descriptor.spec.axes.iter().zip(descriptor.extents()) {
            match &axis.domain {
                SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                    if self.types.equals(axis.ty, unsigned)
                        && let Some(offset) = i128::from(*step).checked_mul(i128::from(extent.saturating_sub(1)))
                        && let Some(last) = start.checked_add(offset)
                        && u64::try_from(*start).is_ok()
                        && u64::try_from(last).is_ok()
                    {
                        unsigned_axes += 1;
                    } else {
                        signed_axes += 1;
                    }
                }
                _ => signed_axes += 1,
            }
        }
        unsigned_axes > signed_axes
    }

    fn space_index_constant(unsigned: bool, value: i64) -> Option<MirOperand> {
        if unsigned {
            Some(MirOperand::Constant(MirConstant::UInt(u64::try_from(value).ok()?)))
        } else {
            Some(MirOperand::Constant(MirConstant::Int(value)))
        }
    }

    pub(in crate::lower) fn lower_space_count_before(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        end: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        self.lower_space_count_before_at_depth(descriptor, end, span, 0)
    }

    pub(in crate::lower) fn lower_space_count_before_at_depth(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        end: MirOperand,
        span: Span,
        depth: usize,
    ) -> Option<MirOperand> {
        self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, span)?;
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let unsigned_dense = self.space_prefers_unsigned_index(descriptor);
        let index_ty = if unsigned_dense {
            MirType::semantic(self.types.primitive(Primitive::Unsigned))
        } else {
            int_ty
        };
        let end = if unsigned_dense {
            match end {
                MirOperand::Constant(MirConstant::Int(value)) => {
                    MirOperand::Constant(MirConstant::UInt(u64::try_from(value).ok()?))
                }
                other => self.convert_space_operand(other, int_ty.semantic_id(), index_ty, span)?,
            }
        } else {
            end
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let dense = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: dense, name: None, ty: index_ty, mutable: true, span });
        self.assign(
            MirPlace::local(dense),
            Self::space_index_constant(unsigned_dense, 0)?,
            index_ty,
            span,
        );
        let count = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: count, name: None, ty: int_ty, mutable: true, span });
        self.assign(MirPlace::local(count), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
        let condition = self.fresh_block(span);
        let decode = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let live = self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(dense)), end, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: after },
            span,
        );
        self.switch_to(decode);
        let mut axis_places = Vec::with_capacity(descriptor.rank());
        for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
            let stride = i64::try_from(descriptor.dense_strides()[axis_index]).ok()?;
            let extent = i64::try_from(descriptor.extents()[axis_index]).ok()?;
            let mut position = MirOperand::Place(MirPlace::local(dense));
            if stride != 1 {
                position = self.binary_temp(
                    MirBinOp::Div,
                    position,
                    Self::space_index_constant(unsigned_dense, stride)?,
                    index_ty,
                    span,
                );
            }
            if axis_index != 0 {
                position = self.binary_temp(
                    MirBinOp::Mod,
                    position,
                    Self::space_index_constant(unsigned_dense, extent)?,
                    index_ty,
                    span,
                );
            }
            let value = self.lower_space_axis_from(
                axis,
                position,
                index_ty.semantic_id(),
                extent,
                span,
                AxisDecodeMode::AllowNested { depth },
            )?;
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
            axis_places.push(MirPlace::local(local));
        }
        let member =
            self.lower_space_predicate_bool(&descriptor.spec.predicate, &descriptor.spec, &axis_places, span)?;
        let admitted = self.fresh_block(span);
        let advance = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: advance },
            span,
        );
        self.switch_to(admitted);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(count)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(count), next, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(advance), span);
        self.switch_to(advance);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(dense)),
            Self::space_index_constant(unsigned_dense, 1)?,
            index_ty,
            span,
        );
        self.assign(MirPlace::local(dense), next, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(after);
        Some(MirOperand::Place(MirPlace::local(count)))
    }
    pub(in crate::lower) fn lower_space_lookup(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(ty) = object.ty
                && let Type::Space(space) = self.normalized_type(ty).clone()
            {
                if self.types.space_mapping(space).is_some() {
                    return self.lower_mapping_lookup(&radix_types::SpaceRef::Named(space), index, expr);
                }
                if self.types.space_relation(space).is_some() {
                    return self.lower_relation_lookup(&radix_types::SpaceRef::Named(space), index, expr);
                }
                if self
                    .types
                    .space_binder(space)
                    .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
                {
                    return self.lower_section_lookup(&radix_types::SpaceRef::Named(space), index, expr);
                }
            }
            self.errors
                .push(MirError::not_yet(expr.span, "device space ordinal lookup"));
            return None;
        }
        let Type::Space(space) = self.normalized_type(object.ty?).clone() else {
            return None;
        };
        if self.types.space_mapping(space).is_some() {
            return self.lower_mapping_lookup(&radix_types::SpaceRef::Named(space), index, expr);
        }
        if self.types.space_relation(space).is_some() {
            return self.lower_relation_lookup(&radix_types::SpaceRef::Named(space), index, expr);
        }
        if self
            .types
            .space_binder(space)
            .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
        {
            return self.lower_section_lookup(&radix_types::SpaceRef::Named(space), index, expr);
        }
        let Some(spec) = self.types.space_domain(space).cloned() else {
            self.errors
                .push(MirError::not_yet(expr.span, "space lookup requires a concrete domain"));
            return None;
        };
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let point_ty = self.expr_ty(expr)?;
        self.lower_space_lookup_operand(&spec, value, source_ty, point_ty, expr.span)
    }

    pub(in crate::lower) fn lower_space_lookup_operand(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        value: MirOperand,
        source_ty: MirType,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        self.lower_space_lookup_operand_at_depth(spec, value, source_ty, point_ty, span, 0)
    }

    fn lower_space_lookup_operand_at_depth(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        value: MirOperand,
        source_ty: MirType,
        point_ty: MirType,
        span: Span,
        depth: usize,
    ) -> Option<MirOperand> {
        let Ok(wide_layout) = radix_types::space::SpaceWideExtentLayout::from_spec(spec, self.types) else {
            self.errors
                .push(MirError::not_yet(span, "space lookup requires a concrete domain"));
            return None;
        };
        if wide_layout.capacity > radix_types::space_count::SpaceCount::from(i64::MAX as u128)
            || radix_types::space::SpaceWideExtentLayout::has_mapping_axis(spec, self.types)
        {
            return self.lower_wide_space_lookup(spec, &wide_layout, value, source_ty, point_ty, span, depth);
        }
        self.emit_space_axis_uniqueness_checks(&spec.axes, span)?;
        let descriptor = match SpaceLoweringDescriptor::from_spec(spec, self.types) {
            Ok(value) => value,
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "space lookup requires a concrete domain"));
                return None;
            }
        };
        let capacity = match i64::try_from(descriptor.capacity()) {
            Ok(value) => value,
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(span, "space lookup capacity exceeds host index range"));
                return None;
            }
        };
        if capacity == 0 {
            // The ordinal has already been evaluated. Keep the trap in the reachable block.
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            self.context.diagnostics.point_membership_failed,
                        ))],
                        return_ty: never,
                    },
                },
                span,
            });
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: point_ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let value = if self
            .types
            .is_assignable(source_ty.semantic_id(), int_ty.semantic_id())
        {
            value
        } else {
            self.convert_operand_to(value, source_ty, int_ty.semantic_id(), span)
        };
        let remaining = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: remaining, name: None, ty: int_ty, mutable: true, span });
        self.assign(MirPlace::local(remaining), value, int_ty, span);
        let unsigned_dense = !descriptor.is_unconstrained && self.space_prefers_unsigned_index(&descriptor);
        let index_ty = if unsigned_dense {
            MirType::semantic(self.types.primitive(Primitive::Unsigned))
        } else {
            int_ty
        };
        let dense = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: dense, name: None, ty: index_ty, mutable: true, span });
        let start = if descriptor.is_unconstrained {
            MirOperand::Place(MirPlace::local(remaining))
        } else {
            Self::space_index_constant(unsigned_dense, 0)?
        };
        self.assign(MirPlace::local(dense), start, index_ty, span);
        let condition = self.fresh_block(span);
        let decode = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let nonnegative = self.binary_temp(
            MirBinOp::GtEq,
            MirOperand::Place(MirPlace::local(remaining)),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: condition, else_block: trap },
            span,
        );
        self.switch_to(condition);
        let in_bounds = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(dense)),
            Self::space_index_constant(unsigned_dense, capacity)?,
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bounds, then_block: decode, else_block: trap },
            span,
        );
        self.switch_to(trap);
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.point_membership_failed,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(decode);
        let mut axis_places = Vec::with_capacity(descriptor.rank());
        for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
            let stride = i64::try_from(descriptor.dense_strides()[axis_index]).ok()?;
            let extent = i64::try_from(descriptor.extents()[axis_index]).ok()?;
            let mut position = MirOperand::Place(MirPlace::local(dense));
            if stride != 1 {
                position = self.binary_temp(
                    MirBinOp::Div,
                    position,
                    Self::space_index_constant(unsigned_dense, stride)?,
                    index_ty,
                    span,
                );
            }
            if axis_index != 0 {
                position = self.binary_temp(
                    MirBinOp::Mod,
                    position,
                    Self::space_index_constant(unsigned_dense, extent)?,
                    index_ty,
                    span,
                );
            }
            let value = self.lower_space_axis_from(
                axis,
                position,
                index_ty.semantic_id(),
                extent,
                span,
                AxisDecodeMode::AllowNested { depth },
            )?;
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
            axis_places.push(MirPlace::local(local));
        }
        if !descriptor.is_unconstrained {
            let member =
                self.lower_space_predicate_bool(&descriptor.spec.predicate, &descriptor.spec, &axis_places, span)?;
            let admitted = self.fresh_block(span);
            let advance = self.fresh_block(span);
            let found = self.fresh_block(span);
            let count = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: advance },
                span,
            );
            self.switch_to(admitted);
            let is_target = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(remaining)),
                MirOperand::Constant(MirConstant::Int(0)),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_target, then_block: found, else_block: count },
                span,
            );
            self.switch_to(count);
            let next = self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(remaining)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(remaining), next, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(advance), span);
            self.switch_to(advance);
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(dense)),
                Self::space_index_constant(unsigned_dense, 1)?,
                index_ty,
                span,
            );
            self.assign(MirPlace::local(dense), next, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(condition), span);
            self.switch_to(found);
        }
        let fields = axis_places
            .into_iter()
            .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
            .collect();
        Some(self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point_ty, span))
    }

    pub(in crate::lower) fn emit_space_trap(&mut self, message: Symbol, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(message))],
                    return_ty: never,
                },
            },
            span,
        });
    }

    fn lower_space_axis_from_wide(
        &mut self,
        axis: &radix_types::SpaceAxisSpec,
        position: MirOperand,
        inf_id: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        let inf_ty = MirType::semantic(inf_id);
        let ty = MirType::semantic(axis.ty);
        match &axis.domain {
            SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                let scaled = if *step == 1 {
                    position
                } else {
                    let step = self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                            &step.to_string(),
                        ))),
                        inf_ty,
                        span,
                    );
                    self.binary_temp(MirBinOp::Mul, position, step, inf_ty, span)
                };
                let value = if *start == 0 {
                    scaled
                } else {
                    let start = self.assign_temp(
                        MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                            &start.to_string(),
                        ))),
                        inf_ty,
                        span,
                    );
                    self.binary_temp(MirBinOp::Add, scaled, start, inf_ty, span)
                };
                self.convert_space_operand(value, inf_id, ty, span)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "space traversal axis domain"));
                None
            }
        }
    }

    fn lower_space_decode_bounded_axes(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        layout: &radix_types::space::SpaceWideDenseLayout,
        dense: MirOperand,
        int_ty: MirType,
        inf_id: TypeId,
        span: Span,
        depth: usize,
    ) -> Option<Vec<MirPlace>> {
        // Callers guarantee `0 <= dense <= EXACT_COUNT_BUDGET <= i64::MAX`.
        // Any stride or extent above `i64::MAX` therefore yields quotient `0` or
        // identity remainder without materializing a wide division in the loop.
        let inf_ty = MirType::semantic(inf_id);
        let mut axis_places = Vec::with_capacity(layout.extents.len());
        for (axis_index, ((axis, &extent), stride)) in spec
            .axes
            .iter()
            .zip(&layout.extents)
            .zip(&layout.strides)
            .enumerate()
        {
            let mut position = if *stride == radix_types::space_count::SpaceCount::ONE {
                dense.clone()
            } else if let Some(stride_i64) = stride.to_u128().and_then(|n| i64::try_from(n).ok()) {
                self.binary_temp(
                    MirBinOp::Div,
                    dense.clone(),
                    MirOperand::Constant(MirConstant::Int(stride_i64)),
                    int_ty,
                    span,
                )
            } else {
                MirOperand::Constant(MirConstant::Int(0))
            };
            if axis_index != 0
                && let Ok(extent_i64) = i64::try_from(extent)
            {
                position = self.binary_temp(
                    MirBinOp::Mod,
                    position,
                    MirOperand::Constant(MirConstant::Int(extent_i64)),
                    int_ty,
                    span,
                );
            }
            let value = if let Ok(extent_i64) = i64::try_from(extent) {
                self.lower_space_axis_from(
                    axis,
                    position,
                    int_ty.semantic_id(),
                    extent_i64,
                    span,
                    AxisDecodeMode::AllowNested { depth },
                )?
            } else {
                let pos_inf = self.convert_space_operand(position, int_ty.semantic_id(), inf_ty, span)?;
                let pos_inf = self.assign_temp(MirValueKind::Operand(pos_inf), inf_ty, span);
                self.lower_space_axis_from_wide(axis, pos_inf, inf_id, span)?
            };
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
            axis_places.push(MirPlace::local(local));
        }
        Some(axis_places)
    }

    /// Count members strictly before `end` in a wide filtered space, trapping if
    /// `end` exceeds `EXACT_COUNT_BUDGET`.
    pub(in crate::lower) fn lower_wide_space_count_before(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        layout: &radix_types::space::SpaceWideDenseLayout,
        end: MirOperand,
        inf_id: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        if spec.predicate.has_unbound_size_param(Some(self.types)) {
            self.errors.push(MirError::not_yet(
                span,
                "wide filtered space predicate contains unbound size parameter",
            ));
            return None;
        }
        let Ok(resolved) = spec.resolve_concrete(self.types) else {
            self.errors
                .push(MirError::not_yet(span, "space member ordinal requires a concrete predicate"));
            return None;
        };
        let inf_ty = MirType::semantic(inf_id);
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let budget = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                &radix_types::EXACT_COUNT_BUDGET.to_string(),
            ))),
            inf_ty,
            span,
        );
        let within_budget = self.binary_temp(MirBinOp::LtEq, end.clone(), budget, bool_ty, span);
        let init = self.fresh_block(span);
        let budget_trap = self.fresh_block(span);
        let condition = self.fresh_block(span);
        let decode = self.fresh_block(span);
        let admitted = self.fresh_block(span);
        let advance = self.fresh_block(span);
        let after = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: within_budget, then_block: init, else_block: budget_trap },
            span,
        );
        self.switch_to(budget_trap);
        self.emit_space_trap(self.context.diagnostics.space_enumeration_budget, span);
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(init);
        let limit = self.convert_space_operand(end, inf_id, int_ty, span)?;
        let limit = self.alloc_point_coord_local(int_ty, limit, span);
        let dense = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        let count = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(dense)),
            MirOperand::Place(MirPlace::local(limit)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: after },
            span,
        );
        self.switch_to(decode);
        let axis_places = self.lower_space_decode_bounded_axes(
            &resolved,
            layout,
            MirOperand::Place(MirPlace::local(dense)),
            int_ty,
            inf_id,
            span,
            0,
        )?;
        let member = self.lower_space_predicate_bool(&resolved.predicate, &resolved, &axis_places, span)?;
        self.terminate_current(
            MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: advance },
            span,
        );
        self.switch_to(admitted);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(count)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(count), next, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(advance), span);
        self.switch_to(advance);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(dense)),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        self.assign(MirPlace::local(dense), next, int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(after);
        Some(MirOperand::Place(MirPlace::local(count)))
    }

    fn lower_wide_space_lookup(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        layout: &radix_types::space::SpaceWideExtentLayout,
        source: MirOperand,
        source_ty: MirType,
        point_ty: MirType,
        span: Span,
        depth: usize,
    ) -> Option<MirOperand> {
        let has_mapping_axis = radix_types::space::SpaceWideExtentLayout::has_mapping_axis(spec, self.types);
        let predicate_const = spec.predicate.constant_bool(Some(self.types));
        if predicate_const == Some(false) {
            self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
            let local = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: point_ty, mutable: false, span });
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        if has_mapping_axis && predicate_const != Some(true) {
            self.errors
                .push(MirError::not_yet(span, "filtered space lookup with mapping coordinate axis"));
            return None;
        }
        self.emit_space_axis_uniqueness_checks(&spec.axes, span)?;
        let inf_id = self
            .types
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf)?;
        let inf_ty = MirType::semantic(inf_id);
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let ordinal = self.convert_space_operand(source, source_ty.semantic_id(), inf_ty, span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf_ty, span);
        let zero = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant("0"))),
            inf_ty,
            span,
        );
        let limit = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                &layout.capacity.to_string(),
            ))),
            inf_ty,
            span,
        );
        let nonnegative = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero, bool_ty, span);
        let check_upper = self.fresh_block(span);
        let in_range = self.fresh_block(span);
        let trap = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: check_upper, else_block: trap },
            span,
        );
        self.switch_to(check_upper);
        let in_bounds = self.binary_temp(MirBinOp::Lt, ordinal.clone(), limit, bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: in_bounds, then_block: in_range, else_block: trap },
            span,
        );
        self.switch_to(trap);
        self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(in_range);
        if predicate_const != Some(true) {
            if spec.predicate.has_unbound_size_param(Some(self.types)) {
                self.errors.push(MirError::not_yet(
                    span,
                    "wide filtered space predicate contains unbound size parameter",
                ));
                return None;
            }
            let Ok(resolved) = spec.resolve_concrete(self.types) else {
                self.errors
                    .push(MirError::not_yet(span, "space lookup requires a concrete predicate"));
                return None;
            };
            let budget_i64 = i64::try_from(radix_types::EXACT_COUNT_BUDGET).ok()?;
            let budget = self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                    &radix_types::EXACT_COUNT_BUDGET.to_string(),
                ))),
                inf_ty,
                span,
            );
            // A filtered scan over at most `EXACT_COUNT_BUDGET` dense positions can
            // yield at most `EXACT_COUNT_BUDGET` members (`0 .. EXACT_COUNT_BUDGET`).
            let within_budget = self.binary_temp(MirBinOp::Lt, ordinal.clone(), budget, bool_ty, span);
            let init_scan = self.fresh_block(span);
            let budget_trap = self.fresh_block(span);
            let condition = self.fresh_block(span);
            let decode = self.fresh_block(span);
            let admitted = self.fresh_block(span);
            let count = self.fresh_block(span);
            let advance = self.fresh_block(span);
            let found = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: within_budget, then_block: init_scan, else_block: budget_trap },
                span,
            );
            self.switch_to(budget_trap);
            self.emit_space_trap(self.context.diagnostics.space_enumeration_budget, span);
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            self.switch_to(init_scan);
            let remaining_init = self.convert_space_operand(ordinal, inf_id, int_ty, span)?;
            let remaining = self.alloc_point_coord_local(int_ty, remaining_init, span);
            let dense = self.alloc_point_coord_local(int_ty, MirOperand::Constant(MirConstant::Int(0)), span);
            self.terminate_current(MirTerminatorKind::Goto(condition), span);
            self.switch_to(condition);
            let live = self.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(dense)),
                MirOperand::Constant(MirConstant::Int(budget_i64)),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: budget_trap },
                span,
            );
            self.switch_to(decode);
            let Some(dense_layout) = layout.try_to_dense() else {
                self.errors
                    .push(MirError::not_yet(span, "filtered space lookup requires concrete dense layout"));
                return None;
            };
            let axis_places = self.lower_space_decode_bounded_axes(
                &resolved,
                &dense_layout,
                MirOperand::Place(MirPlace::local(dense)),
                int_ty,
                inf_id,
                span,
                depth,
            )?;
            let member = self.lower_space_predicate_bool(&resolved.predicate, &resolved, &axis_places, span)?;
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: advance },
                span,
            );
            self.switch_to(admitted);
            let is_target = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(remaining)),
                MirOperand::Constant(MirConstant::Int(0)),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_target, then_block: found, else_block: count },
                span,
            );
            self.switch_to(count);
            let next = self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(remaining)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(remaining), next, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(advance), span);
            self.switch_to(advance);
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(dense)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(dense), next, int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(condition), span);
            self.switch_to(found);
            let fields = axis_places
                .into_iter()
                .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
                .collect();
            return Some(self.construct_temp(
                MirAggregateKind::Point,
                MirAggregateFields::Ordered(fields),
                point_ty,
                span,
            ));
        }
        let mut axis_places = Vec::with_capacity(layout.extents.len());
        for (axis_index, ((axis, extent), stride)) in spec
            .axes
            .iter()
            .zip(&layout.extents)
            .zip(&layout.strides)
            .enumerate()
        {
            let mut position = ordinal.clone();
            if *stride != radix_types::space_count::SpaceCount::ONE {
                let divisor = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                        &stride.to_string(),
                    ))),
                    inf_ty,
                    span,
                );
                position = self.binary_temp(MirBinOp::Div, position, divisor, inf_ty, span);
            }
            if axis_index != 0 {
                let modulus = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(crate::lower::inf_literal_constant(
                        &extent.to_string(),
                    ))),
                    inf_ty,
                    span,
                );
                position = self.binary_temp(MirBinOp::Mod, position, modulus, inf_ty, span);
            }
            let value = if let SpaceAxisDomain::Space(source_ref) = &axis.domain
                && radix_types::space_mapping::is_mapping_ref(source_ref, self.types)
            {
                self.lower_mapping_lookup_verified(source_ref, position, MirType::semantic(axis.ty), span)?
            } else if let Some(extent_i64) = extent.to_u128().and_then(|n| i64::try_from(n).ok()) {
                let position = self.convert_space_operand(position, inf_id, int_ty, span)?;
                self.lower_space_axis_from(
                    axis,
                    position,
                    int_ty.semantic_id(),
                    extent_i64,
                    span,
                    AxisDecodeMode::AllowNested { depth },
                )?
            } else {
                self.lower_space_axis_from_wide(axis, position, inf_id, span)?
            };
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
            axis_places.push(MirPlace::local(local));
        }
        let fields = axis_places
            .into_iter()
            .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
            .collect();
        Some(self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point_ty, span))
    }
    pub(in crate::lower) fn lower_space_map_expr(
        &mut self,
        source: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let HirExpressionKind::MapFields { binder, binder_name, name_binding, coordinates, authored_body, .. } =
            &expr.kind
        else {
            return None;
        };
        let Type::Space(space) = self.normalized_type(source.ty?).clone() else {
            return None;
        };
        // The validity tensor alone needs one addressable byte per dense position.
        self.check_space_execution_capacity(
            space,
            source.span,
            "space_map_allocation_limit",
            "space map allocation",
            "host",
            isize::MAX as u128,
        )?;
        let descriptor = SpaceLoweringDescriptor::from_space_def(space, self.types)?.ok()?;
        let result_ty = self.expr_ty(expr)?;
        let Type::Record(fields) = self.normalized_type(result_ty.semantic_id()).clone() else {
            return None;
        };
        let interner = self.context.interner?;
        let values_name = interner.lookup("values")?;
        let valid_name = interner.lookup("valid")?;
        let values_ty = MirType::semantic(*fields.get(&values_name)?);
        let valid_ty = MirType::semantic(*fields.get(&valid_name)?);
        let Type::Tensor(element, _) = self.normalized_type(values_ty.semantic_id()) else {
            return None;
        };
        let element = MirType::semantic(*element);
        // Match CLIF's TensorCreate carriers: tensor_kind.rs selects the bridge code,
        // tensor_registry_helpers.rs widens narrow codes, and tensor.rs allocates Cells.
        // Vector lanes and unsupported element kinds retain the validity-buffer check.
        let bytes_per_value = match self.normalized_type(element.semantic_id()) {
            Type::Primitive(
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal
                | Primitive::String,
            )
            | Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::U16
                | radix_types::NumericWidth::I64
                | radix_types::NumericWidth::U64
                | radix_types::NumericWidth::D64
                | radix_types::NumericWidth::DecimalBits(_),
            )
            | Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F16 | radix_types::NumericWidth::BF16 | radix_types::NumericWidth::F64,
            )
            | Type::Bits(radix_types::BitsWidth::B16 | radix_types::BitsWidth::B64)
            | Type::Complex(_) => 8,
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::SignedBits(bits))
                if (2..=63).contains(bits) =>
            {
                8
            }
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::UnsignedBits(bits))
                if (1..=63).contains(bits) =>
            {
                8
            }
            Type::Bits(radix_types::BitsWidth::Width(bits)) if (1..=63).contains(bits) => 8,
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::FloatBits(_)) => 8,
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32 | radix_types::NumericWidth::U32)
            | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
            | Type::Bits(radix_types::BitsWidth::B32) => 4,
            _ => 1,
        };
        if bytes_per_value > 1 {
            self.check_space_execution_capacity(
                space,
                source.span,
                "space_map_value_allocation_limit",
                "space map value allocation",
                "host",
                (isize::MAX as u128) / bytes_per_value,
            )?;
        }
        let zero = match self.normalized_type(element.semantic_id()) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            _ => MirConstant::Int(0),
        };
        let index_ty = self.types.primitive(Primitive::Int);
        let dims: Vec<_> = descriptor
            .extents()
            .iter()
            .map(|extent| {
                i64::try_from(*extent)
                    .ok()
                    .map(|value| MirOperand::Constant(MirConstant::Int(value)))
            })
            .collect::<Option<_>>()?;
        let shape = self.reduction_indices(dims, index_ty, expr.span)?;
        let values_seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            values_ty,
            expr.span,
        );
        let values = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![values_seed, MirOperand::Constant(zero), shape.clone()],
            values_ty,
            expr.span,
        );
        let values = MirOperand::Place(self.materialize_operand_place(values, values_ty, expr.span));
        let valid_seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            valid_ty,
            expr.span,
        );
        let valid = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![valid_seed, MirOperand::Constant(MirConstant::Bool(false)), shape],
            valid_ty,
            expr.span,
        );
        let valid = MirOperand::Place(self.materialize_operand_place(valid, valid_ty, expr.span));
        let output = SpaceMapOutput { values: values.clone(), valid: valid.clone(), element };
        let positions: Vec<_> = name_binding
            .iter()
            .copied()
            .chain(coordinates.iter().copied())
            .collect();
        self.lower_space_itera(
            &positions,
            *binder,
            *binder_name,
            source,
            authored_body,
            expr,
            None,
            Some(&output),
        )?;
        let fields = vec![
            MirNamedOperand { name: values_name, value: values },
            MirNamedOperand { name: valid_name, value: valid },
        ];
        Some(self.construct_named_aggregate(NamedAggregateKind::Record, fields, result_ty, expr.span))
    }

    /// Walk the dense rectangular box in row-major order, decoding each axis before
    /// guarding the authored body with the domain predicate. The counter and
    /// loop-control targets belong to this one logical walk; excluded positions
    /// advance without constructing a point or executing user code.
    pub(super) fn lower_space_itera(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
        map_output: Option<&SpaceMapOutput>,
    ) -> Option<()> {
        let device = self.is_device_lowering();
        if device && self.device.lane.is_none() {
            self.errors
                .push(MirError::not_yet(expr.span, "device space traversal"));
            return None;
        }
        let Type::Space(space) = self.normalized_type(iter.ty?).clone() else {
            return None;
        };
        if self.types.space_mapping(space).is_some()
            || self
                .types
                .space_binder(space)
                .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
        {
            return self.lower_mapping_itera(coordinates, binding, name, space, body, expr, target_id, map_output);
        }
        let spec = match Self::resolve_loop_space_spec(iter, space, self.types) {
            Ok(Some(spec)) => spec,
            _ => {
                self.errors
                    .push(MirError::not_yet(iter.span, "space traversal requires a concrete domain"));
                return None;
            }
        };
        self.lower_concrete_space_spec_itera(
            &spec,
            space,
            coordinates,
            binding,
            name,
            iter,
            body,
            expr,
            target_id,
            map_output,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn lower_concrete_space_spec_itera(
        &mut self,
        spec: &radix_types::SpaceDomainSpec,
        space: DefId,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
        target_id: Option<radix_hir::ControlTargetId>,
        map_output: Option<&SpaceMapOutput>,
    ) -> Option<()> {
        let device = self.is_device_lowering();
        let spec = spec.clone();
        if device
            && spec
                .axes
                .iter()
                .any(|axis| matches!(axis.domain, SpaceAxisDomain::Space(_)))
        {
            self.errors
                .push(MirError::not_yet(iter.span, "nested point space traversal"));
            return None;
        }
        if spec.predicate.constant_bool(None) == Some(false) {
            return Some(());
        }
        let (issue, target, limit) = if device {
            ("space_traversal_device_index_limit", "device", u128::from(u32::MAX))
        } else {
            ("space_traversal_host_index_limit", "host", i64::MAX as u128)
        };
        self.check_space_spec_execution_capacity(&spec, iter.span, issue, "space traversal", target, limit)?;
        if radix_types::space::SpaceWideExtentLayout::has_mapping_axis(&spec, self.types)
            && let Ok(wide_layout) = radix_types::space::SpaceWideExtentLayout::from_spec(&spec, self.types)
            && wide_layout.capacity > radix_types::space_count::SpaceCount::from(limit)
        {
            self.errors.push(MirError {
                message: format!(
                    "space traversal on {target} requires rectangular capacity {}; limit is {limit}",
                    wide_layout.capacity
                ),
                issue: issue.to_owned(),
                span: iter.span,
                definition_span: None,
            });
            return None;
        }
        let descriptor = match SpaceLoweringDescriptor::from_spec(&spec, self.types) {
            Ok(descriptor) => descriptor,
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(iter.span, "space traversal requires a concrete domain"));
                return None;
            }
        };
        self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, expr.span)?;
        if descriptor.is_empty() || descriptor.is_constantly_false {
            return Some(());
        }
        let capacity = match i64::try_from(descriptor.capacity()) {
            Ok(value) => value,
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    iter.span,
                    "space traversal capacity exceeds host index range",
                ));
                return None;
            }
        };
        // The device lane counter is narrowed to the KIR lane word on advance.
        // Refuse domains that would wrap it instead of emitting a nonterminating walk.
        if device && u32::try_from(capacity).is_err() {
            self.errors
                .push(MirError::not_yet(iter.span, "device space traversal capacity"));
            return None;
        }
        let point = match &expr.kind {
            HirExpressionKind::For { binding_ty: Some(ty), .. } => MirType::semantic(*ty),
            HirExpressionKind::MapFields { .. } => {
                let ty = (0..self.types.type_count()).find_map(|n| {
                    let ty = TypeId(u32::try_from(n).ok()?);
                    matches!(self.types.get(ty), Type::Point(radix_types::SpaceRef::Named(id)) if *id == space)
                        .then_some(ty)
                })?;
                MirType::semantic(ty)
            }
            _ => {
                self.errors
                    .push(MirError::missing_type(expr.span, "space iteration point binder"));
                return None;
            }
        };
        let (guard_prelude_len, guard, filter) = loop_guards(expr);
        let prelude_entries = if guard_prelude_len == 0 {
            Some(Vec::new())
        } else {
            destructured_point_prelude(body, guard_prelude_len, binding, &descriptor.spec, !device)
        };
        let mut remainder_owned = None;
        let scalar_point = if prelude_entries.is_some() {
            let remainder = if guard_prelude_len == 0 {
                body
            } else {
                let mut cloned = body.clone();
                cloned.statements.drain(..guard_prelude_len);
                remainder_owned.insert(cloned)
            };
            point_binder_is_scalar(remainder, guard, filter, binding, &descriptor.spec)
        } else {
            false
        };
        // A device point is represented by scalar fields, not an aggregate.
        // Reject uses which need the whole value, as for an outer space lane.
        if device && !scalar_point {
            self.errors
                .push(MirError::not_yet(expr.span, "virtual space point binder"));
            return None;
        }
        let unsigned_dense =
            !device && coordinates.is_empty() && map_output.is_none() && self.space_prefers_unsigned_index(&descriptor);
        let index_ty = if unsigned_dense {
            MirType::semantic(self.types.primitive(Primitive::Unsigned))
        } else {
            MirType::semantic(self.types.primitive(Primitive::Int))
        };
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: index_ty, mutable: true, span: expr.span });
        self.assign(
            MirPlace::local(index),
            Self::space_index_constant(unsigned_dense, 0)?,
            index_ty,
            expr.span,
        );
        let point_local = if scalar_point {
            None
        } else {
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(name),
                ty: point,
                mutable: true,
                span: expr.span,
            });
            self.bindings
                .insert(binding, LocalBinding { local, ty: point });
            Some(local)
        };

        let condition = self.fresh_block(expr.span);
        let decode = self.fresh_block(expr.span);
        let increment = self.fresh_block(expr.span);
        let after = self.fresh_block(expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        self.switch_to(condition);
        let live = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(index)),
            Self::space_index_constant(unsigned_dense, capacity)?,
            bool_ty,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: after },
            expr.span,
        );
        self.switch_to(decode);

        let mut axis_places = Vec::with_capacity(descriptor.rank());
        let mut position_values = Vec::with_capacity(descriptor.rank());
        for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
            let stride = i64::try_from(descriptor.dense_strides()[axis_index]).ok()?;
            let extent = i64::try_from(descriptor.extents()[axis_index]).ok()?;
            let mut ordinal = MirOperand::Place(MirPlace::local(index));
            if stride != 1 {
                ordinal = self.binary_temp(
                    MirBinOp::Div,
                    ordinal,
                    Self::space_index_constant(unsigned_dense, stride)?,
                    index_ty,
                    expr.span,
                );
            }
            if axis_index != 0 {
                ordinal = self.binary_temp(
                    MirBinOp::Mod,
                    ordinal,
                    Self::space_index_constant(unsigned_dense, extent)?,
                    index_ty,
                    expr.span,
                );
            }
            let position = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: position,
                name: coordinates.get(axis_index).map(|(_, name)| *name),
                ty: index_ty,
                mutable: false,
                span: expr.span,
            });
            self.assign(MirPlace::local(position), ordinal, index_ty, expr.span);
            position_values.push(MirOperand::Place(MirPlace::local(position)));
            if let Some(&(def, _)) = coordinates.get(axis_index) {
                self.bindings
                    .insert(def, LocalBinding { local: position, ty: index_ty });
            }
            let value = if device {
                self.lower_virtual_axis_at(axis, MirOperand::Place(MirPlace::local(position)), extent, expr.span)?
            } else {
                self.lower_space_axis_from(
                    axis,
                    MirOperand::Place(MirPlace::local(position)),
                    index_ty.semantic_id(),
                    extent,
                    expr.span,
                    AxisDecodeMode::AllowNested { depth: 0 },
                )?
            };
            let local = self.next_local_id();
            let ty = MirType::semantic(axis.ty);
            self.storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span: expr.span });
            self.assign(MirPlace::local(local), value, ty, expr.span);
            axis_places.push(MirPlace::local(local));
        }
        if descriptor.requires_membership_guard() {
            let member =
                self.lower_space_predicate_bool(&descriptor.spec.predicate, &descriptor.spec, &axis_places, expr.span)?;
            let admitted = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: increment },
                expr.span,
            );
            self.switch_to(admitted);
        }
        let mut previous_fields = Vec::new();
        if scalar_point {
            // WHY: reuse `lane_point_fields` for host scalar loops too so `lower_field`
            // and zero-arg space method calls read decoded axis locals directly without
            // materializing a `MirAggregateKind::Point` aggregate per admitted visit.
            for (axis, place) in descriptor.spec.axes.iter().zip(&axis_places) {
                let MirPlaceBase::Local(local) = place.base else {
                    return None;
                };
                let key = (binding, axis.name);
                previous_fields.push((key, self.device.lane_point_fields.insert(key, local)));
            }
            for (def_id, local_name, local_ty, axis, span) in prelude_entries.unwrap_or_default() {
                self.bind_head_value(
                    (def_id, local_name),
                    MirType::semantic(local_ty),
                    MirOperand::Place(axis_places[axis].clone()),
                    span,
                );
            }
        } else {
            let fields = axis_places
                .iter()
                .cloned()
                .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
                .collect();
            let value =
                self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point, expr.span);
            self.assign(MirPlace::local(point_local?), value, point, expr.span);
        }
        let resource_depth = self.scopes.resource_scopes.len();
        let multi_axis = matches!(target_id, Some(radix_hir::ControlTargetId::Sequential(..))) && coordinates.len() > 1;
        let advance_blocks: Vec<_> = if multi_axis {
            (0..coordinates.len() - 1)
                .map(|_| self.fresh_block(expr.span))
                .collect()
        } else {
            Vec::new()
        };
        let pushed = if multi_axis {
            for level in 0..coordinates.len() {
                let rumpe_target = if level == 0 { after } else { advance_blocks[level - 1] };
                let perge_target = if level + 1 == coordinates.len() {
                    Some(increment)
                } else {
                    Some(advance_blocks[level])
                };
                self.scopes.breakables.push(BreakableContext {
                    lane_exit: None,
                    perge_target,
                    rumpe_target,
                    rumpe_used: false,
                    resource_depth,
                    hir_id: None,
                    target_id: Some(radix_hir::ControlTargetId::Sequential(expr.id, level)),
                });
            }
            // Innermost unlabeled context preserves bare `break`/`continue` semantics on the flat walk.
            self.scopes.breakables.push(BreakableContext {
                lane_exit: None,
                perge_target: Some(increment),
                rumpe_target: after,
                rumpe_used: false,
                resource_depth,
                hir_id: Some(expr.id),
                target_id: None,
            });
            coordinates.len() + 1
        } else {
            self.scopes.breakables.push(BreakableContext {
                lane_exit: None,
                perge_target: Some(increment),
                rumpe_target: after,
                rumpe_used: false,
                resource_depth,
                hir_id: Some(expr.id),
                target_id,
            });
            1
        };
        let body_result = if let Some(output) = map_output {
            let value = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: value,
                name: None,
                ty: output.element,
                mutable: true,
                span: expr.span,
            });
            let exit = self.fresh_block(expr.span);
            self.with_breakable(Some(exit), exit, None, None, |builder| {
                builder.with_return_target(
                    ReturnTarget::ThreadCapture(FilumCapture { term_result: value, ty: output.element }),
                    |builder| builder.visit_block(body),
                );
            });
            self.terminate_open_current(MirTerminatorKind::Goto(exit), expr.span);
            self.switch_to(exit);
            let indices = self.reduction_indices(position_values, index_ty.semantic_id(), expr.span)?;
            let void = MirType::semantic(self.types.primitive(Primitive::Void));
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    output.values.clone(),
                    indices.clone(),
                    MirOperand::Place(MirPlace::local(value)),
                ],
                void,
                expr.span,
            );
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    output.valid.clone(),
                    indices,
                    MirOperand::Constant(MirConstant::Bool(true)),
                ],
                void,
                expr.span,
            );
            Some(())
        } else if scalar_point {
            self.lower_guarded_loop_body(remainder_owned.as_ref().unwrap_or(body), 0, guard, filter)
        } else {
            self.lower_guarded_loop_body(body, guard_prelude_len, guard, filter)
        };
        for _ in 0..pushed {
            self.scopes.breakables.pop();
        }
        for (key, previous) in previous_fields {
            if let Some(local) = previous {
                self.device.lane_point_fields.insert(key, local);
            } else {
                self.device.lane_point_fields.remove(&key);
            }
        }
        body_result?;
        self.terminate_open_current(MirTerminatorKind::Goto(increment), expr.span);
        self.switch_to(increment);
        let next = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(index)),
            Self::space_index_constant(unsigned_dense, 1)?,
            index_ty,
            expr.span,
        );
        self.assign(MirPlace::local(index), next, index_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
        for (axis, block) in advance_blocks.into_iter().enumerate() {
            if self.range_increment_has_predecessor(block) {
                self.switch_to(block);
                let stride = i64::try_from(descriptor.dense_strides()[axis]).ok()?;
                let row = self.binary_temp(
                    MirBinOp::Div,
                    MirOperand::Place(MirPlace::local(index)),
                    Self::space_index_constant(unsigned_dense, stride)?,
                    index_ty,
                    expr.span,
                );
                let next_row = self.binary_temp(
                    MirBinOp::Add,
                    row,
                    Self::space_index_constant(unsigned_dense, 1)?,
                    index_ty,
                    expr.span,
                );
                let next_index = self.binary_temp(
                    MirBinOp::Mul,
                    next_row,
                    Self::space_index_constant(unsigned_dense, stride)?,
                    index_ty,
                    expr.span,
                );
                self.assign(MirPlace::local(index), next_index, index_ty, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
            } else {
                self.seal_unreachable(block, expr.span);
            }
        }
        self.switch_to(after);
        Some(())
    }

    /// Decode one concrete axis without constructing the Cartesian product. An
    /// explicit value domain uses a switch; an integer range uses checked
    /// host-width arithmetic and refuses ranges it cannot represent exactly.
    pub(in crate::lower) fn lower_space_axis_at(
        &mut self,
        axis: &radix_types::SpaceAxisSpec,
        position: MirOperand,
        extent: i64,
        span: Span,
    ) -> Option<MirOperand> {
        let index_ty = self.types.primitive(Primitive::Int);
        self.lower_space_axis_from(axis, position, index_ty, extent, span, AxisDecodeMode::FlatOnly)
    }

    pub(in crate::lower) fn lower_space_axis_nested_at(
        &mut self,
        axis: &radix_types::SpaceAxisSpec,
        position: MirOperand,
        extent: i64,
        span: Span,
    ) -> Option<MirOperand> {
        let index_ty = self.types.primitive(Primitive::Int);
        self.lower_space_axis_from(axis, position, index_ty, extent, span, AxisDecodeMode::AllowNested { depth: 0 })
    }

    fn lower_space_axis_from(
        &mut self,
        axis: &radix_types::SpaceAxisSpec,
        position: MirOperand,
        position_ty: TypeId,
        extent: i64,
        span: Span,
        mode: AxisDecodeMode,
    ) -> Option<MirOperand> {
        let ty = MirType::semantic(axis.ty);
        let int_id = self.types.primitive(Primitive::Int);
        let int_ty = MirType::semantic(int_id);
        let unsigned_id = self.types.primitive(Primitive::Unsigned);
        let unsigned = MirType::semantic(unsigned_id);
        let position_is_unsigned = self.types.equals(position_ty, unsigned_id);
        match &axis.domain {
            SpaceAxisDomain::Values(values) => {
                if let [single] = values.as_slice() {
                    return self.space_axis_value_operand(single, axis.ty, span);
                }
                let position = self.convert_space_operand(position, position_ty, int_ty, span)?;
                let output = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: output, name: None, ty, mutable: true, span });
                let join = self.fresh_block(span);
                let blocks: Vec<_> = values.iter().map(|_| self.fresh_block(span)).collect();
                let cases = blocks
                    .iter()
                    .enumerate()
                    .take(blocks.len().saturating_sub(1))
                    .map(|(i, target)| MirSwitchCase { value: MirConstant::Int(i as i64), target: *target })
                    .collect();
                self.terminate_current(
                    MirTerminatorKind::Switch { value: position, cases, default: *blocks.last()? },
                    span,
                );
                for (value, block) in values.iter().zip(blocks) {
                    self.switch_to(block);
                    let value = self.space_axis_value_operand(value, axis.ty, span)?;
                    self.assign(MirPlace::local(output), value, ty, span);
                    self.terminate_current(MirTerminatorKind::Goto(join), span);
                }
                self.switch_to(join);
                Some(MirOperand::Place(MirPlace::local(output)))
            }
            SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                let offset = i128::from(*step) * i128::from(extent - 1);
                let Some(last) = start.checked_add(offset) else {
                    self.errors
                        .push(MirError::not_yet(span, "space axis range exceeds host index arithmetic"));
                    return None;
                };
                if (position_is_unsigned || *start > i128::from(i64::MAX) || last > i128::from(i64::MAX))
                    && let (Ok(start), Ok(_)) = (u64::try_from(*start), u64::try_from(last))
                {
                    let offset = if position_is_unsigned {
                        if *step == 1 {
                            position
                        } else {
                            let position = if matches!(position, MirOperand::Temp(_)) {
                                let local = self.alloc_point_coord_local(unsigned, position, span);
                                MirOperand::Place(MirPlace::local(local))
                            } else {
                                position
                            };
                            self.binary_temp(
                                MirBinOp::Mul,
                                position,
                                MirOperand::Constant(MirConstant::UInt(*step)),
                                unsigned,
                                span,
                            )
                        }
                    } else if offset <= i128::from(i64::MAX)
                        && let Ok(step) = i64::try_from(*step)
                    {
                        let scaled = if step == 1 {
                            position
                        } else {
                            self.binary_temp(
                                MirBinOp::Mul,
                                position,
                                MirOperand::Constant(MirConstant::Int(step)),
                                int_ty,
                                span,
                            )
                        };
                        self.convert_space_operand(scaled, position_ty, unsigned, span)?
                    } else {
                        let position = self.convert_space_operand(position, position_ty, unsigned, span)?;
                        self.binary_temp(
                            MirBinOp::Mul,
                            position,
                            MirOperand::Constant(MirConstant::UInt(*step)),
                            unsigned,
                            span,
                        )
                    };
                    let value = if start == 0 {
                        offset
                    } else {
                        self.binary_temp(
                            MirBinOp::Add,
                            offset,
                            MirOperand::Constant(MirConstant::UInt(start)),
                            unsigned,
                            span,
                        )
                    };
                    return self.convert_space_operand(value, unsigned_id, ty, span);
                }
                let (Ok(start), Ok(step), Ok(_)) = (i64::try_from(*start), i64::try_from(*step), i64::try_from(last))
                else {
                    self.errors
                        .push(MirError::not_yet(span, "space axis range exceeds host index arithmetic"));
                    return None;
                };
                if offset > i128::from(i64::MAX) {
                    self.errors
                        .push(MirError::not_yet(span, "space axis range exceeds host index arithmetic"));
                    return None;
                }
                let position = self.convert_space_operand(position, position_ty, int_ty, span)?;
                let offset = if step == 1 {
                    position
                } else {
                    self.binary_temp(
                        MirBinOp::Mul,
                        position,
                        MirOperand::Constant(MirConstant::Int(step)),
                        int_ty,
                        span,
                    )
                };
                let value = if start == 0 {
                    offset
                } else {
                    self.binary_temp(
                        MirBinOp::Add,
                        offset,
                        MirOperand::Constant(MirConstant::Int(start)),
                        int_ty,
                        span,
                    )
                };
                self.convert_space_operand(value, int_id, ty, span)
            }
            SpaceAxisDomain::Space(source_ref) => match mode {
                AxisDecodeMode::FlatOnly => {
                    self.errors
                        .push(MirError::not_yet(span, "space traversal axis domain"));
                    None
                }
                AxisDecodeMode::AllowNested { depth } => {
                    if depth >= MAX_NESTED_SPACE_DEPTH {
                        self.errors
                            .push(MirError::not_yet(span, "nested point axis depth limit"));
                        return None;
                    }
                    if let SpaceRef::Named(def) = source_ref
                        && self.types.space_mapping(*def).is_some()
                    {
                        self.errors
                            .push(MirError::not_yet(span, "mapping coordinate axis lookup"));
                        return None;
                    }
                    let inner_spec = match self.types.resolve_space_ref_domain_readonly(source_ref) {
                        Ok(Some(spec)) => spec,
                        _ => {
                            self.errors
                                .push(MirError::not_yet(span, "nested point axis requires a concrete domain"));
                            return None;
                        }
                    };
                    self.lower_space_lookup_operand_at_depth(
                        &inner_spec,
                        position,
                        MirType::semantic(position_ty),
                        ty,
                        span,
                        depth + 1,
                    )
                }
            },
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "space traversal axis domain"));
                None
            }
        }
    }
}
