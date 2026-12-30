//! Materialize a rectangular space lane directly from its launch ordinal.

use super::lane_form::lane_word;
use super::*;
use crate::lower::space::SpaceLoweringDescriptor;

impl FunctionBuilder<'_> {
    /// Emit a helper that computes space membership from row-major coordinates.
    pub(in crate::lower) fn virtual_reduction_predicate_helper(
        &mut self,
        descriptor: &SpaceLoweringDescriptor,
        filter: Option<&HirExpression>,
        binding: DefId,
        coordinates: &[(DefId, Symbol)],
        prelude: Option<&[HirStatement]>,
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let mut excluded = FxHashSet::default();
        excluded.insert(binding);
        excluded.extend(coordinates.iter().map(|(id, _)| *id));
        if let Some(prelude) = prelude {
            for statement in prelude {
                if let HirStatementKind::Local(local) = &statement.kind {
                    excluded.insert(local.def_id);
                }
            }
        }
        let captures = filter.map_or_else(Vec::new, |filter| self.collect_expression_captures(excluded, filter));
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::not_yet(span, "virtual reduction filter captures shared state"));
            return None;
        }
        let ordinal = u32::try_from(self.synthetics.functions.len())
            .ok()?
            .checked_add(1)?;
        let id = MirFunctionId(self.signature.parent_function_id.0.checked_add(ordinal)?);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        for capture in &captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        let coordinate_start = nested.storage.params.len();
        for (def, name) in coordinates {
            nested.add_param(*def, *name, integer.semantic_id(), HirParamMode::Owned, span);
        }
        for _ in coordinates.len()..=descriptor.rank() {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty: integer, mode: MirParamMode::Owned, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: integer, mutable: false, span });
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        nested.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, span)?;
        let mut axes = Vec::with_capacity(descriptor.rank());
        for (index, (axis, extent)) in descriptor
            .spec
            .axes
            .iter()
            .zip(descriptor.extents())
            .enumerate()
        {
            let position = MirOperand::Place(MirPlace::local(nested.storage.params[coordinate_start + index].local));
            let value = nested.lower_virtual_axis_at(axis, position, i64::try_from(*extent).ok()?, span)?;
            let local = nested.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
            axes.push(MirPlace::local(local));
        }
        let member = nested.lower_space_predicate_bool(&descriptor.spec.predicate, &descriptor.spec, &axes, span)?;
        if let Some(filter) = filter {
            let admitted = nested.fresh_block(span);
            let excluded = nested.fresh_block(span);
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: excluded },
                span,
            );
            nested.switch_to(excluded);
            nested.terminate_current(
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(false)))),
                span,
            );
            nested.switch_to(admitted);
            for (axis, place) in descriptor.spec.axes.iter().zip(&axes) {
                let MirPlaceBase::Local(local) = place.base else {
                    return None;
                };
                nested
                    .device
                    .lane_point_fields
                    .insert((binding, axis.name), local);
            }
            if let Some(prelude) = prelude {
                for statement in prelude {
                    nested.visit_stmt(statement);
                }
            }
            let filtered = nested.lower_expr_value(filter)?;
            for axis in &descriptor.spec.axes {
                nested
                    .device
                    .lane_point_fields
                    .remove(&(binding, axis.name));
            }
            nested.terminate_open_current(MirTerminatorKind::Return(Some(filtered)), span);
        } else {
            nested.terminate_open_current(MirTerminatorKind::Return(Some(member)), span);
        }
        let blocks = nested.finish_blocks();
        if !nested.errors.is_empty() {
            self.errors.extend(nested.errors);
            return None;
        }
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: MirType::semantic(self.types.primitive(Primitive::Bool)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.device_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity { parent: self.signature.parent_function_id, ordinal },
                role: MirDeviceRole::Kernel,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::SyntheticKernelClosure,
                lane_domain_local: None,
                lane_domain_field: None,
                lane_region_mode: Default::default(),
                group_outer_axes: None,
                refused_backends: radix_mir::device::MirRefusedBackends::default(),
                width_refusal: None,
                tier: radix_mir::device::KernelTier::Default,
                prelaunch: None,
                symbol_suffix: None,
                hidden_size_start: None,
            },
        );
        let args = captures
            .iter()
            .map(|capture| MirOperand::Place(capture.source_place.clone()))
            .collect();
        Some((id, args))
    }

    /// Lower a reduction term using scalar virtual-axis locals in place of a point aggregate.
    pub(in crate::lower) fn lower_virtual_reduction_term(
        &mut self,
        body: &HirBlock,
        descriptor: &SpaceLoweringDescriptor,
        binding: DefId,
        coordinates: &[MirLocalId],
    ) -> Option<Vec<MirBlock>> {
        let captures = radix_hir::capture::CaptureFacts::for_block(body);
        self.lazy_cursor_bindings = super::control::lazy_cursor_bindings(body, &captures.captured);
        self.closures.shared_bindings = captures.shared;
        let entry = self.fresh_block(body.span);
        self.switch_to(entry);
        self.emit_function_entry_shape_check(body.span);
        self.emit_copy_param_entries();
        self.materialize_referenced_top_level_consts(body);
        self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, body.span)?;
        for ((axis, extent), coordinate) in descriptor
            .spec
            .axes
            .iter()
            .zip(descriptor.extents())
            .zip(coordinates)
        {
            let value = self.lower_virtual_axis_at(
                axis,
                MirOperand::Place(MirPlace::local(*coordinate)),
                i64::try_from(*extent).ok()?,
                body.span,
            )?;
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, body.span);
            self.device
                .lane_point_fields
                .insert((binding, axis.name), local);
        }
        self.visit_block(body);
        for axis in &descriptor.spec.axes {
            self.device.lane_point_fields.remove(&(binding, axis.name));
        }
        self.terminate_open_current(MirTerminatorKind::Return(None), body.span);
        Some(self.finish_blocks())
    }

    pub(super) fn lower_virtual_space_lane(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::Space(space) = self.normalized_type(iter.ty?).clone() else {
            return None;
        };
        self.check_space_execution_capacity(
            space,
            iter.span,
            "space_lane_device_grid_limit",
            "space lane traversal",
            "device grid",
            u128::from(u32::MAX),
        )?;
        let descriptor = match SpaceLoweringDescriptor::from_space_def(space, self.types) {
            Some(Ok(value)) => value,
            _ => {
                self.errors.push(MirError::not_yet(
                    iter.span,
                    "virtual space lane requires a concrete rectangular domain",
                ));
                return None;
            }
        };
        if !coordinates.is_empty() && coordinates.len() != descriptor.rank() {
            self.errors
                .push(MirError::not_yet(iter.span, "virtual space lane coordinate rank"));
            return None;
        }
        let extents: Vec<i64> = descriptor
            .extents()
            .iter()
            .map(|&n| i64::try_from(n).ok())
            .collect::<Option<_>>()?;
        if extents.is_empty() || u32::try_from(descriptor.capacity()).is_err() {
            self.errors
                .push(MirError::not_yet(iter.span, "virtual space lane capacity"));
            return None;
        }
        let region = self.device.lane?;
        if region.mode != radix_hir::HirFilumMode::Lane {
            self.errors
                .push(MirError::not_yet(iter.span, "virtual space group traversal"));
            return None;
        }
        self.device.lane.as_mut()?.head_product = true;
        let span = expr.span;
        let word = MirType::semantic(lane_word(self.types)?);
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let lane = MirOperand::Place(MirPlace::local(region.lane));
        let mut total = MirOperand::Constant(MirConstant::Int(extents[0]));
        for extent in &extents[1..] {
            total = self.binary_temp(
                MirBinOp::Mul,
                total,
                MirOperand::Constant(MirConstant::Int(*extent)),
                word,
                span,
            );
        }
        let active = self.binary_temp(MirBinOp::Lt, lane.clone(), total, boolean, span);
        let entry = self.fresh_block(span);
        let exit = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: active, then_block: entry, else_block: exit },
            span,
        );
        self.switch_to(exit);
        self.terminate_current(MirTerminatorKind::Return(None), span);
        self.switch_to(entry);
        if descriptor.is_empty() || descriptor.is_constantly_false {
            self.terminate_current(MirTerminatorKind::Return(None), span);
            self.switch_to(done);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        let mut positions = vec![lane.clone(); extents.len()];
        let mut remaining = lane;
        for axis in (1..extents.len()).rev() {
            let extent = MirOperand::Constant(MirConstant::Int(extents[axis]));
            positions[axis] = self.binary_temp(MirBinOp::Mod, remaining.clone(), extent.clone(), word, span);
            remaining = self.binary_temp(MirBinOp::Div, remaining, extent, word, span);
        }
        positions[0] = remaining;
        let start = self.next_local_id();
        for (index, &(def, name)) in coordinates.iter().enumerate() {
            self.bind_head_value((def, name), integer, positions[index].clone(), span);
        }
        self.device.lane.as_mut()?.coordinate_locals = Some((start, self.next_local_id()));
        self.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, span)?;
        let mut values = Vec::with_capacity(extents.len());
        for (index, (axis, position)) in descriptor.spec.axes.iter().zip(&positions).enumerate() {
            values.push(self.lower_virtual_axis_at(axis, position.clone(), extents[index], span)?);
        }
        let mut axis_places = Vec::with_capacity(values.len());
        for (axis, value) in descriptor.spec.axes.iter().zip(&values) {
            let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value.clone(), span);
            axis_places.push(MirPlace::local(local));
        }
        if descriptor.requires_membership_guard() {
            let member =
                self.lower_space_predicate_bool(&descriptor.spec.predicate, &descriptor.spec, &axis_places, span)?;
            let admitted = self.fresh_block(span);
            let excluded = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: excluded },
                span,
            );
            self.switch_to(excluded);
            self.terminate_current(MirTerminatorKind::Return(None), span);
            self.switch_to(admitted);
        }
        let (prelude, guard, filter) = super::control::loop_guards(expr);
        for statement in body.statements.get(..prelude)? {
            let HirStatementKind::Local(local) = &statement.kind else {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            };
            let Some(HirExpression { kind: HirExpressionKind::Field(subject, field), .. }) = &local.init else {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            };
            if !matches!(subject.kind, HirExpressionKind::Path(id) if id == binding) {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            }
            let axis = descriptor
                .spec
                .axes
                .iter()
                .position(|axis| axis.name == *field)?;
            self.bind_head_value(
                (local.def_id, local.name),
                MirType::semantic(local.ty?),
                values[axis].clone(),
                statement.span,
            );
        }
        let mut remainder = body.clone();
        remainder.statements.drain(..prelude);
        struct PointUse {
            binding: DefId,
            found: bool,
        }
        impl radix_hir::visit::HirVisitor for PointUse {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Field(subject, _) = &expr.kind
                    && matches!(subject.kind, HirExpressionKind::Path(id) if id == self.binding)
                {
                    return;
                }
                if let HirExpressionKind::MethodCall(subject, _, _, args, _) = &expr.kind
                    && args.is_empty()
                    && matches!(subject.kind, HirExpressionKind::Path(id) if id == self.binding)
                {
                    return;
                }
                if matches!(expr.kind, HirExpressionKind::Path(id) if id == self.binding) {
                    self.found = true;
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        use radix_hir::visit::HirVisitor as _;
        let mut point_use = PointUse { binding, found: false };
        point_use.visit_block(&remainder);
        if let Some(guard) = guard {
            point_use.visit_expr(&guard.cond);
        }
        if let Some(filter) = filter {
            point_use.visit_expr(filter);
        }
        if point_use.found {
            self.errors
                .push(MirError::not_yet(expr.span, "virtual space point binder"));
            return None;
        }
        for (axis, place) in descriptor.spec.axes.iter().zip(&axis_places) {
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            self.device
                .lane_point_fields
                .insert((binding, axis.name), local);
        }
        let filum = radix_codegen_shared::lane_region::iteration_thread(expr);
        let lowered = self.with_lane_owner(filum, expr.id, |builder, target_id| {
            builder
                .with_breakable(Some(done), done, None, target_id, |builder| {
                    if matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_))) {
                        builder.scopes.breakables.last_mut().unwrap().lane_exit = Some(done);
                    }
                    builder.lower_guarded_loop_body(&remainder, 0, guard, filter)
                })
                .0
        });
        for axis in &descriptor.spec.axes {
            self.device.lane_point_fields.remove(&(binding, axis.name));
        }
        lowered?;
        self.terminate_open_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Constant(MirConstant::Unit))
    }
    pub(in crate::lower) fn lower_virtual_axis_at(
        &mut self,
        axis: &radix_types::SpaceAxisSpec,
        position: MirOperand,
        extent: i64,
        span: Span,
    ) -> Option<MirOperand> {
        let radix_types::SpaceAxisDomain::Values(values) = &axis.domain else {
            return self.lower_space_axis_at(axis, position, extent, span);
        };
        let (last, prefix) = values.split_last()?;
        let ty = MirType::semantic(axis.ty);
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty, mutable: true, span });
        let join = self.fresh_block(span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        for (index, value) in prefix.iter().enumerate() {
            let matches = self.binary_temp(
                MirBinOp::Eq,
                position.clone(),
                MirOperand::Constant(MirConstant::Int(i64::try_from(index).ok()?)),
                boolean,
                span,
            );
            let found = self.fresh_block(span);
            let next = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: found, else_block: next },
                span,
            );
            self.switch_to(found);
            let value = self.space_axis_value_operand(value, axis.ty, span)?;
            self.assign(MirPlace::local(result), value, ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(next);
        }
        let value = self.space_axis_value_operand(last, axis.ty, span)?;
        self.assign(MirPlace::local(result), value, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        Some(MirOperand::Place(MirPlace::local(result)))
    }
}
