//! Sequential folds over the valid members of a virtual space.

use super::*;
use crate::lower::space::SpaceLoweringDescriptor;

/// A point pattern's generated prelude only reads the hidden point's named fields.
fn axis_pattern(prelude: &[HirStatement], binding: DefId, domain: &radix_types::SpaceDomainSpec) -> bool {
    !prelude.is_empty()
        && prelude.iter().all(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => matches!(local.init.as_ref().map(|init| &init.kind),
            Some(radix_hir::HirExpressionKind::Field(object, name))
                if matches!(object.kind, radix_hir::HirExpressionKind::Path(id) if id == binding)
                    && domain.axis(*name).is_some()),
            HirStatementKind::Expr(expr) => {
                matches!(expr.kind, radix_hir::HirExpressionKind::Path(id) if id == binding)
            }
            _ => false,
        })
}

fn uses_binding(body: &HirBlock, filter: Option<&HirExpression>, binding: DefId) -> bool {
    struct Uses {
        binding: DefId,
        found: bool,
    }
    impl HirVisitor for Uses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.found |= matches!(expr.kind, radix_hir::HirExpressionKind::Path(id) if id == self.binding);
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut uses = Uses { binding, found: false };
    uses.visit_block(body);
    if let Some(filter) = filter {
        uses.visit_expr(filter);
    }
    uses.found
}

impl FunctionBuilder<'_> {
    pub(super) fn lower_space_reduction(&mut self, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr { op, source, coordinates, binding, filter, body, identity, conversion, expr, .. } =
            reduction;
        if !reduction.lockstep.is_empty()
            || reduction.filum.is_some()
            || self.is_device_lowering()
            || (reduction.group.is_some() && matches!(op, Op::ArgMax | Op::ArgMin))
            || matches!(op, Op::Param(_))
        {
            self.errors.push(MirError::not_yet(
                expr.span,
                "grouped arg-extremum, device, or custom space reduction",
            ));
            return None;
        }
        let Type::Space(space) = self.normalized_type(source.ty?).clone() else {
            return None;
        };
        let descriptor = match SpaceLoweringDescriptor::from_space_def(space, self.types) {
            Some(Ok(domain)) => domain,
            _ => {
                self.errors
                    .push(MirError::not_yet(source.span, "space reduction requires a concrete domain"));
                return None;
            }
        };
        let capacity = match i64::try_from(descriptor.capacity()) {
            Ok(value) => value,
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    source.span,
                    "space reduction capacity exceeds host index range",
                ));
                return None;
            }
        };
        let point_id = self
            .types
            .find_equal(&Type::Point(radix_types::SpaceRef::Named(space)))?;
        let point_ty = MirType::semantic(point_id);
        let result_ty = MirType::semantic(expr.ty?);
        let body = body?;
        let binding = binding?;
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
        let term_id = term.0?;
        let term_ty = MirType::semantic(term_id);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let group_dims = if reduction.group.is_some() {
            let Type::Tensor(_, shape) = self.normalized_type(expr.ty?) else {
                return None;
            };
            let Some(dims) = i64s_from_literal_index(*shape, self.types) else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "grouped space reduction requires literal result extents",
                ));
                return None;
            };
            dims.into_iter()
                .map(|dim| usize::try_from(dim).ok())
                .collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let accumulator_ty = match op {
            Op::All | Op::Any => boolean,
            Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => term_ty,
            Op::Sum | Op::Product if reduction.group.is_some() => {
                let Type::Tensor(element, _) = self.normalized_type(expr.ty?) else {
                    return None;
                };
                MirType::semantic(*element)
            }
            Op::Count if reduction.group.is_none() => result_ty,
            Op::Count => integer,
            Op::Sum | Op::Product | Op::First => result_ty,
            Op::Param(_) => return None,
        };
        let zero = match self.types.get(accumulator_ty.semantic_id()) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => MirConstant::Float(0.0),
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(false),
            Type::Option(_) if op == Op::First => MirConstant::Nil,
            _ => MirConstant::Int(0),
        };
        let initial = match op {
            Op::Product if matches!(zero, MirConstant::Float(_)) => MirConstant::Float(1.0),
            Op::Product => MirConstant::Int(1),
            Op::All => MirConstant::Bool(true),
            _ => zero,
        };
        let buckets = self.initialize_reduction_buckets(ReductionBucketSetup {
            op,
            count: if reduction.group.is_some() {
                group_dims.iter().product()
            } else {
                1
            },
            initial,
            term: term_id,
            term_ty,
            accumulator_ty,
            boolean,
            integer,
            grouped_arg: false,
            rank: descriptor.rank(),
            span: expr.span,
        });
        let identity = match identity {
            Some(value) => Some(self.lower_expr_value(value)?),
            None => None,
        };
        if descriptor.is_empty() || descriptor.is_constantly_false {
            if matches!(op, Op::ArgMax | Op::ArgMin) {
                return Some(identity.unwrap_or(MirOperand::Constant(MirConstant::Nil)));
            }
            if op == Op::First {
                return Some(MirOperand::Temp(buckets[0].accumulator));
            }
            return self.finish_tensor_reduction(TensorReductionResult {
                op,
                grouped: reduction.group.is_some(),
                dynamic_output: None,
                identity,
                buckets: &buckets,
                result_ty,
                accumulator_ty,
                group_dims: &group_dims,
                rank: descriptor.rank(),
                unfiltered: false,
                dimensions: None,
                span: expr.span,
            });
        }
        let error_tensor = if reduction.group.is_some() {
            Some(self.reduction_tensor(&buckets, result_ty, accumulator_ty, &group_dims, expr.span)?)
        } else {
            None
        };
        let after = self.fresh_block(expr.span);
        let direct_pattern = op != Op::First
            && !uses_binding(body, filter, binding.0)
            && conversion
                .is_some_and(|(prelude, raw)| raw.is_none() && axis_pattern(prelude, binding.0, &descriptor.spec));
        self.with_bindings_snapshot(|builder| {
            let index = builder.next_local_id();
            builder.storage.locals.push(MirLocalDecl {
                id: index,
                name: None,
                ty: integer,
                mutable: true,
                span: expr.span,
            });
            builder.assign(
                MirPlace::local(index),
                MirOperand::Constant(MirConstant::Int(0)),
                integer,
                expr.span,
            );
            let point = builder.next_local_id();
            builder.storage.locals.push(MirLocalDecl {
                id: point,
                name: Some(binding.1),
                ty: point_ty,
                mutable: true,
                span: expr.span,
            });
            let raw = conversion.and_then(|(_, raw)| raw).unwrap_or(binding);
            builder
                .bindings
                .insert(raw.0, LocalBinding { local: point, ty: point_ty });
            let condition = builder.fresh_block(expr.span);
            let decode = builder.fresh_block(expr.span);
            let increment = builder.fresh_block(expr.span);
            builder.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
            builder.switch_to(condition);
            let live = builder.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(capacity)),
                boolean,
                expr.span,
            );
            builder.terminate_current(
                MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: after },
                expr.span,
            );
            builder.switch_to(decode);
            let mut axes = Vec::with_capacity(descriptor.rank());
            let mut positions = Vec::with_capacity(descriptor.rank());
            for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
                let stride = i64::try_from(descriptor.dense_strides()[axis_index]).ok()?;
                let extent = i64::try_from(descriptor.extents()[axis_index]).ok()?;
                let mut ordinal = MirOperand::Place(MirPlace::local(index));
                if stride != 1 {
                    ordinal = builder.binary_temp(
                        MirBinOp::Div,
                        ordinal,
                        MirOperand::Constant(MirConstant::Int(stride)),
                        integer,
                        expr.span,
                    );
                }
                if axis_index != 0 {
                    ordinal = builder.binary_temp(
                        MirBinOp::Mod,
                        ordinal,
                        MirOperand::Constant(MirConstant::Int(extent)),
                        integer,
                        expr.span,
                    );
                }
                let position = builder.next_local_id();
                builder.storage.locals.push(MirLocalDecl {
                    id: position,
                    name: coordinates.get(axis_index).map(|(_, name)| *name),
                    ty: integer,
                    mutable: false,
                    span: expr.span,
                });
                builder.assign(MirPlace::local(position), ordinal, integer, expr.span);
                if let Some((id, _)) = coordinates.get(axis_index) {
                    builder
                        .bindings
                        .insert(*id, LocalBinding { local: position, ty: integer });
                }
                positions.push(position);
                let value = builder.lower_space_axis_at(
                    axis,
                    MirOperand::Place(MirPlace::local(position)),
                    extent,
                    expr.span,
                )?;
                let local = builder.next_local_id();
                let ty = MirType::semantic(axis.ty);
                builder.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty,
                    mutable: false,
                    span: expr.span,
                });
                builder.assign(MirPlace::local(local), value, ty, expr.span);
                axes.push(MirPlace::local(local));
            }
            if descriptor.requires_membership_guard() {
                let member = builder.lower_space_predicate_bool(
                    &descriptor.spec.predicate,
                    &descriptor.spec,
                    &axes,
                    expr.span,
                )?;
                let admitted = builder.fresh_block(expr.span);
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: increment },
                    expr.span,
                );
                builder.switch_to(admitted);
            }
            if direct_pattern {
                if let Some((prelude, _)) = conversion {
                    for stmt in prelude {
                        let HirStatementKind::Local(local) = &stmt.kind else {
                            continue;
                        };
                        let Some(radix_hir::HirExpressionKind::Field(_, name)) =
                            local.init.as_ref().map(|value| &value.kind)
                        else {
                            return None;
                        };
                        let axis = descriptor
                            .spec
                            .axes
                            .iter()
                            .position(|axis| axis.name == *name)?;
                        let axis_ty = MirType::semantic(descriptor.spec.axes[axis].ty);
                        let target = builder.next_local_id();
                        builder.storage.locals.push(MirLocalDecl {
                            id: target,
                            name: Some(local.name),
                            ty: axis_ty,
                            mutable: local.mutable,
                            span: stmt.span,
                        });
                        builder.assign(
                            MirPlace::local(target),
                            MirOperand::Place(axes[axis].clone()),
                            axis_ty,
                            stmt.span,
                        );
                        builder
                            .bindings
                            .insert(local.def_id, LocalBinding { local: target, ty: axis_ty });
                    }
                }
            } else {
                let fields = axes
                    .into_iter()
                    .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
                    .collect();
                let value = builder.construct_temp(
                    MirAggregateKind::Point,
                    MirAggregateFields::Ordered(fields),
                    point_ty,
                    expr.span,
                );
                builder.assign(MirPlace::local(point), value, point_ty, expr.span);
                if let Some((prelude, _)) = conversion {
                    for stmt in prelude {
                        builder.visit_stmt(stmt);
                    }
                    if !builder.current_is_open() {
                        builder
                            .errors
                            .push(MirError::not_yet(expr.span, REDUCTION_BLOCK_CLOSED_UNSUPPORTED));
                        return None;
                    }
                }
            }
            if let Some(filter) = filter {
                let value = builder.lower_expr_value(filter)?;
                let admitted = builder.fresh_block(filter.span);
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition: value, then_block: admitted, else_block: increment },
                    filter.span,
                );
                builder.switch_to(admitted);
            }
            let fold = ReductionFoldContext {
                ordered: None,
                op,
                term_ty,
                accumulator_ty,
                buckets: buckets.clone(),
                coordinates: positions,
                coordinate_ty: integer,
                group: reduction.group.cloned(),
                group_dims: group_dims.clone(),
                error_tensor: error_tensor.clone(),
                dynamic_output: None,
                element: Some(point),
            };
            builder.with_return_target(
                super::super::super::ReturnTarget::ReductionFold(Box::new(fold)),
                |builder| {
                    builder.visit_block(body);
                    Some(())
                },
            )?;
            builder.terminate_open_current(MirTerminatorKind::Goto(increment), expr.span);
            builder.switch_to(increment);
            let next = builder.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(1)),
                integer,
                expr.span,
            );
            builder.assign(MirPlace::local(index), next, integer, expr.span);
            builder.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
            Some(())
        })?;
        self.switch_to(after);
        if matches!(op, Op::ArgMax | Op::ArgMin) {
            return self.finish_space_arg_extremum(
                &descriptor,
                &buckets[0],
                point_ty,
                result_ty,
                identity,
                filter.is_none() && !matches!(self.types.get(result_ty.semantic_id()), Type::Option(_)),
                expr.span,
            );
        }
        if op == Op::First {
            return Some(MirOperand::Temp(buckets[0].accumulator));
        }
        // Typechecking leaves an optional result whenever the valid-member set may be empty.
        let known_nonempty = matches!(op, Op::Max | Op::Min)
            && filter.is_none()
            && !matches!(self.types.get(result_ty.semantic_id()), Type::Option(_));
        let dimensions = [1];
        self.finish_tensor_reduction(TensorReductionResult {
            op,
            grouped: reduction.group.is_some(),
            dynamic_output: None,
            identity,
            buckets: &buckets,
            result_ty,
            accumulator_ty,
            group_dims: &group_dims,
            rank: descriptor.rank(),
            unfiltered: filter.is_none() && known_nonempty,
            dimensions: known_nonempty.then_some(&dimensions),
            span: expr.span,
        })
    }
}
