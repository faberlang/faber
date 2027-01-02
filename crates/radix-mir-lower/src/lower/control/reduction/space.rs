//! Sequential folds over the valid members of a virtual space.

use super::*;
use crate::lower::FilumCapture;
use crate::lower::control::{
    FilumTermFunction, MirDeviceFunctionMetadata, MirDeviceRole, MirFilumGroupKey, MirFilumGroupOp, MirFunction,
    MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirKernelShaderStage, MirParam, MirParamMode,
    MirSyntheticFunctionIdentity, mir_reduce_op,
};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;

fn integer_literal(mut expr: &HirExpression) -> Option<u64> {
    loop {
        match &expr.kind {
            radix_hir::HirExpressionKind::Conversion { source, implicit: Some(_), .. } => expr = source,
            radix_hir::HirExpressionKind::Widen { operand, .. } => expr = operand,
            radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => return Some(*value),
            radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::IntText { value, .. }) => return Some(*value),
            _ => return None,
        }
    }
}

/// Avoid cache lookup overhead for axis reads, add-only expressions and constant factors.
fn has_reusable_work(body: &HirExpression) -> bool {
    struct Work(bool);
    impl HirVisitor for Work {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let radix_hir::HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind {
                self.0 |= match op {
                    radix_hir::HirBinOp::Mul => integer_literal(lhs).is_none() && integer_literal(rhs).is_none(),
                    radix_hir::HirBinOp::Div | radix_hir::HirBinOp::TrueDiv | radix_hir::HirBinOp::Mod => {
                        integer_literal(rhs).is_none()
                    }
                    _ => false,
                };
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut work = Work(false);
    work.visit_expr(body);
    work.0
}

/// Bound compile-time probing and require every nonempty masked group to repeat.
fn has_repeated_prefix(descriptor: &SpaceLoweringDescriptor, stride: u128) -> bool {
    if descriptor.is_unconstrained {
        return stride > 1;
    }
    const MASK_PROBE_LIMIT: u128 = 4096;
    if descriptor.capacity() > MASK_PROBE_LIMIT {
        return false;
    }
    let mut previous = None;
    let mut repeated = false;
    for position in 0..descriptor.capacity() {
        let Ok(point) = descriptor.decode_dense_position(radix_types::DensePosition(position)) else {
            return false;
        };
        if point.is_member {
            let key = position / stride;
            if previous == Some(key) {
                repeated = true;
            } else {
                if previous.is_some() && !repeated {
                    return false;
                }
                previous = Some(key);
                repeated = false;
            }
        }
    }
    previous.is_some() && repeated
}

/// Cache expression-bodied, immutable point reductions with reusable work and a provably
/// repeated dependency-axis prefix. Each cache is filled lazily at the callsite.
fn projection_candidates(
    body: &HirBlock,
    binding: DefId,
    descriptor: &SpaceLoweringDescriptor,
    types: &radix_types::TypeTable,
    frozen: &crate::lower::context::FrozenDeclarationMaps<'_>,
) -> Vec<(radix_hir::HirId, i64, TypeId)> {
    let [HirStatement { kind: HirStatementKind::Return(Some(term)), .. }] = body.statements.as_slice() else {
        return Vec::new();
    };
    struct Find<'a> {
        binding: DefId,
        descriptor: &'a SpaceLoweringDescriptor,
        types: &'a radix_types::TypeTable,
        frozen: &'a crate::lower::context::FrozenDeclarationMaps<'a>,
        repeats: FxHashMap<u128, bool>,
        found: Vec<(radix_hir::HirId, i64, TypeId)>,
    }
    impl HirVisitor for Find<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            // A call in a conditional arm need not execute for every admitted
            // member. Only descend through expressions with eager operands.
            use radix_hir::{HirBinOp, HirExpressionKind};
            let eager = match &expr.kind {
                HirExpressionKind::Binary(op, ..) => !matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce),
                HirExpressionKind::Unary(..)
                | HirExpressionKind::Conversion { .. }
                | HirExpressionKind::Widen { .. }
                | HirExpressionKind::Field(..)
                | HirExpressionKind::MethodCall(..)
                | HirExpressionKind::Path(..)
                | HirExpressionKind::Literal(..) => true,
                _ => false,
            };
            if !eager {
                return;
            }
            if let radix_hir::HirExpressionKind::MethodCall(receiver, name, generics, args, _) = &expr.kind
                && matches!(receiver.kind, radix_hir::HirExpressionKind::Path(id) if id == self.binding)
                && generics.is_empty()
                && args.is_empty()
                && let Some(spec) = self.descriptor.spec.method(*name)
                && self
                    .frozen
                    .space_method(spec.def_id)
                    .is_some_and(|method| has_reusable_work(&method.body))
                && let Some(ty) = expr.ty
                && matches!(
                    self.types.get(ty),
                    Type::Primitive(Primitive::Unsigned | Primitive::Signed | Primitive::Int)
                )
                && spec
                    .size_bindings
                    .iter()
                    .all(|(_, index)| matches!(radix_types::evaluate_index_dimension(*index, self.types), Ok(Some(_))))
            {
                let count = spec.axis_deps.len();
                if count < self.descriptor.rank()
                    && spec
                        .axis_deps
                        .iter()
                        .zip(&self.descriptor.spec.axes)
                        .all(|(dep, axis)| *dep == axis.def_id)
                {
                    let stride = if count == 0 {
                        self.descriptor.capacity()
                    } else {
                        self.descriptor.dense_strides()[count - 1]
                    };
                    if let Ok(stride_i64) = i64::try_from(stride)
                        && stride_i64 > 1
                    {
                        let descriptor = self.descriptor;
                        let repeats = *self
                            .repeats
                            .entry(stride)
                            .or_insert_with(|| has_repeated_prefix(descriptor, stride));
                        if repeats {
                            self.found.push((expr.id, stride_i64, ty));
                        }
                    }
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut visitor = Find { binding, descriptor, types, frozen, repeats: FxHashMap::default(), found: Vec::new() };
    visitor.visit_expr(term);
    visitor.found
}

/// Coalesce literals have no effects and can be carried without eager evaluation.
fn virtual_coalesce_literal(expr: &HirExpression) -> Option<MirConstant> {
    use radix_hir::{HirExpressionKind as E, HirLiteral as L, HirUnOp};
    match &expr.kind {
        E::Literal(L::Int(value) | L::IntText { value, .. }) => Some(MirConstant::UInt(*value)),
        E::Literal(L::Float(value) | L::FloatText { value, .. }) => Some(MirConstant::Float(*value)),
        E::Literal(L::Infinity) => Some(MirConstant::Float(f64::INFINITY)),
        E::Literal(L::NaN) => Some(MirConstant::Float(f64::NAN)),
        E::Unary(HirUnOp::Neg, inner) => match virtual_coalesce_literal(inner)? {
            MirConstant::UInt(value) => i64::try_from(-i128::from(value)).ok().map(MirConstant::Int),
            MirConstant::Float(value) => Some(MirConstant::Float(-value)),
            _ => None,
        },
        _ => None,
    }
}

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
    pub(in crate::lower) fn lower_virtual_space_reduction(
        &mut self,
        reduction: ReductionExpr<'_>,
        selected_grid: bool,
    ) -> Option<MirOperand> {
        let ReductionExpr { op, source, coordinates, binding, filter, body, identity, conversion, expr, .. } =
            reduction;
        if (!selected_grid && !self.is_lane_region(expr))
            || (reduction.group.is_some()
                && !matches!(
                    op,
                    radix_hir::HirReductionOp::ArgMax
                        | radix_hir::HirReductionOp::ArgMin
                        | radix_hir::HirReductionOp::Sum
                ))
            || !reduction.lockstep.is_empty()
        {
            self.errors
                .push(MirError::not_yet(expr.span, "virtual grid reduction form"));
            return None;
        }
        let Type::Space(space) = self.normalized_type(source.ty?).clone() else {
            return None;
        };
        let Some(spec) = self.types.space_domain(space).cloned() else {
            self.errors.push(MirError::not_yet(
                source.span,
                "virtual grid reduction requires a concrete domain",
            ));
            return None;
        };
        let plan = self.resolve_virtual_space_plan(
            &spec,
            source.span,
            "space_reduction_device_grid_limit",
            "space reduction",
            i32::MAX as u128,
            false,
        )?;
        if !coordinates.is_empty() && coordinates.len() != plan.rank() {
            self.errors
                .push(MirError::not_yet(expr.span, "virtual grid reduction coordinate rank"));
            return None;
        }
        let result = expr.ty?;
        let payload = self.types.nullable_inner(result).unwrap_or(result);
        let fallback = match identity {
            Some(value) if matches!(op, radix_hir::HirReductionOp::Max | radix_hir::HirReductionOp::Min) => {
                match virtual_coalesce_literal(value) {
                    Some(constant) => Some(MirOperand::Constant(constant)),
                    None => {
                        self.errors
                            .push(MirError::not_yet(value.span, "nonliteral virtual reduction coalesce"));
                        return None;
                    }
                }
            }
            Some(value) => {
                self.errors
                    .push(MirError::not_yet(value.span, "virtual reduction identity"));
                return None;
            }
            None => None,
        };
        let Some(op) = mir_reduce_op(op) else {
            self.errors
                .push(MirError::not_yet(expr.span, "virtual grid reduction operator"));
            return None;
        };
        let (group, group_args) = if let Some(group) = reduction.group {
            let (group, args) =
                self.lower_virtual_group_keys(group, source, coordinates, &plan, expr.id, result, expr.span)?;
            (Some(group), args)
        } else {
            (None, Vec::new())
        };
        self.lower_filum_term_function(FilumTermFunction {
            virtual_domain: Some(&plan),
            virtual_filter: filter,
            op,
            form: MirFilumForm::Grid,
            coordinates,
            filum: reduction.filum,
            binding,
            conversion,
            body: body?,
            element_ty: self.types.primitive(Primitive::Int),
            args: fallback.into_iter().collect(),
            group,
            group_args,
            result_mir_ty: MirType::semantic(payload),
            expr,
        })
    }

    pub(super) fn lower_space_reduction(&mut self, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr { op, source, coordinates, binding, filter, body, identity, conversion, expr, .. } =
            reduction;
        if !reduction.lockstep.is_empty()
            || reduction.filum.is_some()
            || self.is_device_lowering()
            || matches!(op, Op::Param(_))
        {
            self.errors
                .push(MirError::not_yet(expr.span, "device or custom space reduction"));
            return None;
        }
        let Type::Space(space) = self.normalized_type(source.ty?).clone() else {
            return None;
        };
        if self.types.space_mapping(space).is_some() {
            return self.lower_mapping_reduction(space, reduction);
        }
        self.check_space_execution_capacity(
            space,
            source.span,
            "space_reduction_host_index_limit",
            "space reduction",
            "host",
            i64::MAX as u128,
        )?;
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
        let named_group_map = if let Some(group) = reduction.group {
            match expr.ty.map(|ty| self.normalized_type(ty)) {
                Some(Type::Map(key_ty, value_ty)) => Some((group, *key_ty, *value_ty)),
                Some(Type::Primitive(Primitive::Unknown)) => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "named-key grouped space reduction pending #4949"));
                    return None;
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some((group, key_ty, _)) = named_group_map {
            self.validate_observed_group_map(group, key_ty, op, expr.span)?;
        }
        let result_ty = MirType::semantic(expr.ty?);
        let Some(body) = body else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "bodyless or named-key space reduction pending #4947",
            ));
            return None;
        };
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
        if let Some((group, key_ty, value_ty)) = named_group_map {
            return self.lower_space_named_group_reduction(
                reduction,
                &descriptor,
                capacity,
                point_ty,
                group,
                key_ty,
                value_ty,
                body,
                binding,
                term_id,
                term_ty,
                result_ty,
            );
        }
        let grouped_arg_axis = if reduction.group.is_some() && matches!(op, Op::ArgMax | Op::ArgMin) {
            let axis = reduction
                .group
                .and_then(|group| super::grouped_arg_axis(group, coordinates));
            if coordinates.len() != descriptor.rank() || axis.is_none() || descriptor.rank() < 2 {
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
            Op::ArgMax | Op::ArgMin if grouped_arg_axis.is_some() => integer,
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
            grouped_arg: grouped_arg_axis.is_some(),
            rank: descriptor.rank(),
            span: expr.span,
        });
        let identity = match identity {
            Some(value) => Some(self.lower_expr_value(value)?),
            None => None,
        };
        if descriptor.is_empty() || descriptor.is_constantly_false {
            if matches!(op, Op::ArgMax | Op::ArgMin) && reduction.group.is_none() {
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
            if grouped_arg_axis.is_some() && identity.is_none() {
                // The bounds sentinel uses the result's optional cell type;
                // a flat list of bare integers would fail before the walk.
                Some(self.reduction_optional_buckets(&buckets, result_ty, accumulator_ty, &group_dims, expr.span)?)
            } else {
                Some(self.reduction_tensor(&buckets, result_ty, accumulator_ty, &group_dims, expr.span)?)
            }
        } else {
            None
        };
        let after = self.fresh_block(expr.span);
        let direct_pattern = op != Op::First
            && !uses_binding(body, filter, binding.0)
            && conversion
                .is_some_and(|(prelude, raw)| raw.is_none() && axis_pattern(prelude, binding.0, &descriptor.spec));
        let candidates = if matches!(&expr.kind, radix_hir::HirExpressionKind::Reduction { mutable: false, .. })
            && !matches!(op, Op::First | Op::ArgMax | Op::ArgMin)
            && filter.is_none()
            && conversion.is_none_or(|(prelude, raw)| prelude.is_empty() && raw.is_none())
        {
            projection_candidates(body, binding.0, &descriptor, self.types, &self.context.frozen)
        } else {
            Vec::new()
        };
        let previous_caches = self.space_projection_caches.clone();
        let lowered = self.with_bindings_snapshot(|builder| {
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
            for (site, stride, ty) in &candidates {
                let end = builder.projection_cache_local(integer, MirConstant::Int(0), expr.span);
                let value_ty = MirType::semantic(*ty);
                let zero = if matches!(builder.types.get(*ty), Type::Primitive(Primitive::Unsigned)) {
                    MirConstant::UInt(0)
                } else {
                    MirConstant::Int(0)
                };
                let value = builder.projection_cache_local(value_ty, zero, expr.span);
                builder.space_projection_caches.insert(
                    *site,
                    crate::lower::SpaceProjectionCache { index, stride: *stride, end, value, value_ty },
                );
            }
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
            builder.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, expr.span)?;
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
            let mut axis_locals = Vec::with_capacity(descriptor.rank());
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
                let value = builder.lower_space_axis_nested_at(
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
                axis_locals.push(local);
            }
            builder.bind_space_reduction_named_axes(expr.id, &descriptor, &axis_locals, expr.span)?;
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
                coordinates: grouped_arg_axis
                    .and_then(|axis| positions.get(axis).copied())
                    .map_or_else(|| positions.clone(), |position| vec![position]),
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
        });
        self.space_projection_caches = previous_caches;
        lowered?;
        self.switch_to(after);
        if matches!(op, Op::ArgMax | Op::ArgMin) && reduction.group.is_none() {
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

    fn lower_mapping_reduction(&mut self, space: DefId, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let ReductionExpr { op, coordinates, binding, filter, body, identity, conversion, expr, .. } = reduction;
        if !coordinates.is_empty()
            || reduction.group.is_some()
            || identity.is_some()
            || binding.is_none()
            || body.is_none()
            || conversion.is_some_and(|(prelude, raw)| !prelude.is_empty() || raw.is_some())
            || !matches!(op, Op::Sum | Op::Product | Op::Count | Op::All | Op::Any)
        {
            self.errors.push(MirError::not_yet(
                expr.span,
                "mapping reduction requires an ungrouped whole-point binder and a supported fold",
            ));
            return None;
        }
        let count = self.mapping_traversal_count(space, expr.span)?;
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
        let inf = self.mapping_inf()?;
        let accumulator_ty = if matches!(op, Op::All | Op::Any) {
            boolean
        } else {
            result_ty
        };
        let initial = match op {
            Op::All => MirConstant::Bool(true),
            Op::Any => MirConstant::Bool(false),
            Op::Product
                if matches!(
                    self.types.get(accumulator_ty.semantic_id()),
                    Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
                ) =>
            {
                MirConstant::Float(1.0)
            }
            Op::Product => MirConstant::Int(1),
            _ if matches!(
                self.types.get(accumulator_ty.semantic_id()),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            ) =>
            {
                MirConstant::Float(0.0)
            }
            _ => MirConstant::Int(0),
        };
        let buckets = self.initialize_reduction_buckets(ReductionBucketSetup {
            op,
            count: 1,
            initial,
            term: term_id,
            term_ty,
            accumulator_ty,
            boolean,
            integer,
            grouped_arg: false,
            rank: 0,
            span: expr.span,
        });
        let after = self.fresh_block(expr.span);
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
            builder
                .bindings
                .insert(binding.0, LocalBinding { local: point, ty: point_ty });
            let condition = builder.fresh_block(expr.span);
            let visit = builder.fresh_block(expr.span);
            let increment = builder.fresh_block(expr.span);
            builder.terminate_current(MirTerminatorKind::Goto(condition), expr.span);
            builder.switch_to(condition);
            let live = builder.binary_temp(
                MirBinOp::Lt,
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(count)),
                boolean,
                expr.span,
            );
            builder.terminate_current(
                MirTerminatorKind::Branch { condition: live, then_block: visit, else_block: after },
                expr.span,
            );
            builder.switch_to(visit);
            let ordinal = builder.convert_space_operand(
                MirOperand::Place(MirPlace::local(index)),
                integer.semantic_id(),
                inf,
                expr.span,
            )?;
            let value = builder.mapping_construct(ordinal, point_ty, expr.span);
            builder.assign(MirPlace::local(point), value, point_ty, expr.span);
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
                coordinates: Vec::new(),
                coordinate_ty: integer,
                group: None,
                group_dims: Vec::new(),
                error_tensor: None,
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
        self.finish_tensor_reduction(TensorReductionResult {
            op,
            grouped: false,
            dynamic_output: None,
            identity: None,
            buckets: &buckets,
            result_ty,
            accumulator_ty,
            group_dims: &[],
            rank: 0,
            unfiltered: false,
            dimensions: None,
            span: expr.span,
        })
    }

    fn projection_cache_local(&mut self, ty: MirType, initial: MirConstant, span: Span) -> MirLocalId {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty, mutable: true, span });
        self.assign(MirPlace::local(id), MirOperand::Constant(initial), ty, span);
        id
    }

    fn validate_observed_group_map(
        &mut self,
        group: &HirExpression,
        map_key_ty: TypeId,
        op: radix_hir::HirReductionOp,
        span: Span,
    ) -> Option<()> {
        let group_keys = radix_hir::reduction_group_keys(group);
        if group_keys.is_empty() {
            self.errors.push(MirError::unsupported(
                span,
                "observed-group reduction requires at least one key",
            ));
            return None;
        }
        if !matches!(
            op,
            radix_hir::HirReductionOp::Sum
                | radix_hir::HirReductionOp::Product
                | radix_hir::HirReductionOp::Count
                | radix_hir::HirReductionOp::Min
                | radix_hir::HirReductionOp::Max
        ) {
            self.errors
                .push(MirError::not_yet(span, "named-key space reduction operator"));
            return None;
        }
        if group_keys.len() == 1 {
            if radix_types::classify_observed_group_key_type(self.types, map_key_ty).is_err() {
                self.errors.push(MirError::unsupported(
                    group_keys[0].span,
                    "observed-group reduction key must be a bounded non-null integer",
                ));
                return None;
            }
            return Some(());
        }
        let Type::Tuple(slot_tys) = self.normalized_type(map_key_ty) else {
            self.errors.push(MirError::unsupported(
                span,
                "multi-key observed-group reduction requires a tuple key map",
            ));
            return None;
        };
        if slot_tys.len() != group_keys.len() {
            self.errors.push(MirError::unsupported(
                span,
                "multi-key observed-group reduction key arity mismatch",
            ));
            return None;
        }
        for (key_expr, &slot_ty) in group_keys.iter().zip(slot_tys.iter()) {
            if radix_types::classify_observed_group_key_type(self.types, slot_ty).is_err() {
                self.errors.push(MirError::unsupported(
                    key_expr.span,
                    "observed-group reduction key must be a bounded non-null integer",
                ));
                return None;
            }
        }
        Some(())
    }

    pub(in crate::lower) fn virtual_space_named_axes(
        &self,
        expr_id: radix_hir::HirId,
        domain: &radix_types::SpaceDomainSpec,
    ) -> Vec<(DefId, Symbol, usize, TypeId)> {
        let mut axes = Vec::new();
        for witness in self
            .context
            .body_tables
            .reduction_labeled_coordinates
            .iter()
        {
            if witness.expr != expr_id || witness.stmt_id.is_some() {
                continue;
            }
            if let Some(axis_index) = domain
                .axes
                .iter()
                .position(|axis| axis.name == witness.label)
                && !axes
                    .iter()
                    .any(|(def_id, _, _, _)| *def_id == witness.label_local)
            {
                axes.push((witness.label_local, witness.label, axis_index, domain.axes[axis_index].ty));
            }
        }
        for candidate in self
            .context
            .body_tables
            .reduction_group_key_candidates
            .iter()
        {
            if candidate.expr != expr_id {
                continue;
            }
            if let Some(axis_index) = domain
                .axes
                .iter()
                .position(|axis| axis.name == candidate.name)
                && !axes
                    .iter()
                    .any(|(def_id, _, _, _)| *def_id == candidate.def_id)
            {
                axes.push((candidate.def_id, candidate.name, axis_index, domain.axes[axis_index].ty));
            }
        }
        axes
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_virtual_group_keys(
        &mut self,
        group: &HirExpression,
        source: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        plan: &crate::lower::virtual_space_lane::VirtualSpacePlan,
        expr_id: radix_hir::HirId,
        result_ty: TypeId,
        span: Span,
    ) -> Option<(MirFilumGroupOp, Vec<MirOperand>)> {
        let named_axes = self.virtual_space_named_axes(expr_id, &plan.spec);
        let keys = radix_hir::reduction_group_keys(group);
        let uses_named = !named_axes.is_empty()
            && keys.iter().any(|key| {
                matches!(key.kind, radix_hir::HirExpressionKind::Path(id)
                    if named_axes.iter().any(|(def_id, _, _, _)| *def_id == id))
            });
        if !uses_named {
            return self.lower_filum_group_keys(group, source, coordinates, result_ty, span);
        }
        let (result_element_ty, shape) = if let Type::Tensor(element, shape) = self.normalized_type(result_ty) {
            (*element, *shape)
        } else {
            self.errors
                .push(MirError::not_yet(span, "grouped grid reduction result before tensor lowering"));
            return None;
        };
        let (dimensions, rank) = if let Some(literal_dimensions) = i64s_from_literal_index(shape, self.types) {
            let Ok(dimensions) = literal_dimensions
                .into_iter()
                .map(u64::try_from)
                .collect::<Result<Vec<_>, _>>()
            else {
                self.errors
                    .push(MirError::not_yet(span, "grouped grid reduction result extent is outside u64"));
                return None;
            };
            let rank = dimensions.len();
            (dimensions, rank)
        } else {
            self.errors.push(MirError::not_yet(
                span,
                "grouped virtual space reduction requires literal result extents",
            ));
            return None;
        };
        if rank != keys.len() {
            self.errors
                .push(MirError::unsupported(span, "grouped grid reduction shape/key rank mismatch"));
            return None;
        }
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let mut used = vec![false; plan.rank()];
        let mut args = Vec::with_capacity(keys.len());
        let mut key_plans = Vec::with_capacity(keys.len());
        for key in keys {
            let radix_hir::HirExpressionKind::Path(id) = key.kind else {
                self.errors.push(MirError::unsupported(
                    key.span,
                    "named virtual space group key must be a bare axis binding",
                ));
                return None;
            };
            let Some(axis_index) = named_axes
                .iter()
                .find(|(def_id, _, _, _)| *def_id == id)
                .map(|(_, _, axis_index, _)| *axis_index)
                .or_else(|| coordinates.iter().position(|(coord_id, _)| *coord_id == id))
            else {
                self.errors.push(MirError::unsupported(
                    key.span,
                    "named virtual space group key does not match any space axis",
                ));
                return None;
            };
            if axis_index >= plan.rank() || used[axis_index] {
                self.errors
                    .push(MirError::unsupported(key.span, "duplicate or out-of-range grouped axis key"));
                return None;
            }
            used[axis_index] = true;
            let function = self.lower_virtual_positional_key_function(plan.rank(), axis_index, integer, span)?;
            args.push(MirOperand::Constant(MirConstant::Function(function)));
            key_plans.push(MirFilumGroupKey { captures: 0, key_ty: integer });
        }
        Some((
            MirFilumGroupOp { dimensions, result_element_ty: MirType::semantic(result_element_ty), keys: key_plans },
            args,
        ))
    }

    fn lower_virtual_positional_key_function(
        &mut self,
        rank: usize,
        axis_index: usize,
        integer: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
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
        for _ in 0..rank {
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
        let selected = nested.storage.params.get(axis_index)?.local;
        nested.terminate_current(
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(selected)))),
            span,
        );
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
            return_ty: integer,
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
        Some(id)
    }

    /// Lower one or more observed-group key expressions into a single MIR operand:
    /// the scalar key directly when `keys.len() == 1`, or a positional `Tuple`
    /// aggregate matching authored `per [...]` slot order when `keys.len() >= 2`.
    pub(super) fn lower_observed_group_key_operand(
        &mut self,
        group: &HirExpression,
        map_key_ty: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        let group_keys = radix_hir::reduction_group_keys(group);
        if group_keys.len() == 1 {
            let key_expr = group_keys[0];
            let raw_key = self.lower_expr_value(key_expr)?;
            let key_mir_ty = MirType::semantic(map_key_ty);
            return Some(match key_expr.ty {
                Some(from_ty) => self.convert_space_operand(raw_key, from_ty, key_mir_ty, key_expr.span)?,
                None => raw_key,
            });
        }
        let slot_tys = match self.normalized_type(map_key_ty) {
            Type::Tuple(elems) if elems.len() == group_keys.len() => elems.clone(),
            _ => {
                self.errors.push(MirError::unsupported(
                    span,
                    "multi-key observed-group reduction requires a tuple key matching key count",
                ));
                return None;
            }
        };
        let mut fields = Vec::with_capacity(group_keys.len());
        for (key_expr, slot_ty) in group_keys.iter().zip(slot_tys) {
            let raw_key = self.lower_expr_value(key_expr)?;
            let slot_mir_ty = MirType::semantic(slot_ty);
            let val = match key_expr.ty {
                Some(from_ty) => self.convert_space_operand(raw_key, from_ty, slot_mir_ty, key_expr.span)?,
                None => raw_key,
            };
            fields.push(MirAggregateItem::Operand(val));
        }
        Some(self.construct_temp(
            MirAggregateKind::Tuple,
            MirAggregateFields::Ordered(fields),
            MirType::semantic(map_key_ty),
            span,
        ))
    }
    fn bind_space_reduction_named_axes(
        &mut self,
        expr_id: radix_hir::HirId,
        descriptor: &SpaceLoweringDescriptor,
        axis_locals: &[MirLocalId],
        span: Span,
    ) -> Option<()> {
        let labels = self
            .context
            .body_tables
            .reduction_labeled_coordinates
            .clone();
        for witness in labels.iter() {
            if witness.expr != expr_id || witness.stmt_id.is_some() {
                continue;
            }
            let Some(axis_index) = descriptor
                .spec
                .axes
                .iter()
                .position(|axis| axis.name == witness.label)
            else {
                self.errors
                    .push(MirError::unsupported(span, "labeled reduction axis not found in space"));
                return None;
            };
            let axis_ty = MirType::semantic(descriptor.spec.axes[axis_index].ty);
            self.bindings.insert(
                witness.label_local,
                LocalBinding { local: axis_locals[axis_index], ty: axis_ty },
            );
        }
        let candidates = self
            .context
            .body_tables
            .reduction_group_key_candidates
            .clone();
        for candidate in candidates.iter() {
            if candidate.expr != expr_id {
                continue;
            }
            let Some(axis_index) = descriptor
                .spec
                .axes
                .iter()
                .position(|axis| axis.name == candidate.name)
            else {
                self.errors
                    .push(MirError::unsupported(span, "named group key axis not found in space"));
                return None;
            };
            let axis_ty = MirType::semantic(descriptor.spec.axes[axis_index].ty);
            self.bindings
                .insert(candidate.def_id, LocalBinding { local: axis_locals[axis_index], ty: axis_ty });
        }
        Some(())
    }

    pub(super) fn init_observed_group_map(&mut self, result_ty: MirType, span: Span) -> MirLocalId {
        let map_local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: map_local, name: None, ty: result_ty, mutable: true, span });
        let empty = self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(Vec::new()), result_ty, span);
        self.assign(MirPlace::local(map_local), empty, result_ty, span);
        map_local
    }

    fn emit_observed_group_extremum_take(
        &mut self,
        prev: MirOperand,
        candidate: MirOperand,
        cmp: MirBinOp,
        is_float: bool,
        span: Span,
    ) -> MirOperand {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let better = self.binary_temp(cmp, candidate.clone(), prev.clone(), boolean, span);
        if !is_float {
            return better;
        }
        let prev_nan = self.binary_temp(MirBinOp::NotEq, prev.clone(), prev, boolean, span);
        let val_num = self.binary_temp(MirBinOp::Eq, candidate.clone(), candidate, boolean, span);
        let replaces_nan = self.binary_temp(MirBinOp::And, prev_nan, val_num, boolean, span);
        self.binary_temp(MirBinOp::Or, better, replaces_nan, boolean, span)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_observed_group_map_update(
        &mut self,
        map_local: MirLocalId,
        key_val: MirOperand,
        term_val: MirOperand,
        term_id: TypeId,
        value_ty: TypeId,
        op: radix_hir::HirReductionOp,
        span: Span,
    ) -> Option<()> {
        use radix_hir::HirReductionOp as Op;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Void));
        let value_mir_ty = MirType::semantic(value_ty);
        let map_op = MirOperand::Place(MirPlace::local(map_local));
        let done_bb = self.fresh_block(span);

        if op == Op::Count {
            let zero = self.space_axis_int_constant(0, value_ty, span)?;
            let one = self.space_axis_int_constant(1, value_ty, span)?;
            let already = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![map_op.clone(), key_val.clone()],
                boolean,
                span,
            );
            let existing_bb = self.fresh_block(span);
            let insert_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: already, then_block: existing_bb, else_block: insert_bb },
                span,
            );
            self.switch_to(existing_bb);
            let inc_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: term_val.clone(), then_block: inc_bb, else_block: done_bb },
                span,
            );
            self.switch_to(inc_bb);
            let prev = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![map_op.clone(), key_val.clone()],
                value_mir_ty,
                span,
            );
            let next = self.binary_temp(MirBinOp::Add, prev, one.clone(), value_mir_ty, span);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map_op.clone(), key_val.clone(), next],
                vacuum,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done_bb), span);

            self.switch_to(insert_bb);
            let ins_one_bb = self.fresh_block(span);
            let ins_zero_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: term_val, then_block: ins_one_bb, else_block: ins_zero_bb },
                span,
            );
            self.switch_to(ins_one_bb);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map_op.clone(), key_val.clone(), one],
                vacuum,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
            self.switch_to(ins_zero_bb);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map_op, key_val, zero],
                vacuum,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
            self.switch_to(done_bb);
            return Some(());
        }

        if let (Type::Option(term_inner), Type::Option(value_inner)) =
            (self.normalized_type(term_id).clone(), self.normalized_type(value_ty).clone())
        {
            let value_inner_mir_ty = MirType::semantic(value_inner);
            let term_present =
                self.assign_temp(MirValueKind::Option(MirOptionOp::IsNotNil(term_val.clone())), boolean, span);
            let term_some_bb = self.fresh_block(span);
            let term_none_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: term_present,
                    then_block: term_some_bb,
                    else_block: term_none_bb,
                },
                span,
            );

            // Absent measure: omit from numerical fold, but preserve key with `null` if unseen.
            self.switch_to(term_none_bb);
            let already_none = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![map_op.clone(), key_val.clone()],
                boolean,
                span,
            );
            let insert_none_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: already_none, then_block: done_bb, else_block: insert_none_bb },
                span,
            );
            self.switch_to(insert_none_bb);
            let none_val = self.assign_temp(MirValueKind::Option(MirOptionOp::None), value_mir_ty, span);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map_op.clone(), key_val.clone(), none_val],
                vacuum,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done_bb), span);

            // Present measure: initialize key if unseen or previously `null`, otherwise fold.
            self.switch_to(term_some_bb);
            let unwrapped = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: term_val, mode: MirOptionUnwrapMode::Assume }),
                MirType::semantic(term_inner),
                span,
            );
            let val_inner = self.convert_space_operand(unwrapped, term_inner, value_inner_mir_ty, span)?;
            let val_some =
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(val_inner.clone())), value_mir_ty, span);
            let already = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![map_op.clone(), key_val.clone()],
                boolean,
                span,
            );
            let existing_bb = self.fresh_block(span);
            let insert_some_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: already, then_block: existing_bb, else_block: insert_some_bb },
                span,
            );
            self.switch_to(existing_bb);
            let prev_opt = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![map_op.clone(), key_val.clone()],
                value_mir_ty,
                span,
            );
            let prev_present =
                self.assign_temp(MirValueKind::Option(MirOptionOp::IsNotNil(prev_opt.clone())), boolean, span);
            let combine_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: prev_present,
                    then_block: combine_bb,
                    else_block: insert_some_bb,
                },
                span,
            );
            self.switch_to(combine_bb);
            let prev_inner = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: prev_opt, mode: MirOptionUnwrapMode::Assume }),
                value_inner_mir_ty,
                span,
            );
            match op {
                Op::Sum | Op::Product => {
                    let bin_op = if op == Op::Sum { MirBinOp::Add } else { MirBinOp::Mul };
                    let combined = self.binary_temp(bin_op, prev_inner, val_inner, value_inner_mir_ty, span);
                    let combined_opt =
                        self.assign_temp(MirValueKind::Option(MirOptionOp::Some(combined)), value_mir_ty, span);
                    self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Put),
                        vec![map_op.clone(), key_val.clone(), combined_opt],
                        vacuum,
                        span,
                    );
                    self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
                }
                Op::Min | Op::Max => {
                    let cmp = if op == Op::Max { MirBinOp::Gt } else { MirBinOp::Lt };
                    let is_float = self.is_float_space_type(value_inner);
                    let take = self.emit_observed_group_extremum_take(prev_inner, val_inner, cmp, is_float, span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: take, then_block: insert_some_bb, else_block: done_bb },
                        span,
                    );
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(span, "named-key space reduction operator"));
                    return None;
                }
            }
            self.switch_to(insert_some_bb);
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Put),
                vec![map_op, key_val, val_some],
                vacuum,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
            self.switch_to(done_bb);
            return Some(());
        }

        let term_converted = self.convert_space_operand(term_val, term_id, value_mir_ty, span)?;
        let already = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Contains),
            vec![map_op.clone(), key_val.clone()],
            boolean,
            span,
        );
        let existing_bb = self.fresh_block(span);
        let insert_bb = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: already, then_block: existing_bb, else_block: insert_bb },
            span,
        );
        self.switch_to(existing_bb);
        let prev = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![map_op.clone(), key_val.clone()],
            value_mir_ty,
            span,
        );
        match op {
            Op::Sum | Op::Product => {
                let bin_op = if op == Op::Sum { MirBinOp::Add } else { MirBinOp::Mul };
                let combined = self.binary_temp(bin_op, prev, term_converted.clone(), value_mir_ty, span);
                self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Put),
                    vec![map_op.clone(), key_val.clone(), combined],
                    vacuum,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
            }
            Op::Min | Op::Max => {
                let cmp = if op == Op::Max { MirBinOp::Gt } else { MirBinOp::Lt };
                let is_float = self.is_float_space_type(value_ty);
                let take = self.emit_observed_group_extremum_take(prev, term_converted.clone(), cmp, is_float, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: take, then_block: insert_bb, else_block: done_bb },
                    span,
                );
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "named-key space reduction operator"));
                return None;
            }
        }
        self.switch_to(insert_bb);
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Put),
            vec![map_op, key_val, term_converted],
            vacuum,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(done_bb), span);
        self.switch_to(done_bb);
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_space_named_group_reduction(
        &mut self,
        reduction: ReductionExpr<'_>,
        descriptor: &SpaceLoweringDescriptor,
        capacity: i64,
        point_ty: MirType,
        group: &HirExpression,
        key_ty: TypeId,
        value_ty: TypeId,
        body: &HirBlock,
        binding: &(DefId, Symbol),
        term_id: TypeId,
        term_ty: MirType,
        result_ty: MirType,
    ) -> Option<MirOperand> {
        let ReductionExpr { op, coordinates, filter, conversion, identity, expr, .. } = reduction;
        if identity.is_some() {
            self.errors
                .push(MirError::not_yet(expr.span, "named-key grouped reduction coalesce"));
            return None;
        }
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let map_local = self.init_observed_group_map(result_ty, expr.span);
        if descriptor.is_empty() || descriptor.is_constantly_false {
            return Some(MirOperand::Place(MirPlace::local(map_local)));
        }
        let after = self.fresh_block(expr.span);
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
            builder.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, expr.span)?;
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
            let mut axis_locals = Vec::with_capacity(descriptor.rank());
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
                let value = builder.lower_space_axis_nested_at(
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
                axis_locals.push(local);
            }
            builder.bind_space_reduction_named_axes(expr.id, descriptor, &axis_locals, expr.span)?;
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
            let fields = axes
                .into_iter()
                .map(|place| MirAggregateItem::Operand(MirOperand::Place(place)))
                .collect();
            let point_value = builder.construct_temp(
                MirAggregateKind::Point,
                MirAggregateFields::Ordered(fields),
                point_ty,
                expr.span,
            );
            builder.assign(MirPlace::local(point), point_value, point_ty, expr.span);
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
            if let Some(filter) = filter {
                let value = builder.lower_expr_value(filter)?;
                let admitted = builder.fresh_block(filter.span);
                builder.terminate_current(
                    MirTerminatorKind::Branch { condition: value, then_block: admitted, else_block: increment },
                    filter.span,
                );
                builder.switch_to(admitted);
            }
            let term_local = builder.next_local_id();
            builder.storage.locals.push(MirLocalDecl {
                id: term_local,
                name: None,
                ty: term_ty,
                mutable: true,
                span: expr.span,
            });
            let yielded = builder.fresh_block(expr.span);
            builder.with_breakable(Some(yielded), after, None, None, |builder| {
                builder.with_return_target(
                    super::super::super::ReturnTarget::ThreadCapture(FilumCapture {
                        term_result: term_local,
                        ty: term_ty,
                    }),
                    |builder| builder.visit_block(body),
                );
            });
            builder.terminate_open_current(MirTerminatorKind::Goto(yielded), expr.span);
            builder.switch_to(yielded);
            let key_val = builder.lower_observed_group_key_operand(group, key_ty, expr.span)?;
            builder.emit_observed_group_map_update(
                map_local,
                key_val,
                MirOperand::Place(MirPlace::local(term_local)),
                term_id,
                value_ty,
                op,
                expr.span,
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
        Some(MirOperand::Place(MirPlace::local(map_local)))
    }

    pub(super) fn lower_field_reduction(&mut self, reduction: ReductionExpr<'_>) -> Option<MirOperand> {
        let ReductionExpr { op, source, coordinates, binding, filter, body, identity, expr, .. } = reduction;
        if !reduction.lockstep.is_empty() || reduction.filum.is_some() {
            self.errors
                .push(MirError::not_yet(expr.span, "field reduction form"));
            return None;
        }
        if identity.is_some() {
            self.errors
                .push(MirError::not_yet(expr.span, "named-key grouped reduction coalesce"));
            return None;
        }
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        let Type::Field { domain, element, layout } = self.normalized_type(source_ty).clone() else {
            return None;
        };
        let Some(group) = reduction.group else {
            self.errors
                .push(MirError::not_yet(expr.span, "ungrouped field reduction"));
            return None;
        };
        let Some(Type::Map(key_ty, value_ty)) = expr.ty.map(|ty| self.normalized_type(ty).clone()) else {
            self.errors
                .push(MirError::not_yet(expr.span, "field reduction requires observed-key map result"));
            return None;
        };
        self.validate_observed_group_map(group, key_ty, op, expr.span)?;
        let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&domain) else {
            self.errors.push(MirError::not_yet(
                source.span,
                "field reduction requires a concrete space domain",
            ));
            return None;
        };
        let Ok(descriptor) = SpaceLoweringDescriptor::from_spec(&spec, self.types) else {
            self.errors.push(MirError::not_yet(
                source.span,
                "field reduction requires a concrete dense layout",
            ));
            return None;
        };
        let Ok(capacity) = i64::try_from(descriptor.capacity()) else {
            self.errors.push(MirError::not_yet(
                source.span,
                "field reduction capacity exceeds host index range",
            ));
            return None;
        };
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let result_ty = MirType::semantic(expr.ty?);
        let elem_ty = MirType::semantic(element);
        let Some(list_ty_id) = radix_semantic_core::lista_tensor_conversio::lista_numerus_type(self.types) else {
            self.errors
                .push(MirError::missing_type(expr.span, "field reduction coordinate list wrapper"));
            return None;
        };
        let list_ty = MirType::semantic(list_ty_id);
        if matches!(layout, radix_types::FieldLayout::Compact) {
            self.require_supported_compact_field(&domain, element, expr.span)?;
        } else {
            self.require_supported_masked_field(&domain, element, expr.span)?;
        }
        let map_local = self.init_observed_group_map(result_ty, expr.span);
        if descriptor.is_empty() || descriptor.is_constantly_false {
            return Some(MirOperand::Place(MirPlace::local(map_local)));
        }
        let receiver_val = self.lower_expr_value(source)?;
        let receiver_ty = MirType::semantic(source_ty);
        let receiver_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: receiver_local,
            name: None,
            ty: receiver_ty,
            mutable: false,
            span: source.span,
        });
        self.assign(MirPlace::local(receiver_local), receiver_val, receiver_ty, source.span);
        let term_id = if let Some(body) = body {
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
        let term_ty = MirType::semantic(term_id);
        let after = self.fresh_block(expr.span);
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
            let compact_ordinal = matches!(layout, radix_types::FieldLayout::Compact).then(|| {
                let local = builder.next_local_id();
                builder.storage.locals.push(MirLocalDecl {
                    id: local,
                    name: None,
                    ty: integer,
                    mutable: true,
                    span: expr.span,
                });
                builder.assign(
                    MirPlace::local(local),
                    MirOperand::Constant(MirConstant::Int(0)),
                    integer,
                    expr.span,
                );
                local
            });
            builder.emit_space_axis_uniqueness_checks(&descriptor.spec.axes, expr.span)?;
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
            let mut axis_locals = Vec::with_capacity(descriptor.rank());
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
                let value = builder.lower_space_axis_nested_at(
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
                axis_locals.push(local);
            }
            builder.bind_space_reduction_named_axes(expr.id, &descriptor, &axis_locals, expr.span)?;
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
            let coord = if let Some(ord_local) = compact_ordinal {
                let ord_op = MirOperand::Place(MirPlace::local(ord_local));
                let coord_arr = builder.construct_temp(
                    MirAggregateKind::Array,
                    MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(ord_op.clone())]),
                    list_ty,
                    expr.span,
                );
                // Advance compact ordinal immediately after membership admission so a
                // filtered-out member never shifts subsequent members' storage indices.
                let next_ord = builder.binary_temp(
                    MirBinOp::Add,
                    ord_op,
                    MirOperand::Constant(MirConstant::Int(1)),
                    integer,
                    expr.span,
                );
                builder.assign(MirPlace::local(ord_local), next_ord, integer, expr.span);
                coord_arr
            } else {
                let items = positions
                    .into_iter()
                    .map(|p| MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(p))))
                    .collect();
                builder.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(items), list_ty, expr.span)
            };
            let elem_val = builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![MirOperand::Place(MirPlace::local(receiver_local)), coord],
                elem_ty,
                expr.span,
            );
            if let Some(binding) = binding {
                let elem_local = builder.next_local_id();
                builder.storage.locals.push(MirLocalDecl {
                    id: elem_local,
                    name: Some(binding.1),
                    ty: elem_ty,
                    mutable: false,
                    span: expr.span,
                });
                builder.assign(MirPlace::local(elem_local), elem_val.clone(), elem_ty, expr.span);
                builder
                    .bindings
                    .insert(binding.0, LocalBinding { local: elem_local, ty: elem_ty });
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
            let term_val = if let Some(body) = body {
                let term_local = builder.next_local_id();
                builder.storage.locals.push(MirLocalDecl {
                    id: term_local,
                    name: None,
                    ty: term_ty,
                    mutable: true,
                    span: expr.span,
                });
                let yielded = builder.fresh_block(expr.span);
                builder.with_breakable(Some(yielded), after, None, None, |builder| {
                    builder.with_return_target(
                        super::super::super::ReturnTarget::ThreadCapture(FilumCapture {
                            term_result: term_local,
                            ty: term_ty,
                        }),
                        |builder| builder.visit_block(body),
                    );
                });
                builder.terminate_open_current(MirTerminatorKind::Goto(yielded), expr.span);
                builder.switch_to(yielded);
                MirOperand::Place(MirPlace::local(term_local))
            } else {
                elem_val
            };
            let key_val = builder.lower_observed_group_key_operand(group, key_ty, expr.span)?;
            builder.emit_observed_group_map_update(map_local, key_val, term_val, term_id, value_ty, op, expr.span)?;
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
        Some(MirOperand::Place(MirPlace::local(map_local)))
    }
}
