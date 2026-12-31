//! Conversions (`conversio`): sources, recovery regions, implicit checked stores,
//! struct defaults, and handled runtime conversion helpers.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Lower an analyzed conversion or implicit store to explicit MIR.
    ///
    /// `target`/symbols use the builder's arenas; `expr` supplies the result type. `implicit` marks
    /// a trapping store, bypassing handlers. `recovery` is a fallback except for padded snapshots,
    /// where it is an eager fill. Register/tensor and interval paths precede ordinary `Convert`.
    /// Recovery-free authored conversions under a handler use a helper; call-containing fallbacks
    /// use detached regions. Registered rows live in `conversio_route.rs`. Declared defaults for
    /// `valor`/`json` sources evaluate after source/shape lowering, before fallback/helper emission.
    /// Failed children or missing facts return `None` without rollback; final validation certifies
    /// the conversion, not this emitter.
    pub(in crate::lower) fn lower_conversio(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        implicit: Option<radix_hir::HirStoreSite>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if implicit.is_some()
            && let Some(folded) = self.fold_word_store_constant(source, target)
        {
            // A bare integer constant loses the policy type at aggregate validation.
            return Some(self.assign_temp(MirValueKind::Operand(folded), MirType::semantic(target), expr.span));
        }
        let source_ty = MirType::semantic(
            self.types
                .peel_access_marker(self.expr_ty(source)?.semantic_id())
                .1,
        );
        let source_type_id = source_ty.semantic_id();
        // A conversion assignment expression has the type of its destination expression,
        // which can carry a mutable access marker. The conversion itself produces the
        // destination's value type, supplied by assignment-place lowering. The shaped `↞`
        // assignment shares that destination-typed rule.
        let ty = if matches!(
            expr.kind,
            HirExpressionKind::ConversionAssign { .. } | HirExpressionKind::ShapedConversionAssign { .. }
        ) {
            MirType::semantic(target)
        } else {
            self.expr_ty(expr)?
        };
        let target = self.materialized_conversio_target(target, ty);
        if matches!(
            expr.kind,
            HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_)
        ) {
            let operand = self.lower_expr_value(source)?;
            let (operand, recovery) = if let Some(recovery) = recovery {
                // Capture the source before evaluating the default, including paths
                // and projections whose storage the default could rebind.
                let operand = self.assign_temp(MirValueKind::Operand(operand), source_ty, source.span);
                // Only a read-only default (a literal or a named place) may be evaluated
                // up front: an index, an operator or a call could fail or run before any
                // element converts, so it is refused instead of being evaluated eagerly.
                if !radix_hir::visit::expr_is_eager_safe_read(recovery) {
                    self.errors
                        .push(MirError::unsupported(expr.span, "shaped conversion default must be eager"));
                    return None;
                }
                let default = self.lower_expr_value(recovery)?;
                (operand, Some(default))
            } else {
                (operand, None)
            };
            let span = expr.span;
            if recovery.is_none() && !self.is_device_lowering() {
                if let Some(error_ty) = self.conversion_edge(source_type_id, target, false, span) {
                    let (helper, _) = self.push_conversio_helper(
                        MirConversionFlavor::Shaped,
                        &[source_ty],
                        target,
                        params,
                        ty,
                        error_ty,
                        &[],
                        span,
                    )?;
                    return self.lower_failable_call(
                        MirCallee::Function(helper),
                        vec![operand],
                        ty,
                        error_ty,
                        None,
                        span,
                    );
                }
                if let Some(handler) = self
                    .scopes
                    .handlers
                    .last()
                    .cloned()
                    .filter(|handler| self.conversion_has_handler_edge(handler, source_type_id, target, false))
                {
                    return self.lower_handled_conversio(HandledConversio {
                        flavor: MirConversionFlavor::Shaped,
                        source: operand,
                        shape: None,
                        source_ty,
                        faber_served: false,
                        target,
                        params,
                        return_ty: ty,
                        struct_defaults: Vec::new(),
                        handler,
                        span,
                    });
                }
            }
            return Some(self.emit_shaped_conversion(operand, source_ty, ty, params, recovery, span));
        }
        if let Some(site) = implicit.as_ref()
            && matches!(source.kind, HirExpressionKind::Reduction { .. })
            && let (Type::Option(src), Type::Option(dst)) =
                (self.normalized_type(source_type_id), self.normalized_type(target))
            && matches!(
                self.normalized_type(*src),
                Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::SignedBits(128))
            )
            && matches!(self.normalized_type(*dst), Type::Primitive(Primitive::Int | Primitive::Signed))
        {
            let src = *src;
            let dst = *dst;
            return self.lower_optional_reduction_store(source, src, dst, ty, site.clone(), expr.span);
        }
        // A record and a genus with the same fields convert field by field in
        // either direction. Lower the pair as an ordinary construction so every
        // MIR backend runs it instead of refusing a generic runtime conversion.
        match (
            self.normalized_type(source_type_id).clone(),
            self.normalized_type(target).clone(),
        ) {
            (Type::Record(_), Type::Struct(def_id)) => {
                return self.lower_record_to_genus_conversio(source, def_id, expr);
            }
            (Type::Struct(def_id), Type::Record(fields)) => {
                return self.lower_genus_to_record_conversio(source, def_id, &fields, expr);
            }
            _ => {}
        }
        if recovery.is_none()
            && matches!(self.normalized_type(source_type_id), Type::Range(..))
            && matches!(self.normalized_type(target), Type::Array(_) | Type::Tensor(_, _))
        {
            let source = self.lower_expr_value(source)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalMaterialize),
                vec![source],
                ty,
                expr.span,
            ));
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_vector_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Matrix(_, _))
            && matches!(self.normalized_type(source_type_id), Type::Tensor(_, _))
        {
            return self.lower_tensor_to_matrix_conversio(source, target, ty, expr.span);
        }
        if recovery.is_none() {
            match (
                self.normalized_type(source_type_id).clone(),
                self.normalized_type(target).clone(),
            ) {
                (Type::Vector(src_elem, _), Type::Vector(dst_elem, width)) if src_elem != dst_elem => {
                    if let Some(lanes) = radix_semantic_core::literal_vector_width(width, self.types) {
                        let src_val = self.lower_expr_value(source)?;
                        let src_place = self.value_base_place(src_val, source_ty, source.span);
                        let src_elem_ty = MirType::semantic(src_elem);
                        let dst_elem_ty = MirType::semantic(dst_elem);
                        let mut fields = Vec::with_capacity(usize::from(lanes));
                        for lane in 0..lanes {
                            let elem = vector_lane_operand(&src_place, lane);
                            let converted = self.runtime_call_value(
                                MirIntrinsic::Convert(MirConversion {
                                    store: implicit.clone(),
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: src_elem_ty,
                                    target_ty: dst_elem_ty,
                                    params: params.to_vec(),
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                vec![elem],
                                dst_elem_ty,
                                expr.span,
                            );
                            fields.push(MirAggregateItem::Operand(converted));
                        }
                        return Some(self.construct_temp(
                            MirAggregateKind::Vector,
                            MirAggregateFields::Ordered(fields),
                            ty,
                            expr.span,
                        ));
                    }
                }
                (Type::Matrix(src_elem, _), Type::Matrix(dst_elem, shape)) if src_elem != dst_elem => {
                    if let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types) {
                        let src_val = self.lower_expr_value(source)?;
                        let src_place = self.value_base_place(src_val, source_ty, source.span);
                        let src_elem_ty = MirType::semantic(src_elem);
                        let dst_elem_ty = MirType::semantic(dst_elem);
                        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
                        for row in 0..rows {
                            for column in 0..columns {
                                let elem = matrix_cell_operand(&src_place, row, column);
                                let converted = self.runtime_call_value(
                                    MirIntrinsic::Convert(MirConversion {
                                        store: implicit.clone(),
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: src_elem_ty,
                                        target_ty: dst_elem_ty,
                                        params: params.to_vec(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    vec![elem],
                                    dst_elem_ty,
                                    expr.span,
                                );
                                fields.push(MirAggregateItem::Operand(converted));
                            }
                        }
                        return Some(self.construct_temp(
                            MirAggregateKind::Matrix,
                            MirAggregateFields::Ordered(fields),
                            ty,
                            expr.span,
                        ));
                    }
                }
                _ => {}
            }
        }
        if recovery.is_none()
            && matches!(self.normalized_type(target), Type::Vector(_, _))
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_array(elements, expr, MirAggregateKind::Vector);
        }
        if recovery.is_none()
            && let Type::Matrix(_, shape) = self.normalized_type(target).clone()
            && let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types)
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_matrix_from_nested_lista(elements, rows, columns, ty, expr);
        }
        // Padded snapshots interpret recovery as an eager fill value, so they must precede the
        // ordinary fallback route even when a recovery expression is present.
        if self
            .padded_snapshot_elem(source, source_type_id, target)
            .is_some()
        {
            let payload_ty = self.tensor_conversion_payload_ty(target, ty);
            let value = self.lower_bounded_lista_to_padded_tensor_conversio(
                source,
                source_type_id,
                target,
                payload_ty,
                recovery,
                expr.span,
            )?;
            return Some(self.wrap_tensor_conversion(value, payload_ty, ty, expr.span));
        }
        // The exact flat row shares the analysis verdict: validator-passing sources, and flat
        // literals whose cells adopt the tensor element (the analysis admission for untyped
        // constants), lower through TensorFromFlat. Everything else keeps the generic route.
        if recovery.is_none()
            && (validate_lista_to_tensor_source(source_type_id, target, self.types).is_ok()
                || flat_literal_adopts_tensor_element(source, target, self.types))
        {
            let payload_ty = self.tensor_conversion_payload_ty(target, ty);
            let value = self.lower_lista_to_tensor_conversio(source, target, payload_ty, expr.span)?;
            return Some(self.wrap_tensor_conversion(value, payload_ty, ty, expr.span));
        }
        if recovery.is_none() && analyze_rectangular_lista_literal(source, target, self.types).is_ok() {
            let payload_ty = self.tensor_conversion_payload_ty(target, ty);
            let value =
                self.lower_rectangular_lista_literal_to_tensor_conversio(source, target, payload_ty, expr.span)?;
            return Some(self.wrap_tensor_conversion(value, payload_ty, ty, expr.span));
        }

        if recovery.is_none()
            && let Some(ok) = self.validate_compact_field_conversion(source_type_id, target, expr.span)
            && !ok
        {
            return None;
        }
        // Runtime axes come from the declared target, but result validation uses the expression's
        // solved type. Keep those identities separate when supplying an explicit shape operand.
        let declared_target = target;
        let runtime_extent_tensor = self.is_octeti_runtime_extent_tensor(source_type_id, declared_target);
        let target = if runtime_extent_tensor {
            ty.semantic_id()
        } else {
            declared_target
        };
        let source_operand = self.lower_conversio_source(source, target)?;
        let conversion_source_ty = self.lowered_conversio_source_ty(source, &source_operand, source_type_id, target);
        // Read before `source` is shadowed by its operand: the checker derives the
        // stream failure payload from this same expression's shape.
        let faber_served = self.source_is_faber_served(source);
        let source = source_operand;
        let shape = if runtime_extent_tensor {
            Some(self.lower_octeti_tensor_shape(source.clone(), declared_target, expr.span)?)
        } else {
            None
        };
        let struct_defaults = self.valor_genus_struct_defaults(source_type_id, target, expr.span)?;
        let conversion_block = self.storage.frontier.current();
        let lowered_recovery = match recovery {
            Some(recovery) => Some(self.lower_conversio_recovery(recovery, expr.span)?),
            None => None,
        };
        // Explicit runtime conversions have the same recoverable error edge as failable calls.
        // Give that edge the active capture's checker-selected error type, then let the common
        // failable-call router choose the innermost trap/handler by lexical depth.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && let Some(error_ty) = self.conversion_edge(source_type_id, target, faber_served, expr.span)
        {
            let param_tys: Vec<MirType> = std::iter::once(conversion_source_ty)
                .chain(shape.as_ref().map(|(_, ty)| *ty))
                .collect();
            let (helper, default_args) = self.push_conversio_helper(
                MirConversionFlavor::Runtime,
                &param_tys,
                target,
                params,
                ty,
                error_ty,
                &struct_defaults,
                expr.span,
            )?;
            let args: Vec<MirOperand> = std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(default_args)
                .collect();
            return self.lower_failable_call(MirCallee::Function(helper), args, ty, error_ty, None, expr.span);
        }
        // Implicit stores trap; only authored conversions take this recoverable handler route.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && let Some(handler) = self.scopes.handlers.last().cloned().filter(|handler| {
                self.scopes
                    .traps
                    .last()
                    .is_none_or(|trap| handler.depth > trap.depth)
                    && self.conversion_has_handler_edge(handler, source_type_id, target, faber_served)
            })
        {
            return self.lower_handled_conversio(HandledConversio {
                flavor: MirConversionFlavor::Runtime,
                source,
                shape,
                source_ty: conversion_source_ty,
                faber_served,
                target,
                params,
                return_ty: ty,
                struct_defaults,
                handler,
                span: expr.span,
            });
        }
        // Conversation failure data is `valor`; adapt it on a helper error edge only when no
        // active capture owns the failure and a direct declared-channel conversion row exists.
        if lowered_recovery.is_none()
            && implicit.is_none()
            && self.scopes.traps.is_empty()
            && let Some(row) = self.sermo_failure_row(source_type_id)
        {
            let param_tys: Vec<MirType> = std::iter::once(conversion_source_ty)
                .chain(shape.as_ref().map(|(_, ty)| *ty))
                .collect();
            let value_ty = MirType::semantic(self.types.primitive(Primitive::Value));
            let (helper, default_args) = self.push_conversio_helper(
                MirConversionFlavor::Runtime,
                &param_tys,
                target,
                params,
                ty,
                value_ty,
                &struct_defaults,
                expr.span,
            )?;
            let args: Vec<MirOperand> = std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(default_args)
                .collect();
            return self.lower_failable_call(MirCallee::Function(helper), args, ty, value_ty, Some(row), expr.span);
        }
        // An argument store whose witness ends name the callee's generic parameters cannot be
        // lowered here: the caller is still evaluating the arguments that bind them. Defer the
        // checked store to the call's shape check, where every argument operand is available.
        if let Some(store) = implicit.as_ref()
            && store.kind == radix_hir::HirStoreKind::Argument
            && shape.is_none()
            && self.active_witness_call_frame().is_some()
            && self.witness_store_target_needs_call_witness(target)
        {
            let ordinal = self.scopes.witness_calls.active_argument_ordinal()?;
            self.scopes.witness_calls.push_pending(PendingWitnessArg {
                ordinal,
                value: source.clone(),
                target,
                source_ty: conversion_source_ty,
                params: params.to_vec(),
                site: store.clone(),
                span: expr.span,
            });
            return Some(source);
        }
        let witness_bounds = if implicit.is_some() {
            self.lower_witness_store_bounds(target, expr.span)?
        } else {
            Vec::new()
        };
        let result = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: implicit,
                flavor: MirConversionFlavor::Runtime,
                source_ty: conversion_source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: lowered_recovery
                    .as_ref()
                    .map(|(operand, _)| operand.clone()),
                recovery_block: lowered_recovery
                    .as_ref()
                    .and_then(|(_, region)| region.map(|(entry, _)| entry)),
                struct_defaults,
            }),
            std::iter::once(source)
                .chain(shape.map(|(operand, _)| operand))
                .chain(witness_bounds)
                .collect(),
            ty,
            expr.span,
        );
        self.wire_conversio_recovery_tail(lowered_recovery.as_ref(), conversion_block, &result, ty, expr.span);
        Some(result)
    }

    /// Narrow only a present selected extremum; an empty result stays absent.
    fn lower_optional_reduction_store(
        &mut self,
        source: &HirExpression,
        src: TypeId,
        dst: TypeId,
        result_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(source)?;
        if !self.current_is_open() {
            return None;
        }
        let absent = self.fresh_block(span);
        let present = self.fresh_block(span);
        let join = self.fresh_block(span);
        let result = self.push_temp(result_ty, span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: value.clone() },
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: absent, else_block: present },
            span,
        );
        self.switch_to(absent);
        let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), result_ty, span);
        self.assign(MirPlace::temp(result), none, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(present);
        let source_ty = MirType::semantic(src);
        let target_ty = MirType::semantic(dst);
        let payload = self.assign_temp(
            MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
            source_ty,
            span,
        );
        let converted = self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![payload],
            target_ty,
            span,
        );
        let some = self.assign_temp(MirValueKind::Option(MirOptionOp::Some(converted)), result_ty, span);
        self.assign(MirPlace::temp(result), some, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        Some(MirOperand::Temp(result))
    }

    /// Materialize the inclusive ends of a witness-ended store target as `numerus` operands.
    ///
    /// Empty for every other target. Each end becomes a run-time scalar exactly as a shape extent
    /// does, so a store can apply the range without depending on the type table later.
    pub(in crate::lower) fn lower_witness_store_bounds(
        &mut self,
        target: TypeId,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let Some((_, _, lo, hi)) = self.types.witness_ranged_parts(target) else {
            return Some(Vec::new());
        };
        let lo = self.lower_witness_store_bound(lo, span)?;
        let hi = self.lower_witness_store_bound(hi, span)?;
        Some(vec![lo, hi])
    }

    /// One inclusive end of a witness-ended range as a run-time `numerus` operand.
    fn lower_witness_store_bound(&mut self, index: radix_types::IndexId, span: Span) -> Option<MirOperand> {
        if let IndexExpr::Literal(value) = self.types.get_index(index) {
            return witness_bound_int_constant(i128::from(*value));
        }
        let mut arguments = Vec::new();
        let expression = match self.lower_shape_expr(index, &mut arguments, None, ShapeRelationBoundary::Store, 0) {
            Ok(expression) => expression,
            Err(message) => {
                self.errors.push(MirError::not_yet(span, message));
                return None;
            }
        };
        self.materialize_witness_bound(expression, arguments, span)
    }

    /// Materialize one lowered witness end as a run-time integer operand without passing through
    /// `f64`.
    ///
    /// A literal extent (or an affine shift of a literal) folds to an exact integer constant.
    /// A top-level `Affine { base, offset }` is peeled: the non-negative base crosses the `u64`
    /// shape bridge as an integer `TensorShapeSize`, and the signed offset rides a `numerus` add,
    /// so an end below zero (an empty or inverted range) reaches the store trap as an integer
    /// instead of failing in the bridge, and high 64-bit witnesses never suffer `f64` rounding.
    fn materialize_witness_bound(
        &mut self,
        expression: MirShapeExpr,
        arguments: Vec<MirOperand>,
        span: Span,
    ) -> Option<MirOperand> {
        if let MirShapeExpr::Literal(value) = expression {
            return witness_bound_int_constant(i128::from(value));
        }
        let (base, offset) = match expression {
            MirShapeExpr::Affine { base, offset } => (*base, offset),
            expression => (expression, 0),
        };
        if let MirShapeExpr::Literal(value) = base {
            let total = i128::from(value).checked_add(offset)?;
            return witness_bound_int_constant(total);
        }
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let base_value = self.runtime_call_value(MirIntrinsic::TensorShapeSize(base), arguments, numerus, span);
        if offset == 0 {
            return Some(base_value);
        }
        let offset_operand = witness_bound_int_constant(offset)?;
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Add, lhs: base_value, rhs: offset_operand },
            numerus,
            span,
        ))
    }

    /// Emit the checked stores deferred by the call frame whose arguments are now all lowered.
    ///
    /// The call's shape check has already run, so every argument operand is available. Each
    /// pending store is emitted before the call and overwrites its argument slot, keeping the
    /// argument evaluation order. A missing binding row reports the same named decline as a
    /// directly lowered unresolved witness.
    pub(super) fn drain_call_witness_stores(
        &mut self,
        site: radix_hir::HirId,
        callee: Option<DefId>,
        arguments: &mut [MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<()> {
        let Some(pending) = self.scopes.witness_calls.peek_completed_top() else {
            return Some(());
        };
        let pending = pending.to_vec();
        if !pending.is_empty() {
            // Bounds read the arguments as evaluated, before any pending slot is overwritten.
            let original = arguments.to_vec();
            for entry in pending {
                let bounds =
                    self.call_witness_bounds(entry.target, site, callee, &original, callee_parameter_offset, span)?;
                let (Some(lo), Some(hi)) = (bounds.first().cloned(), bounds.get(1).cloned()) else {
                    self.errors
                        .push(MirError::not_yet(span, "runtime witness store has no inclusive ends"));
                    return None;
                };
                let target_ty = MirType::semantic(entry.target);
                let store = self.call_argument_store_site(callee, entry.ordinal, callee_parameter_offset, &entry.site);
                let converted = self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: Some(store),
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: entry.source_ty,
                        target_ty,
                        params: entry.params,
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![entry.value, lo, hi],
                    target_ty,
                    entry.span,
                );
                let Some(index) = entry.ordinal.checked_add(callee_parameter_offset) else {
                    self.errors
                        .push(MirError::not_yet(span, "runtime witness store argument ordinal overflow"));
                    return None;
                };
                let Some(slot) = usize::try_from(index)
                    .ok()
                    .and_then(|index| arguments.get_mut(index))
                else {
                    self.errors
                        .push(MirError::not_yet(span, "runtime witness store argument is out of range"));
                    return None;
                };
                *slot = converted;
            }
        }
        self.scopes.witness_calls.pop_completed_top();
        Some(())
    }

    /// Name a positional argument store with its callee parameter, as the trap identity expects.
    ///
    /// The checker names an argument site only when the source wrote `name: value`; a positional
    /// argument still traps under the parameter it fills. Missing callee metadata leaves the
    /// original site unchanged.
    fn call_argument_store_site(
        &self,
        callee: Option<DefId>,
        ordinal: u32,
        callee_parameter_offset: u32,
        site: &radix_hir::HirStoreSite,
    ) -> radix_hir::HirStoreSite {
        let mut site = site.clone();
        if site.kind != radix_hir::HirStoreKind::Argument || site.slot.is_some() {
            return site;
        }
        let Some(callee) = callee else {
            return site;
        };
        let Some(index) = ordinal.checked_add(callee_parameter_offset) else {
            return site;
        };
        let Some(param) = self
            .context
            .body_tables
            .function_params
            .get(&callee)
            .and_then(|params| params.get(usize::try_from(index).unwrap_or(usize::MAX)))
        else {
            return site;
        };
        site.slot = param.name;
        site
    }

    /// Materialize a witness-ended argument target's inclusive ends against this call's operands.
    ///
    /// Each callee generic size parameter is replaced by the run-time witness recorded for the
    /// call, or by the literal static binding. Affine and division terms are rebuilt over the
    /// substitution before the shape expression is lowered at the call boundary.
    pub(in crate::lower) fn call_witness_bounds(
        &mut self,
        target: TypeId,
        site_call: radix_hir::HirId,
        callee: Option<DefId>,
        arguments: &[MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let Some((_, _, lo, hi)) = self.types.witness_ranged_parts(target) else {
            self.errors
                .push(MirError::not_yet(span, "runtime witness store target has no inclusive ends"));
            return None;
        };
        let lo = self.lower_call_witness_bound(lo, site_call, callee, arguments, callee_parameter_offset, span)?;
        let hi = self.lower_call_witness_bound(hi, site_call, callee, arguments, callee_parameter_offset, span)?;
        Some(vec![lo, hi])
    }

    /// One inclusive end of a witness-ended argument target as a run-time `numerus` operand.
    fn lower_call_witness_bound(
        &mut self,
        index: IndexId,
        site_call: radix_hir::HirId,
        callee: Option<DefId>,
        arguments: &[MirOperand],
        callee_parameter_offset: u32,
        span: Span,
    ) -> Option<MirOperand> {
        if let IndexExpr::Literal(value) = self.types.get_index(index) {
            return witness_bound_int_constant(i128::from(*value));
        }
        let mut shape_arguments = arguments.to_vec();
        let expression = match self.lower_call_witness_expr(
            index,
            site_call,
            callee,
            &mut shape_arguments,
            callee_parameter_offset,
            span,
        ) {
            Ok(expression) => expression,
            Err(message) => {
                self.errors.push(MirError::not_yet(span, message));
                return None;
            }
        };
        self.materialize_witness_bound(expression, shape_arguments, span)
    }

    /// Lower one index term, substituting callee generic size parameters at a call boundary.
    fn lower_call_witness_expr(
        &mut self,
        index: IndexId,
        site_call: radix_hir::HirId,
        callee: Option<DefId>,
        arguments: &mut Vec<MirOperand>,
        callee_parameter_offset: u32,
        span: Span,
    ) -> Result<MirShapeExpr, String> {
        match self.types.get_index(index).clone() {
            IndexExpr::Param(symbol) => {
                let is_callee_param = self
                    .call_resolved_generic_row(callee, site_call)
                    .is_some_and(|row| {
                        row.bindings.iter().any(|binding| {
                            binding.name == symbol && matches!(binding.witness, radix_types::GenericWitness::Size(_))
                        })
                    });
                if !is_callee_param {
                    return self.lower_bound_call_witness(index, arguments, None, callee_parameter_offset);
                }
                let witness = self.call_witness_for_symbol(symbol, index, site_call, callee)?;
                match witness {
                    radix_types::GenericWitness::Size(witness) => {
                        self.lower_bound_call_witness(witness, arguments, None, callee_parameter_offset)
                    }
                    radix_types::GenericWitness::Type(_) => {
                        Err("runtime witness store names a type parameter".to_owned())
                    }
                    radix_types::GenericWitness::Policy(_) => {
                        Err("runtime witness store names a policy parameter".to_owned())
                    }
                }
            }
            IndexExpr::Affine { base, offset } => Ok(MirShapeExpr::Affine {
                base: Box::new(self.lower_call_witness_expr(
                    base,
                    site_call,
                    callee,
                    arguments,
                    callee_parameter_offset,
                    span,
                )?),
                offset,
            }),
            IndexExpr::Divide { numerator, divisor } if divisor != 0 => Ok(MirShapeExpr::Divide {
                numerator: Box::new(self.lower_call_witness_expr(
                    numerator,
                    site_call,
                    callee,
                    arguments,
                    callee_parameter_offset,
                    span,
                )?),
                divisor,
            }),
            IndexExpr::Divide { .. } => Err("runtime shape division has a zero divisor".to_owned()),
            _ => self.lower_shape_expr(index, arguments, None, ShapeRelationBoundary::Call, callee_parameter_offset),
        }
    }

    /// Find the binding recorded for one callee generic size parameter at this call.
    pub(super) fn call_witness_for_symbol(
        &self,
        symbol: Symbol,
        index: IndexId,
        site_call: radix_hir::HirId,
        callee: Option<DefId>,
    ) -> Result<radix_types::GenericWitness, String> {
        let row = self
            .call_resolved_generic_row(callee, site_call)
            .ok_or_else(|| "runtime shape relation retains an unbound generic dimension".to_owned())?;
        let Some(ordinal) = row.bindings.iter().position(|binding| {
            binding.name == symbol && matches!(binding.witness, radix_types::GenericWitness::Size(_))
        }) else {
            return Err("runtime shape relation retains an unbound generic dimension".to_owned());
        };
        let ordinal =
            u32::try_from(ordinal).map_err(|_| "runtime witness generic ordinal is not addressable".to_owned())?;
        if let Some(binding) = self
            .context
            .shapes
            .call_size_bindings
            .get(&site_call)
            .and_then(|bindings| bindings.iter().find(|binding| binding.parameter == ordinal))
        {
            return Ok(radix_types::GenericWitness::Size(binding.witness));
        }
        let binding = row
            .bindings
            .get(usize::try_from(ordinal).unwrap_or(usize::MAX))
            .ok_or_else(|| "runtime shape relation retains an unbound generic dimension".to_owned())?;
        if let radix_types::GenericWitness::Size(witness) = binding.witness
            && witness == index
            && !self
                .signature
                .size_params
                .iter()
                .any(|(_, name)| *name == symbol)
        {
            return Err("runtime shape relation retains an unbound generic dimension".to_owned());
        }
        Ok(binding.witness)
    }

    /// Resolve the generic-call row for the call expression `call_id`, preferring an exact
    /// callee identity.
    pub(super) fn call_resolved_generic_row(
        &self,
        callee: Option<DefId>,
        call_id: radix_hir::HirId,
    ) -> Option<&radix_types::ResolvedGenericCall> {
        radix_types::find_resolved_generic_call(&self.types.resolved_generic_calls, callee, call_id)
    }

    /// Join a deferred recovery tail to its conversion; eager or absent recoveries require no
    /// wiring.
    ///
    /// A missing conversion frontier records an error rather than wiring a sealed block.
    pub(super) fn wire_conversio_recovery_tail(
        &mut self,
        lowered_recovery: Option<&(MirOperand, Option<(MirBlockId, MirBlockId)>)>,
        conversion_block: Option<MirBlockId>,
        result: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        if let Some((recovery_value, Some((_, tail_block)))) = lowered_recovery {
            let Some(conversion_block) = conversion_block else {
                self.errors
                    .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
                return;
            };
            self.wire_conversio_recovery_block(conversion_block, *tail_block, recovery_value.clone(), result, ty, span);
        }
    }

    /// Store an awaited success payload by implicit checked conversion into `destination`.
    ///
    /// `site` retains store posture; `slot_ty` must match storage. The promise wrapper is removed
    /// from the source type. Store failures trap despite handlers; child/type failure returns `None`.
    pub(in crate::lower) fn lower_await_store(
        &mut self,
        init: &HirExpression,
        destination: MirPlace,
        slot_ty: MirType,
        site: radix_hir::HirStoreSite,
        span: Span,
    ) -> Option<()> {
        let init_ty = self.expr_ty(init)?.semantic_id();
        let awaited = match self.normalized_type(init_ty) {
            Type::Promise(inner) | Type::PromiseFailable(inner, _) => *inner,
            _ => init_ty,
        };
        let future = self.lower_await_operand(init)?;
        // Conversion validation must see the payload type rather than the promise wrapper.
        let source = self.assign_temp(MirValueKind::Operand(future), MirType::semantic(awaited), span);
        self.runtime_call_to_place(
            Some(destination),
            MirIntrinsic::Convert(MirConversion {
                store: Some(site),
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(awaited),
                target_ty: slot_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![source],
            slot_ty,
            span,
        );
        Some(())
    }

    /// Fold a constant implicit store under wrapping/saturating word or ranged-integer policy.
    ///
    /// Returns `None` for nonconstants, unsupported targets, or unrepresentable carriers. Wrapping
    /// uses the declared range's modulus; saturation clamps. The checker owns trapping constant
    /// stores.
    pub(super) fn fold_word_store_constant(&self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        let value = radix_semantic_core::passes::const_int_value(source)?;
        let (width, saturating, lo, hi) = match self.normalized_type(target) {
            Type::ModularWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, false, lo, hi)
            }
            Type::SaturatingWord(width) => {
                let (lo, hi) = width.integer_range()?;
                (*width, true, lo, hi)
            }
            Type::RangedInt { policy: radix_types::IntPolicy::Wrapping, width, lo, hi } => (*width, false, *lo, *hi),
            Type::RangedInt { policy: radix_types::IntPolicy::Saturating, width, lo, hi } => (*width, true, *lo, *hi),
            _ => return None,
        };
        let folded = if saturating {
            value.clamp(lo, hi)
        } else {
            lo + (value - lo).rem_euclid(hi - lo + 1)
        };
        Some(MirOperand::Constant(if width.integer_range()?.0 >= 0 {
            MirConstant::UInt(u64::try_from(folded).ok()?)
        } else {
            MirConstant::Int(i64::try_from(folded).ok()?)
        }))
    }

    /// Use the solved tensor payload for optional contextual results, retaining its inferred shape.
    fn tensor_conversion_payload_ty(&self, target: TypeId, result: MirType) -> MirType {
        if matches!(self.normalized_type(target), Type::Tensor(..))
            && let Some(inner) = self.types.nullable_inner(result.semantic_id())
            && matches!(self.normalized_type(inner), Type::Tensor(..))
        {
            return MirType::semantic(inner);
        }
        result
    }

    fn wrap_tensor_conversion(
        &mut self,
        value: MirOperand,
        payload: MirType,
        result: MirType,
        span: Span,
    ) -> MirOperand {
        if payload != result {
            self.assign_temp(MirValueKind::Option(MirOptionOp::Some(value)), result, span)
        } else {
            value
        }
    }

    /// Use a literal-capacity ASCII result when inference left a hole in the authored target.
    ///
    /// Only this family is substituted; all other or still-symbolic targets remain unchanged.
    pub(super) fn materialized_conversio_target(&self, target: TypeId, return_ty: MirType) -> TypeId {
        let Type::BoundedAscii { capacity } = self.normalized_type(target) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            return target;
        }

        let result = return_ty.semantic_id();
        let Type::BoundedAscii { capacity } = self.normalized_type(result) else {
            return target;
        };
        if matches!(self.types.get_index(*capacity), IndexExpr::Literal(_)) {
            result
        } else {
            target
        }
    }

    /// Present an admitted lane coordinate using the semantic `i32` carrier when an intrinsic's
    /// contract is expressed in the HIR numeric type rather than the device's `Numerus` storage.
    ///
    /// The lane-region identity and exact HIR type guards preserve the admission proof: arbitrary
    /// integer locals are not retyped, and the checked coordinate range fits the signed carrier.
    pub(super) fn adapt_lane_coordinate_operand(&mut self, operand: MirOperand, source: &HirExpression) -> MirOperand {
        let Some(source_ty) = source.ty else {
            return operand;
        };
        let is_coordinate = if let MirOperand::Place(place) = &operand
            && place.projections.is_empty()
            && let MirPlaceBase::Local(local) = place.base
            && self
                .device
                .lane
                .and_then(|region| region.coordinate_locals)
                .is_some_and(|(start, end)| local.0 >= start.0 && local.0 < end.0)
        {
            matches!(
                self.normalized_type(source_ty),
                Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32)
                    | Type::RangedInt { width: radix_types::NumericWidth::I32, .. }
                    | Type::WitnessRangedInt { width: radix_types::NumericWidth::I32, .. }
            )
        } else {
            false
        };
        if is_coordinate {
            self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(source_ty), source.span)
        } else {
            operand
        }
    }

    /// Lift a scalar extremum operand to the width the call's result carries.
    ///
    /// WHY: the store's expected width types an extremum chain above its receiver
    /// (`sit i64 ip ← (i + 1).minimus(NR - 1)` types the call as `i64` while the
    /// receiver still lowers at `i32`), and the clamp call contract keeps receiver,
    /// argument, and result at one type. A plain scalar numeric operand (either the
    /// receiver or the argument) widens to the call's result width before the call,
    /// the same lift device arithmetic applies to its operands; a narrower result, a
    /// non-numeric or policy operand, and matching widths pass through untouched.
    pub(super) fn lift_extremum_operand_to_call_width(
        &mut self,
        operand: MirOperand,
        source: &HirExpression,
        call_ty: MirType,
    ) -> MirOperand {
        let Some(source_ty) = self.expr_ty(source) else {
            return operand;
        };
        let source_payload = self.types.peel_access_marker(source_ty.semantic_id()).1;
        let result_payload = self.types.peel_access_marker(call_ty.semantic_id()).1;
        // Integer constants lose their contextual width in MIR. Materialize the
        // already checked literal in the extremum's width before the intrinsic
        // validates its receiver and result as the same type.
        if matches!(operand, MirOperand::Constant(MirConstant::Int(_) | MirConstant::UInt(_)))
            && matches!(self.normalized_type(result_payload), Type::SizedNumeric(Primitive::Int, _))
            && (self.types.equals(source_payload, result_payload)
                || self.types.is_assignable(source_payload, result_payload))
        {
            return self.convert_operand_to(operand, source_ty, result_payload, source.span);
        }
        if !matches!(
            self.normalized_type(source_payload),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        ) || !matches!(
            self.normalized_type(result_payload),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        ) {
            return operand;
        }
        if self.types.equals(source_payload, result_payload)
            || !self.types.is_assignable(source_payload, result_payload)
        {
            return operand;
        }
        self.convert_operand_to(operand, source_ty, result_payload, source.span)
    }

    /// Preserve JSON literal target typing and admitted i32 lane-coordinate views at conversion
    /// sites.
    ///
    /// Ordinary source operands pass through; the typed coordinate temp makes the conversion's
    /// source contract agree with an otherwise integer-valued coordinate binder.
    pub(super) fn lower_conversio_source(&mut self, source: &HirExpression, target: TypeId) -> Option<MirOperand> {
        if let HirExpressionKind::Literal(HirLiteral::JsonValue(value)) = &source.kind
            && matches!(self.normalized_type(target), Type::Primitive(Primitive::Value))
        {
            return self.lower_json_value_literal(value, Some(target), source.span);
        }
        let operand = self.lower_expr_value(source)?;
        Some(self.adapt_lane_coordinate_operand(operand, source))
    }

    /// Lower non-allocating call-free fallbacks eagerly; isolate call-containing and
    /// pure nullary container-construction fallbacks from normal control flow.
    ///
    /// Returns the fallback operand and optional deferred tail block. `None` tail means eager;
    /// `Some(tail)` leaves a region for the caller to join after emitting `Convert`. A deferred
    /// fallback must leave an open frontier or a diagnostic is recorded.
    pub(super) fn lower_conversio_recovery(
        &mut self,
        recovery: &HirExpression,
        span: Span,
    ) -> Option<(MirOperand, Option<(MirBlockId, MirBlockId)>)> {
        if !self.should_defer_conversio_recovery(recovery) {
            return Some((self.lower_expr_value(recovery)?, None));
        }
        let Some(main_block) = self.storage.frontier.current() else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        let recovery_entry = self.fresh_block(span);
        self.switch_to(recovery_entry);
        let operand = self.lower_expr_value(recovery)?;
        let Some(tail_block) = self.storage.frontier.current() else {
            self.errors
                .push(MirError::unsupported(span, "conversio recovery after a sealed MIR block"));
            return None;
        };
        self.switch_to(main_block);
        Some((operand, Some((recovery_entry, tail_block))))
    }

    fn emit_shaped_conversion(
        &mut self,
        operand: MirOperand,
        source_ty: MirType,
        target_ty: MirType,
        params: &[Symbol],
        recovery: Option<MirOperand>,
        span: Span,
    ) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Shaped,
                source_ty,
                target_ty,
                params: params.to_vec(),
                recovery,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![operand],
            target_ty,
            span,
        )
    }

    /// Connect normal and recovery tails to one join, copying the fallback into a temp destination.
    ///
    /// The conversion carries its entry as the explicit failure CFG successor; this routine wires
    /// both successful conversion flow and the recovery tail to the same join.
    pub(super) fn wire_conversio_recovery_block(
        &mut self,
        conversion_block: MirBlockId,
        tail_block: MirBlockId,
        recovery_value: MirOperand,
        destination: &MirOperand,
        ty: MirType,
        span: Span,
    ) {
        let join_block = self.fresh_block(span);
        self.switch_to(tail_block);
        if let MirOperand::Temp(temp) = destination {
            let value = self.new_value(MirValueKind::Operand(recovery_value), ty, span);
            self.append_stmt(MirStatement {
                kind: MirStatementKind::Assign { place: MirPlace::temp(*temp), value },
                span,
            });
        }
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(conversion_block);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(join_block);
    }

    /// Match a JSON literal materialized as `valor` to that type, and unwrap ranged coordinate
    /// sources whose lowered MIR operand already carries the plain integer carrier; preserve other
    /// source types.
    pub(super) fn lowered_conversio_source_ty(
        &mut self,
        source: &HirExpression,
        source_operand: &MirOperand,
        source_type_id: TypeId,
        target: TypeId,
    ) -> MirType {
        // A checked byte view converts off its own record: keep the unpeeled
        // `ref list<b8, size N>` in the conversion's source type so validation matches the
        // operand and the CLIF planner selects the zero-copy `BYTE_VIEW_*` helpers instead of the
        // owned byte-list plans. Only an operand that actually carries the view keeps it: a source
        // lowered to the payload (an ordinary `ref` byte binding's place) converts off that
        // carrier, matching the operand and the owned byte-list plans.
        if let Some(view) = self.byte_view_conversio_source(source)
            && self
                .operand_storage_ty(source_operand)
                .is_some_and(|storage| self.is_checked_byte_view_ref(storage.semantic_id()))
        {
            return MirType::semantic(view);
        }
        if matches!(
            (&source.kind, self.normalized_type(target)),
            (
                HirExpressionKind::Literal(HirLiteral::JsonValue(_)),
                Type::Primitive(Primitive::Value)
            )
        ) {
            return MirType::semantic(target);
        }
        // Sized integer literals still lower as plain integer constants, unlike
        // typed bindings whose operands retain their storage type.
        if matches!(self.normalized_type(source_type_id), Type::SizedNumeric(Primitive::Int, _))
            && matches!(source_operand, MirOperand::Constant(MirConstant::Int(_)))
        {
            return MirType::semantic(self.types.primitive(Primitive::Int));
        }
        // Integer literals typed as a numeric-family parameter (`signed I`, `unsigned U`) lower
        // to untyped `MirConstant::Int` (or `MirConstant::UInt` above `i64::MAX` for `unsigned U`)
        // operands whose MIR types are `Primitive::Numerus` / `u64`.
        if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &source.kind
            && let Type::Param(sym) = self.normalized_type(source_type_id)
            && let Some(&kind) = self.signature.numeric_params.get(sym)
            && matches!(
                kind,
                radix_syntax::NumericParamKind::Signed | radix_syntax::NumericParamKind::Unsigned
            )
        {
            if i64::try_from(*value).is_ok() {
                return MirType::semantic(self.types.primitive(Primitive::Int));
            }
            if kind == radix_syntax::NumericParamKind::Unsigned {
                return MirType::semantic(
                    self.types
                        .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                        .unwrap_or_else(|| self.types.primitive(Primitive::Int)),
                );
            }
        }
        if let Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } =
            self.normalized_type(source_type_id)
        {
            let carrier = if *width == radix_types::NumericWidth::I64 {
                self.types.primitive(Primitive::Int)
            } else {
                self.types
                    .find_sized_numeric(Primitive::Int, *width)
                    .unwrap_or_else(|| self.types.primitive(Primitive::Int))
            };
            if self
                .operand_storage_ty(source_operand)
                .is_some_and(|ty| ty.semantic_id() == carrier)
            {
                return MirType::semantic(carrier);
            }
        }
        MirType::semantic(source_type_id)
    }

    /// The unpeeled `ref list<b8, size N>` type of a checked byte-view conversion source, or
    /// `None` for every other source.
    ///
    /// The view's bounded byte payload is what makes it a view; a mutable reference or an owned
    /// byte buffer keeps the peeled payload path.
    fn byte_view_conversio_source(&mut self, source: &HirExpression) -> Option<TypeId> {
        let id = self.expr_ty(source)?.semantic_id();
        self.is_checked_byte_view_ref(id).then_some(id)
    }

    /// Whether `ty` is the checked, read-only byte-view reference (`ref list<b8, size N>`), the
    /// one-word zero-copy carrier a conversion source or a `ref` binding can hold.
    ///
    /// The view's bounded byte payload is what makes it a view; a mutable reference or an owned
    /// byte buffer keeps the peeled payload path.
    pub(in crate::lower) fn is_checked_byte_view_ref(&self, ty: TypeId) -> bool {
        let Type::Ref(SemanticMutability::Immutable, inner) = self.normalized_type(ty) else {
            return false;
        };
        match self.normalized_type(*inner) {
            Type::BoundedBytes { .. } => true,
            Type::BoundedArray { element, .. } => {
                matches!(self.normalized_type(*element), Type::Bits(radix_types::BitsWidth::B8))
            }
            _ => false,
        }
    }

    /// The storage type a lowered operand actually carries, for places and temporaries; constants
    /// and value IDs carry none.
    pub(in crate::lower) fn operand_storage_ty(&self, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_ty(place),
            MirOperand::Temp(id) => self
                .temps
                .iter()
                .find(|temp| temp.id == *id)
                .map(|temp| temp.ty),
            MirOperand::Constant(_) | MirOperand::Value(_) => None,
        }
    }

    /// Collect defaults for a `valor`/`json` source's target, once per struct definition.
    ///
    /// Other sources yield an empty vector. Defaults evaluate eagerly in the caller, not lazily per
    /// decoded instance or missing field. Child failure returns `None` without rollback.
    pub(super) fn valor_genus_struct_defaults(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: Span,
    ) -> Option<Vec<MirStructFieldDefaults>> {
        if !matches!(
            self.normalized_type(source),
            Type::Primitive(Primitive::Value | Primitive::Json)
        ) {
            return Some(Vec::new());
        }
        let mut seen = FxHashSet::default();
        let mut defaults = Vec::new();
        self.collect_type_struct_defaults(target, &mut seen, &mut defaults, span)?;
        Some(defaults)
    }

    /// Walk target wrappers/containers, collecting defaults once per reachable struct.
    ///
    /// Peels aliases/references; visits nullable unions, elements, map/ledger values, and applied
    /// bases without argument substitution. Other families stop. `seen` cuts struct recursion, not
    /// wrapper cycles. Child failure returns `None`, retaining prior defaults and emission.
    pub(super) fn collect_type_struct_defaults(
        &mut self,
        ty: TypeId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        let mut ty = ty;
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        match self.types.get(ty).clone() {
            Type::Struct(def_id) => self.collect_struct_defaults(def_id, seen, defaults, span),
            Type::Union(_) => match self.types.nullable_inner(ty) {
                Some(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
                None => Some(()),
            },
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Option(inner) => self.collect_type_struct_defaults(inner, seen, defaults, span),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => self.collect_type_struct_defaults(element, seen, defaults, span),
            Type::Map(_, value) | Type::Ledger(_, value) => {
                self.collect_type_struct_defaults(value, seen, defaults, span)
            }
            Type::Applied(base, _) => self.collect_type_struct_defaults(base, seen, defaults, span),
            _ => Some(()),
        }
    }

    /// Lower declared initializers once per struct, then visit field types for nested defaults.
    ///
    /// Local declarations override imported defaults. `seen` cuts cycles/duplicates; structs without
    /// initializers add no row. Missing field-type metadata stops recursion for that definition.
    /// Child failure returns `None` without rollback.
    pub(super) fn collect_struct_defaults(
        &mut self,
        def_id: DefId,
        seen: &mut FxHashSet<DefId>,
        defaults: &mut Vec<MirStructFieldDefaults>,
        span: Span,
    ) -> Option<()> {
        if !seen.insert(def_id) {
            return Some(());
        }
        // Optional absence already decodes to nil; it is not a declared default. Synthesizing an
        // untyped nil here would also lose the field type when defaults become helper arguments.
        let mut fields = Vec::new();
        if let Some(field_defs) = self.context.body_tables.structs.get(&def_id).cloned() {
            for field in field_defs {
                if let Some(init) = &field.init {
                    let value = self.lower_expr_value(init)?;
                    fields.push(MirNamedOperand { name: field.name, value });
                }
            }
        } else if let Some(imported) = self
            .context
            .frozen
            .consts
            .imported_struct_defaults
            .get(&def_id)
            .cloned()
        {
            for (name, init) in imported {
                let value = self.lower_expr_value(&init)?;
                fields.push(MirNamedOperand { name, value });
            }
        }
        if !fields.is_empty() {
            defaults.push(MirStructFieldDefaults { def_id, fields });
        }
        let field_types = self
            .context
            .body_tables
            .structs
            .get(&def_id)
            .map(|fields| fields.iter().map(|field| field.ty).collect::<Vec<_>>())
            .or_else(|| {
                self.context
                    .body_tables
                    .struct_field_types
                    .get(&def_id)
                    .map(|fields| {
                        fields
                            .values()
                            .map(|ty| ty.semantic_id())
                            .collect::<Vec<_>>()
                    })
            })
            .unwrap_or_default();
        for field_ty in field_types {
            self.collect_type_struct_defaults(field_ty, seen, defaults, span)?;
        }
        Some(())
    }

    /// Resolve the failure payload member a conversion contributes to a handler slot.
    ///
    /// Regex compilation produces text; stream materialization retains its own
    /// text or open-value protocol. Other built-in rows use the conversion fault.
    pub(super) fn conversio_handler_payload_ty(
        &self,
        source_ty: TypeId,
        target_ty: TypeId,
        faber_served: bool,
    ) -> Option<MirType> {
        if matches!(self.normalized_type(target_ty), Type::Primitive(Primitive::Regex)) {
            return Some(MirType::semantic(self.types.primitive(Primitive::String)));
        }
        if matches!(
            self.normalized_type(source_ty),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        ) {
            return Some(MirType::semantic(self.types.primitive(Primitive::String)));
        }
        if matches!(
            self.normalized_type(source_ty),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
        ) && matches!(
            self.normalized_type(target_ty),
            Type::Primitive(Primitive::Decimal)
                | Type::SizedNumeric(_, radix_types::NumericWidth::D64 | radix_types::NumericWidth::DecimalBits(_))
        ) {
            return Some(MirType::semantic(self.types.primitive(Primitive::String)));
        }
        // Integer narrowing to a non-native signed cell carries the legacy text
        // payload, including when a mixed handler collects multiple error types.
        if matches!(
            self.normalized_type(target_ty),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::SignedBits(_))
                | Type::RangedInt {
                    policy: radix_types::IntPolicy::Trapping,
                    width: radix_types::NumericWidth::SignedBits(_),
                    ..
                }
                | Type::WitnessRangedInt {
                    policy: radix_types::IntPolicy::Trapping,
                    width: radix_types::NumericWidth::SignedBits(_),
                    ..
                }
        ) && match self.normalized_type(source_ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
            Type::SizedNumeric(_, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => width.is_fixed_int(),
            _ => false,
        } {
            return Some(MirType::semantic(self.types.primitive(Primitive::String)));
        }
        let sermo = self.context.frozen.channels.sermo;
        let source_struct = match self.normalized_type(source_ty) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        };
        if source_struct.is_some() && source_struct == sermo {
            let primitive = if faber_served {
                Primitive::String
            } else {
                Primitive::Value
            };
            return Some(MirType::semantic(self.types.primitive(primitive)));
        }
        let def = self.context.frozen.enums.conversion_fault?;
        self.types
            .find_interned(&Type::Enum(def))
            .map(MirType::semantic)
    }

    /// A mixed capture or declared exit needs a member ABI, just like a mixed catch.
    /// Singleton declared exits are emitted directly in their own function.
    fn conversion_edge(&mut self, source: TypeId, target: TypeId, served: bool, span: Span) -> Option<MirType> {
        let destination = if let Some(trap) = self.take_innermost_trap() {
            self.conversio_capture_error_ty(&trap, span)?
        } else if self.scopes.handlers.is_empty() {
            self.signature.error_ty?
        } else {
            return None;
        };
        if let Type::Union(members) = self.normalized_type(destination.semantic_id()) {
            let member = self.conversio_handler_payload_ty(source, target, served)?;
            return members
                .iter()
                .any(|ty| self.types.equals(*ty, member.semantic_id()))
                .then_some(member);
        }
        (!self.scopes.traps.is_empty()).then_some(destination)
    }

    /// The checker records no fault member for a proven infallible conversion.
    /// Such a site must not force an unrelated mixed handler to accept one.
    fn conversion_has_handler_edge(
        &self,
        handler: &HandlerContext,
        source: TypeId,
        target: TypeId,
        served: bool,
    ) -> bool {
        let Type::Union(members) = self.normalized_type(handler.error_ty.semantic_id()) else {
            return true;
        };
        self.conversio_handler_payload_ty(source, target, served)
            .is_some_and(|payload| {
                members
                    .iter()
                    .any(|ty| self.types.equals(*ty, payload.semantic_id()))
            })
    }

    /// Whether the checker routes this source's stream failure through the text
    /// channel: a direct `ad` route expression whose handler this module can see
    /// (`check_sermo_failure_channel`'s `faber_served`) keeps the text payload
    /// instead of `valor`.
    fn source_is_faber_served(&self, source: &HirExpression) -> bool {
        matches!(
            &source.kind,
            HirExpressionKind::Route { route, .. }
                if self.context.frozen.served_ad_routes.contains(route)
        )
    }

    /// Resolve the error payload type selected by an active capture boundary.
    /// Tagged `trap` obtains its thrown slot from the checker-built `trapped<R, T>` carrier;
    /// raw-error capture uses the destination's declared type.
    pub(super) fn conversio_capture_error_ty(&mut self, trap: &TrapContext, span: Span) -> Option<MirType> {
        let error_ty = match &trap.carrier {
            TrapCarrier::Tagged { ty, .. } => match self.types.get(ty.semantic_id()) {
                Type::Applied(_, args) => match args.get(1) {
                    Some(AppliedArg::Type(error_ty)) => Some(MirType::semantic(*error_ty)),
                    _ => None,
                },
                _ => None,
            },
            TrapCarrier::RawError => match trap.destination.base {
                MirPlaceBase::Local(local) => self
                    .storage
                    .locals
                    .iter()
                    .find(|decl| decl.id == local)
                    .map(|decl| decl.ty),
                MirPlaceBase::Temp(temp) => self
                    .temps
                    .iter()
                    .find(|decl| decl.id == temp)
                    .map(|decl| decl.ty),
            },
        };
        error_ty.or_else(|| {
            self.errors
                .push(MirError::missing_type(span, "conversion capture error payload"));
            None
        })
    }

    /// Call a conversion helper and transfer its typed error temporary to the selected handler.
    ///
    /// Source, optional shape, and defaults are already evaluated. Unlike `lower_failable_call`,
    /// this route does not select an innermost trap or declared error conversion. Success selects
    /// a fresh block and yields temp/unit; missing default field types diagnose and return `None`.
    pub(super) fn lower_handled_conversio(&mut self, request: HandledConversio<'_>) -> Option<MirOperand> {
        let HandledConversio {
            flavor,
            source,
            shape,
            source_ty,
            faber_served,
            target,
            params,
            return_ty,
            struct_defaults,
            handler,
            span,
        } = request;
        // A conversion helper fails with its own payload member, never with the
        // handler's whole error type: the checker accumulates this conversion's
        // payload as a member of a collecting catch slot, and the runtime raises
        // the payload on that member's channel. Build the helper on the member
        // channel and let the error edge widen it into the handler slot, exactly
        // like a failable call's member payload does (`lower_failable_call`).
        let union_handler = matches!(self.normalized_type(handler.error_ty.semantic_id()), Type::Union(_));
        let error_ty = if union_handler {
            let payload = self.conversio_handler_payload_ty(source_ty.semantic_id(), target, faber_served)?;
            if !self.handler_accepts_error(&handler, payload, span) {
                return None;
            }
            payload
        } else {
            handler.error_ty
        };
        let param_tys: Vec<MirType> = std::iter::once(source_ty)
            .chain(shape.as_ref().map(|(_, ty)| *ty))
            .collect();
        let args: Vec<MirOperand> = std::iter::once(source)
            .chain(shape.map(|(operand, _)| operand))
            .collect();
        let (callee, default_args) = self.push_conversio_helper(
            flavor,
            &param_tys,
            target,
            params,
            return_ty,
            error_ty,
            &struct_defaults,
            span,
        )?;
        let args: Vec<MirOperand> = args.into_iter().chain(default_args).collect();
        let ok_block = self.fresh_block(span);
        let error_block = self.fresh_block(span);
        let error_temp = self.push_temp(error_ty, span);
        let destination = (!self.is_vacuum(return_ty)).then(|| self.push_temp(return_ty, span));
        self.terminate_current(
            MirTerminatorKind::TryCall {
                destination: destination.map(MirPlace::temp),
                callee: MirCallee::Function(callee),
                args,
                ok_block,
                error_place: MirPlace::temp(error_temp),
                error_block,
            },
            span,
        );
        // Keep the helper's payload error separate from the handler slot: the
        // edge assigns the member representation, and a union handler widens it
        // in place on the way to the catch.
        self.switch_to(error_block);
        self.assign(handler.error_place, MirOperand::Temp(error_temp), error_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(handler.error_block), span);
        self.switch_to(ok_block);
        Some(destination.map_or(MirOperand::Constant(MirConstant::Unit), MirOperand::Temp))
    }

    /// Cache a failable function containing one `Convert`, returning its ID and default arguments.
    ///
    /// `param_tys` contains source then optional runtime shape; defaults follow as owned parameters
    /// in row/field order. Returned operands stay caller-scoped, even on cache hits. Equal keys
    /// reuse the first helper/span, never a caller's default values. Missing field type metadata
    /// diagnoses and returns `None`; helper errors merge into `errors`.
    ///
    /// # Panics
    /// Panics on a cache miss if `param_tys` is empty; callers must supply a source type.
    pub(super) fn push_conversio_helper(
        &mut self,
        flavor: MirConversionFlavor,
        param_tys: &[MirType],
        target: TypeId,
        params: &[Symbol],
        return_ty: MirType,
        error_ty: MirType,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let mut default_signature = Vec::with_capacity(struct_defaults.len());
        let mut default_param_tys = Vec::new();
        for defaults in struct_defaults {
            let mut fields = Vec::with_capacity(defaults.fields.len());
            for field in &defaults.fields {
                let Some(ty) = self
                    .context
                    .body_tables
                    .struct_field_types
                    .get(&defaults.def_id)
                    .and_then(|fields| fields.get(&field.name))
                    .copied()
                else {
                    self.errors
                        .push(MirError::unsupported(span, "conversion default without field type metadata"));
                    return None;
                };
                fields.push((field.name, ty));
                default_param_tys.push(ty);
            }
            default_signature.push((defaults.def_id, fields));
        }
        let helper_param_tys: Vec<MirType> = param_tys
            .iter()
            .copied()
            .chain(default_param_tys.iter().copied())
            .collect();
        let default_args: Vec<MirOperand> = struct_defaults
            .iter()
            .flat_map(|defaults| defaults.fields.iter().map(|field| field.value.clone()))
            .collect();
        let key = SyntheticHelperKey::Conversion {
            flavor,
            params: helper_param_tys.clone(),
            target,
            conversion_params: params.to_vec(),
            struct_defaults: default_signature.clone(),
            return_ty,
            error_ty,
        };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return Some((id, default_args));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut nested_args = Vec::with_capacity(helper_param_tys.len());
        for (index, ty) in helper_param_tys.iter().enumerate() {
            let param = nested.next_local_id();
            // Dense tensor decoding only reads its byte source. Borrow it even when the
            // caller owns the list, so an existing byte carrier crosses this helper intact.
            let dense_tensor = match nested.normalized_type(target) {
                Type::Tensor(element, _) => matches!(
                    nested.normalized_type(*element),
                    Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                        | Type::SizedNumeric(
                            Primitive::Int,
                            radix_types::NumericWidth::I8
                                | radix_types::NumericWidth::U8
                                | radix_types::NumericWidth::I16
                                | radix_types::NumericWidth::U16
                                | radix_types::NumericWidth::I32
                                | radix_types::NumericWidth::U32
                                | radix_types::NumericWidth::I64
                                | radix_types::NumericWidth::U64
                        )
                        | Type::SizedNumeric(
                            Primitive::Float,
                            radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                        )
                        | Type::Bits(
                            radix_types::BitsWidth::B8 | radix_types::BitsWidth::B32 | radix_types::BitsWidth::B64
                        )
                ),
                _ => false,
            };
            let mode = if index == 0
                && dense_tensor
                && matches!(nested.types.get(ty.semantic_id()), Type::Array(element)
                    if matches!(nested.types.get(*element), Type::Bits(radix_types::BitsWidth::B8)))
            {
                MirParamMode::Ref
            } else {
                MirParamMode::Owned
            };
            nested
                .storage
                .params
                .push(MirParam { local: param, name: None, ty: *ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: param, name: None, ty: *ty, mutable: false, span });
            nested_args.push(MirOperand::Place(MirPlace::local(param)));
        }
        let source_ty = param_tys[0];
        // Caller temp/local IDs cannot appear in another function's metadata. Rebind each default
        // to its owned helper parameter while preserving the signature's row/field order.
        let mut default_param_index = param_tys.len();
        let nested_defaults = struct_defaults
            .iter()
            .zip(&default_signature)
            .map(|(defaults, (def_id, fields))| {
                let remapped_fields = defaults
                    .fields
                    .iter()
                    .zip(fields)
                    .map(|(_, (name, _))| {
                        let value = nested_args[default_param_index].clone();
                        default_param_index += 1;
                        MirNamedOperand { name: *name, value }
                    })
                    .collect();
                MirStructFieldDefaults { def_id: *def_id, fields: remapped_fields }
            })
            .collect();

        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let destination = nested.push_temp(return_ty, span);
        nested.runtime_call_to_place(
            Some(MirPlace::temp(destination)),
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor,
                source_ty,
                target_ty: MirType::semantic(target),
                params: params.to_vec(),
                recovery: None,
                recovery_block: None,
                struct_defaults: nested_defaults,
            }),
            nested_args[..param_tys.len()].to_vec(),
            return_ty,
            span,
        );
        nested.terminate_current(MirTerminatorKind::Return(Some(MirOperand::Temp(destination))), span);
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty,
            error_ty: Some(error_ty),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.helpers.insert(key, id);
        Some((id, default_args))
    }

    /// Lower `record<…> ↦ Genus` as a field-by-field construction.
    ///
    /// The source is evaluated once and every target field is read from that
    /// temporary by name, so field order is irrelevant. This pair is infallible
    /// once the checker has proved the field sets and types equal, so no
    /// conversion recovery is emitted; a genus `creo` hook still runs.
    fn lower_record_to_genus_conversio(
        &mut self,
        source: &HirExpression,
        def_id: DefId,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source_ty = self.expr_ty(source)?;
        let operand = self.lower_expr_value(source)?;
        let temp = self.assign_new_temp(MirValueKind::Operand(operand), source_ty, expr.span);
        let target_ty = self.expr_ty(expr)?;
        let field_names = self.conversio_struct_field_names(def_id);
        let named: Vec<MirNamedOperand> = field_names
            .into_iter()
            .map(|name| {
                let mut value = MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(temp),
                    projections: vec![MirProjection::Field(name)],
                });
                if let Some(field_ty) = self.conversio_struct_field_ty(def_id, name) {
                    value = self.duplicate_explicit_value_field(value, field_ty, expr.span);
                }
                MirNamedOperand { name, value }
            })
            .collect();
        let constructed = self.construct_temp(
            MirAggregateKind::Struct(def_id),
            MirAggregateFields::Named(named),
            target_ty,
            expr.span,
        );
        self.call_creo_hook(def_id, &constructed, expr.span);
        Some(constructed)
    }

    /// Lower `Genus ↦ record<…>` as a field-by-field construction.
    ///
    /// The record keeps the genus's declaration order as its written display
    /// order; any target label the declaration metadata lacks is appended from
    /// the target field set so construction stays complete.
    fn lower_genus_to_record_conversio(
        &mut self,
        source: &HirExpression,
        def_id: DefId,
        target_fields: &FxHashMap<Symbol, TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let source_ty = self.expr_ty(source)?;
        let operand = self.lower_expr_value(source)?;
        let temp = self.assign_new_temp(MirValueKind::Operand(operand), source_ty, expr.span);
        let target_ty = self.expr_ty(expr)?;
        let mut field_names: Vec<Symbol> = self
            .conversio_struct_field_names(def_id)
            .into_iter()
            .filter(|name| target_fields.contains_key(name))
            .collect();
        for name in target_fields.keys() {
            if !field_names.contains(name) {
                field_names.push(*name);
            }
        }
        let named = field_names
            .into_iter()
            .map(|name| {
                let mut value = MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(temp),
                    projections: vec![MirProjection::Field(name)],
                });
                if let Some(&field_ty) = target_fields.get(&name) {
                    value = self.duplicate_explicit_value_field(value, field_ty, expr.span);
                }
                MirNamedOperand { name, value }
            })
            .collect();
        Some(self.construct_temp(MirAggregateKind::Record, MirAggregateFields::Named(named), target_ty, expr.span))
    }

    /// Declaration field order for a genus, falling back to the field/type map
    /// for imported genera whose ordered declaration list is not local.
    fn conversio_struct_field_names(&self, def_id: DefId) -> Vec<Symbol> {
        if let Some(fields) = self.context.body_tables.structs.get(&def_id) {
            return fields.iter().map(|field| field.name).collect();
        }
        self.context
            .body_tables
            .struct_field_types
            .get(&def_id)
            .map(|fields| fields.keys().copied().collect())
            .unwrap_or_default()
    }

    /// The declared type of one genus field, in the same two-tier order
    /// [`Self::conversio_struct_field_names`] uses. Imported genera fall back
    /// to the field/type map.
    fn conversio_struct_field_ty(&self, def_id: DefId, name: Symbol) -> Option<TypeId> {
        if let Some(fields) = self.context.body_tables.structs.get(&def_id) {
            return fields
                .iter()
                .find(|field| field.name == name)
                .map(|field| field.ty);
        }
        self.context
            .body_tables
            .struct_field_types
            .get(&def_id)
            .and_then(|fields| fields.get(&name))
            .map(|ty| ty.semantic_id())
    }

    /// Wrap a field operand in `Duplicate` when it is an unmarked bounded
    /// explicit value (operator ruling, issue 3566): a record/genus
    /// conversion is the one unmarked read of a named place the analyzer
    /// admits as a fresh value, so its bounded-buffer fields must copy (deep)
    /// and never share the source place's carrier. Marked view fields keep
    /// their view semantics; every other field keeps its conversion sharing.
    fn duplicate_explicit_value_field(&mut self, value: MirOperand, field_ty: TypeId, span: Span) -> MirOperand {
        let (marker, bare) = self.types.peel_access_marker(field_ty);
        if marker.is_none() && self.types.is_explicit_value(bare) {
            return self.runtime_call_value(MirIntrinsic::Duplicate, vec![value], MirType::semantic(field_ty), span);
        }
        value
    }
}

/// Represent a compile-time integer witness bound or affine offset as an exact MIR constant.
fn witness_bound_int_constant(value: i128) -> Option<MirOperand> {
    if let Ok(signed) = i64::try_from(value) {
        Some(MirOperand::Constant(MirConstant::Int(signed)))
    } else if let Ok(unsigned) = u64::try_from(value) {
        Some(MirOperand::Constant(MirConstant::UInt(unsigned)))
    } else {
        None
    }
}

#[cfg(test)]
#[path = "conversion_handler_test.rs"]
mod conversion_handler_test;
