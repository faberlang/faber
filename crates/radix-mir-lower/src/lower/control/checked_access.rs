//! Call defaults and kernel-checked tensor access: default-argument calls, axis
//! extents, in-range conditions, and default tensor reads.

use super::{
    CollectionIteraKind, FunctionBuilder, HirArrayElement, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirExpressionLoweringVisitor, HirForMode, HirStatementKind, LoweringFailure, LoweringProbe, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirBinOp, MirCollectionOp, MirConstant, MirError, MirIntrinsic, MirOperand,
    MirPlace, MirProjection, MirTerminatorKind, MirType, MirValueKind, Primitive, Span, TrapCarrier, Type, TypeId,
};

impl FunctionBuilder<'_> {
    /// Join a call block's success value with a lazily evaluated failure default.
    /// Host error payloads go to a discarded raw-error temp; panics are not caught.
    /// Kernel bodies instead use the restricted checked-tensor-read path below.
    ///
    /// # Errors
    /// Returns `None` for missing result/error-channel types, failed default lowering,
    /// or unsupported kernel calls. `err_ty == None` is invalid on the host path;
    /// body errors can accumulate without changing the returned result operand.
    pub(in crate::lower) fn lower_call_default_expr(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        err_ty: Option<TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.device.role.is_some() {
            return self.lower_kernel_call_default(body, default, expr);
        }
        let ty = self.expr_ty(expr)?;
        let span = expr.span;
        let Some(err_ty) = err_ty else {
            self.errors
                .push(MirError::missing_type(span, "call default error channel"));
            return None;
        };
        let destination_temp = self.push_temp(ty, span);
        let destination = MirPlace::temp(destination_temp);
        let error_temp = self.push_temp(MirType::semantic(err_ty), span);
        let fail_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        let resource_depth = self.resource_scope_depth();

        let trap = self.scopes.next_trap_context(
            MirPlace::temp(error_temp),
            fail_block,
            TrapCarrier::RawError,
            resource_depth,
        );
        let (body_result, trap) = self.with_trap(trap, |builder| {
            builder.lower_block_to_destination_in_resource_scope(body, destination.clone(), ty, span)
        });
        let error_paths = trap.is_some_and(|trap| {
            self.drop_inner_resource_scopes(trap.resource_depth);
            trap.error_paths
        });
        body_result?;
        let body_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), span);

        let mut default_reaches = false;
        if error_paths {
            self.switch_to(fail_block);
            self.lower_expr_to_destination(default, destination, ty)?;
            default_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join), default.span);
        } else {
            self.seal_unreachable(fail_block, span);
        }

        if body_reaches || default_reaches {
            self.switch_to(join);
        } else {
            self.seal_unreachable(join, span);
        }
        self.current_is_open()
            .then_some(MirOperand::Temp(destination_temp))
    }

    /// Lower one kernel call default. Total floating `power` lowers the body once
    /// with its ordinary operand order; only the checked tensor-read form emits a
    /// bounds branch and evaluates `default` on its alternate arm. Device tensor
    /// coordinates are snapshotted once for both the bounds check and projection.
    /// Unrecognized shapes yield `None`.
    pub(super) fn lower_kernel_call_default(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let span = expr.span;
        let ty = self.expr_ty(expr)?;
        if let Some(call) = self.kernel_handled_float_power(body) {
            // Floating `power` is total in MIR: exceptional inputs produce their IEEE
            // result (NaN or infinity), not an alternate error exit. Lower the whole
            // call once so receiver and exponent retain their normal evaluation order.
            // The fallback is therefore lazy and is not emitted for this admitted form.
            let destination_temp = self.push_temp(ty, span);
            self.lower_expr_to_destination(call, MirPlace::temp(destination_temp), ty)?;
            return Some(MirOperand::Temp(destination_temp));
        }
        let Some((receiver, index)) = self.kernel_default_tensor_read(body) else {
            self.errors.push(MirError {
                message: "device lowering of `⊥` is pending for this call: a kernel admits only a total floating `power` call or the checked tensor read `t.get([i, ..]) ⊥ d`".to_owned(),
                issue: crate::lower::lane_form::KERNEL_CALL_DEFAULT_PENDING_ISSUE.to_owned(),
                span,
                definition_span: None,
            });
            return None;
        };
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        let rank = index.len();
        let CollectionIteraKind::Shaped { rank: tensor_rank, literal, matrix: false, .. } =
            self.classify_collection_itera(receiver_ty, HirForMode::From, rank)
        else {
            self.errors
                .push(MirError::unsupported(span, "`⊥` read of a source that is not a ranked tensor"));
            return None;
        };
        if tensor_rank != rank {
            self.errors
                .push(MirError::unsupported(span, "`⊥` read coordinate count differs from rank"));
            return None;
        }
        let lowered = self.lower_expr_value(receiver)?;
        let tensor = self.materialize_operand_place(lowered, MirType::semantic(receiver_ty), receiver.span);
        let extents = self.tensor_axis_extents(&tensor, literal.as_deref(), rank, span)?;
        let mut values = Vec::with_capacity(rank);
        for coordinate in &index {
            let value = self.lower_expr_value(coordinate)?;
            if self.is_device_lowering() {
                let coordinate_ty = self.expr_ty(coordinate)?;
                let temp = self.push_temp(coordinate_ty, coordinate.span);
                self.assign(MirPlace::temp(temp), value, coordinate_ty, coordinate.span);
                values.push(MirOperand::Temp(temp));
            } else {
                values.push(value);
            }
        }
        let condition = self.tensor_in_range_condition(&values, &extents, span)?;

        let destination_temp = self.push_temp(ty, span);
        let destination = MirPlace::temp(destination_temp);
        let read_block = self.fresh_block(span);
        let default_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: read_block, else_block: default_block },
            span,
        );

        self.switch_to(read_block);
        if self.is_device_lowering() {
            // Device reads need linear places; `TensorGet` uses a host index list.
            let linear = if rank == 1 {
                values[0].clone()
            } else {
                let extents: Vec<Option<i64>> = match literal.as_deref() {
                    Some(dimensions) => dimensions.iter().copied().map(Some).collect(),
                    None => vec![None; rank],
                };
                let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
                let index_ty = self.linear_index_arithmetic_ty(index[0].ty, numerus);
                self.lower_row_major_linear_index_operands(&tensor, &values, index_ty, &extents, span)?
            };
            let mut read = tensor;
            read.projections.push(MirProjection::Index(linear));
            self.assign(destination.clone(), MirOperand::Place(read), ty, span);
        } else {
            // The explicit branch already checked bounds; do not create a second fault site.
            let channel = self.signature.error_ty.take();
            self.lower_block_to_destination(body, destination.clone(), ty, span);
            self.signature.error_ty = channel;
        }
        self.terminate_open_current(MirTerminatorKind::Goto(join), span);

        self.switch_to(default_block);
        self.lower_expr_to_destination(default, destination, ty)?;
        self.terminate_open_current(MirTerminatorKind::Goto(join), default.span);

        self.switch_to(join);
        Some(MirOperand::Temp(destination_temp))
    }

    /// Recognize only floating `power` as a total handled method in a kernel.
    /// Integer power has a genuine negative-exponent alternate exit and unrelated
    /// failable calls remain outside this specialization.
    fn kernel_handled_float_power<'h>(&self, body: &'h HirBlock) -> Option<&'h HirExpression> {
        if !body.statements.is_empty() || body.breakable.is_some() {
            return None;
        }
        let call = body.expr.as_deref()?;
        let HirExpressionKind::MethodCall(receiver, method, generic_args, args, conversion) = &call.kind else {
            return None;
        };
        if !generic_args.is_empty() || conversion.is_some() {
            return None;
        }
        let [argument] = args.as_slice() else {
            return None;
        };
        // No device trap surrounds operand evaluation here. Admit only operands
        // whose evaluation cannot itself take the handled alternate exit.
        if !self.kernel_power_operand_is_total(receiver) || !self.kernel_power_operand_is_total(&argument.expr) {
            return None;
        }
        if self.resolve_method_name(*method)? != "power" {
            return None;
        }
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        if !self.is_fractus_family(receiver_ty) {
            return None;
        }
        let entry = radix_intrinsics::lookup_method_for_type(self.normalized_type(receiver_ty), "power", 1)?;
        (entry.failable && matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric)).then_some(call)
    }

    /// The float family: `float`, sized floats, policy floats, and range-bounded
    /// floats. Every member lowers to IEEE-total scalar arithmetic in MIR.
    fn is_fractus_family(&self, ty: TypeId) -> bool {
        matches!(
            self.normalized_type(ty),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        )
    }

    /// Decide whether evaluating one expression can take the handled alternate
    /// exit. Admitted, recursively: literals; binding reads; locally defined
    /// parameterless literal-return calls; float arithmetic (`+`, `-`, `*`, `/`, `÷`)
    /// over float-typed total operands (IEEE-total, while integer arithmetic can trap); member
    /// reads of total places; a constant lane on a sized vector (a static
    /// `VectorLane` projection with no runtime bounds site, the lane already
    /// proven against the width by the checker); and non-failable scalar float
    /// intrinsic calls over total operands. Failable calls, other operand
    /// families, and unknown callees stay refused.
    fn kernel_power_operand_is_total(&self, operand: &HirExpression) -> bool {
        match &operand.kind {
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Path(id) => {
                self.bindings.contains_key(id) || self.closures.captured_bindings.contains_key(id)
            }
            HirExpressionKind::Call(callee, type_args, args, conversion)
                if type_args.is_empty() && args.is_empty() && conversion.is_none() =>
            {
                matches!(&callee.kind, HirExpressionKind::Path(id) if self.context.frozen.callables.literal_return_functions.contains(id))
            }
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(
                    op,
                    HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv
                ) =>
            {
                operand.ty.is_some_and(|ty| self.is_fractus_family(ty))
                    && lhs.ty.is_some_and(|ty| self.is_fractus_family(ty))
                    && rhs.ty.is_some_and(|ty| self.is_fractus_family(ty))
                    && self.kernel_power_operand_is_total(lhs)
                    && self.kernel_power_operand_is_total(rhs)
            }
            HirExpressionKind::Field(base, _) => self.kernel_power_operand_is_total(base),
            HirExpressionKind::Index(base, index) => {
                base.ty.is_some_and(|ty| {
                    matches!(self.normalized_type(self.types.peel_access_marker(ty).1), Type::Vector(..))
                }) && radix_semantic_core::passes::const_int_value(index).is_some_and(|lane| u8::try_from(lane).is_ok())
                    && self.kernel_power_operand_is_total(base)
            }
            HirExpressionKind::MethodCall(receiver, method, generic_args, args, conversion)
                if generic_args.is_empty() && conversion.is_none() =>
            {
                let Some(name) = self.resolve_method_name(*method) else {
                    return false;
                };
                let Some(receiver_ty) = receiver.ty else {
                    return false;
                };
                let receiver_ty = self.method_receiver_payload_id(receiver_ty);
                if !self.is_fractus_family(receiver_ty) {
                    return false;
                }
                radix_intrinsics::lookup_method_for_type(self.normalized_type(receiver_ty), name, args.len())
                    .is_some_and(|entry| {
                        !entry.failable
                            && self.kernel_power_operand_is_total(receiver)
                            && args
                                .iter()
                                .all(|arg| self.kernel_power_operand_is_total(&arg.expr))
                    })
            }
            _ => false,
        }
    }

    /// Produce `rank` constant or `TensorExtent` operands for a tensor.
    /// A literal slice must have at least `rank` entries (otherwise indexing panics);
    /// without it, an axis outside `u32` returns `None` without a diagnostic.
    pub(super) fn tensor_axis_extents(
        &mut self,
        tensor: &MirPlace,
        literal: Option<&[i64]>,
        rank: usize,
        span: Span,
    ) -> Option<Vec<MirOperand>> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        (0..rank)
            .map(|axis| match literal {
                Some(dimensions) => Some(MirOperand::Constant(MirConstant::Int(dimensions[axis]))),
                None => Some(self.assign_temp(
                    MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(tensor.clone()),
                        axis: u32::try_from(axis).ok()?,
                    },
                    numerus,
                    span,
                )),
            })
            .collect()
    }

    /// Conjoin `0 <= coordinate < extent` for each paired axis, without short-circuiting.
    /// Callers supply equally sized slices; `zip` ignores excess entries. No paired
    /// axes yields `None`, not a constant-true condition.
    pub(super) fn tensor_in_range_condition(
        &mut self,
        values: &[MirOperand],
        extents: &[MirOperand],
        span: Span,
    ) -> Option<MirOperand> {
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut within: Option<MirOperand> = None;
        for (value, extent) in values.iter().zip(extents) {
            let low = self.binary_temp(
                MirBinOp::GtEq,
                value.clone(),
                MirOperand::Constant(MirConstant::Int(0)),
                bivalens,
                span,
            );
            let high = self.binary_temp(MirBinOp::Lt, value.clone(), extent.clone(), bivalens, span);
            let axis_in = self.binary_temp(MirBinOp::And, low, high, bivalens, span);
            within = Some(match within {
                Some(previous) => self.binary_temp(MirBinOp::And, previous, axis_in, bivalens, span),
                None => axis_in,
            });
        }
        within
    }

    /// Try explicit bounds/error lowering of an unhandled kernel tensor get/set.
    ///
    /// Requires a text alternate-exit channel, no active handlers/traps, and a
    /// nonempty literal coordinate list matching tensor rank. `lowered_receiver`
    /// is the already-evaluated receiver. An out-of-range access returns the stored
    /// diagnostic text via `ReturnError`, not `TryCall`; valid device accesses use
    /// linear places and host accesses use collection intrinsics.
    ///
    /// # Errors
    /// Outer `None` declines this specialization so the caller can try ordinary
    /// lowering. `Some(Err(_))` means it was selected but emission failed; `Some(Ok(_))`
    /// contains the read result or the unit store result. Emission errors accumulate.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower) fn lower_kernel_checked_tensor_access(
        &mut self,
        op: MirCollectionOp,
        lowered_receiver: &MirOperand,
        receiver: &HirExpression,
        method_name: &str,
        args: &[radix_hir::HirCallArg],
        expr_ty: MirType,
        span: Span,
    ) -> LoweringProbe<MirOperand> {
        if self.device.role.is_none() || !self.scopes.handlers.is_empty() || !self.scopes.traps.is_empty() {
            return None;
        }
        let channel = self.signature.error_ty?;
        if !matches!(self.types.get(channel.semantic_id()), Type::Primitive(Primitive::String)) {
            return None;
        }
        let is_set = op == MirCollectionOp::TensorSet;
        if args.len() != if is_set { 2 } else { 1 } || !self.is_failable_tensor_method(receiver, method_name, args) {
            return None;
        }
        let HirExpressionKind::Array(items) = &args[0].expr.kind else {
            return None;
        };
        let coordinates: Vec<&HirExpression> = items
            .iter()
            .map(|item| match item {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect::<Option<_>>()?;
        let rank = coordinates.len();
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        let CollectionIteraKind::Shaped { rank: tensor_rank, literal, matrix: false, .. } =
            self.classify_collection_itera(receiver_ty, HirForMode::From, rank)
        else {
            return None;
        };
        if rank == 0 || tensor_rank != rank {
            return None;
        }
        Some(
            self.emit_kernel_checked_tensor_access(
                is_set,
                lowered_receiver,
                MirType::semantic(receiver_ty),
                args,
                &coordinates,
                literal.as_deref(),
                expr_ty,
                span,
            )
            .ok_or(LoweringFailure),
        )
    }

    /// Emit bounds/error edges, evaluating coordinates and store arguments before branching.
    /// Requires nonempty coordinates and matching extents; missing types yield `None`.
    /// The failure returns immediately rather than rejoining the access.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_kernel_checked_tensor_access(
        &mut self,
        is_set: bool,
        lowered_receiver: &MirOperand,
        receiver_ty: MirType,
        args: &[radix_hir::HirCallArg],
        coordinates: &[&HirExpression],
        literal: Option<&[i64]>,
        expr_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let rank = coordinates.len();
        let tensor = self.materialize_operand_place(lowered_receiver.clone(), receiver_ty, span);
        let extents = self.tensor_axis_extents(&tensor, literal, rank, span)?;
        let mut values = Vec::with_capacity(rank);
        for coordinate in coordinates {
            values.push(self.lower_expr_value(coordinate)?);
        }
        let stored = if is_set {
            Some(self.lower_marked_call_arg(&args[1])?)
        } else {
            None
        };
        let condition = self.tensor_in_range_condition(&values, &extents, span)?;

        let ok_block = self.fresh_block(span);
        let fail_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: ok_block, else_block: fail_block },
            span,
        );
        self.switch_to(fail_block);
        let text = if is_set {
            self.context.diagnostics.ponde_invalid_index
        } else {
            self.context.diagnostics.accipe_invalid_index
        };
        self.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(text))),
            span,
        );
        self.switch_to(ok_block);

        if self.is_device_lowering() {
            // Device accesses need linear places; tensor intrinsics use host index lists.
            let mut linear = values[0].clone();
            for (value, extent) in values.iter().zip(&extents).skip(1) {
                let scaled = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Mul, lhs: linear, rhs: extent.clone() },
                    numerus,
                    span,
                );
                linear = self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Add, lhs: scaled, rhs: value.clone() },
                    numerus,
                    span,
                );
            }
            let mut place = tensor;
            place.projections.push(MirProjection::Index(linear));
            return Some(if let Some(value) = stored {
                let value_ty = MirType::semantic(args[1].expr.ty?);
                self.assign(place, value, value_ty, span);
                MirOperand::Constant(MirConstant::Unit)
            } else {
                let destination = self.push_temp(expr_ty, span);
                self.assign(MirPlace::temp(destination), MirOperand::Place(place), expr_ty, span);
                MirOperand::Temp(destination)
            });
        }

        let items: Vec<MirAggregateItem> = values.into_iter().map(MirAggregateItem::Operand).collect();
        let list_ty = MirType::semantic(self.widen_ranged_array_for_operands(args[0].expr.ty?, &items));
        let list = self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(items), list_ty, span);
        let receiver = MirOperand::Place(tensor);
        Some(match stored {
            Some(value) => {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![receiver, list, value],
                    expr_ty,
                    span,
                );
                MirOperand::Constant(MirConstant::Unit)
            }
            None => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![receiver, list],
                expr_ty,
                span,
            ),
        })
    }

    /// Recognize exactly one failable tensor method call with nonempty array indices.
    /// Accept a tail expression or one expression statement, not additional work.
    /// Returns borrowed receiver/coordinates, or `None` without recording an error.
    pub(super) fn kernel_default_tensor_read<'h>(
        &self,
        body: &'h HirBlock,
    ) -> Option<(&'h HirExpression, Vec<&'h HirExpression>)> {
        let call = match (body.statements.as_slice(), body.expr.as_deref()) {
            ([], Some(call)) => call,
            ([statement], None) => match &statement.kind {
                HirStatementKind::Expr(call) => call,
                _ => return None,
            },
            _ => return None,
        };
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &call.kind else {
            return None;
        };
        let method_name = self.resolve_method_name(*method)?;
        let payload = self
            .types
            .get(self.method_receiver_payload_id(receiver.ty?));
        let entry = radix_intrinsics::lookup_method_for_type(payload, method_name, args.len())?;
        if !entry.failable || args.len() != 1 || !matches!(payload, Type::Tensor(..)) {
            return None;
        }
        let HirExpressionKind::Array(items) = &args[0].expr.kind else {
            return None;
        };
        let coordinates: Vec<&HirExpression> = items
            .iter()
            .map(|item| match item {
                HirArrayElement::Expr(expr) => Some(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect::<Option<_>>()?;
        (!coordinates.is_empty()).then_some((receiver.as_ref(), coordinates))
    }
}
