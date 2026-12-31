//! Collection receiver methods: tensor `limes` and rope, list elementwise,
//! negation and `ordina`, glyph products and collection ops, vector outer product, and `SiLU`.

#[allow(clippy::wildcard_imports)]
use super::*;

impl FunctionBuilder<'_> {
    /// Read a saturating word operand as the exact integer carrier its method math runs in.
    ///
    /// A saturating integer cell reads as an exact integer: `abs`, `signum`, `minimus` and
    /// `maximus` compute in the carrier the checker selected (`numerus`, or `u64` for
    /// `saturating<u64>`), and the destination store applies saturation. A non-saturating
    /// operand passes through unchanged.
    pub(super) fn settle_saturating_word_operand(
        &mut self,
        operand: MirOperand,
        source: &HirExpression,
        carrier: MirType,
        span: Span,
    ) -> MirOperand {
        let Some(source_ty) = source.ty else {
            return operand;
        };
        let payload = self.method_receiver_payload_id(source_ty);
        if !matches!(self.normalized_type(payload), Type::SaturatingWord(_)) {
            return operand;
        }
        self.convert_operand_to(operand, MirType::semantic(payload), carrier.semantic_id(), span)
    }

    /// Settle a saturating word argument for scalar `minimus`/`maximus` calls into the exact
    /// scalar carrier `carrier`, leaving list and tensor elementwise extrema untouched.
    pub(super) fn settle_extremum_saturating_arg(
        &mut self,
        operand: MirOperand,
        source: &HirExpression,
        carrier: MirType,
        span: Span,
    ) -> MirOperand {
        if !matches!(
            self.normalized_type(carrier.semantic_id()),
            Type::Primitive(_) | Type::SizedNumeric(..)
        ) {
            return operand;
        }
        self.settle_saturating_word_operand(operand, source, carrier, span)
    }

    /// Give an unsized float receiver the sized float result's width when contextual typing
    /// selected it.
    ///
    /// Otherwise preserve the operand. This prevents same-as-receiver math intrinsics from carrying
    /// inconsistent input/result widths; a missing receiver type returns `None`.
    pub(super) fn settle_unsized_float_receiver(
        &mut self,
        receiver: &HirExpression,
        lowered: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let receiver_ty = self.expr_ty(receiver)?;
        let unsized_float = matches!(
            self.normalized_type(receiver_ty.semantic_id()),
            Type::Primitive(Primitive::Float)
        );
        let sized_float = matches!(
            self.normalized_type(result_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Float, _)
        );
        if unsized_float && sized_float {
            return Some(self.assign_temp(MirValueKind::Operand(lowered), result_ty, span));
        }
        Some(lowered)
    }

    /// Lower the analyzed tensor edge policy, queuing custom/deferred dispatch for later
    /// resolution.
    ///
    /// No value arguments are allowed. Custom policies temporarily use a builtin tag keyed by the
    /// result temp; missing policy facts, a non-temp result, or a poisoned pending queue diagnose.
    pub(super) fn lower_tensor_limes(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if !args.is_empty() {
            self.errors.push(MirError::validation(
                expr.span,
                "tensor edge resolution does not accept value arguments",
            ));
            return None;
        }
        let Some(policy) = self
            .context
            .tensor_edges
            .policies
            .calls
            .get(&expr.id)
            .copied()
        else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "tensor edge resolution policy resolution is missing from semantic analysis",
            ));
            return None;
        };
        let (mir_policy, pending) = match policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => (
                MirEdgePolicy::Builtin(match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
                }),
                None,
            ),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => (
                // Staging tag only: pending dispatch must replace it before final validation.
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                Some(super::PendingTensorLimesDispatch::Custom { policy_def, remap, transform }),
            ),
            radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type } => (
                // Generic templates retain this tag until a concrete policy can be instantiated.
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                Some(super::PendingTensorLimesDispatch::Deferred { policy_type }),
            ),
        };
        let lowered_receiver = self.lower_expr_value(receiver)?;
        let return_ty = self.expr_ty(expr)?;
        let value = self.runtime_call_value(
            MirIntrinsic::TensorEdgePolicy(mir_policy),
            vec![lowered_receiver],
            return_ty,
            expr.span,
        );
        if let Some(dispatch) = pending {
            let MirOperand::Temp(destination) = value else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "custom tensor edge resolution did not lower to a value temporary",
                ));
                return None;
            };
            if let Ok(mut queue) = self.context.tensor_edges.pending_limes.lock() {
                queue.push(super::PendingTensorLimes {
                    function: self.signature.parent_function_id,
                    destination,
                    dispatch,
                    span: expr.span,
                });
            } else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "tensor edge resolution callback queue was poisoned during lowering",
                ));
                return None;
            }
        }
        Some(value)
    }

    /// Emit the registry-selected rotary tensor operation with operands `[receiver, pos, dim,
    /// table]`.
    ///
    /// Requires two value arguments and an explicit size argument. Concrete dimensions are integer
    /// constants; symbolic dimensions remain `ShapeSize` terms until generic instantiation.
    pub(super) fn lower_tensor_rope(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        method_name: &str,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self
            .collection_method_op(receiver, method, args, expr.id, expr.span)
            .is_none()
        {
            self.errors.push(MirError::not_yet(
                expr.span,
                format!("{method_name} method is not admitted for this receiver"),
            ));
            return None;
        }
        let (op, deferred_policy) = match self.resolve_rope_layout_policy(generic_args, expr.id, expr.span)? {
            super::TensorRopeLayout::Interleaved => (MirCollectionOp::TensorRope, None),
            super::TensorRopeLayout::Half => (MirCollectionOp::TensorRopeHalf, None),
            super::TensorRopeLayout::Forwarded(policy_param) => (MirCollectionOp::TensorRope, Some(policy_param)),
        };
        let [pos, rope_table] = args else {
            self.errors.push(MirError::validation(
                expr.span,
                format!("{method_name} requires a position and an explicit rope table argument"),
            ));
            return None;
        };
        let receiver = self.lower_expr_value(receiver)?;
        let pos = self.lower_expr_value(&pos.expr)?;
        let rope_table = self.lower_expr_value(&rope_table.expr)?;
        let dim = self.lower_rope_dim(method_name, generic_args, expr.span)?;
        let ty = self.expr_ty(expr)?;
        let value = self.runtime_call_value(
            MirIntrinsic::Collection(op),
            vec![receiver, pos, dim, rope_table],
            ty,
            expr.span,
        );
        if let Some(policy_param) = deferred_policy {
            self.record_deferred_tensor_policy(
                &value,
                super::MirTensorPolicyOp::RopeLayout,
                policy_param,
                expr.id,
                expr.span,
            )?;
        }
        Some(value)
    }

    /// Read the first explicit size argument as a natural dimension or an interned symbolic
    /// witness.
    ///
    /// Missing/non-size arguments or names without a matching index parameter diagnose and return
    /// `None`. This relies on semantic admission for dimension bounds and generic arity.
    pub(super) fn lower_rope_dim(
        &mut self,
        method_name: &str,
        generic_args: &[TypeId],
        span: Span,
    ) -> Option<MirOperand> {
        let Some(&generic_arg) = generic_args.first() else {
            self.errors.push(MirError::validation(
                span,
                format!("{method_name} requires one concrete magnitudo generic argument"),
            ));
            return None;
        };
        let size = match self.types.get(generic_arg) {
            Type::Param(symbol) => self
                .context
                .interner
                .and_then(|interner| radix_types::parse_explicit_size(interner.resolve(*symbol))),
            _ => None,
        };
        let name = match size {
            Some(radix_types::ExplicitSize::Natural(value)) => {
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "Faber natural capacities are bounded before MIR lowering"
                )]
                return Some(MirOperand::Constant(MirConstant::Int(value as i64)));
            }
            Some(radix_types::ExplicitSize::Name(name)) => name,
            Some(radix_types::ExplicitSize::Shape(_)) | None => {
                self.errors.push(MirError::validation(
                    span,
                    format!("{method_name} generic dimension is not a magnitudo argument"),
                ));
                return None;
            }
        };
        let symbol = self
            .context
            .interner
            .and_then(|interner| interner.lookup(name));
        let Some(shape) = symbol.and_then(|symbol| {
            (0..self.types.index_count()).find_map(|ordinal| {
                #[expect(clippy::cast_possible_truncation, reason = "IndexId is a bounded arena index")]
                let id = IndexId(ordinal as u32);
                matches!(self.types.get_index(id), IndexExpr::Param(found) if *found == symbol).then_some(id)
            })
        }) else {
            self.errors.push(MirError::validation(
                span,
                format!("{method_name} generic dimension has no shape witness"),
            ));
            return None;
        };
        Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }))
    }

    /// Lower `x.topk<size K[, via asc|desc]>([axis k])` on a Tensor receiver to
    /// `MirCollectionOp::TensorTopk(receiver, k, axis, descending)`.
    pub(super) fn lower_tensor_topk(
        &mut self,
        receiver: &HirExpression,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
        argsort: bool,
    ) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let ty = if argsort {
            let recv_ty = self.method_receiver_payload_id(receiver.ty?);
            let Type::Tensor(elem, _) = self.types.get(recv_ty) else {
                return None;
            };
            let Type::Tensor(_, shape) = self.types.get(result_ty.semantic_id()) else {
                return None;
            };
            let pair = (0..self.types.type_count()).find_map(|n| {
                let id = TypeId(u32::try_from(n).ok()?);
                let Type::Tuple(items) = self.types.get(id) else { return None; };
                let [values, indices] = items.as_slice() else { return None; };
                (matches!(self.types.get(*values), Type::Tensor(e, s) if self.types.equals(*e, *elem) && self.types.index_equals(*s, *shape)) && self.types.equals(*indices, result_ty.semantic_id())).then_some(id)
            })?;
            MirType::semantic(pair)
        } else {
            result_ty
        };
        let lowered_receiver = self.lower_expr_value(receiver)?;
        let axis: i64 = if args.is_empty() {
            0
        } else if args.len() == 1 {
            let axis_val = match &args[0].expr.kind {
                HirExpressionKind::Literal(HirLiteral::Int(v)) => i64::try_from(*v).ok(),
                _ => match self.lower_expr_value(&args[0].expr)? {
                    MirOperand::Constant(MirConstant::Int(v)) => Some(v),
                    _ => None,
                },
            };
            match axis_val {
                Some(v) if v >= 0 => v,
                _ => {
                    self.errors.push(MirError::validation(
                        args[0].span,
                        "tensor topk axis must be a non-negative integer constant",
                    ));
                    return None;
                }
            }
        } else {
            self.errors
                .push(MirError::validation(expr.span, "tensor topk expects zero or one axis argument"));
            return None;
        };
        let axis_idx = usize::try_from(axis).ok()?;
        let k: i64 = if argsort {
            // Reserved ordering ABI tag: select the receiver's entire axis.
            -1
        } else {
            let mut ret = ty.semantic_id();
            while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(ret) {
                ret = *inner;
            }
            let Type::Tuple(items) = self.types.get(ret) else {
                self.errors.push(MirError::validation(
                    expr.span,
                    "tensor topk result must be a two-element tensor tuple",
                ));
                return None;
            };
            let mut vals = *items.first()?;
            while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.types.get(vals) {
                vals = *inner;
            }
            let Type::Tensor(_, shape) = self.types.get(vals) else {
                self.errors
                    .push(MirError::validation(expr.span, "tensor topk values result must be a tensor"));
                return None;
            };
            let dim = match self.types.get_index(*shape) {
                IndexExpr::Tuple(dims) => dims.get(axis_idx).copied(),
                IndexExpr::Literal(_) if axis_idx == 0 => Some(*shape),
                _ => None,
            };
            match dim.map(|d| self.types.get_index(d)) {
                Some(IndexExpr::Literal(v)) => i64::try_from(*v).ok()?,
                _ => {
                    self.errors.push(MirError::validation(
                        expr.span,
                        "tensor topk could not resolve compile-time size K from result shape",
                    ));
                    return None;
                }
            }
        };
        let dir_args = if argsort {
            generic_args
        } else if generic_args.len() > 1 {
            &generic_args[1..]
        } else {
            &[]
        };
        let descending = self.resolve_list_direction_bool(dir_args, expr.id, expr.span, !argsort)?;
        let pair = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorTopk),
            vec![
                lowered_receiver,
                MirOperand::Constant(MirConstant::Int(k)),
                MirOperand::Constant(MirConstant::Int(axis)),
                MirOperand::Constant(MirConstant::Bool(descending)),
            ],
            ty,
            expr.span,
        );
        if argsort {
            let MirOperand::Temp(temp) = pair else {
                return None;
            };
            let mut place = MirPlace::temp(temp);
            place
                .projections
                .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
            Some(MirOperand::Place(place))
        } else {
            Some(pair)
        }
    }

    /// Lower admitted list arithmetic, comparisons, and Boolean pairs to one collection intrinsic.
    ///
    /// Operands are evaluated left to right and the result uses `expr`'s analyzed type. Live-length
    /// agreement is runtime work, not inferred from bounded capacities. An unrecognized operator
    /// records an unsupported error; failed/divergent operands or missing result types return
    /// `None`.
    pub(in crate::lower) fn lower_lista_elementwise(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let collection_op = match op {
            HirBinOp::Add => MirCollectionOp::ArrayAdd,
            HirBinOp::Sub => MirCollectionOp::ArraySub,
            HirBinOp::Mul | HirBinOp::Hadamard => MirCollectionOp::ArrayMul,
            HirBinOp::Div | HirBinOp::HadamardDiv => MirCollectionOp::ArrayDiv,
            HirBinOp::Mod => MirCollectionOp::ArrayMod,
            HirBinOp::TrueDiv => MirCollectionOp::ArrayTrueDiv,
            HirBinOp::Lt => MirCollectionOp::ArrayLt,
            HirBinOp::Gt => MirCollectionOp::ArrayGt,
            HirBinOp::LtEq => MirCollectionOp::ArrayLtEq,
            HirBinOp::GtEq => MirCollectionOp::ArrayGtEq,
            HirBinOp::ApproxEq => MirCollectionOp::ArrayValueEq,
            HirBinOp::ApproxNotEq => MirCollectionOp::ArrayValueNotEq,
            HirBinOp::And => MirCollectionOp::ArrayAnd,
            HirBinOp::Or => MirCollectionOp::ArrayOr,
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "lista elementwise lowering received a non-arithmetic operator",
                ));
                return None;
            }
        };
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        let result_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(collection_op),
            vec![lhs_value, rhs_value],
            result_ty,
            expr.span,
        ))
    }

    /// Probe list negation or Boolean complement after peeling access markers.
    ///
    /// The caller must supply `Neg` or `Not`. Outer `None` means no receiver type or no list
    /// carrier; `Some(Err(_))` means a recognized list failed to lower; `Some(Ok(value))` is the
    /// result.
    pub(in crate::lower) fn lower_lista_negate(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let ty = operand.ty?;
        let payload = self.types.peel_access_marker(ty).1;
        if !matches!(
            self.normalized_type(payload),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            return None;
        }
        let lowered = (|| {
            let value = self.lower_expr_value(operand)?;
            let result_ty = self.expr_ty(expr)?;
            Some(self.runtime_call_value(
                MirIntrinsic::Collection(if op == HirUnOp::Not {
                    MirCollectionOp::ArrayNot
                } else {
                    MirCollectionOp::ArrayNeg
                }),
                vec![value],
                result_ty,
                expr.span,
            ))
        })();
        Some(lowered.ok_or(LoweringFailure))
    }

    /// Lower shaped arithmetic through vector/matrix/tensor method equivalents.
    ///
    /// Covers elementwise addition/subtraction, dot/cross, outer, and Hadamard operations; Kronecker
    /// products are refused. Missing types/unsupported families diagnose. Selected routes evaluate
    /// operands once; failure returns `None`.
    pub(in crate::lower) fn lower_glyph_product(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(lhs_ty_id) = lhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph product lhs operand"));
            return None;
        };
        let Some(rhs_ty_id) = rhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph product rhs operand"));
            return None;
        };
        let lhs_ty = self
            .normalized_type(self.types.peel_access_marker(lhs_ty_id).1)
            .clone();
        let rhs_ty = self
            .normalized_type(self.types.peel_access_marker(rhs_ty_id).1)
            .clone();

        if op == HirBinOp::TensorProduct {
            if matches!((&lhs_ty, &rhs_ty), (Type::Vector(..), Type::Vector(..))) {
                return self.lower_vector_outer(lhs, rhs, expr);
            }
            let detail = if matches!((&lhs_ty, &rhs_ty), (Type::Matrix(..), Type::Matrix(..))) {
                "matrix tensor product (Kronecker)"
            } else if matches!((&lhs_ty, &rhs_ty), (Type::Tensor(..), Type::Tensor(..))) {
                "tensor tensor product (Kronecker)"
            } else {
                "tensor product"
            };
            self.glyph_fail_closed(detail, expr.span);
            return None;
        }

        if op == HirBinOp::Dot && matches!((&lhs_ty, &rhs_ty), (Type::Vector(..), Type::Matrix(..))) {
            return self.lower_vector_matrix_dot(lhs, rhs, expr);
        }

        let Some(method_name) = glyph_method_name(op, &lhs_ty, &rhs_ty) else {
            self.glyph_fail_closed("glyph product operand types", expr.span);
            return None;
        };

        match (&lhs_ty, &rhs_ty) {
            (Type::Tensor(..), Type::Tensor(..)) => self.lower_glyph_collection_op(lhs, method_name, rhs, expr),
            (Type::Vector(..), Type::Vector(..)) => {
                let arg = HirCallArg { name: None, spread: false, marker: None, expr: rhs.clone(), span: rhs.span };
                self.lower_vector_method(lhs, method_name, std::slice::from_ref(&arg), expr)
                    .and_then(Result::ok)
            }
            (Type::Matrix(..), Type::Matrix(..) | Type::Vector(..)) => {
                let arg = HirCallArg { name: None, spread: false, marker: None, expr: rhs.clone(), span: rhs.span };
                self.lower_matrix_method(lhs, method_name, std::slice::from_ref(&arg), expr)
            }
            _ => {
                self.glyph_fail_closed("glyph product operand types", expr.span);
                None
            }
        }
    }

    /// Record unsupported shaped arithmetic instead of inventing a replacement intrinsic.
    pub(super) fn glyph_fail_closed(&mut self, detail: &str, span: Span) {
        self.errors
            .push(MirError::not_yet(span, format!("{detail} is not supported on the MIR target")));
    }

    /// Reuse the tensor method registry for a binary glyph with one peer operand.
    ///
    /// A missing receiver type diagnoses; no matching row/op returns `None` without a new
    /// diagnostic.
    pub(super) fn lower_glyph_collection_op(
        &mut self,
        lhs: &HirExpression,
        method_name: &str,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Some(receiver_ty) = lhs.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "glyph collection receiver"));
            return None;
        };
        let receiver_ty = self.normalized_type(self.method_receiver_payload_id(receiver_ty));
        let entry = radix_intrinsics::lookup_method_for_type(receiver_ty, method_name, 1)?;
        let op = radix_intrinsics::mir_collection_op(entry)?;
        let lowered_args = vec![self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?];
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Collection(op), lowered_args, ty, expr.span))
    }

    /// Build row-major outer-product cells, evaluating each vector operand once.
    ///
    /// Requires literal widths and a result no larger than 4x4; other shapes diagnose. Cell
    /// products use the left vector's element type and the aggregate uses the analyzed result type.
    pub(super) fn lower_vector_outer(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (Type::Vector(lhs_elem, lhs_width), Type::Vector(_, rhs_width)) =
            (self.normalized_type(lhs.ty?).clone(), self.normalized_type(rhs.ty?).clone())
        else {
            self.errors
                .push(MirError::unsupported(expr.span, "outer product requires vector operands"));
            return None;
        };
        let Some(rows) = radix_semantic_core::literal_vector_width(lhs_width, self.types) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "outer product with non-literal width before MIR lowering",
            ));
            return None;
        };
        let Some(columns) = radix_semantic_core::literal_vector_width(rhs_width, self.types) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "outer product with non-literal width before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors.push(MirError::not_yet(
                expr.span,
                "outer product matrix register exceeds 4x4 CPU subset",
            ));
            return None;
        }
        let lhs_operand = self.lower_expr_value(lhs)?;
        let lhs_place = self.value_base_place(lhs_operand, MirType::semantic(lhs.ty?), lhs.span);
        let rhs_operand = self.lower_expr_value(rhs)?;
        let rhs_place = self.value_base_place(rhs_operand, MirType::semantic(rhs.ty?), rhs.span);
        let elem_ty = MirType::semantic(lhs_elem);
        let matrix_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let lhs = vector_lane_operand(&lhs_place, row);
                let rhs = vector_lane_operand(&rhs_place, column);
                let value = self.assign_temp(MirValueKind::Binary { op: MirBinOp::Mul, lhs, rhs }, elem_ty, expr.span);
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            matrix_ty,
            expr.span,
        )
        .into()
    }

    /// Compose the tensor GELU approximation over scalar arithmetic, reading x once.
    ///
    /// On the host, narrow bare/trapping floats compute in binary64 and narrow once into
    /// the declared result type; device bodies and saturating/ranged cells keep per-step
    /// operations at `result_ty`.
    pub(super) fn lower_scalar_gelu(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let rec_ty = self.expr_ty(receiver)?;
        let work_ty = self.scalar_activation_work_type(result_ty)?;
        let input = self.lower_expr_value(receiver)?;
        let x = if work_ty == result_ty {
            input
        } else {
            self.activation_convert(input, rec_ty, work_ty, expr.span)
        };
        let x2 = self.binary_temp(MirBinOp::Mul, x.clone(), x.clone(), work_ty, expr.span);
        let x3 = self.binary_temp(MirBinOp::Mul, x2, x.clone(), work_ty, expr.span);
        let cubic = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Constant(MirConstant::Float(0.044715)),
            x3,
            work_ty,
            expr.span,
        );
        let sum = self.binary_temp(MirBinOp::Add, x.clone(), cubic, work_ty, expr.span);
        let inner = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Constant(MirConstant::Float(0.7978845608028654)),
            sum,
            work_ty,
            expr.span,
        );
        let tanh = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Tanh)),
            vec![inner],
            work_ty,
            expr.span,
        );
        let raised = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Constant(MirConstant::Float(1.0)),
            tanh,
            work_ty,
            expr.span,
        );
        let half_x = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Constant(MirConstant::Float(0.5)),
            x,
            work_ty,
            expr.span,
        );
        let result = self.binary_temp(MirBinOp::Mul, half_x, raised, work_ty, expr.span);
        Some(if work_ty == result_ty {
            result
        } else {
            self.activation_convert(result, work_ty, result_ty, expr.span)
        })
    }

    /// Compose scalar SiLU (`x / (1 + exp(-x))`) from scalar arithmetic, evaluating `x` once.
    ///
    /// On the host, narrow bare/trapping floats compute in binary64 and narrow once into
    /// the declared result type; device bodies and saturating/ranged cells keep per-step
    /// operations at `result_ty`.
    pub(super) fn lower_scalar_silu(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let rec_ty = self.expr_ty(receiver)?;
        let work_ty = self.scalar_activation_work_type(result_ty)?;
        let input = self.lower_expr_value(receiver)?;
        let x = if work_ty == result_ty {
            input
        } else {
            self.activation_convert(input, rec_ty, work_ty, expr.span)
        };
        let negated =
            self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: x.clone() }, work_ty, expr.span);
        let exponent = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Exp)),
            vec![negated],
            work_ty,
            expr.span,
        );
        let denominator = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Constant(MirConstant::Float(1.0)),
            exponent,
            work_ty,
            expr.span,
        );
        let result = self.binary_temp(MirBinOp::Div, x, denominator, work_ty, expr.span);
        Some(if work_ty == result_ty {
            result
        } else {
            self.activation_convert(result, work_ty, result_ty, expr.span)
        })
    }

    /// Keep a composed host scalar activation in binary64 until its declared narrow result is stored.
    ///
    /// `None` means arena preparation omitted `ensure_activation_f64_work_types`, not that narrow
    /// intermediates should be emitted. Kernel/device bodies, binary64/unbounded floats, and
    /// saturating/ranged cells retain `result_ty` directly.
    fn scalar_activation_work_type(&self, result_ty: MirType) -> Option<MirType> {
        if self.device.shader_stage.is_some() || self.device.role.is_some() {
            return Some(result_ty);
        }
        if !matches!(
            self.types.get(result_ty.semantic_id()),
            Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::FloatBits(_)
            )
        ) {
            return Some(result_ty);
        }
        self.types
            .find_sized_numeric(Primitive::Float, NumericWidth::F64)
            .map(MirType::semantic)
    }

    /// Compose `x / (1 + exp(-x))` from existing tensor/unary intrinsics, evaluating `x` once.
    pub(super) fn lower_tensor_silu(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let tensor_ty = self.expr_ty(expr)?;
        let work_ty = self.tensor_silu_work_type(tensor_ty)?;
        let input = self.lower_expr_value(receiver)?;
        let x = if work_ty == tensor_ty {
            input
        } else {
            self.activation_convert(input, tensor_ty, work_ty, expr.span)
        };
        let negated = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
            vec![x.clone()],
            work_ty,
            expr.span,
        );
        let exponent = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Exp, operand: negated }, work_ty, expr.span);
        let denominator = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
            vec![exponent, MirOperand::Constant(MirConstant::Float(1.0))],
            work_ty,
            expr.span,
        );
        let result = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
            vec![x, denominator],
            work_ty,
            expr.span,
        );
        Some(if work_ty == tensor_ty {
            result
        } else {
            self.activation_convert(result, work_ty, tensor_ty, expr.span)
        })
    }

    /// Keep the composed host activation in binary64 until its declared tensor result is stored.
    ///
    /// `None` means arena preparation omitted `ensure_activation_f64_work_types`, not that f32
    /// intermediates should be emitted. Kernel/device bodies retain their per-operation
    /// element-width rounding contract.
    fn tensor_silu_work_type(&self, tensor_ty: MirType) -> Option<MirType> {
        if self.device.shader_stage.is_some() || self.device.role.is_some() {
            return Some(tensor_ty);
        }
        let Type::Tensor(element, shape) = self.types.get(tensor_ty.semantic_id()) else {
            return Some(tensor_ty);
        };
        if !matches!(
            self.types.get(*element),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        ) {
            return Some(tensor_ty);
        }
        let double = self
            .types
            .find_sized_numeric(Primitive::Float, NumericWidth::F64)?;
        self.types
            .find_equal(&Type::Tensor(double, *shape))
            .map(MirType::semantic)
    }

    /// Convert one activation operand between its declared type and the host work type.
    fn activation_convert(
        &mut self,
        value: MirOperand,
        source_ty: MirType,
        target_ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            target_ty,
            span,
        )
    }

    /// `.detach()` is stop-gradient: forward it is the receiver's own value (same type,
    /// same shape, no copy); the AIR lane's reverse walk is what routes cotangents around it.
    pub(super) fn lower_detach(&mut self, receiver: &HirExpression) -> Option<MirOperand> {
        self.lower_expr_value(receiver)
    }

    /// Compose the logistic activation from `tanh`, evaluating `x` once.
    ///
    /// `sigmoid(x) = 1 / (1 + exp(-x))` is the definition, and
    /// `0.5 * (1 + tanh(x / 2))` is its stable equivalent: the same value without an
    /// exponential that can overflow for a large negative argument, so the result
    /// saturates to 1 and 0 instead of trapping. The scalar and lifted-tensor registry
    /// rows share this expansion, so every consumer of MIR gets one definition rather
    /// than a hand-written formula per target. It is inexact, like `tanh`.
    pub(super) fn lower_sigmoid(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let payload = self
            .types
            .get(self.method_receiver_payload_id(receiver.ty?));
        let entry = radix_intrinsics::lookup_method_for_type(payload, "sigmoid", 0)?;
        let half = MirOperand::Constant(MirConstant::Float(0.5));
        let one = MirOperand::Constant(MirConstant::Float(1.0));
        let x = self.lower_expr_value(receiver)?;
        if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor) {
            let halved = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                vec![x, half.clone()],
                result_ty,
                expr.span,
            );
            let tanh = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorMath(radix_types::MirMathFunction::Tanh)),
                vec![halved],
                result_ty,
                expr.span,
            );
            let raised = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                vec![tanh, one],
                result_ty,
                expr.span,
            );
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                vec![raised, half],
                result_ty,
                expr.span,
            ));
        }
        if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Float) {
            return None;
        }
        let halved = self.binary_temp(MirBinOp::Mul, x, half.clone(), result_ty, expr.span);
        let tanh = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Tanh)),
            vec![halved],
            result_ty,
            expr.span,
        );
        let raised = self.binary_temp(MirBinOp::Add, tanh, one, result_ty, expr.span);
        Some(self.binary_temp(MirBinOp::Mul, raised, half, result_ty, expr.span))
    }

    /// Compose linear interpolation `a + (b - a) * t` from existing arithmetic, evaluating
    /// each operand once. A scalar `t` broadcasts through the tensor multiply.
    pub(super) fn lower_lerp(
        &mut self,
        receiver: &HirExpression,
        peer: &HirExpression,
        weight: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let payload = self
            .types
            .get(self.method_receiver_payload_id(receiver.ty?));
        let entry = radix_intrinsics::lookup_method_for_type(payload, "lerp", 2)?;
        let a = self.lower_expr_value(receiver)?;
        let b = self.lower_expr_value(peer)?;
        let t = self.lower_expr_value(weight)?;
        if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor) {
            let difference = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                vec![b, a.clone()],
                result_ty,
                expr.span,
            );
            let scaled = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                vec![difference, t],
                result_ty,
                expr.span,
            );
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                vec![a, scaled],
                result_ty,
                expr.span,
            ));
        }
        if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Float) {
            return None;
        }
        let difference = self.binary_temp(MirBinOp::Sub, b, a.clone(), result_ty, expr.span);
        let scaled = self.binary_temp(MirBinOp::Mul, difference, t, result_ty, expr.span);
        Some(self.binary_temp(MirBinOp::Add, a, scaled, result_ty, expr.span))
    }

    /// Replace an addressable plain list with its sorted result for zero-argument `ordina`.
    ///
    /// Access markers are peeled for dispatch. Other receivers/methods/arities return `None`; the
    /// successful operation stores back to the receiver and yields unit. Descending sorts reverse
    /// before and after the stable ascending sort so equal elements keep source order.
    pub(super) fn lower_lista_ordina(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<Result<MirOperand, ()>> {
        if method_name != "ordina" || !args.is_empty() {
            return None;
        }
        let payload_ty = self.method_receiver_payload_id(receiver.ty?);
        if !matches!(self.normalized_type(payload_ty), Type::Array(_)) {
            return None;
        }

        let Some(direction) = self.resolve_list_direction(generic_args, expr.id, expr.span, false) else {
            return Some(Err(()));
        };
        let Some(collection_ty) = self.expr_ty(receiver) else {
            return Some(Err(()));
        };
        let Some((place, ty)) = self.lower_assignment_place_with_fallback(receiver, collection_ty) else {
            return Some(Err(()));
        };
        let sorted = match direction {
            super::ListSortDirection::Descending => {
                let reversed = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Reverse),
                    vec![MirOperand::Place(place.clone())],
                    ty,
                    expr.span,
                );
                let sorted = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Sort),
                    vec![reversed],
                    ty,
                    expr.span,
                );
                self.runtime_call_value(MirIntrinsic::Collection(MirCollectionOp::Reverse), vec![sorted], ty, expr.span)
            }
            super::ListSortDirection::Ascending => self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Sort),
                vec![MirOperand::Place(place.clone())],
                ty,
                expr.span,
            ),
            super::ListSortDirection::Forwarded(policy_param) => {
                let sorted = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Sort),
                    vec![MirOperand::Place(place.clone())],
                    ty,
                    expr.span,
                );
                if self
                    .record_deferred_sort_direction(&sorted, policy_param, expr.id, expr.span)
                    .is_none()
                {
                    return Some(Err(()));
                }
                sorted
            }
        };
        self.assign(place, sorted, ty, expr.span);
        Some(Ok(MirOperand::Constant(MirConstant::Unit)))
    }
}

#[cfg(test)]
#[path = "collection_methods_test.rs"]
mod collection_methods_test;
