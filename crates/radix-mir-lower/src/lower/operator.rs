//! Unary, binary and comparison operators: type checks, ordering, range membership,
//! true division, tuple ordering, short-circuit logic, and argument widening.

use super::{
    DefId, FunctionBuilder, HirBinOp, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirLiteral,
    HirRangeKind, HirUnOp, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirCollectionOp,
    MirConstant, MirConversion, MirConversionFlavor, MirError, MirIntrinsic, MirOperand, MirOptionOp,
    MirOptionUnwrapMode, MirPlace, MirPlaceBase, MirTerminatorKind, MirType, MirTypeCheckOp, MirUnOp, MirValueKind,
    NumericWidth, Primitive, Type, TypeId, mir_bin_op, mir_un_op,
};

fn scaled_view<'a>(operand: &'a HirExpression, interner: &super::Interner) -> Option<&'a HirExpression> {
    let target = match &operand.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if interner.resolve(*method) == "transpose" && args.is_empty() =>
        {
            receiver.as_ref()
        }
        _ => operand,
    };
    match &target.kind {
        HirExpressionKind::MethodCall(_, method, _, _, _) if interner.resolve(*method) == "scaled" => Some(target),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    fn nullable_field_index_inner(&self, expr: &HirExpression) -> Option<TypeId> {
        let mut cursor = expr;
        loop {
            match &cursor.kind {
                HirExpressionKind::Ascribe { source: inner, .. }
                | HirExpressionKind::Ref(_, inner)
                | HirExpressionKind::Deref(inner) => cursor = inner,
                HirExpressionKind::Index(object, _) => {
                    let obj_ty = object.ty?;
                    let obj_norm = self.normalized_type(self.types.peel_access_marker(obj_ty).1);
                    let Type::Field { element, .. } = obj_norm else {
                        return None;
                    };
                    return self
                        .types
                        .nullable_inner(self.types.peel_access_marker(*element).1);
                }
                _ => return None,
            }
        }
    }

    fn is_absence_aware_nullable_field_predicate_op(&self, op: HirBinOp) -> bool {
        matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::LtEq
                | HirBinOp::Gt
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Contains
                | HirBinOp::NotContains
                | HirBinOp::Between
                | HirBinOp::NotBetween
        )
    }

    /// Lower a two-valued absence-aware comparison, equality, or containment predicate
    /// over one or two checked nullable typed field reads (`field<D, T ∪ none>[id]`, `#4963`).
    ///
    /// Evaluates LHS once then RHS once in written order, checks presence tags via
    /// `MirUnOp::IsNil` before unwrapping any payload (`MirOptionOp::Unwrap::Assume`),
    /// and never conflates `none` with a present empty string `""` or genuine `0`.
    fn lower_absence_aware_nullable_field_predicate(
        &mut self,
        op: HirBinOp,
        sides: radix_types::AbsenceAwarePredicate,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let lhs_inner = if sides.lhs {
            let Some(inner) = self.nullable_field_index_inner(lhs) else {
                self.errors.push(MirError::validation(
                    lhs.span,
                    "absence-aware predicate operand is not a nullable field read",
                ));
                return None;
            };
            Some(inner)
        } else {
            None
        };
        let rhs_inner = if sides.rhs {
            let Some(inner) = self.nullable_field_index_inner(rhs) else {
                self.errors.push(MirError::validation(
                    rhs.span,
                    "absence-aware predicate operand is not a nullable field read",
                ));
                return None;
            };
            Some(inner)
        } else {
            None
        };
        let is_membership = matches!(
            op,
            HirBinOp::Contains | HirBinOp::NotContains | HirBinOp::Between | HirBinOp::NotBetween
        );
        let lhs_raw = if !is_membership && let Some(lit) = self.exact_comparison_literal_operand(lhs) {
            lit
        } else {
            self.bind_eval_temp(lhs)?
        };
        let rhs_raw = if !is_membership && let Some(lit) = self.exact_comparison_literal_operand(rhs) {
            lit
        } else {
            self.bind_eval_temp(rhs)?
        };
        let bool_ty = self.expr_ty(expr)?;
        let any_nil = match (lhs_inner, rhs_inner) {
            (Some(_), None) => self.lower_nil_test(true, lhs_raw.clone(), bool_ty, lhs.span),
            (None, Some(_)) => self.lower_nil_test(true, rhs_raw.clone(), bool_ty, rhs.span),
            (Some(_), Some(_)) => {
                let l_nil = self.lower_nil_test(true, lhs_raw.clone(), bool_ty, lhs.span);
                let r_nil = self.lower_nil_test(true, rhs_raw.clone(), bool_ty, rhs.span);
                self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Or, lhs: l_nil, rhs: r_nil },
                    bool_ty,
                    expr.span,
                )
            }
            (None, None) => return None,
        };
        let absent_result = matches!(
            op,
            HirBinOp::NotEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::NotContains
                | HirBinOp::NotBetween
        );
        let result = self.push_temp(bool_ty, expr.span);
        let result_place = MirPlace::temp(result);
        let absent_block = self.fresh_block(expr.span);
        let present_block = self.fresh_block(expr.span);
        let join_block = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: any_nil, then_block: absent_block, else_block: present_block },
            expr.span,
        );

        self.switch_to(absent_block);
        self.assign(
            result_place.clone(),
            MirOperand::Constant(MirConstant::Bool(absent_result)),
            bool_ty,
            expr.span,
        );
        let absent_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_block), expr.span);

        self.switch_to(present_block);
        let mut lhs_val = match lhs_inner {
            Some(inner) => self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: lhs_raw, mode: MirOptionUnwrapMode::Assume }),
                MirType::semantic(inner),
                lhs.span,
            ),
            None => lhs_raw,
        };
        let mut rhs_val = match rhs_inner {
            Some(inner) => self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: rhs_raw, mode: MirOptionUnwrapMode::Assume }),
                MirType::semantic(inner),
                rhs.span,
            ),
            None => rhs_raw,
        };
        let lhs_eff_ty = lhs_inner.or(lhs.ty);
        let rhs_eff_ty = rhs_inner.or(rhs.ty);
        let inner_result = if is_membership {
            let (mut carrier, carrier_ty, carrier_span, mut needle, needle_ty, needle_span, negated) = match op {
                HirBinOp::Contains | HirBinOp::NotContains => (
                    lhs_val,
                    lhs_eff_ty,
                    lhs.span,
                    rhs_val,
                    rhs_eff_ty,
                    rhs.span,
                    op == HirBinOp::NotContains,
                ),
                HirBinOp::Between | HirBinOp::NotBetween => (
                    rhs_val,
                    rhs_eff_ty,
                    rhs.span,
                    lhs_val,
                    lhs_eff_ty,
                    lhs.span,
                    op == HirBinOp::NotBetween,
                ),
                _ => return None,
            };
            if carrier_ty.is_some_and(|ty| self.is_cord_text_type(ty)) {
                carrier = self.widen_text_value(carrier, carrier_span)?;
                if needle_ty.is_some_and(|ty| self.is_cord_text_type(ty)) {
                    needle = self.widen_text_value(needle, needle_span)?;
                }
            }
            let contained = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![carrier, needle],
                bool_ty,
                expr.span,
            );
            if negated {
                self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, bool_ty, expr.span)
            } else {
                contained
            }
        } else {
            let Some(mir_op) = mir_bin_op(op) else {
                self.errors
                    .push(MirError::not_yet(expr.span, "binary operator without a MIR primitive"));
                return None;
            };
            if matches!(op, HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq) {
                lhs_val = self.widen_bounded_cord_value(lhs_val, lhs.span)?;
                rhs_val = self.widen_bounded_cord_value(rhs_val, rhs.span)?;
            } else if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
                && lhs_eff_ty.is_some_and(|ty| self.is_cord_text_type(ty))
                && rhs_eff_ty.is_some_and(|ty| self.is_cord_text_type(ty))
            {
                lhs_val = self.widen_text_value(lhs_val, lhs.span)?;
                rhs_val = self.widen_text_value(rhs_val, rhs.span)?;
            }
            self.assign_temp(
                MirValueKind::Binary { op: mir_op, lhs: lhs_val, rhs: rhs_val },
                bool_ty,
                expr.span,
            )
        };
        self.assign(result_place, inner_result, bool_ty, expr.span);
        let present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_block), expr.span);

        if absent_reaches || present_reaches {
            self.switch_to(join_block);
        } else {
            self.seal_unreachable(join_block, expr.span);
        }
        Some(MirOperand::Temp(result))
    }

    fn widen_text_value(&mut self, operand: MirOperand, span: super::Span) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let carrier = self.operand_carrier_ty(&operand);
        match carrier.map(|ty| self.normalized_type(ty.semantic_id())) {
            Some(Type::Primitive(Primitive::Ascii)) => {
                Some(self.assign_temp(MirValueKind::Operand(operand), textus, span))
            }
            Some(Type::BoundedString { .. } | Type::BoundedAscii { .. }) => {
                let source_ty = carrier?;
                Some(self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty: textus,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![operand],
                    textus,
                    span,
                ))
            }
            _ => Some(operand),
        }
    }

    fn widen_bounded_cord_value(&mut self, operand: MirOperand, span: super::Span) -> Option<MirOperand> {
        let Some(source_ty) = self.operand_carrier_ty(&operand) else {
            return Some(operand);
        };
        if !matches!(
            self.normalized_type(source_ty.semantic_id()),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        ) {
            return Some(operand);
        }
        let target_ty = MirType::semantic(self.types.primitive(Primitive::String));
        Some(self.runtime_call_value(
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
            vec![operand],
            target_ty,
            span,
        ))
    }

    fn lower_scaled_product(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<Option<MirOperand>> {
        let interner = self.context.interner?;
        let call = scaled_view(lhs, interner).or_else(|| scaled_view(rhs, interner))?;
        let contract = self.types.scaled_contractions.get(&call.id.0)?.clone();
        Some((|| {
            let mut peer = None;
            let mut weights = None;
            let mut scale_args = Vec::new();
            for operand in [lhs, rhs] {
                if let Some(call) = scaled_view(operand, interner) {
                    if let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &call.kind {
                        weights = Some(self.lower_expr_value(receiver)?);
                        for arg in args {
                            scale_args.push(self.lower_expr_value(&arg.expr)?);
                        }
                    }
                } else {
                    peer = Some(self.lower_expr_value(operand)?);
                }
            }
            let mut args = vec![peer?, weights?];
            args.extend(scale_args);
            if args.len() != contract.argument_types().count() {
                self.errors
                    .push(MirError::validation(expr.span, "scaled contraction arity mismatch"));
                return None;
            }
            // The checker records value-carrier types, while a local may retain an access
            // marker. Only retype storage when its peeled carrier is structurally identical.
            // A matrix receiver is the one intentional matrix-to-tensor view in the contract.
            let mut checked_args = Vec::with_capacity(args.len());
            for (position, (operand, ty)) in args.into_iter().zip(contract.argument_types()).enumerate() {
                let actual = self.operand_storage_ty(&operand)?.semantic_id();
                if actual == ty {
                    checked_args.push(operand);
                    continue;
                }
                let actual = self.types.peel_access_marker(actual).1;
                let equivalent = self.types.equals(actual, ty)
                    || (position == 1
                        && matches!(
                            (self.types.get(actual), self.types.get(ty)),
                            (Type::Matrix(a, ashape), Type::Tensor(b, bshape))
                                if self.types.equals(*a, *b) && ashape == bshape
                        ));
                if !equivalent {
                    self.errors
                        .push(MirError::validation(expr.span, "scaled contraction operand carrier mismatch"));
                    return None;
                }
                checked_args.push(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(ty), expr.span));
            }
            let args = checked_args;
            let ty = self.expr_ty(expr)?;
            Some(self.runtime_call_value(MirIntrinsic::ScaledContraction(contract), args, ty, expr.span))
        })())
    }

    /// Dispatch shaped lifts before scalar operations; retain typed payloads and the exact
    /// signed-minimum literal.
    pub(super) fn lower_unary(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(lift) = self.tensor_lift_unary_op(op, operand) {
            return self.lower_tensor_lift(lift, &[operand], expr);
        }
        if op == HirUnOp::Neg
            && let Some(lowered) = self.lower_register_negate(operand, expr)
        {
            return lowered.ok();
        }
        if op == HirUnOp::Not
            && let Some(lowered) = self.lower_register_not(operand, expr)
        {
            return lowered.ok();
        }
        if matches!(op, HirUnOp::Neg | HirUnOp::Not)
            && let Some(lowered) = self.lower_lista_negate(op, operand, expr)
        {
            return lowered.ok();
        }
        if op == HirUnOp::Neg
            && operand.ty.is_some_and(|ty| {
                self.types
                    .complex_component(self.types.peel_access_marker(ty).1)
                    .is_some()
            })
        {
            let value = self.lower_expr_value(operand)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Complex(radix_types::MirComplexOp::Neg),
                vec![value],
                ty,
                expr.span,
            ));
        }
        let mir_op = mir_un_op(op);
        // `-9223372036854775808`: the magnitude 2^63 has no `Int(i64)` form, but its negation is
        // exactly `i64::MIN` (an untyped constant is an exact value), so the negated literal is one
        // constant.
        if op == HirUnOp::Neg
            && let HirExpressionKind::Literal(HirLiteral::Int(magnitude)) = &operand.kind
            && !self.literal_ty_is_unsigned(operand.ty)
        {
            if let Some(width) = self.decimal_literal_width(expr.ty) {
                let text = format!("-{magnitude}");
                let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(&text, width) else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "decimal literal carrier is outside the declared width",
                    ));
                    return None;
                };
                let ty = self.expr_ty(expr)?;
                return Some(self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(super::literal::decimal_constant(carrier, width))),
                    ty,
                    expr.span,
                ));
            }
            if *magnitude == i64::MIN.unsigned_abs() {
                return Some(MirOperand::Constant(MirConstant::Int(i64::MIN)));
            }
            if let Some(negated) = i64::try_from(*magnitude).ok().and_then(i64::checked_neg) {
                return Some(MirOperand::Constant(MirConstant::Int(negated)));
            }
        }
        if op == HirUnOp::Neg
            && let HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) = &operand.kind
            && let Some(width) = self.decimal_literal_width(expr.ty)
            && let Some(interner) = self.context.interner
        {
            let negated_text = format!("-{}", interner.resolve(*text));
            let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(&negated_text, width) else {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "decimal literal carrier is outside the declared width",
                ));
                return None;
            };
            let ty = self.expr_ty(expr)?;
            return Some(self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(super::literal::decimal_constant(carrier, width))),
                ty,
                expr.span,
            ));
        }
        let op = mir_op;
        let operand_expr = operand;
        let mut operand = self.lower_expr_value(operand_expr)?;
        let mut ty = self.expr_ty(expr)?;
        if op == MirUnOp::Neg {
            let operand_ty = self.expr_ty(operand_expr)?;
            let (operand_marker, operand_payload) = self.types.peel_access_marker(operand_ty.semantic_id());
            ty = MirType::semantic(self.types.peel_access_marker(ty.semantic_id()).1);
            // A contextual optional type describes the destination, not the negation.
            // Compute at the payload width; the enclosing store boxes the result.
            if let Some(inner) = self.types.nullable_inner(ty.semantic_id()) {
                ty = MirType::semantic(inner);
            }
            if operand_marker.is_some() {
                // Parameter slots already hold payloads; type the operand/result as payloads so MIR
                // does not negate a nonnumeric access wrapper.
                operand = self.assign_temp(
                    MirValueKind::Operand(operand),
                    MirType::semantic(operand_payload),
                    operand_expr.span,
                );
            }
        }

        Some(self.assign_carried_temp(expr.id, MirValueKind::Unary { op, operand }, ty, expr.span))
    }

    /// Carry the target type for runtime variant testing; null-presence tests use the dedicated
    /// unary operation. Union and optional target sets evaluate the operand once and combine
    /// per-constituent checks with boolean OR (negated once for negative polarity).
    pub(super) fn lower_type_check(
        &mut self,
        positive: bool,
        ty: TypeId,
        expr: &HirExpression,
        outer: &HirExpression,
    ) -> Option<MirOperand> {
        let operand = self.lower_expr_value(expr)?;
        let result_ty = self.expr_ty(outer)?;
        let targets = flatten_type_check_targets(self.types, ty);
        if targets.len() <= 1 {
            let target = targets.first().copied().unwrap_or(ty);
            // Null tests inspect presence, not variant identity; retain the unary nil-probe path.
            if matches!(self.types.get(target), Type::Primitive(Primitive::None)) {
                return Some(self.lower_nil_test(positive, operand, result_ty, outer.span));
            }
            return Some(self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive, ty: MirType::semantic(target) }),
                vec![operand],
                result_ty,
                outer.span,
            ));
        }

        let mut acc: Option<MirOperand> = None;
        for target in targets {
            let check = if matches!(self.types.get(target), Type::Primitive(Primitive::None)) {
                self.lower_nil_test(true, operand.clone(), result_ty, outer.span)
            } else {
                self.runtime_call_value(
                    MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: true, ty: MirType::semantic(target) }),
                    vec![operand.clone()],
                    result_ty,
                    outer.span,
                )
            };
            acc = Some(match acc {
                None => check,
                Some(prev) => self.assign_temp(
                    MirValueKind::Binary { op: MirBinOp::Or, lhs: prev, rhs: check },
                    result_ty,
                    outer.span,
                ),
            });
        }
        let combined = acc?;
        if positive {
            Some(combined)
        } else {
            Some(self.assign_temp(
                MirValueKind::Unary { op: MirUnOp::Not, operand: combined },
                result_ty,
                outer.span,
            ))
        }
    }

    /// Dispatch a typed binary expression by operand family before scalar primitive lowering.
    ///
    /// The caller supplies the operands and enclosing result type consistently.
    /// Tensor/register/list lifts precede scalar short-circuiting; boolean `And`/`Or` conditionally
    /// evaluate the RHS. Other families may use conversions, runtime calls, or CFGs rather than one
    /// MIR binary value.
    ///
    /// # Errors
    /// Returns `None` for missing facts, unsupported lowering, or divergent operands; errors and
    /// partial MIR may remain. A returned operand is not a guarantee of an open frontier.
    ///
    /// # Panics
    /// Can panic if operand/result types or referenced symbols are outside the supplied arenas.
    pub fn lower_binary(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(sides) = self.types.absence_aware_predicates.get(&expr.id.0).copied()
            && self.is_absence_aware_nullable_field_predicate_op(op)
        {
            return self.lower_absence_aware_nullable_field_predicate(op, sides, lhs, rhs, expr);
        }
        // A scalar operator over tensors is one elementwise lift; both operands are always
        // evaluated, so it precedes the short-circuit.
        if let Some(lift) = self.tensor_lift_binary_op(op, lhs, rhs) {
            return self.lower_tensor_lift(lift, &[lhs, rhs], expr);
        }
        // A scalar operator against a register vector or matrix unrolls per lane.
        if let Some(lowered) = self.lower_register_lift_binary(op, lhs, rhs, expr) {
            return lowered.ok();
        }
        if matches!(
            op,
            HirBinOp::ApproxEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq
        ) && let Some(lowered) = self.lower_aggregate_value_equality(op, lhs, rhs, expr)
        {
            return lowered;
        }
        // List `% ÷ ⊙ ⊘` are elementwise collection ops, not scalar or glyph products.
        if matches!(
            op,
            HirBinOp::Mod | HirBinOp::TrueDiv | HirBinOp::Hadamard | HirBinOp::HadamardDiv
        ) && self.is_lista_or_queue_stack_arithmetic_operand(lhs, rhs)
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        // `et` / `aut` over a `lista<bivalens>` lift per element; both sides are always evaluated,
        // so this precedes the short-circuit.
        if matches!(op, HirBinOp::And | HirBinOp::Or)
            && expr.ty.is_some_and(|ty| {
                matches!(
                    self.normalized_type(ty),
                    Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                )
            })
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::And | HirBinOp::Or) {
            return self.lower_logical_short_circuit(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::Eq | HirBinOp::NotEq)
            && lhs
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
            && rhs
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
        {
            let relation = if op == HirBinOp::Eq {
                radix_types::space::SpaceRelation::Equal
            } else {
                radix_types::space::SpaceRelation::NotEqual
            };
            return self.lower_space_relation(lhs, rhs, relation, expr);
        }
        if matches!(op, HirBinOp::Is | HirBinOp::IsNot | HirBinOp::Eq | HirBinOp::NotEq)
            && let Some(predicate) = self.lower_is_predicate(op, lhs, rhs, expr)
        {
            return Some(predicate);
        }
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            if rhs
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
            {
                if self.is_dependent_space_expr(rhs) {
                    return self.lower_dependent_space_membership(lhs, rhs, op == HirBinOp::NotBetween, expr);
                }
                return self.lower_point_space_membership(lhs, rhs, op == HirBinOp::NotBetween, expr);
            }
            return self.lower_between_comparison(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::InRange | HirBinOp::NotInRange) {
            return self.lower_range_membership(op == HirBinOp::NotInRange, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::Contains | HirBinOp::NotContains) {
            let negated = op == HirBinOp::NotContains;
            let lhs_ty = lhs
                .ty
                .map(|ty| self.normalized_type(self.types.peel_access_marker(ty).1));
            if matches!(lhs_ty, Some(Type::Space(_))) {
                if self.is_dependent_space_expr(lhs) {
                    return self.lower_dependent_space_membership(rhs, lhs, negated, expr);
                }
                return self.lower_point_space_membership(rhs, lhs, negated, expr);
            }
            if matches!(lhs_ty, Some(Type::Range(..))) {
                return self.lower_reverse_range_membership(negated, lhs, rhs, expr);
            }
            return self.lower_reverse_between_comparison(negated, lhs, rhs, expr);
        }
        // Glyph products dispatch by operand family before the primitive `mir_bin_op` fallback
        // (which fails them closed).
        if op.is_glyph_product() {
            if op == HirBinOp::Dot
                && let Some(lowered) = self.lower_scaled_product(lhs, rhs, expr)
            {
                return lowered;
            }
            return self.lower_glyph_product(op, lhs, rhs, expr);
        }
        if let Some(complex_op) = self.complex_binary_op(op, lhs, rhs) {
            let lhs_val = self.lower_expr_value(lhs)?;
            let lhs_val = self.lift_real_complex_operand(lhs, lhs_val, expr)?;
            let rhs_val = self.lower_expr_value(rhs)?;
            let rhs_val = self.lift_real_complex_operand(rhs, rhs_val, expr)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Complex(complex_op),
                vec![lhs_val, rhs_val],
                ty,
                expr.span,
            ));
        }
        if op == HirBinOp::TrueDiv {
            return self.lower_true_division(lhs, rhs, expr);
        }
        // Numeric tensor/vector/matrix `+`/`-` take the live `addita`/`subtrahe` method paths
        // (`TensorAdd` / `TensorSub`), never primitive scalar ops.
        if matches!(op, HirBinOp::Add | HirBinOp::Sub) && self.is_addita_plus_operands(lhs, rhs) {
            return self.lower_glyph_product(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
            return self.lower_fuzzy_comparison(op, lhs, rhs, expr);
        }
        // Numeric collection arithmetic has a dedicated MIR collection-op seam: every pair reaches
        // the runner, which pairs the live lengths (a capacity never stands in for one).
        if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div)
            && self.is_lista_or_queue_stack_arithmetic_operand(lhs, rhs)
        {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        // `≺ ≻ ≼ ≽ ≅ ≇` over a numeric list lift per element to a `lista<bivalens>` (the
        // typechecker types the result as a list; a whole-value `≅` over non-numeric lists stays
        // one `bivalens`).
        if matches!(
            op,
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq | HirBinOp::ApproxEq | HirBinOp::ApproxNotEq
        ) && expr.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(ty),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        }) {
            return self.lower_lista_elementwise(op, lhs, rhs, expr);
        }
        if matches!(op, HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq)
            && lhs
                .ty
                .is_some_and(|ty| matches!(self.types.get(self.types.peel_access_marker(ty).1), Type::Tuple(_)))
        {
            return self.lower_tuple_order(op, lhs, rhs, expr);
        }
        // Enum order uses declared discriminants, with checked rows keyed by the left operand, not
        // runtime tag order.
        if matches!(op, HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq)
            && let Some(rows) = self
                .context
                .tensor_edges
                .policies
                .ordo_order
                .comparisons
                .get(&lhs.id)
                .cloned()
        {
            return self.lower_ordo_order_compare(op, &rows, lhs, rhs, expr);
        }
        let Some(mir_op) = mir_bin_op(op) else {
            self.errors
                .push(MirError::not_yet(expr.span, "binary operator without a MIR primitive"));
            return None;
        };
        let word_route = self
            .context
            .tensor_edges
            .policies
            .word_routes
            .get(&expr.id)
            .copied();
        let mir_op = match (mir_op, word_route) {
            (MirBinOp::Div, Some(route)) => MirBinOp::DivWord(route.width),
            (MirBinOp::Mod, Some(route)) => MirBinOp::ModWord(route.width),
            (op, _) => op,
        };
        // The decimal d64-scale join is the shared comparison join: ordering and the ≅/≈
        // value-equality tiers both widen decimal operands at the d64 carrier before the bool op.
        // A comparison stores nothing, so a narrow float literal operand keeps its exact f64
        // carrier instead of the contextual-width temp `lower_literal` would emit: every MIR
        // consumer rounds a value at its declared cell width before it becomes observable, and
        // binary32 `1/3` sits strictly above the decimal `0.33333334`, so the rounded temp would
        // invert the verdict. The Rust backend joins the same comparison at f64.
        let (mut lhs_value, mut rhs_value) = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            let lhs_literal = self.exact_comparison_literal_operand(lhs);
            let rhs_literal = self.exact_comparison_literal_operand(rhs);
            if lhs_literal.is_some() || rhs_literal.is_some() {
                let lower_other = |this: &mut Self, expr: &HirExpression| -> Option<MirOperand> {
                    let operand = this.lower_expr_value(expr)?;
                    this.typed_decimal_operand(expr, operand)
                };
                let lhs_value = match lhs_literal {
                    Some(value) => value,
                    None => lower_other(self, lhs)?,
                };
                let rhs_value = match rhs_literal {
                    Some(value) => value,
                    None => lower_other(self, rhs)?,
                };
                (lhs_value, rhs_value)
            } else {
                self.lower_decimal_join_operands(lhs, rhs)?
            }
        } else {
            (self.lower_expr_value(lhs)?, self.lower_expr_value(rhs)?)
        };
        if matches!(
            op,
            HirBinOp::Add | HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
        ) {
            lhs_value = self.widen_bounded_cord_operand(lhs_value, lhs)?;
            rhs_value = self.widen_bounded_cord_operand(rhs_value, rhs)?;
        }
        // Cross-carrier text `≅`/`≇` compares character sequences: both sides widen to `string`.
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
            && self.is_cord_text_expr(lhs)
            && self.is_cord_text_expr(rhs)
        {
            lhs_value = self.widen_text_argument(lhs_value, lhs)?;
            rhs_value = self.widen_text_argument(rhs_value, rhs)?;
        }
        let ty = self.expr_ty(expr)?;
        // Device arithmetic joins plain peers at the wider width (`u8 + i32` types
        // as `i32`), so a scalar numeric operand lifts to the result width before
        // the op. Host lowering keeps its `float_widen` typing and untouched operands.
        if matches!(
            op,
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
        ) && self.is_device_lowering()
        {
            lhs_value = self.adapt_device_arithmetic_operand(lhs_value, lhs, ty.semantic_id())?;
            rhs_value = self.adapt_device_arithmetic_operand(rhs_value, rhs, ty.semantic_id())?;
        }

        Some(self.assign_carried_temp(
            expr.id,
            MirValueKind::Binary { op: mir_op, lhs: lhs_value, rhs: rhs_value },
            ty,
            expr.span,
        ))
    }

    /// Lift a device arithmetic operand to the result's scalar numeric width.
    ///
    /// Kernel typing joins plain peers at the wider width (`u8 + i32` types as
    /// `i32`) while each operand still lowers at its written type, so a scalar
    /// numeric operand differing from the result converts with the same runtime
    /// conversion `lower_join_operand` emits. Non-numeric, matching, policy, and
    /// word-family operands pass through untouched; host lowering is untouched.
    fn adapt_device_arithmetic_operand(
        &mut self,
        operand: MirOperand,
        expr: &HirExpression,
        result_ty: TypeId,
    ) -> Option<MirOperand> {
        let source_ty = self.expr_ty(expr)?;
        let source_payload = self.types.peel_access_marker(source_ty.semantic_id()).1;
        if !matches!(
            self.normalized_type(source_payload),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        ) {
            return Some(operand);
        }
        let result_payload = self.types.peel_access_marker(result_ty).1;
        if self.types.equals(source_payload, result_payload) {
            return Some(operand);
        }
        Some(self.convert_operand_to(operand, source_ty, result_payload, expr.span))
    }

    /// An exact-comparison float literal operand as a plain constant, or `None` when the operand
    /// keeps its ordinary lowering.
    ///
    /// A comparison reads its operands without storing them, so a literal keeps its exact f64
    /// value; a contextual narrow float temp would round it like a cell store. A negated literal
    /// folds to the negated constant, because negation is exact and the negation temp would
    /// round at the declared width. Decimal contextual types keep the typed scaled carrier the
    /// scale-aware comparison join reads, and f64 cells round nothing, so both stay on the
    /// ordinary path.
    fn exact_comparison_literal_operand(&self, expr: &HirExpression) -> Option<MirOperand> {
        let (literal, negated) = match &expr.kind {
            HirExpressionKind::Literal(literal) => (literal, false),
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => match &operand.kind {
                HirExpressionKind::Literal(literal) => (literal, true),
                _ => return None,
            },
            _ => return None,
        };
        let value = match literal {
            HirLiteral::Float(value) => *value,
            HirLiteral::FloatText { value, .. } => *value,
            _ => return None,
        };
        let ty = self.sized_fractus_literal_ty(expr.ty)?;
        let rounds = matches!(
            self.types.get(ty.semantic_id()),
            Type::SizedNumeric(Primitive::Float, width)
                | Type::PolicyFloat(_, width)
                | Type::RangedFloat { width, .. }
                if *width != NumericWidth::F64
        );
        if !rounds {
            return None;
        }
        let value = if negated { -value } else { value };
        Some(MirOperand::Constant(MirConstant::Float(value)))
    }

    /// Whether the expression's checked type is a text or ASCII carrier, bounded or not.
    fn is_cord_text_expr(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.types.peel_access_marker(ty).1),
                Type::Primitive(Primitive::String | Primitive::Ascii)
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
            )
        })
    }

    /// Widen bounded text operands to the unbounded text carrier required by MIR.
    pub(super) fn widen_bounded_cord_operand(
        &mut self,
        operand: MirOperand,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Range-index text windows project to the unbounded family (`string` / `ascii`)
        // in MIR place validation even when HIR proves an exact length `N`.
        if let MirOperand::Place(place) = &operand
            && let Some(radix_mir::MirProjection::Index(index_op) | radix_mir::MirProjection::ProvenIndex(index_op)) =
                place.projections.last()
            && self
                .operand_carrier_ty(index_op)
                .is_some_and(|ty| matches!(self.normalized_type(ty.semantic_id()), Type::Range(..)))
        {
            return Some(operand);
        }
        let source_ty = self
            .operand_carrier_ty(&operand)
            .or_else(|| self.expr_ty(expr))?;
        if !matches!(
            self.normalized_type(source_ty.semantic_id()),
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        ) {
            return Some(operand);
        }
        let target_ty = MirType::semantic(self.types.primitive(Primitive::String));
        Some(self.runtime_call_value(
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
            vec![operand],
            target_ty,
            expr.span,
        ))
    }

    /// Lower argument `index` (receiver excluded) of a collection runtime call. Explicit
    /// `copy` argument markers duplicate before any text widening; the text operands the
    /// MIR validator requires to be exactly `textus` (`starts_with`/`ends_with`/`split`
    /// separator, `replace` pair) widen from the ASCII family first.
    pub(crate) fn lower_collection_call_arg(
        &mut self,
        op: MirCollectionOp,
        index: usize,
        arg: &radix_hir::HirCallArg,
    ) -> Option<MirOperand> {
        let lowered = self.lower_marked_call_arg(arg)?;
        let text_operand = match op {
            MirCollectionOp::StartsWith
            | MirCollectionOp::EndsWith
            | MirCollectionOp::Split
            | MirCollectionOp::Join
            | MirCollectionOp::Find => index == 0,
            MirCollectionOp::Replace => index < 2,
            _ => false,
        };
        if text_operand {
            self.widen_text_argument(lowered, &arg.expr)
        } else {
            Some(lowered)
        }
    }

    /// Widen an ASCII-family text argument to the `textus` carrier the MIR text rows require. The
    /// checker admits bare `ascii` and `ascii<1>` where `textus` is expected (implicit ASCII
    /// widening) and retypes the argument expression to the parameter, so the operand's own carrier
    /// is read from MIR. Bare `ascii` is retyped the way `let string t ← x` retypes it; a bounded
    /// cord takes the `↦ textus` copy.
    pub(super) fn widen_text_argument(&mut self, operand: MirOperand, expr: &HirExpression) -> Option<MirOperand> {
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let carrier = self.operand_carrier_ty(&operand);
        match carrier.map(|ty| self.normalized_type(ty.semantic_id())) {
            Some(Type::Primitive(Primitive::Ascii)) => {
                Some(self.assign_temp(MirValueKind::Operand(operand), textus, expr.span))
            }
            Some(Type::BoundedString { .. } | Type::BoundedAscii { .. }) => {
                let source_ty = carrier?;
                Some(self.runtime_call_value(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty: textus,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![operand],
                    textus,
                    expr.span,
                ))
            }
            _ => Some(operand),
        }
    }

    /// Infer an ASCII constant's carrier or look up a temp/plain local in builder storage.
    /// Other constants, projected places, and unknown IDs return `None`.
    pub(super) fn operand_carrier_ty(&self, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Constant(MirConstant::Ascii(_)) => {
                Some(MirType::semantic(self.types.primitive(Primitive::Ascii)))
            }
            MirOperand::Temp(temp) => self.temps.iter().find(|t| t.id == *temp).map(|t| t.ty),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(local) => self
                    .storage
                    .locals
                    .iter()
                    .find(|l| l.id == local)
                    .map(|l| l.ty)
                    .or_else(|| {
                        self.storage
                            .params
                            .iter()
                            .find(|p| p.local == local)
                            .map(|p| p.ty)
                    }),
                MirPlaceBase::Temp(temp) => self.temps.iter().find(|t| t.id == temp).map(|t| t.ty),
            },
            _ => None,
        }
    }

    /// Lower an `ordo` ordering comparison by converting both operands to their declared
    /// discriminants and comparing the integers.
    pub(super) fn lower_ordo_order_compare(
        &mut self,
        op: HirBinOp,
        rows: &[(DefId, i64)],
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let int_ty = self.types.primitive(Primitive::Int);
        let lhs_value = self.lower_ordo_operand_discriminant(lhs, rows, int_ty)?;
        let rhs_value = self.lower_ordo_operand_discriminant(rhs, rows, int_ty)?;
        let mir_op = mir_bin_op(op)?;
        let result_ty = self.expr_ty(expr)?;
        Some(self.assign_temp(
            MirValueKind::Binary { op: mir_op, lhs: lhs_value, rhs: rhs_value },
            result_ty,
            expr.span,
        ))
    }

    /// Convert one `ordo` operand to its declared discriminant: an equality chain over the members,
    /// in declaration order, that writes one integer temp — the same shape `lower_ordo_conversio`
    /// emits for `Ordo ↦ numerus`.
    pub(super) fn lower_ordo_operand_discriminant(
        &mut self,
        source: &HirExpression,
        rows: &[(DefId, i64)],
        int_ty: TypeId,
    ) -> Option<MirOperand> {
        let span = source.span;
        let source_ty = self.expr_ty(source)?;
        let value = self.lower_expr_value(source)?;
        let mir_int_ty = MirType::semantic(int_ty);
        let result = MirPlace::temp(self.push_temp(mir_int_ty, span));
        let join_id = self.fresh_block(span);
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut reaches_join = false;

        for (variant, declared) in rows {
            let probe = self.construct_temp(
                MirAggregateKind::EnumVariant(*variant),
                MirAggregateFields::Ordered(Vec::new()),
                source_ty,
                span,
            );
            let condition = self.binary_temp(MirBinOp::Eq, value.clone(), probe, bool_ty, span);
            let then_id = self.fresh_block(span);
            let else_id = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                span,
            );
            self.switch_to(then_id);
            self.assign(
                result.clone(),
                MirOperand::Constant(MirConstant::Int(*declared)),
                mir_int_ty,
                span,
            );
            reaches_join |= self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);
            self.switch_to(else_id);
        }

        // Every `ordo` value is one of the members, so the fall-through cannot be reached.
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        if reaches_join {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Place(result))
    }

    /// Collection membership evaluates the RHS collection before the LHS needle; text membership
    /// evaluates LHS before RHS into temporaries and widens ASCII/bounded text operands to match
    /// `text.contains(needle)`. Negation shares `Contains`.
    pub(super) fn lower_between_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let contained = if self.is_cord_text_expr(rhs) {
            let value = self.bind_eval_temp(lhs)?;
            let haystack = self.bind_eval_temp(rhs)?;
            let haystack = self.widen_text_argument(haystack, rhs)?;
            let value = self.widen_text_argument(value, lhs)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![haystack, value],
                ty,
                expr.span,
            )
        } else {
            let collection = self.lower_expr_value(rhs)?;
            let value = self.lower_expr_value(lhs)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![collection, value],
                ty,
                expr.span,
            )
        };
        if op == HirBinOp::Between {
            return Some(contained);
        }
        // `∉` is the existing boolean negation of the same `Contains` call.
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// Lower `carrier ∋ probe` / `carrier ∌ probe` evaluating LHS before RHS into temporaries.
    /// Text carriers widen ASCII/bounded text operands to match `text.contains(needle)`.
    pub(super) fn lower_reverse_between_comparison(
        &mut self,
        negated: bool,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut collection = self.bind_eval_temp(lhs)?;
        let mut value = self.bind_eval_temp(rhs)?;
        if self.is_cord_text_expr(lhs) {
            collection = self.widen_text_argument(collection, lhs)?;
            value = self.widen_text_argument(value, rhs)?;
        }
        let ty = self.expr_ty(expr)?;
        let contained = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Contains),
            vec![collection, value],
            ty,
            expr.span,
        );
        if !negated {
            return Some(contained);
        }
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// Evaluate an expression once and bind non-constant, non-temp operands into a fresh temp so
    /// written LHS-then-RHS evaluation order is preserved before executing the membership test.
    fn bind_eval_temp(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let value = self.lower_expr_value(expr)?;
        if matches!(value, MirOperand::Constant(_) | MirOperand::Temp(_)) {
            return Some(value);
        }
        let ty = self
            .operand_storage_ty(&value)
            .or_else(|| self.expr_ty(expr))?;
        Some(self.assign_temp(MirValueKind::Operand(value), ty, expr.span))
    }

    /// Classify a binary expression on `Type::Complex` operands into its `MirComplexOp`.
    fn complex_binary_op(
        &self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<radix_types::MirComplexOp> {
        let is_complex = |expr: &HirExpression| {
            expr.ty.is_some_and(|ty| {
                self.types
                    .complex_component(self.types.peel_access_marker(ty).1)
                    .is_some()
            })
        };
        let lhs_complex = is_complex(lhs);
        let rhs_complex = is_complex(rhs);
        if !lhs_complex && !rhs_complex {
            return None;
        }
        if !(lhs_complex && rhs_complex)
            && !matches!(
                op,
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv
            )
        {
            return None;
        }
        use radix_types::MirComplexOp;
        match op {
            HirBinOp::Add => Some(MirComplexOp::Add),
            HirBinOp::Sub => Some(MirComplexOp::Sub),
            HirBinOp::Mul => Some(MirComplexOp::Mul),
            HirBinOp::Div | HirBinOp::TrueDiv => Some(MirComplexOp::Div),
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => Some(MirComplexOp::Eq),
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => Some(MirComplexOp::Ne),
            HirBinOp::FuzzyEq => Some(MirComplexOp::ApproxEq),
            HirBinOp::FuzzyNotEq => Some(MirComplexOp::ApproxNe),
            HirBinOp::Mod
            | HirBinOp::Dot
            | HirBinOp::Cross
            | HirBinOp::TensorProduct
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::Coalesce
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
            | HirBinOp::Is
            | HirBinOp::IsNot
            | HirBinOp::InRange
            | HirBinOp::Between
            | HirBinOp::NotInRange
            | HirBinOp::NotBetween
            | HirBinOp::Contains
            | HirBinOp::NotContains => None,
        }
    }

    /// Lift a real operand once, preserving left-to-right evaluation.
    fn lift_real_complex_operand(
        &mut self,
        operand: &HirExpression,
        value: MirOperand,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let operand_ty = operand.ty?;
        let (_, peeled_operand_ty) = self.types.peel_access_marker(operand_ty);
        if self.types.complex_component(peeled_operand_ty).is_some() {
            return Some(value);
        }
        let complex_ty = self.expr_ty(expr)?;
        let component_ty = self
            .types
            .complex_component(self.types.peel_access_marker(complex_ty.semantic_id()).1)
            .unwrap_or(peeled_operand_ty);
        let zero = self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
            MirType::semantic(component_ty),
            operand.span,
        );
        Some(self.construct_temp(
            MirAggregateKind::Complex,
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(value), MirAggregateItem::Operand(zero)]),
            complex_ty,
            operand.span,
        ))
    }

    /// Use joined decimal carriers and fixed relative/absolute tolerances for approximate
    /// comparison.
    pub(super) fn lower_fuzzy_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Fuzzy equality joins decimal operands at the d64 scale like every other comparison tier;
        // raw scaled carriers would compare a d64 carrier against a peer at another scale.
        let (lhs, rhs) = self.lower_decimal_join_operands(lhs, rhs)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Approximate),
            vec![
                lhs,
                rhs,
                MirOperand::Constant(MirConstant::Float(1e-9)),
                MirOperand::Constant(MirConstant::Float(0.0)),
                MirOperand::Constant(MirConstant::Bool(matches!(op, HirBinOp::FuzzyNotEq))),
            ],
            ty,
            expr.span,
        ))
    }

    /// Evaluate needle first. Step-free literal bounds become scalar comparisons without an
    /// interval object; other ranges use `IntervalContains`. Exclusive/inclusive bounds select
    /// `<`/`<=`; negate last.
    pub(super) fn lower_range_membership(
        &mut self,
        negated: bool,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let value = self.lower_expr_value(lhs)?;
        let contained = if let HirExpressionKind::Range { start, end, step: None, kind, .. } = &rhs.kind {
            let low = self.lower_expr_value(start)?;
            let high = self.lower_expr_value(end)?;
            let upper = if matches!(kind, HirRangeKind::Inclusive) {
                MirBinOp::LtEq
            } else {
                MirBinOp::Lt
            };
            let above = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::GtEq, lhs: value.clone(), rhs: low },
                ty,
                expr.span,
            );
            let below = self.assign_temp(MirValueKind::Binary { op: upper, lhs: value, rhs: high }, ty, expr.span);
            self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::And, lhs: above, rhs: below },
                ty,
                expr.span,
            )
        } else {
            let interval = self.lower_expr_value(rhs)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalContains),
                vec![interval, value],
                ty,
                expr.span,
            )
        };
        if !negated {
            return Some(contained);
        }
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// Lower `range ∋ probe` / `range ∌ probe`, evaluating the range carrier (LHS) before the
    /// probe (RHS) into temporaries. Step-free literal ranges compare bounds directly without
    /// constructing an interval object; other ranges use `IntervalContains`.
    pub(super) fn lower_reverse_range_membership(
        &mut self,
        negated: bool,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let contained = if let HirExpressionKind::Range { start, end, step: None, kind, .. } = &lhs.kind {
            let low = self.bind_eval_temp(start)?;
            let high = self.bind_eval_temp(end)?;
            let value = self.bind_eval_temp(rhs)?;
            let upper = if matches!(kind, HirRangeKind::Inclusive) {
                MirBinOp::LtEq
            } else {
                MirBinOp::Lt
            };
            let above = self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::GtEq, lhs: value.clone(), rhs: low },
                ty,
                expr.span,
            );
            let below = self.assign_temp(MirValueKind::Binary { op: upper, lhs: value, rhs: high }, ty, expr.span);
            self.assign_temp(
                MirValueKind::Binary { op: MirBinOp::And, lhs: above, rhs: below },
                ty,
                expr.span,
            )
        } else {
            let interval = self.bind_eval_temp(lhs)?;
            let value = self.bind_eval_temp(rhs)?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::IntervalContains),
                vec![interval, value],
                ty,
                expr.span,
            )
        };
        if !negated {
            return Some(contained);
        }
        Some(self.assign_temp(MirValueKind::Unary { op: MirUnOp::Not, operand: contained }, ty, expr.span))
    }

    /// `÷`: integer operands convert to `f64` and divide; float and decimal operands lower exactly
    /// like `/`. An integer zero divisor traps through a discarded integer `1 / divisor`, which
    /// fails with the runtime's standard division error.
    pub(super) fn lower_true_division(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let lhs_ty = self.expr_ty(lhs)?;
        let rhs_ty = self.expr_ty(rhs)?;
        let is_integer = |this: &Self, ty: MirType| {
            let semantic = this.types.peel_access_marker(ty.semantic_id()).1;
            // `wrapping` and `saturating` words are integers too.
            matches!(
                this.normalized_type(semantic),
                Type::Primitive(Primitive::Int | Primitive::Signed)
                    | Type::SizedNumeric(Primitive::Int, _)
                    | Type::ModularWord(_)
                    | Type::SaturatingWord(_)
                    | Type::RangedInt { .. }
                    | Type::WitnessRangedInt { .. }
            ) && !matches!(
                this.normalized_type(semantic),
                Type::SizedNumeric(_, width) if width.is_decimal()
            )
        };
        if !(is_integer(self, lhs_ty) && is_integer(self, rhs_ty)) {
            let (lhs, rhs) = self.lower_decimal_join_operands(lhs, rhs)?;
            return Some(self.assign_temp(MirValueKind::Binary { op: MirBinOp::Div, lhs, rhs }, ty, expr.span));
        }
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        // The discarded `1 / divisor` is an intentional zero trap, not dead code. Only a known
        // nonzero constant can omit it.
        if !matches!(
            rhs_value,
            MirOperand::Constant(MirConstant::Int(value)) if value != 0
        ) && !matches!(
            rhs_value,
            MirOperand::Constant(MirConstant::UInt(value)) if value != 0
        ) {
            let one = MirOperand::Constant(MirConstant::Int(1));
            self.binary_temp(MirBinOp::Div, one, rhs_value.clone(), rhs_ty, expr.span);
        }
        // Validate conversions against a constant's actual MIR primitive carrier, not its possibly
        // narrower HIR contextual type.
        let convert = |this: &mut Self, value: MirOperand, source_ty: MirType| {
            let source_ty = match &value {
                MirOperand::Constant(MirConstant::Int(_)) => MirType::semantic(this.types.primitive(Primitive::Int)),
                MirOperand::Constant(MirConstant::UInt(_)) => this
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                    .map_or_else(|| MirType::semantic(this.types.primitive(Primitive::Int)), MirType::semantic),
                _ => source_ty,
            };
            this.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty: ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![value],
                ty,
                expr.span,
            )
        };
        let lhs_float = convert(self, lhs_value, lhs_ty);
        let rhs_float = convert(self, rhs_value, rhs_ty);
        Some(self.assign_temp(
            MirValueKind::Binary { op: MirBinOp::Div, lhs: lhs_float, rhs: rhs_float },
            ty,
            expr.span,
        ))
    }

    /// Compare built-in-orderable tuples lexicographically; user-method element ordering is not
    /// expanded and is diagnosed.
    pub(super) fn lower_tuple_order(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let tuple_ty = lhs.ty?;
        if radix_types::ordering::builtin_ordering_kind(self.types, tuple_ty).is_none() {
            self.errors.push(MirError::not_yet(
                expr.span,
                "tuple ordering over a genus element is not lowered on MIR",
            ));
            return None;
        }
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        let numerus = MirType::semantic(self.types.primitive(Primitive::Int));
        let ordering = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Compare),
            vec![lhs_value, rhs_value],
            numerus,
            expr.span,
        );
        let mir_op = mir_bin_op(op)?;
        let ty = self.expr_ty(expr)?;
        Some(self.assign_temp(
            MirValueKind::Binary { op: mir_op, lhs: ordering, rhs: MirOperand::Constant(MirConstant::Int(0)) },
            ty,
            expr.span,
        ))
    }

    /// Store both branch outcomes in one temp: block-local value IDs cannot carry a result across
    /// the join.
    pub(super) fn lower_logical_short_circuit(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let result = self.push_temp(ty, expr.span);
        let result_place = MirPlace::temp(result);
        let lhs_value = self.lower_expr_value(lhs)?;

        let rhs_id = self.fresh_block(rhs.span);
        let settled_id = self.fresh_block(expr.span);
        let join_id = self.fresh_block(expr.span);
        let (then_block, else_block, settled_value) = match op {
            HirBinOp::And => (rhs_id, settled_id, false),
            HirBinOp::Or => (settled_id, rhs_id, true),
            _ => return None,
        };

        self.terminate_current(
            MirTerminatorKind::Branch { condition: lhs_value, then_block, else_block },
            expr.span,
        );

        self.switch_to(rhs_id);
        let rhs_value = self.lower_expr_value(rhs)?;
        self.assign(result_place.clone(), rhs_value, ty, rhs.span);
        let rhs_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        self.switch_to(settled_id);
        self.assign(
            result_place.clone(),
            MirOperand::Constant(MirConstant::Bool(settled_value)),
            ty,
            expr.span,
        );
        let settled_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        if rhs_reaches || settled_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }

        Some(MirOperand::Temp(result))
    }
}

/// Expand a `TypeCheck` target type into its tested constituent types.
///
/// Follows aliases, access wrappers, unions, and options (`T ∪ none`) so
/// MIR lowering can emit single-constituent tag/nil checks combined by OR.
fn flatten_type_check_targets(types: &radix_types::TypeTable, ty: TypeId) -> Vec<TypeId> {
    let mut out = Vec::new();
    collect_type_check_targets(types, ty, 0, &mut out);
    out
}

fn collect_type_check_targets(types: &radix_types::TypeTable, ty: TypeId, depth: u8, out: &mut Vec<TypeId>) {
    if depth >= 8 {
        if !out.iter().any(|existing| types.equals(*existing, ty)) {
            out.push(ty);
        }
        return;
    }
    match types.get(ty).clone() {
        Type::Alias(_, inner) | Type::Ref(_, inner) => {
            collect_type_check_targets(types, inner, depth + 1, out);
        }
        Type::Union(members) => {
            for member in members {
                collect_type_check_targets(types, member, depth + 1, out);
            }
        }
        Type::Option(inner) => {
            collect_type_check_targets(types, inner, depth + 1, out);
            let nihil = types.primitive(Primitive::None);
            if !out.iter().any(|existing| types.equals(*existing, nihil)) {
                out.push(nihil);
            }
        }
        _ => {
            if !out.iter().any(|existing| types.equals(*existing, ty)) {
                out.push(ty);
            }
        }
    }
}

#[cfg(test)]
#[path = "operator_test.rs"]
mod operator_test;
