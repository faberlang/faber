//! Optional values: `nil` tests and predicates, coalescing, and guarded option chains.

use super::{
    FunctionBuilder, HirBinOp, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirLiteral,
    MirIntrinsic, MirOperand, MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode, MirPlace, MirTerminatorKind,
    MirType, MirTypeCheckOp, MirUnOp, MirValueKind, Primitive, Span, TypeId,
};

impl FunctionBuilder<'_> {
    fn is_none_carrier_expr(&self, expr: &HirExpression) -> bool {
        if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
            return true;
        }
        let Some(ty) = expr.ty else {
            return false;
        };
        let mut cursor = ty;
        for _ in 0..64 {
            let next = self.types.peel_access_marker(cursor).1;
            match self.types.get(next) {
                super::Type::Alias(_, inner) if *inner != next => cursor = *inner,
                super::Type::Primitive(Primitive::None) => return true,
                _ => return false,
            }
        }
        false
    }

    /// Intercept imported type tests and nil probes; `None` also means the generic equality path
    /// should handle it.
    pub(super) fn lower_is_predicate(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        if matches!(op, HirBinOp::Is | HirBinOp::IsNot)
            && let HirExpressionKind::Field(object, member) = &rhs.kind
            && let HirExpressionKind::Path(import_def) = &object.kind
            && let Some(target_ty) = self
                .context
                .frozen
                .imports
                .imported_type_members
                .get(&(*import_def, *member))
                .copied()
        {
            let operand = self.lower_expr_value(lhs)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::TypeCheck(MirTypeCheckOp { positive: matches!(op, HirBinOp::Is), ty: target_ty }),
                vec![operand],
                result_ty,
                expr.span,
            ));
        }
        if self.is_none_carrier_expr(rhs) {
            let operand = self.lower_expr_value(lhs)?;
            if !matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
                let _ = self.lower_expr_value(rhs)?;
            }
            return Some(self.lower_nil_test(matches!(op, HirBinOp::Is | HirBinOp::Eq), operand, result_ty, expr.span));
        }
        if self.is_none_carrier_expr(lhs) {
            if !matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
                let _ = self.lower_expr_value(lhs)?;
            }
            let operand = self.lower_expr_value(rhs)?;
            return Some(self.lower_nil_test(matches!(op, HirBinOp::Is | HirBinOp::Eq), operand, result_ty, expr.span));
        }
        None
    }

    /// `est nihil` → `IsNil`, `non est nihil` → `IsNotNil`.
    pub(super) fn lower_nil_test(
        &mut self,
        positive: bool,
        operand: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let op = if positive { MirUnOp::IsNil } else { MirUnOp::IsNotNil };
        self.assign_temp(MirValueKind::Unary { op, operand }, result_ty, span)
    }

    /// Only effect-free fallback operands may use eager coalescing; other fallbacks require a
    /// nil-guarded branch.
    pub(super) fn lower_coalesce(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // An optional *whole tensor* chooses one value and must short-circuit; only a tensor
        // of optional cells uses the eager elementwise lift.
        let optional_tensor = lhs.ty.is_some_and(|ty| {
            self.types
                .nullable_inner(ty)
                .is_some_and(|inner| matches!(self.normalized_type(inner), super::Type::Tensor(..)))
        });
        if !optional_tensor && let Some(lift) = self.tensor_lift_binary_op(HirBinOp::Coalesce, lhs, rhs) {
            return self.lower_tensor_lift(lift, &[lhs, rhs], expr);
        }
        if rhs.is_effect_free_operand() {
            let value = self.lower_expr_value(lhs)?;
            let fallback = self.lower_expr_value(rhs)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.assign_temp(
                MirValueKind::Option(MirOptionOp::Coalesce { value, fallback }),
                ty,
                expr.span,
            ));
        }
        self.lower_coalesce_short_circuit(lhs, rhs, expr)
    }

    /// Guard effectful fallback evaluation; carry a proven-present payload only for a nonnullable
    /// result.
    pub(super) fn lower_coalesce_short_circuit(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let result = self.push_temp(ty, expr.span);
        let result_place = MirPlace::temp(result);
        let value = self.lower_expr_value(lhs)?;
        // WHY: a projected place (such as an `optional` / `sponte` class field)
        // keeps its raw non-nullable field type in MIR storage metadata even
        // though HIR types the load as `T ∪ nihil`. Capturing a projected place
        // into a temp of `lhs.ty` evaluates the projection once and carries the
        // nullable type into `IsNil` and `Unwrap`.
        let value = if let MirOperand::Place(place) = value {
            if !place.projections.is_empty() {
                let lhs_ty = self.expr_ty(lhs)?;
                self.assign_temp(MirValueKind::Operand(MirOperand::Place(place)), lhs_ty, lhs.span)
            } else {
                MirOperand::Place(place)
            }
        } else {
            value
        };
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: value.clone() },
            bivalens,
            lhs.span,
        );

        let fallback_id = self.fresh_block(rhs.span);
        let present_id = self.fresh_block(lhs.span);
        let join_id = self.fresh_block(expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: fallback_id, else_block: present_id },
            expr.span,
        );

        self.switch_to(fallback_id);
        if let Some(fallback) = self.lower_expr_value(rhs) {
            self.assign(result_place.clone(), fallback, ty, rhs.span);
        } else if self.current_is_open() {
            return None;
        }
        let fallback_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        self.switch_to(present_id);
        // WHY: a nullable result (`T ∪ nihil vel T ∪ nihil`) keeps the option carrier; a
        // non-nullable result takes the proven-present payload.
        let result_nullable = expr.ty.is_some_and(|ty| {
            self.types.nullable_inner(ty).is_some() || self.types.equals(ty, self.types.primitive(Primitive::None))
        });
        let lhs_nullable = lhs
            .ty
            .is_some_and(|ty| self.types.nullable_inner(ty).is_some());
        let operand_is_nonnull_local = matches!(
            &value,
            MirOperand::Place(place)
                if self
                    .place_ty(place)
                    .is_some_and(|ty| self.types.nullable_inner(ty.semantic_id()).is_none())
        );
        let present = if lhs_nullable && !result_nullable && !operand_is_nonnull_local {
            self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
                ty,
                lhs.span,
            )
        } else {
            value
        };
        self.assign(result_place, present, ty, lhs.span);
        let present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), expr.span);

        if fallback_reaches || present_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, expr.span);
        }
        Some(MirOperand::Temp(result))
    }

    /// Guard effectful link operands when the base is nullable; absent bases must not evaluate
    /// them. Nonnullable bases and effect-free operands use one option-chain operation. `None`
    /// propagates missing receiver types or link-construction failure; partial CFG may remain.
    pub(crate) fn lower_option_chain_guarded(
        &mut self,
        base: &MirOperand,
        base_ty: Option<TypeId>,
        operands_effect_free: bool,
        ty: MirType,
        span: Span,
        build: impl FnOnce(&mut Self, &MirOperand) -> Option<MirOptionChainLink>,
    ) -> Option<MirOperand> {
        // WHY: a place operand would otherwise be read once by the nil test and again after
        // effectful index/call operands. Capture the receiver now, before the guard and before
        // those operands run.
        let base = if let MirOperand::Place(place) = base {
            let base_ty = MirType::semantic(base_ty?);
            self.assign_temp(MirValueKind::Operand(MirOperand::Place(place.clone())), base_ty, span)
        } else {
            base.clone()
        };
        let base_nullable = base_ty.is_some_and(|ty| self.types.nullable_inner(ty).is_some());
        if operands_effect_free || !base_nullable {
            let link = build(self, &base)?;
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Chain { base, link }), ty, span));
        }
        let result = self.push_temp(ty, span);
        let result_place = MirPlace::temp(result);
        let bivalens = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_nil = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::IsNil, operand: base.clone() },
            bivalens,
            span,
        );
        let absent_id = self.fresh_block(span);
        let present_id = self.fresh_block(span);
        let join_id = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_nil, then_block: absent_id, else_block: present_id },
            span,
        );

        self.switch_to(absent_id);
        let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), ty, span);
        self.assign(result_place.clone(), none, ty, span);
        let absent_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        self.switch_to(present_id);
        let link = build(self, &base)?;
        let chained = self.assign_temp(MirValueKind::Option(MirOptionOp::Chain { base: base.clone(), link }), ty, span);
        self.assign(result_place, chained, ty, span);
        let present_reaches = self.terminate_open_current(MirTerminatorKind::Goto(join_id), span);

        if absent_reaches || present_reaches {
            self.switch_to(join_id);
        } else {
            self.seal_unreachable(join_id, span);
        }
        Some(MirOperand::Temp(result))
    }
}
