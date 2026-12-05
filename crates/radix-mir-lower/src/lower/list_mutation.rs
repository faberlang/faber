//! Checked in-place list insert and swap expansion.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirCallArg;

impl FunctionBuilder<'_> {
    pub(super) fn lower_list_mutation(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
        insert: bool,
        conversion: Option<DefId>,
    ) -> Option<MirOperand> {
        let receiver_ty = self.checked_tensor_receiver_ty(receiver)?;
        let element = match self.normalized_type(receiver_ty.semantic_id()) {
            Type::Array(element) | Type::RangedArray { element, max: None, .. } => *element,
            _ => {
                self.errors
                    .push(MirError::not_yet(expr.span, "bounded list insert/swap"));
                return None;
            }
        };
        if self.device.role.is_some() {
            self.errors
                .push(MirError::not_yet(expr.span, "projected list insert/swap"));
            return None;
        }
        let receiver = self.stabilize_list_mutation_receiver(receiver)?;
        let index_ty = self.expr_ty(&args[0].expr)?;
        let mut second_ty = self.expr_ty(&args[1].expr)?;
        let result_ty = self.expr_ty(expr)?;
        let index = self.lower_call_arg_value(&args[0].expr)?;
        let index = self.assign_temp(MirValueKind::Operand(index), index_ty, args[0].expr.span);
        let second = self.lower_call_arg_value(&args[1].expr)?;
        let second = self.assign_temp(MirValueKind::Operand(second), second_ty, args[1].expr.span);
        let second = if insert && !self.types.equals(element, second_ty.semantic_id()) {
            if self
                .types
                .nullable_inner(element)
                .is_some_and(|inner| self.types.equals(inner, second_ty.semantic_id()))
            {
                second_ty = MirType::semantic(element);
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(second)), second_ty, args[1].expr.span)
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "list insert element conversion"));
                return None;
            }
        } else {
            second
        };
        let error_ty = MirType::semantic(self.types.primitive(Primitive::String));
        let helper = self.push_list_mutation_helper(
            receiver_ty,
            MirType::semantic(element),
            index_ty,
            second_ty,
            result_ty,
            error_ty,
            expr.span,
            insert,
        );
        Some(self.lower_failable_call(
            MirCallee::Function(helper),
            vec![MirOperand::Place(receiver), index, second],
            result_ty,
            error_ty,
            conversion,
            expr.span,
        ))
    }

    /// Evaluate each projection and force its access before lowering the next one.
    /// Saved indices, not borrowed receivers, survive evaluation of the arguments.
    fn stabilize_list_mutation_receiver(&mut self, expr: &HirExpression) -> Option<MirPlace> {
        match &expr.kind {
            HirExpressionKind::Path(_) => self.lower_projectable_place(expr),
            HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Value)
                if matches!(base.kind, HirExpressionKind::Path(_)) =>
            {
                match self.lower_non_null(base, &radix_hir::HirNonNullKind::Value, expr)? {
                    MirOperand::Place(place) => Some(place),
                    _ => None,
                }
            }
            HirExpressionKind::Field(base, name) => {
                let base_ty = self.types.peel_access_marker(base.ty?).1;
                if !matches!(
                    self.normalized_type(base_ty),
                    Type::Struct(_) | Type::Record(_) | Type::Applied(..)
                ) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "list mutation field receiver"));
                    return None;
                }
                let mut place = self.stabilize_list_mutation_receiver(base)?;
                place
                    .projections
                    .push(self.lower_field_projection(base.ty, *name));
                Some(place)
            }
            HirExpressionKind::Index(base, index) => {
                let base_ty = self.types.peel_access_marker(base.ty?).1;
                if !matches!(
                    self.normalized_type(base_ty),
                    Type::Array(_) | Type::RangedArray { .. } | Type::BoundedArray { .. } | Type::Map(..)
                ) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "list mutation indexed receiver"));
                    return None;
                }
                let mut place = self.stabilize_list_mutation_receiver(base)?;
                let ty = self.expr_ty(index)?;
                let value = self.lower_expr_value(index)?;
                let saved = self.assign_temp(MirValueKind::Operand(value), ty, index.span);
                place.projections.push(MirProjection::Index(saved));
                let value_ty = self.expr_ty(expr)?;
                self.assign_temp(MirValueKind::Operand(MirOperand::Place(place.clone())), value_ty, expr.span);
                Some(place)
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(expr.span, "list mutation receiver"));
                None
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "helper ABI and operation")]
    fn push_list_mutation_helper(
        &mut self,
        receiver_ty: MirType,
        element_ty: MirType,
        index_ty: MirType,
        second_ty: MirType,
        result_ty: MirType,
        error_ty: MirType,
        span: Span,
        insert: bool,
    ) -> MirFunctionId {
        #[expect(clippy::cast_possible_truncation, reason = "function IDs are bounded by u32")]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            Some(error_ty),
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut locals = Vec::new();
        for (ty, mode) in [
            (receiver_ty, MirParamMode::MutRef),
            (index_ty, MirParamMode::Owned),
            (second_ty, MirParamMode::Owned),
        ] {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
            locals.push(local);
        }
        let list = MirPlace::local(locals[0]);
        let index = MirOperand::Place(MirPlace::local(locals[1]));
        let second = MirOperand::Place(MirPlace::local(locals[2]));
        let int = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let entry = nested.fresh_block(span);
        let upper = nested.fresh_block(span);
        let ok = nested.fresh_block(span);
        let fail = nested.fresh_block(span);
        nested.switch_to(entry);
        let length = nested.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(list.clone())],
            int,
            span,
        );
        let negative = nested.binary_temp(
            MirBinOp::Lt,
            index.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: negative, then_block: fail, else_block: upper },
            span,
        );
        nested.switch_to(upper);
        let too_large = nested.binary_temp(
            if insert { MirBinOp::Gt } else { MirBinOp::GtEq },
            index.clone(),
            length.clone(),
            boolean,
            span,
        );
        let check_second = if insert { ok } else { nested.fresh_block(span) };
        nested.terminate_current(
            MirTerminatorKind::Branch { condition: too_large, then_block: fail, else_block: check_second },
            span,
        );
        if !insert {
            let check_second_upper = nested.fresh_block(span);
            nested.switch_to(check_second);
            let negative = nested.binary_temp(
                MirBinOp::Lt,
                second.clone(),
                MirOperand::Constant(MirConstant::Int(0)),
                boolean,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: negative, then_block: fail, else_block: check_second_upper },
                span,
            );
            nested.switch_to(check_second_upper);
            let too_large = nested.binary_temp(MirBinOp::GtEq, second.clone(), length.clone(), boolean, span);
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: too_large, then_block: fail, else_block: ok },
                span,
            );
        }
        nested.switch_to(ok);
        if insert {
            // Append the new value, then shift the existing suffix right to open its slot.
            nested.runtime_call_to_place(
                None,
                MirIntrinsic::Collection(MirCollectionOp::Append),
                vec![MirOperand::Place(list.clone()), second.clone()],
                result_ty,
                span,
            );
            let cursor = nested.next_local_id();
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: cursor, name: None, ty: int, mutable: true, span });
            nested.assign(MirPlace::local(cursor), length, int, span);
            let cond = nested.fresh_block(span);
            let body = nested.fresh_block(span);
            let done = nested.fresh_block(span);
            nested.terminate_current(MirTerminatorKind::Goto(cond), span);
            nested.switch_to(cond);
            let continues = nested.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(cursor)),
                index.clone(),
                boolean,
                span,
            );
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: continues, then_block: body, else_block: done },
                span,
            );
            nested.switch_to(body);
            let prev = nested.binary_temp(
                MirBinOp::Sub,
                MirOperand::Place(MirPlace::local(cursor)),
                MirOperand::Constant(MirConstant::Int(1)),
                int,
                span,
            );
            let mut from = list.clone();
            from.projections.push(MirProjection::Index(prev.clone()));
            let mut to = list.clone();
            to.projections
                .push(MirProjection::Index(MirOperand::Place(MirPlace::local(cursor))));
            nested.assign(to, MirOperand::Place(from), element_ty, span);
            nested.assign(MirPlace::local(cursor), prev, int, span);
            nested.terminate_current(MirTerminatorKind::Goto(cond), span);
            nested.switch_to(done);
            let mut to = list;
            to.projections.push(MirProjection::Index(index));
            nested.assign(to, second, element_ty, span);
        } else {
            let mut first = list.clone();
            first.projections.push(MirProjection::Index(index));
            let mut last = list;
            last.projections.push(MirProjection::Index(second));
            let saved = nested.assign_temp(MirValueKind::Operand(MirOperand::Place(first.clone())), element_ty, span);
            nested.assign(first, MirOperand::Place(last.clone()), element_ty, span);
            nested.assign(last, saved, element_ty, span);
        }
        nested.terminate_current(MirTerminatorKind::Return(None), span);
        nested.switch_to(fail);
        let message = if insert {
            nested.context.diagnostics.insert_out_of_range
        } else {
            nested.context.diagnostics.swap_out_of_range
        };
        nested.terminate_current(
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(message))),
            span,
        );
        Self::finish_synthetic_function(
            &mut self.errors,
            &mut self.synthetics.functions,
            id,
            nested,
            result_ty,
            error_ty,
            span,
        )
    }
}

#[cfg(test)]
#[path = "list_mutation_test.rs"]
mod tests;
