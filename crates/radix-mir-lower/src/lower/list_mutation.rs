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
        // Contextual typing can describe the destination rather than the value returned by
        // a call or projection. Preserve the actual carrier before snapshotting and widening.
        if insert && let Some(storage_ty) = self.operand_storage_ty(&second) {
            second_ty = storage_ty;
        }
        let second = self.assign_temp(MirValueKind::Operand(second), second_ty, args[1].expr.span);
        let second = if insert && !self.types.equals(element, second_ty.semantic_id()) {
            let payload = self.types.nullable_inner(element).unwrap_or(element);
            let wrap = payload != element;
            let already_optional = self.types.nullable_inner(second_ty.semantic_id()).is_some();
            let optional_into_value =
                !wrap && matches!(self.normalized_type(payload), Type::Primitive(Primitive::Value));
            let second = if (wrap || optional_into_value)
                && let Some(source) = self.types.nullable_inner(second_ty.semantic_id())
                && (self.types.equals(source, payload) || self.list_mutation_can_widen(source, payload))
            {
                self.widen_list_mutation_optional(second, source, payload, element, wrap, args[1].expr.span)
            } else if self.types.equals(payload, second_ty.semantic_id()) {
                second
            } else if self.list_mutation_can_widen(second_ty.semantic_id(), payload) {
                self.convert_operand_to(second, second_ty, payload, args[1].expr.span)
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "list insert element conversion"));
                return None;
            };
            second_ty = MirType::semantic(element);
            if wrap && !already_optional {
                self.assign_temp(MirValueKind::Option(MirOptionOp::Some(second)), second_ty, args[1].expr.span)
            } else {
                second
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

    /// Admit implemented numeric, instant, character and open-data widenings.
    fn list_mutation_can_widen(&self, source: TypeId, target: TypeId) -> bool {
        radix_types::is_numeric_assignable(self.types, source, target)
            || radix_types::is_instans_assignable(self.types, source, target)
            || (matches!(self.normalized_type(target), Type::Primitive(Primitive::Value))
                && matches!(
                    self.normalized_type(source),
                    Type::Primitive(
                        Primitive::Bool
                            | Primitive::Int
                            | Primitive::Signed
                            | Primitive::Float
                            | Primitive::String
                            | Primitive::Ascii
                    ) | Type::SizedNumeric(
                        Primitive::Int,
                        radix_types::NumericWidth::I8
                            | radix_types::NumericWidth::I16
                            | radix_types::NumericWidth::I32
                            | radix_types::NumericWidth::I64
                            | radix_types::NumericWidth::U8
                            | radix_types::NumericWidth::U16
                            | radix_types::NumericWidth::U32
                            | radix_types::NumericWidth::U64
                            | radix_types::NumericWidth::Inf
                            | radix_types::NumericWidth::SignedBits(65..)
                            | radix_types::NumericWidth::UnsignedBits(65..)
                    ) | Type::SizedNumeric(
                        Primitive::Float,
                        radix_types::NumericWidth::F16
                            | radix_types::NumericWidth::BF16
                            | radix_types::NumericWidth::F32
                            | radix_types::NumericWidth::F64
                            | radix_types::NumericWidth::FloatBits(_)
                    )
                )
                && self.types.is_assignable(source, target))
            || (matches!(self.normalized_type(target), Type::Primitive(Primitive::Value))
                && matches!(self.normalized_type(source), Type::Array(element)
                    if self.list_mutation_open_list_element(*element))
                && self.types.is_assignable(source, target))
            || (matches!(self.normalized_type(target), Type::Primitive(Primitive::Value))
                && matches!(self.normalized_type(source), Type::Map(key, element)
                if matches!(self.normalized_type(*key), Type::Primitive(Primitive::String))
                && self.list_mutation_open_list_element(*element))
                && self.types.is_assignable(source, target))
            || (matches!(self.normalized_type(target), Type::Primitive(Primitive::String))
                && (matches!(self.normalized_type(source), Type::Primitive(Primitive::Char))
                    || self.types.ascii_payload_widens_to_textus(source)))
    }

    /// Dynamic boxing recursively copies supported lists and text-keyed maps.
    fn list_mutation_open_list_element(&self, ty: TypeId) -> bool {
        match self.normalized_type(ty) {
            Type::Array(element) => self.list_mutation_open_list_element(*element),
            Type::Map(key, element) => {
                matches!(self.normalized_type(*key), Type::Primitive(Primitive::String))
                    && self.list_mutation_open_list_element(*element)
            }
            Type::Primitive(
                Primitive::Int
                | Primitive::Float
                | Primitive::Bool
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Value
                | Primitive::Instant,
            )
            | Type::SizedInstant(_)
            | Type::Bits(radix_types::BitsWidth::B8)
            | Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32
                | NumericWidth::U64
                | NumericWidth::Inf
                | NumericWidth::SignedBits(65..=128)
                | NumericWidth::UnsignedBits(65..=128),
            )
            | Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16
                | NumericWidth::BF16
                | NumericWidth::F32
                | NumericWidth::F64
                | NumericWidth::FloatBits(_),
            ) => true,
            _ => false,
        }
    }

    /// Widen a nullable operand once; open data can hold nil without an option wrapper.
    fn widen_list_mutation_optional(
        &mut self,
        value: MirOperand,
        source: TypeId,
        payload: TypeId,
        target: TypeId,
        wrap: bool,
        span: Span,
    ) -> MirOperand {
        let target = MirType::semantic(target);
        let result = self.push_temp(target, span);
        let present = self.assign_temp(
            MirValueKind::Option(MirOptionOp::IsNotNil(value.clone())),
            MirType::semantic(self.types.primitive(Primitive::Bool)),
            span,
        );
        let some_block = self.fresh_block(span);
        let none_block = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: present, then_block: some_block, else_block: none_block },
            span,
        );
        self.switch_to(some_block);
        let inner = self.assign_temp(
            MirValueKind::Option(MirOptionOp::Unwrap { value, mode: MirOptionUnwrapMode::Assume }),
            MirType::semantic(source),
            span,
        );
        let inner = if self.types.equals(source, payload) {
            inner
        } else {
            self.convert_operand_to(inner, MirType::semantic(source), payload, span)
        };
        let some = if wrap {
            self.assign_temp(MirValueKind::Option(MirOptionOp::Some(inner)), target, span)
        } else {
            inner
        };
        self.assign(MirPlace::temp(result), some, target, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(none_block);
        let none = if wrap {
            self.assign_temp(MirValueKind::Option(MirOptionOp::None), target, span)
        } else {
            MirOperand::Constant(MirConstant::Nil)
        };
        self.assign(MirPlace::temp(result), none, target, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        MirOperand::Temp(result)
    }

    /// Evaluate each projection and force its access before lowering the next one.
    /// Saved indices, not borrowed receivers, survive evaluation of the arguments.
    fn stabilize_list_mutation_receiver(&mut self, expr: &HirExpression) -> Option<MirPlace> {
        match &expr.kind {
            HirExpressionKind::Path(_) => self.lower_projectable_place(expr),
            HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Value) => {
                let storage_place = self.stabilize_list_mutation_receiver(base)?;
                let (payload, storage) = self.lower_non_null_base_at_place(base, storage_place)?;
                if let Some((storage, storage_ty)) = storage {
                    self.aux
                        .asserted_receivers
                        .push((storage, payload.clone(), storage_ty));
                }
                Some(payload)
            }
            HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Member(name)) => {
                let storage_place = self.stabilize_list_mutation_receiver(base)?;
                let (mut payload, storage) = self.lower_non_null_base_at_place(base, storage_place)?;
                if let Some((storage, storage_ty)) = storage {
                    self.aux
                        .asserted_receivers
                        .push((storage, payload.clone(), storage_ty));
                }
                let inner = self.types.nullable_inner(base.ty?).unwrap_or(base.ty?);
                if !matches!(
                    self.normalized_type(inner),
                    Type::Struct(_) | Type::Record(_) | Type::Applied(..)
                ) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "list mutation field receiver"));
                    return None;
                }
                payload
                    .projections
                    .push(self.lower_field_projection(Some(inner), *name));
                Some(payload)
            }
            HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Index(index)) => {
                let inner = self.types.nullable_inner(base.ty?).unwrap_or(base.ty?);
                if !matches!(
                    self.normalized_type(inner),
                    Type::Array(_) | Type::RangedArray { .. } | Type::BoundedArray { .. } | Type::Map(..)
                ) {
                    self.errors
                        .push(MirError::not_yet(expr.span, "list mutation indexed receiver"));
                    return None;
                }
                let storage_place = self.stabilize_list_mutation_receiver(base)?;
                let (mut payload, storage) = self.lower_non_null_base_at_place(base, storage_place)?;
                if let Some((storage, storage_ty)) = storage {
                    self.aux
                        .asserted_receivers
                        .push((storage, payload.clone(), storage_ty));
                }
                let ty = self.expr_ty(index)?;
                let value = self.lower_expr_value(index)?;
                let saved = self.assign_temp(MirValueKind::Operand(value), ty, index.span);
                payload.projections.push(MirProjection::Index(saved));
                let value_ty = self.expr_ty(expr)?;
                self.assign_temp(MirValueKind::Operand(MirOperand::Place(payload.clone())), value_ty, expr.span);
                Some(payload)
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
