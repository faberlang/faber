//! Compact host representation of indexed finite mappings.
use super::*;
use radix_hir::HirCallArg;

use radix_types::space_count::SpaceCount;
use radix_types::space_mapping::{SpaceMappingOperands, mapping_operands, numeric_count};

impl FunctionBuilder<'_> {
    fn mapping_info(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<(SpaceMappingOperands, SpaceCount, SpaceCount)> {
        let mut types = self.types.clone();
        let Ok(Some(info)) = mapping_operands(space, &mut types) else {
            self.errors
                .push(MirError::not_yet(span, "mapping operation requires resolved operands"));
            return None;
        };
        if !info.refinements.is_empty() {
            self.errors
                .push(MirError::not_yet(span, "specialized mapping refinements"));
            return None;
        }
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.domain.refs_in_bounds(types_len, indices_len) || !info.codomain.refs_in_bounds(types_len, indices_len)
        {
            self.errors.push(MirError::not_yet(
                span,
                "mapping operation requires retained specialized operand types",
            ));
            return None;
        }
        let Ok(inputs) = numeric_count(&info.domain, &mut types) else {
            self.errors.push(MirError::not_yet(
                span,
                "mapping operation requires a materializable input count",
            ));
            return None;
        };
        // The empty domain has exactly one mapping even when the codomain is
        // too large to materialize; it has no observable output digits.
        if inputs == SpaceCount::ZERO {
            return Some((info, inputs, SpaceCount::ZERO));
        }
        let Ok(outputs) = numeric_count(&info.codomain, &mut types) else {
            self.errors.push(MirError::not_yet(
                span,
                "mapping operation requires a materializable output count",
            ));
            return None;
        };
        Some((info, inputs, outputs))
    }

    pub(in crate::lower) fn mapping_inf(&self) -> Option<MirType> {
        self.types
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf)
            .map(MirType::semantic)
    }

    fn mapping_constant(&mut self, n: &SpaceCount, ty: MirType, span: Span) -> MirOperand {
        self.assign_temp(
            MirValueKind::Operand(MirOperand::Constant(inf_literal_constant(&n.to_string()))),
            ty,
            span,
        )
    }

    fn mapping_payload(&mut self, value: MirOperand, point_ty: MirType, span: Span) -> MirOperand {
        let place = self.assign_temp_place(MirValueKind::Operand(value), point_ty, span);
        let mut tag = place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        let valid = self.fresh_block(span);
        let invalid = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: indexed, then_block: valid, else_block: invalid },
            span,
        );
        self.switch_to(invalid);
        self.mapping_trap(span);
        self.switch_to(valid);
        let mut payload = place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        MirOperand::Place(payload)
    }

    pub(in crate::lower) fn mapping_construct(
        &mut self,
        ordinal: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                MirAggregateItem::Operand(ordinal),
            ]),
            point_ty,
            span,
        )
    }

    fn mapping_trap(&mut self, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.point_membership_failed,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    // Repeated division stops when the ordinal becomes zero, independent of the
    // domain size; this avoids expanding a potentially astronomical count.
    fn mapping_check_ordinal(
        &mut self,
        ordinal: MirOperand,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let check = self.fresh_block(span);
        let trap = self.fresh_block(span);
        let done = self.fresh_block(span);
        let nonnegative = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero.clone(), bool_ty, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: check, else_block: trap },
            span,
        );
        self.switch_to(check);
        if inputs == &SpaceCount::ZERO || outputs == &SpaceCount::ONE {
            let valid = self.binary_temp(MirBinOp::Eq, ordinal, zero, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: valid, then_block: done, else_block: trap },
                span,
            );
        } else if outputs == &SpaceCount::ZERO {
            self.terminate_current(MirTerminatorKind::Goto(trap), span);
        } else {
            let quotient = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span });
            self.assign(MirPlace::local(quotient), ordinal, inf, span);
            let remaining = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: remaining, name: None, ty: inf, mutable: true, span });
            let count = self.mapping_constant(inputs, inf, span);
            self.assign(MirPlace::local(remaining), count, inf, span);
            let base = self.mapping_constant(outputs, inf, span);
            let loop_block = self.fresh_block(span);
            let test_count = self.fresh_block(span);
            let step = self.fresh_block(span);
            self.terminate_current(MirTerminatorKind::Goto(loop_block), span);
            self.switch_to(loop_block);
            let finished = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(quotient)),
                zero.clone(),
                bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: test_count },
                span,
            );
            self.switch_to(test_count);
            let available =
                self.binary_temp(MirBinOp::Gt, MirOperand::Place(MirPlace::local(remaining)), zero, bool_ty, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: available, then_block: step, else_block: trap },
                span,
            );
            self.switch_to(step);
            let next = self.binary_temp(MirBinOp::Div, MirOperand::Place(MirPlace::local(quotient)), base, inf, span);
            self.assign(MirPlace::local(quotient), next, inf, span);
            let next = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(remaining)), one, inf, span);
            self.assign(MirPlace::local(remaining), next, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(loop_block), span);
        }
        self.switch_to(trap);
        self.mapping_trap(span);
        self.switch_to(done);
        Some(())
    }

    pub(super) fn lower_mapping_lookup(
        &mut self,
        space: &radix_types::SpaceRef,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device mapping point lookup"));
            return None;
        }
        let (_, inputs, outputs) = self.mapping_info(space, expr.span)?;
        let inf = self.mapping_inf()?;
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let value = self.assign_temp(MirValueKind::Operand(value), source_ty, index.span);
        let ordinal = self.convert_space_operand(value, source_ty.semantic_id(), inf, index.span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf, expr.span);
        self.mapping_check_ordinal(ordinal.clone(), &inputs, &outputs, expr.span)?;
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct(ordinal, point_ty, expr.span))
    }

    pub(super) fn lower_mapping_inverse(&mut self, point: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device mapping point ordinal"));
            return None;
        }
        let point_ty = self.expr_ty(point)?;
        let value = self.lower_expr_value(point)?;
        let ordinal = self.mapping_payload(value, point_ty, expr.span);
        let inf = self.mapping_inf()?;
        let result_ty = self.expr_ty(expr)?;
        self.convert_space_operand(ordinal, inf.semantic_id(), result_ty, expr.span)
    }

    pub(super) fn lower_mapping_application(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(expr.span, "device mapping application"));
            return None;
        }
        let callee_ty = self.expr_ty(callee)?;
        let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() else {
            return None;
        };
        let (info, inputs, outputs) = self.mapping_info(&space, expr.span)?;
        let [key] = args else {
            self.errors
                .push(MirError::validation(expr.span, "mapping application arity mismatch"));
            return None;
        };
        let function = self.lower_expr_value(callee)?;
        let ordinal = self.mapping_payload(function, callee_ty, expr.span);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping application requires inf type"));
            return None;
        };
        let mut scratch = self.types.clone();
        let Ok(key_mapping) = mapping_operands(&info.domain, &mut scratch) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "mapping application requires a resolved input domain",
            ));
            return None;
        };
        let key_mapping = key_mapping.is_some();
        let key_ordinal = if key_mapping {
            let ty = self.expr_ty(&key.expr)?;
            let value = self.lower_expr_value(&key.expr)?;
            self.mapping_payload(value, ty, expr.span)
        } else {
            let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&info.domain) else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "mapping application requires a concrete input domain",
                ));
                return None;
            };
            let key_ty = self.expr_ty(&key.expr)?;
            let value = self.lower_expr_value(&key.expr)?;
            self.lower_space_member_ordinal_operand(&spec, value, key_ty, expr.span)?
        };
        if inputs == SpaceCount::ZERO || outputs == SpaceCount::ZERO {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
            return None;
        }
        let digit = if outputs == SpaceCount::ONE {
            self.mapping_constant(&SpaceCount::ZERO, inf, expr.span)
        } else {
            self.mapping_digit(ordinal, key_ordinal, &inputs, &outputs, expr.span)?
        };
        let result_ty = self.expr_ty(expr)?;
        let Ok(output_mapping) = mapping_operands(&info.codomain, &mut scratch) else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "mapping application requires a resolved output domain",
            ));
            return None;
        };
        if output_mapping.is_some() {
            Some(self.mapping_construct(digit, result_ty, expr.span))
        } else {
            let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&info.codomain) else {
                self.errors.push(MirError::not_yet(
                    expr.span,
                    "mapping application requires a concrete output domain",
                ));
                return None;
            };
            self.lower_space_lookup_operand(&spec, digit, inf, result_ty, expr.span)
        }
    }

    fn mapping_digit(
        &mut self,
        ordinal: MirOperand,
        key: MirOperand,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let last = self.mapping_constant(&inputs.checked_sub(&SpaceCount::ONE)?, inf, span);
        let exponent = self.binary_temp(MirBinOp::Sub, last, key, inf, span);
        let remaining = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: remaining, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(remaining), exponent, inf, span);
        let quotient = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: quotient, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(quotient), ordinal, inf, span);
        let base = self.mapping_constant(outputs, inf, span);
        let condition = self.fresh_block(span);
        let check_value = self.fresh_block(span);
        let step = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let finished = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(remaining)),
            zero.clone(),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: check_value },
            span,
        );
        self.switch_to(check_value);
        let finished =
            self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(quotient)), zero, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: finished, then_block: done, else_block: step },
            span,
        );
        self.switch_to(step);
        let next = self.binary_temp(
            MirBinOp::Div,
            MirOperand::Place(MirPlace::local(quotient)),
            base.clone(),
            inf,
            span,
        );
        self.assign(MirPlace::local(quotient), next, inf, span);
        let next = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(remaining)), one, inf, span);
        self.assign(MirPlace::local(remaining), next, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(done);
        Some(self.binary_temp(MirBinOp::Mod, MirOperand::Place(MirPlace::local(quotient)), base, inf, span))
    }
}
