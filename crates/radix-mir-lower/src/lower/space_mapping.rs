//! Compact host representation of finite mappings.
use super::*;
use radix_hir::HirCallArg;

use radix_types::space_count::SpaceCount;
use radix_types::space_mapping::{SpaceMappingOperands, count_at_least, mapping_operands, numeric_count};
use radix_types::space_mapping_device::{MappingSource, classify_mapping};

// Indexed ordinals below this bound have only one possibly nonzero digit
// whenever the exact output radix is known to be at least this large.
const SMALL_ORDINAL_BOUND: u128 = 1_u128 << 64;

enum MappingOutputs {
    Exact(SpaceCount),
    AtLeastSmallBound,
}

impl FunctionBuilder<'_> {
    fn refuse_device_mapping(
        &mut self,
        space: &radix_types::SpaceRef,
        source: MappingSource,
        span: Span,
        operation: &'static str,
    ) {
        let class = classify_mapping(space, source, self.types);
        let mut error = MirError::not_yet(span, operation);
        error.message = format!("unsupported MIR lowering: {operation} ({})", class.label());
        self.errors.push(error);
    }

    fn mapping_info(
        &mut self,
        space: &radix_types::SpaceRef,
        span: Span,
    ) -> Option<(SpaceMappingOperands, SpaceCount, MappingOutputs)> {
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
            return Some((info, inputs, MappingOutputs::Exact(SpaceCount::ZERO)));
        }
        let outputs = match numeric_count(&info.codomain, &mut types) {
            Ok(outputs) => MappingOutputs::Exact(outputs),
            Err(radix_types::space_mapping::MappingNumericError::BudgetExceeded)
                if count_at_least(&info.codomain, &mut types, SMALL_ORDINAL_BOUND) =>
            {
                MappingOutputs::AtLeastSmallBound
            }
            Err(_) => {
                self.errors.push(MirError::not_yet(
                    span,
                    "mapping operation requires a materializable or bounded output count",
                ));
                return None;
            }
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

    pub(in crate::lower) fn mapping_construct(
        &mut self,
        ordinal: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> MirOperand {
        self.mapping_construct_tagged(0, ordinal, point_ty, span)
    }

    fn mapping_construct_tagged(&mut self, tag: i64, payload: MirOperand, point_ty: MirType, span: Span) -> MirOperand {
        self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(tag))),
                MirAggregateItem::Operand(payload),
            ]),
            point_ty,
            span,
        )
    }

    pub(super) fn lower_mapping_closure(
        &mut self,
        params: &[radix_hir::HirParam],
        ret: Option<&TypeId>,
        err: Option<&TypeId>,
        body: &HirExpression,
        expr: &HirExpression,
        space: &radix_types::SpaceRef,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.refuse_device_mapping(space, MappingSource::Closure, expr.span, "device closure-backed mapping");
            return None;
        }
        let Some((domain, codomain)) = radix_hir::mapping_closure::mapping_operands(space, self.types) else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping closure operands"));
            return None;
        };
        let return_ok = ret.is_none_or(|ret| matches!(self.normalized_type(*ret), Type::Point(actual) if self.types.space_refs_equal(actual, &codomain)));
        if !return_ok
            || err.is_some()
            || !radix_hir::mapping_closure::admits(params, body, &domain, &codomain, self.types)
        {
            self.errors
                .push(MirError::validation(expr.span, "mapping closure admission proof failed"));
            return None;
        }
        let Some(plan) = closure_plan(body, params[0].def_id, &domain, &codomain, self.types) else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping closure expression shape"));
            return None;
        };
        let (tag, payload) = match plan {
            ClosurePlan::Leaf(ClosureLeaf::Identity) => (1, SpaceCount::ZERO),
            ClosurePlan::Leaf(ClosureLeaf::Constant(n)) => (2, SpaceCount::from(u128::from(n))),
            ClosurePlan::Branch { axis, yes, no } => {
                let tag = i64::try_from(axis).ok()?.checked_add(3)?;
                let base = SpaceCount::from(1_u128 << 65);
                let high = &base * &SpaceCount::from(leaf_code(yes));
                (tag, &high + &SpaceCount::from(leaf_code(no)))
            }
        };
        let inf = self.mapping_inf()?;
        let payload = self.mapping_constant(&payload, inf, expr.span);
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct_tagged(tag, payload, point_ty, expr.span))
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

    // Nonnegative ordinals below 2^64 are valid when the input is nonempty
    // and the output count is proven at least 2^64. Larger values may be valid,
    // but need the full radix and therefore receive an explicit budget refusal.
    fn mapping_check_small_ordinal(&mut self, ordinal: MirOperand, span: Span) -> Option<()> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let cap = self.mapping_constant(&SpaceCount::from(SMALL_ORDINAL_BOUND), inf, span);
        let check_bound = self.fresh_block(span);
        let invalid = self.fresh_block(span);
        let too_large = self.fresh_block(span);
        let done = self.fresh_block(span);
        let nonnegative = self.binary_temp(MirBinOp::GtEq, ordinal.clone(), zero, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonnegative, then_block: check_bound, else_block: invalid },
            span,
        );
        self.switch_to(invalid);
        self.mapping_trap(span);
        self.switch_to(check_bound);
        let within = self.binary_temp(MirBinOp::Lt, ordinal, cap, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: within, then_block: done, else_block: too_large },
            span,
        );
        self.switch_to(too_large);
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.mapping_small_ordinal_budget,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
        self.switch_to(done);
        Some(())
    }

    fn mapping_small_digit(
        &mut self,
        ordinal: MirOperand,
        key: MirOperand,
        inputs: &SpaceCount,
        span: Span,
    ) -> Option<MirOperand> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let last = self.mapping_constant(&inputs.checked_sub(&SpaceCount::ONE)?, inf, span);
        let is_last = self.binary_temp(MirBinOp::Eq, key, last, boolean, span);
        let last_block = self.fresh_block(span);
        let earlier = self.fresh_block(span);
        let done = self.fresh_block(span);
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty: inf, mutable: true, span });
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_last, then_block: last_block, else_block: earlier },
            span,
        );
        self.switch_to(last_block);
        self.assign(MirPlace::local(result), ordinal, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(earlier);
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(result), zero, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    pub(in crate::lower) fn lower_mapping_lookup_verified(
        &mut self,
        space: &radix_types::SpaceRef,
        ordinal_inf: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.errors
                .push(MirError::not_yet(span, "device mapping point lookup"));
            return None;
        }
        let (_, inputs, outputs) = self.mapping_info(space, span)?;
        let inf = self.mapping_inf()?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal_inf), inf, span);
        if matches!(outputs, MappingOutputs::AtLeastSmallBound) && inputs != SpaceCount::ZERO {
            self.mapping_check_small_ordinal(ordinal.clone(), span)?;
        }
        Some(self.mapping_construct(ordinal, point_ty, span))
    }

    pub(super) fn lower_mapping_lookup(
        &mut self,
        space: &radix_types::SpaceRef,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.refuse_device_mapping(space, MappingSource::OrdinalTable, expr.span, "device mapping point lookup");
            return None;
        }
        let (_, inputs, outputs) = self.mapping_info(space, expr.span)?;
        let inf = self.mapping_inf()?;
        let source_ty = self.expr_ty(index)?;
        let value = self.lower_expr_value(index)?;
        let value = self.assign_temp(MirValueKind::Operand(value), source_ty, index.span);
        let ordinal = self.convert_space_operand(value, source_ty.semantic_id(), inf, index.span)?;
        let ordinal = self.assign_temp(MirValueKind::Operand(ordinal), inf, expr.span);
        match &outputs {
            MappingOutputs::Exact(outputs) => {
                self.mapping_check_ordinal(ordinal.clone(), &inputs, outputs, expr.span)?
            }
            MappingOutputs::AtLeastSmallBound => self.mapping_check_small_ordinal(ordinal.clone(), expr.span)?,
        }
        let point_ty = self.expr_ty(expr)?;
        Some(self.mapping_construct(ordinal, point_ty, expr.span))
    }

    pub(super) fn lower_mapping_inverse(&mut self, point: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(ty) = point.ty
                && let Type::Point(space) = self.normalized_type(ty).clone()
            {
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping point ordinal",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping point ordinal"));
            }
            return None;
        }
        let point_ty = self.expr_ty(point)?;
        let value = self.lower_expr_value(point)?;
        let ordinal = self.lower_mapping_ordinal_operand(value, point_ty, expr.span)?;
        let inf = self.mapping_inf()?;
        let result_ty = self.expr_ty(expr)?;
        self.convert_space_operand(ordinal, inf.semantic_id(), result_ty, expr.span)
    }

    /// Recover the canonical `inf` ordinal of an already evaluated mapping point.
    /// Shared by explicit inverse queries, mapping-valued keys, and mixed-radix coordinates.
    pub(in crate::lower) fn lower_mapping_ordinal_operand(
        &mut self,
        value: MirOperand,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let Type::Point(space) = self.normalized_type(point_ty.semantic_id()).clone() else {
            return None;
        };
        let preflight = self.mapping_ordinal_preflight(&space);
        let place = self.assign_temp_place(MirValueKind::Operand(value), point_ty, span);
        let mut tag = place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let inf = self.mapping_inf()?;
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty: inf, mutable: true, span });
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let indexed = self.fresh_block(span);
        let closure = self.fresh_block(span);
        let done = self.fresh_block(span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: closure },
            span,
        );
        self.switch_to(indexed);
        self.assign(MirPlace::local(result), MirOperand::Place(payload.clone()), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(closure);
        if let Some((info, inputs, outputs)) = preflight {
            self.mapping_inverse_closure(&info, &inputs, &outputs, tag, payload, result, done, span)?;
        } else {
            self.mapping_inverse_refusal(span);
        }
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    /// Resolve and bound closure inverse work without leaking scratch-only
    /// handles or scoped refinement witnesses into the original type table.
    fn mapping_ordinal_preflight(
        &self,
        space: &radix_types::SpaceRef,
    ) -> Option<(SpaceMappingOperands, SpaceCount, SpaceCount)> {
        let mut scratch = self.types.clone();
        let info = match mapping_operands(space, &mut scratch) {
            Ok(Some(info)) => info,
            Ok(None) | Err(_) => return None,
        };
        let types_len = self.types.type_count();
        let indices_len = self.types.index_count();
        if !info.refinements.is_empty()
            || !info.domain.refs_in_bounds(types_len, indices_len)
            || !info.codomain.refs_in_bounds(types_len, indices_len)
        {
            return None;
        }
        // Check the dense extent before asking for a member count: a constrained
        // count itself can visit every dense position. Indexed points must remain
        // available even when this preflight cannot resolve or afford the domain.
        let descriptor = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()
            .flatten()
            .and_then(|spec| super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types).ok());
        let inputs = descriptor.and_then(|descriptor| {
            if descriptor.is_constantly_false || descriptor.capacity() == 0 {
                Some(SpaceCount::ZERO)
            } else if descriptor.capacity() <= 256 {
                numeric_count(&info.domain, &mut scratch).ok()
            } else {
                None
            }
        });
        let (inputs, outputs) = inputs.and_then(|inputs| {
            let outputs = if inputs == SpaceCount::ZERO {
                Some(SpaceCount::ONE)
            } else {
                let affordable = self
                    .types
                    .resolve_space_ref_domain_readonly(&info.codomain)
                    .ok()
                    .flatten()
                    .and_then(|spec| super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types).ok())
                    .is_some_and(|d| d.is_unconstrained || d.is_constantly_false || d.capacity() <= 256);
                if affordable {
                    numeric_count(&info.codomain, &mut scratch).ok()
                } else {
                    None
                }
            }?;
            Some((inputs, outputs))
        })?;
        Some((info, inputs, outputs))
    }

    fn mapping_inverse_refusal(&mut self, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(
                        self.context.diagnostics.mapping_inverse_budget,
                    ))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    // Bound both the number of closure evaluations and the maximum accumulated
    // ordinal width. Constrained lookup can scan the dense capacity, so it is
    // bounded separately by the same 256-position limit.
    fn mapping_inverse_closure(
        &mut self,
        info: &SpaceMappingOperands,
        inputs: &SpaceCount,
        outputs: &SpaceCount,
        tag: MirPlace,
        payload: MirPlace,
        result: MirLocalId,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let count = inputs.to_u128();
        let spec = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()
            .flatten();
        let descriptor = spec
            .as_ref()
            .and_then(|s| super::space::SpaceLoweringDescriptor::from_spec(s, self.types).ok());
        let affordable = count.is_some_and(|n| n <= 256 && n.saturating_mul(u128::from(outputs.bit_len())) <= 4096)
            && (inputs == &SpaceCount::ZERO || descriptor.as_ref().is_some_and(|d| d.capacity() <= 256));
        if !affordable {
            self.mapping_inverse_refusal(span);
            return Some(());
        }
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(result), zero, inf, span);
        if inputs == &SpaceCount::ZERO {
            self.terminate_current(MirTerminatorKind::Goto(done), span);
            return Some(());
        }
        let spec = spec?;
        let Some(point_id) = self
            .types
            .types()
            .iter()
            .position(|ty| matches!(ty, Type::Point(space) if self.types.space_refs_equal(space, &info.domain)))
        else {
            self.mapping_inverse_refusal(span);
            return Some(());
        };
        let point_ty = MirType::semantic(TypeId(u32::try_from(point_id).ok()?));
        let index = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: index, name: None, ty: inf, mutable: true, span });
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        self.assign(MirPlace::local(index), zero, inf, span);
        let condition = self.fresh_block(span);
        let body = self.fresh_block(span);
        let step = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        self.switch_to(condition);
        let limit = self.mapping_constant(inputs, inf, span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let more = self.binary_temp(MirBinOp::Lt, MirOperand::Place(MirPlace::local(index)), limit, boolean, span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: done },
            span,
        );
        self.switch_to(body);
        let key =
            self.lower_space_lookup_operand(&spec, MirOperand::Place(MirPlace::local(index)), inf, point_ty, span)?;
        let key = self.assign_temp_place(MirValueKind::Operand(key), point_ty, span);
        let digit = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: digit, name: None, ty: inf, mutable: true, span });
        let identity = self.fresh_block(span);
        let next = self.fresh_block(span);
        let is_identity = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(1)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: next },
            span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_inverse_identity_digit(info, &key, index, span) {
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(step), span);
        } else {
            self.mapping_inverse_refusal(span);
        }
        self.switch_to(next);
        let constant = self.fresh_block(span);
        let mut next = self.fresh_block(span);
        let is_constant = self.binary_temp(
            MirBinOp::Eq,
            MirOperand::Place(tag.clone()),
            MirOperand::Constant(MirConstant::Int(2)),
            boolean,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_constant, then_block: constant, else_block: next },
            span,
        );
        self.switch_to(constant);
        self.assign(MirPlace::local(digit), MirOperand::Place(payload.clone()), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(step), span);
        for (axis_index, axis) in spec.axes.iter().enumerate() {
            if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                continue;
            }
            self.switch_to(next);
            let branch = self.fresh_block(span);
            next = self.fresh_block(span);
            let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
            let matches = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(tag.clone()),
                MirOperand::Constant(MirConstant::Int(axis_tag)),
                boolean,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: branch, else_block: next },
                span,
            );
            self.switch_to(branch);
            let mut field = key.clone();
            field.projections.push(MirProjection::Field(axis.name));
            let yes = self.fresh_block(span);
            let no = self.fresh_block(span);
            let selected = self.next_local_id();
            self.storage
                .locals
                .push(MirLocalDecl { id: selected, name: None, ty: inf, mutable: true, span });
            let decode = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                span,
            );
            self.switch_to(yes);
            let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
            let code = self.binary_temp(MirBinOp::Div, MirOperand::Place(payload.clone()), base, inf, span);
            self.assign(MirPlace::local(selected), code, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(decode), span);
            self.switch_to(no);
            let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, span);
            let code = self.binary_temp(MirBinOp::Mod, MirOperand::Place(payload.clone()), base, inf, span);
            self.assign(MirPlace::local(selected), code, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(decode), span);
            self.switch_to(decode);
            let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
            let is_identity =
                self.binary_temp(MirBinOp::Eq, MirOperand::Place(MirPlace::local(selected)), zero, boolean, span);
            let identity = self.fresh_block(span);
            let constant = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: constant },
                span,
            );
            self.switch_to(identity);
            if let Some(value) = self.mapping_inverse_identity_digit(info, &key, index, span) {
                self.assign(MirPlace::local(digit), value, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(step), span);
            } else {
                self.mapping_inverse_refusal(span);
            }
            self.switch_to(constant);
            let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
            let value = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(selected)), one, inf, span);
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(step), span);
        }
        self.switch_to(next);
        self.mapping_trap(span);
        self.switch_to(step);
        let base = self.mapping_constant(outputs, inf, span);
        let shifted = self.binary_temp(MirBinOp::Mul, MirOperand::Place(MirPlace::local(result)), base, inf, span);
        let value = self.binary_temp(MirBinOp::Add, shifted, MirOperand::Place(MirPlace::local(digit)), inf, span);
        self.assign(MirPlace::local(result), value, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let value = self.binary_temp(MirBinOp::Add, MirOperand::Place(MirPlace::local(index)), one, inf, span);
        self.assign(MirPlace::local(index), value, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(condition), span);
        Some(())
    }

    fn mapping_inverse_identity_digit(
        &mut self,
        info: &SpaceMappingOperands,
        key: &MirPlace,
        index: MirLocalId,
        span: Span,
    ) -> Option<MirOperand> {
        if self.types.space_refs_equal(&info.domain, &info.codomain) {
            return Some(MirOperand::Place(MirPlace::local(index)));
        }
        if self.types.space_ref_subset(&info.domain, &info.codomain) != Some(true) {
            return None;
        }
        let source = self
            .types
            .resolve_space_ref_domain_readonly(&info.domain)
            .ok()??;
        let target = self
            .types
            .resolve_space_ref_domain_readonly(&info.codomain)
            .ok()??;
        let descriptor = super::space::SpaceLoweringDescriptor::from_spec(&target, self.types).ok()?;
        if descriptor.capacity() > 256 || source.axes.len() != target.axes.len() {
            return None;
        }
        let point_id =
            self.types.types().iter().position(
                |ty| matches!(ty, Type::Point(space) if self.types.space_refs_equal(space, &info.codomain)),
            )?;
        let point_ty = MirType::semantic(TypeId(u32::try_from(point_id).ok()?));
        let mut fields = Vec::with_capacity(target.axes.len());
        for (input, output) in source.axes.iter().zip(&target.axes) {
            if input.name != output.name || !self.types.equals(input.ty, output.ty) {
                return None;
            }
            let mut coordinate = key.clone();
            coordinate
                .projections
                .push(MirProjection::Field(input.name));
            fields.push(MirAggregateItem::Operand(MirOperand::Place(coordinate)));
        }
        let point = self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point_ty, span);
        self.lower_space_member_ordinal_operand(&target, point, point_ty, span)
    }

    pub(super) fn lower_mapping_application(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(ty) = callee.ty
                && let Type::Point(space) = self.normalized_type(ty).clone()
            {
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping application",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping application"));
            }
            return None;
        }
        let callee_ty = self.expr_ty(callee)?;
        let function = self.lower_expr_value(callee)?;
        self.lower_mapping_application_operand(function, callee_ty, args, expr)
    }

    pub(super) fn lower_mapping_application_operand(
        &mut self,
        function: MirOperand,
        callee_ty: MirType,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() {
                self.refuse_device_mapping(
                    &space,
                    MappingSource::OrdinalTable,
                    expr.span,
                    "device mapping application",
                );
            } else {
                self.errors
                    .push(MirError::not_yet(expr.span, "device mapping application"));
            }
            return None;
        }
        let Type::Point(space) = self.normalized_type(callee_ty.semantic_id()).clone() else {
            return None;
        };
        let (info, inputs, outputs) = self.mapping_info(&space, expr.span)?;
        let [key] = args else {
            self.errors
                .push(MirError::validation(expr.span, "mapping application arity mismatch"));
            return None;
        };
        let function = self.assign_temp_place(MirValueKind::Operand(function), callee_ty, expr.span);
        let mut tag = function.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = function;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        let tag = MirOperand::Place(tag);
        let payload = MirOperand::Place(payload);
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping application requires inf type"));
            return None;
        };
        let key_ty = self.expr_ty(&key.expr)?;
        let key_value = self.lower_expr_value(&key.expr)?;
        let key_place = self.assign_temp_place(MirValueKind::Operand(key_value), key_ty, key.expr.span);
        let result_ty = self.expr_ty(expr)?;
        let result = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: result,
            name: None,
            ty: result_ty,
            mutable: true,
            span: expr.span,
        });
        let done = self.fresh_block(expr.span);
        let indexed = self.fresh_block(expr.span);
        let other = self.fresh_block(expr.span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: other },
            expr.span,
        );
        self.switch_to(indexed);
        let mut scratch = self.types.clone();
        let key_mapping = match mapping_operands(&info.domain, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(expr.span, "mapping key requires resolved operands"));
                return None;
            }
        };
        let key_ordinal = if key_mapping {
            self.lower_mapping_ordinal_operand(MirOperand::Place(key_place.clone()), key_ty, expr.span)?
        } else {
            let spec = match self.types.resolve_space_ref_domain_readonly(&info.domain) {
                Ok(Some(spec)) => spec,
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "mapping key requires a resolved space domain"));
                    return None;
                }
            };
            self.lower_space_member_ordinal_operand(&spec, MirOperand::Place(key_place.clone()), key_ty, key.expr.span)?
        };
        if inputs == SpaceCount::ZERO || matches!(&outputs, MappingOutputs::Exact(n) if n == &SpaceCount::ZERO) {
            self.errors
                .push(MirError::not_yet(expr.span, "application of empty mapping domain"));
            return None;
        }
        let digit = match &outputs {
            MappingOutputs::Exact(outputs) if outputs == &SpaceCount::ONE => {
                self.mapping_constant(&SpaceCount::ZERO, inf, expr.span)
            }
            MappingOutputs::Exact(outputs) => {
                self.mapping_digit(payload.clone(), key_ordinal, &inputs, outputs, expr.span)?
            }
            MappingOutputs::AtLeastSmallBound => {
                // Points can also arrive through arguments or traversal, so verify
                // the shortcut's bound here as well as at indexed construction.
                self.mapping_check_small_ordinal(payload.clone(), expr.span)?;
                self.mapping_small_digit(payload.clone(), key_ordinal, &inputs, expr.span)?
            }
        };
        let indexed_result = self.mapping_result(&info.codomain, digit, result_ty, expr.span)?;
        self.assign(MirPlace::local(result), indexed_result, result_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(other);
        let identity = self.fresh_block(expr.span);
        let next = self.fresh_block(expr.span);
        let is_identity = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: next },
            expr.span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_identity(&info.domain, &info.codomain, &key_place, result_ty, expr.span) {
            self.assign(MirPlace::local(result), value, result_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(done), expr.span);
        } else {
            self.mapping_trap(expr.span);
        }

        self.switch_to(next);
        let constant = self.fresh_block(expr.span);
        let mut next = self.fresh_block(expr.span);
        let is_constant = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(2)),
            boolean,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_constant, then_block: constant, else_block: next },
            expr.span,
        );
        self.switch_to(constant);
        let value = self.mapping_result(&info.codomain, payload.clone(), result_ty, expr.span)?;
        self.assign(MirPlace::local(result), value, result_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        if let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&info.domain) {
            for (axis_index, axis) in spec.axes.iter().enumerate() {
                if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                    continue;
                }
                self.switch_to(next);
                let branch = self.fresh_block(expr.span);
                next = self.fresh_block(expr.span);
                let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
                let matches = self.binary_temp(
                    MirBinOp::Eq,
                    tag.clone(),
                    MirOperand::Constant(MirConstant::Int(axis_tag)),
                    boolean,
                    expr.span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matches, then_block: branch, else_block: next },
                    expr.span,
                );
                self.switch_to(branch);
                let mut field = key_place.clone();
                field.projections.push(MirProjection::Field(axis.name));
                let yes = self.fresh_block(expr.span);
                let no = self.fresh_block(expr.span);
                let selected = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: selected,
                    name: None,
                    ty: inf,
                    mutable: true,
                    span: expr.span,
                });
                let select_done = self.fresh_block(expr.span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                    expr.span,
                );
                self.switch_to(yes);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, expr.span);
                let code = self.binary_temp(MirBinOp::Div, payload.clone(), base, inf, expr.span);
                self.assign(MirPlace::local(selected), code, inf, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(select_done), expr.span);
                self.switch_to(no);
                let base = self.mapping_constant(&SpaceCount::from(1_u128 << 65), inf, expr.span);
                let code = self.binary_temp(MirBinOp::Mod, payload.clone(), base, inf, expr.span);
                self.assign(MirPlace::local(selected), code, inf, expr.span);
                self.terminate_current(MirTerminatorKind::Goto(select_done), expr.span);
                self.switch_to(select_done);
                self.mapping_selected_leaf(
                    MirOperand::Place(MirPlace::local(selected)),
                    &info,
                    &key_place,
                    result,
                    result_ty,
                    done,
                    expr.span,
                )?;
            }
        }
        self.switch_to(next);
        self.mapping_trap(expr.span);
        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result)))
    }

    fn mapping_result(
        &mut self,
        codomain: &radix_types::SpaceRef,
        ordinal: MirOperand,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let mut scratch = self.types.clone();
        let Ok(output_mapping) = mapping_operands(codomain, &mut scratch) else {
            self.errors
                .push(MirError::not_yet(span, "mapping application requires a resolved output domain"));
            return None;
        };
        if output_mapping.is_some() {
            Some(self.mapping_construct(ordinal, result_ty, span))
        } else {
            let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(codomain) else {
                self.errors
                    .push(MirError::not_yet(span, "mapping application requires a concrete output domain"));
                return None;
            };
            let inf = self.mapping_inf()?;
            self.lower_space_lookup_operand(&spec, ordinal, inf, result_ty, span)
        }
    }

    fn mapping_selected_leaf(
        &mut self,
        code: MirOperand,
        info: &SpaceMappingOperands,
        key: &MirPlace,
        result: MirLocalId,
        result_ty: MirType,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let is_identity = self.binary_temp(MirBinOp::Eq, code.clone(), zero, boolean, span);
        let identity = self.fresh_block(span);
        let constant = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_identity, then_block: identity, else_block: constant },
            span,
        );
        self.switch_to(identity);
        if let Some(value) = self.mapping_identity(&info.domain, &info.codomain, key, result_ty, span) {
            self.assign(MirPlace::local(result), value, result_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(done), span);
        } else {
            self.mapping_trap(span);
        }
        self.switch_to(constant);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let ordinal = self.binary_temp(MirBinOp::Sub, code, one, inf, span);
        let value = self.mapping_result(&info.codomain, ordinal, result_ty, span)?;
        self.assign(MirPlace::local(result), value, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        Some(())
    }

    fn mapping_identity(
        &mut self,
        domain: &radix_types::SpaceRef,
        codomain: &radix_types::SpaceRef,
        key: &MirPlace,
        result_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if self.types.space_refs_equal(domain, codomain) {
            return Some(MirOperand::Place(key.clone()));
        }
        if self.types.space_ref_subset(domain, codomain) != Some(true) {
            return None;
        }
        let source = self
            .types
            .resolve_space_ref_domain_readonly(domain)
            .ok()??;
        let target = self
            .types
            .resolve_space_ref_domain_readonly(codomain)
            .ok()??;
        if source.axes.len() != target.axes.len() {
            return None;
        }
        let mut fields = Vec::with_capacity(target.axes.len());
        for (input, output) in source.axes.iter().zip(&target.axes) {
            if input.name != output.name || !self.types.equals(input.ty, output.ty) {
                return None;
            }
            let mut coordinate = key.clone();
            coordinate
                .projections
                .push(MirProjection::Field(input.name));
            fields.push(MirAggregateItem::Operand(MirOperand::Place(coordinate)));
        }
        Some(self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), result_ty, span))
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

#[derive(Clone, Copy)]
enum ClosureLeaf {
    Identity,
    Constant(u64),
}

enum ClosurePlan {
    Leaf(ClosureLeaf),
    Branch {
        axis: usize,
        yes: ClosureLeaf,
        no: ClosureLeaf,
    },
}

fn leaf_code(leaf: ClosureLeaf) -> u128 {
    match leaf {
        ClosureLeaf::Identity => 0,
        ClosureLeaf::Constant(n) => u128::from(n) + 1,
    }
}

fn closure_value(expr: &HirExpression) -> Option<&HirExpression> {
    match &expr.kind {
        radix_hir::HirExpressionKind::Block(block) => match (block.statements.as_slice(), &block.expr) {
            ([], Some(value)) => closure_value(value),
            ([stmt], None) => match &stmt.kind {
                radix_hir::HirStatementKind::Return(Some(value)) => closure_value(value),
                _ => None,
            },
            _ => None,
        },
        _ => Some(expr),
    }
}

fn block_value(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
    match (block.statements.as_slice(), &block.expr) {
        ([], Some(value)) => closure_value(value),
        ([stmt], None) => match &stmt.kind {
            radix_hir::HirStatementKind::Return(Some(value)) => closure_value(value),
            _ => None,
        },
        _ => None,
    }
}

fn closure_leaf(
    expr: &HirExpression,
    param: DefId,
    domain: &radix_types::SpaceRef,
    codomain: &radix_types::SpaceRef,
    types: &TypeTable,
) -> Option<ClosureLeaf> {
    use radix_hir::{HirExpressionKind as E, HirLiteral};
    match &closure_value(expr)?.kind {
        E::Path(id) if *id == param && types.space_ref_subset(domain, codomain) == Some(true) => {
            Some(ClosureLeaf::Identity)
        }
        E::Index(object, index) => {
            let Type::Space(id) = types.get(object.ty?) else {
                return None;
            };
            if !types.space_refs_equal(&radix_types::SpaceRef::Named(*id), codomain) {
                return None;
            }
            match index.kind {
                E::Literal(HirLiteral::Int(n)) | E::Literal(HirLiteral::IntText { value: n, .. }) => {
                    Some(ClosureLeaf::Constant(n))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn closure_plan(
    expr: &HirExpression,
    param: DefId,
    domain: &radix_types::SpaceRef,
    codomain: &radix_types::SpaceRef,
    types: &TypeTable,
) -> Option<ClosurePlan> {
    use radix_hir::{HirExpressionKind as E, HirLiteral, HirUnOp};
    let value = closure_value(expr)?;
    if let Some(leaf) = closure_leaf(value, param, domain, codomain, types) {
        return Some(ClosurePlan::Leaf(leaf));
    }
    let E::If { cond, then_block, then_catch: None, else_block: Some(other) } = &value.kind else {
        return None;
    };
    let mut yes = closure_leaf(block_value(then_block)?, param, domain, codomain, types)?;
    let mut no = closure_leaf(block_value(other)?, param, domain, codomain, types)?;
    let mut condition = cond.as_ref();
    while let E::Unary(HirUnOp::Not, inner) = &condition.kind {
        std::mem::swap(&mut yes, &mut no);
        condition = inner;
    }
    if let E::Literal(HirLiteral::Bool(b)) = condition.kind {
        return Some(ClosurePlan::Leaf(if b { yes } else { no }));
    }
    let E::Field(base, name) = &condition.kind else {
        return None;
    };
    if !matches!(base.kind, E::Path(id) if id == param) {
        return None;
    }
    let spec = types.resolve_space_ref_domain_readonly(domain).ok()??;
    let axis = spec
        .axes
        .iter()
        .position(|axis| axis.name == *name && matches!(types.get(axis.ty), Type::Primitive(Primitive::Bool)))?;
    Some(ClosurePlan::Branch { axis, yes, no })
}
