//! Host MIR lowering for finite endomap powers `f.power(n)` (`point<S → S>`).
//!
//! Powered mapping points stay inside the existing 2-element `[tag: i64, payload: inf]`
//! carrier used by `radix-mir-clif-lower`:
//! - `tag == 0`: indexed ordinal-backed mapping (`payload = ordinal`)
//! - `tag == 1`: closure identity mapping (`payload = 0`)
//! - `tag == 2`: closure constant mapping (`payload = codomain ordinal`)
//! - `tag >= 3`: closure conditional on boolean axis `tag - 3`
//! - `tag < 0`: powered mapping with `base_tag = -1 - tag` (involution),
//!   `base_payload = payload / 2^64`, and `exponent = payload % 2^64` (`2 <= exponent < 2^64`).
//!
//! Normalization rules applied during `f.power(n)`:
//! - `n < 0`: panic with `potentia_negative_exponent`.
//! - `n == 0`: return identity `(1, 0)` immediately without inspecting `f`'s payload.
//! - `n == 1`: return `f` unchanged.
//! - `n >= 2^64` (or chained `old_exp * n >= 2^64`): panic with `mapping_power_exponent_budget`.
//! - `id^n = id` and `const_c^n = const_c` (`n >= 1`) never wrap in a negative tag.
//! - `(g^a)^b = g^(a * b)` collapses chained powers into one packed carrier.

use super::space_mapping::MappingOutputs;
use super::*;
use radix_types::space_count::SpaceCount;
use radix_types::space_mapping::{SpaceMappingOperands, mapping_operands};
use radix_types::space_mapping_device::MappingSource;

/// Exclusive upper bound on host mapping-power exponents packed in the low 64 bits of `payload`.
pub(super) const MAPPING_POWER_EXP_BASE: u128 = 1_u128 << 64;

/// Shift base matching `space_mapping::closure_plan` for boolean-branch closure leaves.
const CLOSURE_PACK_BASE: u128 = 1_u128 << 65;

fn small_const_exp(operand: &MirOperand) -> Option<u64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(v)) if *v >= 0 => u64::try_from(*v).ok(),
        MirOperand::Constant(MirConstant::UInt(v)) => Some(*v),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    fn mapping_power_panic(&mut self, message: Symbol, span: Span) {
        let never = MirType::semantic(self.types.primitive(Primitive::Never));
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Constant(MirConstant::String(message))],
                    return_ty: never,
                },
            },
            span,
        });
        self.terminate_current(MirTerminatorKind::Unreachable, span);
    }

    fn mapping_point_parts(&mut self, value: MirOperand, ty: MirType, span: Span) -> (MirPlace, MirPlace) {
        let place = self.assign_temp_place(MirValueKind::Operand(value), ty, span);
        let mut tag = place.clone();
        tag.projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))));
        let mut payload = place;
        payload
            .projections
            .push(MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))));
        (tag, payload)
    }

    fn mapping_unpack_powered(
        &mut self,
        tag: MirOperand,
        payload: MirOperand,
        inf: MirType,
        span: Span,
    ) -> (MirOperand, MirOperand, MirOperand) {
        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let base_tag = self.binary_temp(MirBinOp::Sub, MirOperand::Constant(MirConstant::Int(-1)), tag, int_ty, span);
        let pack_base = self.mapping_constant(&SpaceCount::from(MAPPING_POWER_EXP_BASE), inf, span);
        let base_payload = self.binary_temp(MirBinOp::Div, payload.clone(), pack_base.clone(), inf, span);
        let exp = self.binary_temp(MirBinOp::Mod, payload, pack_base, inf, span);
        (base_tag, base_payload, exp)
    }

    /// Lower `f.power(n)` for a selected finite endomap `point<S → S>`.
    ///
    /// Evaluates `receiver` and `exp_expr` once each in source order without enumerating `S → S`
    /// or inverting `f`'s ordinal.
    pub(super) fn lower_mapping_power(
        &mut self,
        receiver: &HirExpression,
        exp_expr: &HirExpression,
        space: &radix_types::SpaceRef,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            self.refuse_device_mapping_with_issue(
                space,
                MappingSource::OrdinalTable,
                expr.span,
                "device mapping power",
                "function_space_device_power_not_yet",
            );
            return None;
        }
        let mut scratch = self.types.clone();
        let Ok(Some(info)) = mapping_operands(space, &mut scratch) else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping power requires resolved operands"));
            return None;
        };
        if !info.refinements.is_empty() {
            self.errors
                .push(MirError::not_yet(expr.span, "specialized mapping power refinements"));
            return None;
        }
        let Some(inf) = self.mapping_inf() else {
            self.errors
                .push(MirError::not_yet(expr.span, "mapping power requires inf type"));
            return None;
        };
        let point_ty = self.expr_ty(expr)?;
        let recv_ty = self.expr_ty(receiver)?;
        let recv_val = self.lower_expr_value(receiver)?;
        let exp_ty = self.expr_ty(exp_expr)?;
        let exp_val = self.lower_expr_value(exp_expr)?;
        let const_exp = small_const_exp(&exp_val);

        if const_exp == Some(0) {
            // Receiver was already evaluated once above; materialize its temp and return identity.
            self.assign_temp_place(MirValueKind::Operand(recv_val), recv_ty, receiver.span);
            let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
            return Some(self.mapping_construct_tagged(1, zero, point_ty, expr.span));
        }
        if const_exp == Some(1) {
            return Some(self.assign_temp(MirValueKind::Operand(recv_val), point_ty, expr.span));
        }

        let (tag_place, payload_place) = self.mapping_point_parts(recv_val, recv_ty, receiver.span);
        let exp_inf = self.convert_space_operand(exp_val, exp_ty.semantic_id(), inf, exp_expr.span)?;
        let exp_inf = self.assign_temp(MirValueKind::Operand(exp_inf), inf, exp_expr.span);

        let int_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, expr.span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, expr.span);
        let pack_base = self.mapping_constant(&SpaceCount::from(MAPPING_POWER_EXP_BASE), inf, expr.span);

        let result_local = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id: result_local,
            name: None,
            ty: point_ty,
            mutable: true,
            span: expr.span,
        });
        let done = self.fresh_block(expr.span);

        let nonneg_block = self.fresh_block(expr.span);
        let neg_trap = self.fresh_block(expr.span);
        let is_neg = self.binary_temp(MirBinOp::Lt, exp_inf.clone(), zero.clone(), bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_neg, then_block: neg_trap, else_block: nonneg_block },
            expr.span,
        );
        self.switch_to(neg_trap);
        self.mapping_power_panic(self.context.diagnostics.potentia_negative_exponent, exp_expr.span);

        self.switch_to(nonneg_block);
        let zero_block = self.fresh_block(expr.span);
        let nonzero_block = self.fresh_block(expr.span);
        let is_zero = self.binary_temp(MirBinOp::Eq, exp_inf.clone(), zero.clone(), bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_zero, then_block: zero_block, else_block: nonzero_block },
            expr.span,
        );
        self.switch_to(zero_block);
        let id_point = self.mapping_construct_tagged(1, zero, point_ty, expr.span);
        self.assign(MirPlace::local(result_local), id_point, point_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(nonzero_block);
        let one_block = self.fresh_block(expr.span);
        let many_block = self.fresh_block(expr.span);
        let is_one = self.binary_temp(MirBinOp::Eq, exp_inf.clone(), one, bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_one, then_block: one_block, else_block: many_block },
            expr.span,
        );
        self.switch_to(one_block);
        let orig_point = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Place(tag_place.clone())),
                MirAggregateItem::Operand(MirOperand::Place(payload_place.clone())),
            ]),
            point_ty,
            expr.span,
        );
        self.assign(MirPlace::local(result_local), orig_point, point_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(many_block);
        let exp_ok_block = self.fresh_block(expr.span);
        let exp_trap_block = self.fresh_block(expr.span);
        let exp_in_budget = self.binary_temp(MirBinOp::Lt, exp_inf.clone(), pack_base.clone(), bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: exp_in_budget,
                then_block: exp_ok_block,
                else_block: exp_trap_block,
            },
            expr.span,
        );
        self.switch_to(exp_trap_block);
        self.mapping_power_panic(self.context.diagnostics.mapping_power_exponent_budget, exp_expr.span);

        self.switch_to(exp_ok_block);
        let tag = MirOperand::Place(tag_place);
        let payload = MirOperand::Place(payload_place);
        let keep_block = self.fresh_block(expr.span);
        let wrap_or_chain = self.fresh_block(expr.span);
        let is_id = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            bool_ty,
            expr.span,
        );
        let is_const = self.binary_temp(
            MirBinOp::Eq,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(2)),
            bool_ty,
            expr.span,
        );
        let is_stationary = self.binary_temp(MirBinOp::Or, is_id, is_const, bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_stationary, then_block: keep_block, else_block: wrap_or_chain },
            expr.span,
        );
        self.switch_to(keep_block);
        let kept = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(tag.clone()),
                MirAggregateItem::Operand(payload.clone()),
            ]),
            point_ty,
            expr.span,
        );
        self.assign(MirPlace::local(result_local), kept, point_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(wrap_or_chain);
        let chain_block = self.fresh_block(expr.span);
        let wrap_block = self.fresh_block(expr.span);
        let already_powered = self.binary_temp(
            MirBinOp::Lt,
            tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            expr.span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: already_powered, then_block: chain_block, else_block: wrap_block },
            expr.span,
        );

        self.switch_to(chain_block);
        let (_, base_payload, old_exp) = self.mapping_unpack_powered(tag.clone(), payload.clone(), inf, expr.span);
        let new_exp = self.binary_temp(MirBinOp::Mul, old_exp, exp_inf.clone(), inf, expr.span);
        let chain_ok = self.fresh_block(expr.span);
        let chain_in_budget = self.binary_temp(MirBinOp::Lt, new_exp.clone(), pack_base.clone(), bool_ty, expr.span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: chain_in_budget, then_block: chain_ok, else_block: exp_trap_block },
            expr.span,
        );
        self.switch_to(chain_ok);
        let chained_high = self.binary_temp(MirBinOp::Mul, base_payload, pack_base.clone(), inf, expr.span);
        let chained_payload = self.binary_temp(MirBinOp::Add, chained_high, new_exp, inf, expr.span);
        let chained = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(tag.clone()),
                MirAggregateItem::Operand(chained_payload),
            ]),
            point_ty,
            expr.span,
        );
        self.assign(MirPlace::local(result_local), chained, point_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(wrap_block);
        let new_tag = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Constant(MirConstant::Int(-1)),
            tag,
            int_ty,
            expr.span,
        );
        let wrapped_high = self.binary_temp(MirBinOp::Mul, payload, pack_base, inf, expr.span);
        let wrapped_payload = self.binary_temp(MirBinOp::Add, wrapped_high, exp_inf, inf, expr.span);
        let wrapped = self.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(new_tag),
                MirAggregateItem::Operand(wrapped_payload),
            ]),
            point_ty,
            expr.span,
        );
        self.assign(MirPlace::local(result_local), wrapped, point_ty, expr.span);
        self.terminate_current(MirTerminatorKind::Goto(done), expr.span);

        self.switch_to(done);
        Some(MirOperand::Place(MirPlace::local(result_local)))
    }

    /// Evaluate a powered mapping point (`tag < 0`) on `key_place`, assigning the output to
    /// `result` and jumping to `done`.
    #[expect(
        clippy::too_many_arguments,
        reason = "shares lowering state with lower_mapping_application_operand"
    )]
    pub(super) fn lower_mapping_power_application(
        &mut self,
        tag: MirOperand,
        payload: MirOperand,
        info: &SpaceMappingOperands,
        inputs: &SpaceCount,
        outputs: &MappingOutputs,
        key_place: &MirPlace,
        key_ty: MirType,
        result: MirLocalId,
        result_ty: MirType,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let (base_tag, base_payload, exp) = self.mapping_unpack_powered(tag, payload, inf, span);

        let indexed = self.fresh_block(span);
        let non_indexed = self.fresh_block(span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: non_indexed },
            span,
        );

        // Indexed ordinal-backed base map: decode key ordinal once, step purely in `inf`,
        // and materialize the final codomain point once after the loop.
        self.switch_to(indexed);
        self.emit_powered_indexed_apply(
            base_payload.clone(),
            exp.clone(),
            info,
            inputs,
            outputs,
            key_place,
            key_ty,
            result,
            result_ty,
            done,
            span,
        )?;

        self.switch_to(non_indexed);
        let id_block = self.fresh_block(span);
        let non_id = self.fresh_block(span);
        let is_id = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_id, then_block: id_block, else_block: non_id },
            span,
        );
        self.switch_to(id_block);
        if let Some(value) = self.mapping_identity(&info.domain, &info.codomain, key_place, result_ty, span) {
            self.assign(MirPlace::local(result), value, result_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(done), span);
        } else {
            self.mapping_trap(span);
        }

        self.switch_to(non_id);
        let const_block = self.fresh_block(span);
        let branch_block = self.fresh_block(span);
        let is_const = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(2)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_const, then_block: const_block, else_block: branch_block },
            span,
        );
        self.switch_to(const_block);
        let const_val = self.mapping_result(&info.codomain, base_payload.clone(), result_ty, span)?;
        self.assign(MirPlace::local(result), const_val, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);

        self.switch_to(branch_block);
        let rem = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: rem, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(rem), exp, inf, span);
        let cur = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: cur, name: None, ty: result_ty, mutable: true, span });
        let Some(init_cur) = self.mapping_identity(&info.domain, &info.codomain, key_place, result_ty, span) else {
            self.mapping_trap(span);
            return Some(());
        };
        self.assign(MirPlace::local(cur), init_cur, result_ty, span);

        let cond = self.fresh_block(span);
        let body = self.fresh_block(span);
        let step = self.fresh_block(span);
        let finish = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(rem)),
            zero.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: finish },
            span,
        );
        self.switch_to(body);
        let mut next = self.fresh_block(span);
        let first_branch = next;
        self.terminate_current(MirTerminatorKind::Goto(first_branch), span);
        if let Ok(Some(spec)) = self.types.resolve_space_ref_domain_readonly(&info.domain) {
            for (axis_index, axis) in spec.axes.iter().enumerate() {
                if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                    continue;
                }
                self.switch_to(next);
                let arm = self.fresh_block(span);
                next = self.fresh_block(span);
                let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
                let matches = self.binary_temp(
                    MirBinOp::Eq,
                    base_tag.clone(),
                    MirOperand::Constant(MirConstant::Int(axis_tag)),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matches, then_block: arm, else_block: next },
                    span,
                );
                self.switch_to(arm);
                let mut field = MirPlace::local(cur);
                field.projections.push(MirProjection::Field(axis.name));
                let yes = self.fresh_block(span);
                let no = self.fresh_block(span);
                let decode = self.fresh_block(span);
                let selected = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: selected, name: None, ty: inf, mutable: true, span });
                let pack = self.mapping_constant(&SpaceCount::from(CLOSURE_PACK_BASE), inf, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                    span,
                );
                self.switch_to(yes);
                let yes_code = self.binary_temp(MirBinOp::Div, base_payload.clone(), pack.clone(), inf, span);
                self.assign(MirPlace::local(selected), yes_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(no);
                let no_code = self.binary_temp(MirBinOp::Mod, base_payload.clone(), pack, inf, span);
                self.assign(MirPlace::local(selected), no_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(decode);
                // An identity leaf is an exact fixed point, so we can exit the loop immediately.
                let is_id_leaf = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(selected)),
                    zero.clone(),
                    bool_ty,
                    span,
                );
                let const_leaf = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_id_leaf, then_block: finish, else_block: const_leaf },
                    span,
                );
                self.switch_to(const_leaf);
                let next_ord = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(selected)),
                    one.clone(),
                    inf,
                    span,
                );
                let next_pt = self.mapping_result(&info.codomain, next_ord, result_ty, span)?;
                self.assign(MirPlace::local(cur), next_pt, result_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(step), span);
            }
        }
        self.switch_to(next);
        self.mapping_trap(span);

        self.switch_to(step);
        let next_rem = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(rem)), one, inf, span);
        self.assign(MirPlace::local(rem), next_rem, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);

        self.switch_to(finish);
        self.assign(
            MirPlace::local(result),
            MirOperand::Place(MirPlace::local(cur)),
            result_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        Some(())
    }

    #[expect(clippy::too_many_arguments, reason = "shared indexed stepping parameters")]
    fn emit_powered_indexed_apply(
        &mut self,
        base_payload: MirOperand,
        exp: MirOperand,
        info: &SpaceMappingOperands,
        inputs: &SpaceCount,
        outputs: &MappingOutputs,
        key_place: &MirPlace,
        key_ty: MirType,
        result: MirLocalId,
        result_ty: MirType,
        done: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let mut scratch = self.types.clone();
        let key_mapping = match mapping_operands(&info.domain, &mut scratch) {
            Ok(value) => value.is_some(),
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(span, "mapping key requires resolved operands"));
                return None;
            }
        };
        let key_ord = if key_mapping {
            self.lower_mapping_ordinal_operand(MirOperand::Place(key_place.clone()), key_ty, span)?
        } else {
            let spec = match self.types.resolve_space_ref_domain_readonly(&info.domain) {
                Ok(Some(spec)) => spec,
                _ => {
                    self.errors
                        .push(MirError::not_yet(span, "mapping key requires a resolved space domain"));
                    return None;
                }
            };
            self.lower_space_member_ordinal_operand(&spec, MirOperand::Place(key_place.clone()), key_ty, span)?
        };
        if inputs == &SpaceCount::ZERO || matches!(outputs, MappingOutputs::Exact(n) if n == &SpaceCount::ZERO) {
            self.errors
                .push(MirError::not_yet(span, "application of empty mapping domain"));
            return None;
        }
        if matches!(outputs, MappingOutputs::AtLeastSmallBound) {
            self.mapping_check_small_ordinal(base_payload.clone(), span)?;
        }
        let cur_ord = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: cur_ord, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(cur_ord), key_ord, inf, span);
        let rem = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: rem, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(rem), exp, inf, span);

        let cond = self.fresh_block(span);
        let body = self.fresh_block(span);
        let advance = self.fresh_block(span);
        let finish = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);
        self.switch_to(cond);
        let more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(rem)),
            zero.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: body, else_block: finish },
            span,
        );
        self.switch_to(body);
        let next_ord = match outputs {
            MappingOutputs::Exact(out_count) if out_count == &SpaceCount::ONE => zero,
            MappingOutputs::Exact(out_count) => self.mapping_digit(
                base_payload,
                MirOperand::Place(MirPlace::local(cur_ord)),
                inputs,
                out_count,
                span,
            )?,
            MappingOutputs::AtLeastSmallBound => {
                self.mapping_small_digit(base_payload, MirOperand::Place(MirPlace::local(cur_ord)), inputs, span)?
            }
        };
        let next_ord = self.assign_temp(MirValueKind::Operand(next_ord), inf, span);
        let unchanged = self.binary_temp(
            MirBinOp::Eq,
            next_ord.clone(),
            MirOperand::Place(MirPlace::local(cur_ord)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: unchanged, then_block: finish, else_block: advance },
            span,
        );
        self.switch_to(advance);
        self.assign(MirPlace::local(cur_ord), next_ord, inf, span);
        let next_rem = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(rem)), one, inf, span);
        self.assign(MirPlace::local(rem), next_rem, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(cond), span);

        self.switch_to(finish);
        let out = self.mapping_result(&info.codomain, MirOperand::Place(MirPlace::local(cur_ord)), result_ty, span)?;
        self.assign(MirPlace::local(result), out, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        Some(())
    }

    /// Compute one output digit for a powered mapping point (`tag < 0`) during bounded
    /// ordinal inversion (`.ordinal()`) or inverse-image traversal (`.right_fiber()` /
    /// `.fibra_dextra()`), assigning `digit` and jumping to `step`.
    #[expect(clippy::too_many_arguments, reason = "shares state with mapping_inverse_closure")]
    pub(super) fn lower_mapping_power_inverse_digit(
        &mut self,
        tag: MirOperand,
        payload: MirOperand,
        info: &SpaceMappingOperands,
        spec: Option<&radix_types::SpaceDomainSpec>,
        point_ty: MirType,
        inputs: &SpaceCount,
        outputs: &MappingOutputs,
        key: &MirPlace,
        index: MirLocalId,
        digit: MirLocalId,
        step: MirBlockId,
        span: Span,
    ) -> Option<()> {
        let inf = self.mapping_inf()?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let zero = self.mapping_constant(&SpaceCount::ZERO, inf, span);
        let one = self.mapping_constant(&SpaceCount::ONE, inf, span);
        let (base_tag, base_payload, exp) = self.mapping_unpack_powered(tag, payload, inf, span);

        let cur_idx = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: cur_idx, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(cur_idx), MirOperand::Place(MirPlace::local(index)), inf, span);
        let rem = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: rem, name: None, ty: inf, mutable: true, span });
        self.assign(MirPlace::local(rem), exp, inf, span);

        let indexed = self.fresh_block(span);
        let non_indexed = self.fresh_block(span);
        let done_digit = self.fresh_block(span);
        let is_indexed = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(0)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_indexed, then_block: indexed, else_block: non_indexed },
            span,
        );

        self.switch_to(indexed);
        if matches!(outputs, MappingOutputs::AtLeastSmallBound) {
            self.mapping_check_small_ordinal(base_payload.clone(), span)?;
        }
        let idx_cond = self.fresh_block(span);
        let idx_body = self.fresh_block(span);
        let idx_adv = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(idx_cond), span);
        self.switch_to(idx_cond);
        let more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(rem)),
            zero.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: idx_body, else_block: done_digit },
            span,
        );
        self.switch_to(idx_body);
        let next_ord = match outputs {
            MappingOutputs::Exact(out_count) if out_count == &SpaceCount::ONE => zero.clone(),
            MappingOutputs::Exact(out_count) => self.mapping_digit(
                base_payload.clone(),
                MirOperand::Place(MirPlace::local(cur_idx)),
                inputs,
                out_count,
                span,
            )?,
            MappingOutputs::AtLeastSmallBound => self.mapping_small_digit(
                base_payload.clone(),
                MirOperand::Place(MirPlace::local(cur_idx)),
                inputs,
                span,
            )?,
        };
        let next_ord = self.assign_temp(MirValueKind::Operand(next_ord), inf, span);
        let unchanged = self.binary_temp(
            MirBinOp::Eq,
            next_ord.clone(),
            MirOperand::Place(MirPlace::local(cur_idx)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: unchanged, then_block: done_digit, else_block: idx_adv },
            span,
        );
        self.switch_to(idx_adv);
        self.assign(MirPlace::local(cur_idx), next_ord, inf, span);
        let next_rem = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(rem)), one.clone(), inf, span);
        self.assign(MirPlace::local(rem), next_rem, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(idx_cond), span);

        self.switch_to(non_indexed);
        let id_block = self.fresh_block(span);
        let non_id = self.fresh_block(span);
        let is_id = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_id, then_block: id_block, else_block: non_id },
            span,
        );
        self.switch_to(id_block);
        if let Some(value) = self.mapping_inverse_identity_digit(info, key, index, span) {
            self.assign(MirPlace::local(digit), value, inf, span);
            self.terminate_current(MirTerminatorKind::Goto(step), span);
        } else {
            self.mapping_inverse_refusal(span);
        }

        self.switch_to(non_id);
        let const_block = self.fresh_block(span);
        let branch_block = self.fresh_block(span);
        let is_const = self.binary_temp(
            MirBinOp::Eq,
            base_tag.clone(),
            MirOperand::Constant(MirConstant::Int(2)),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_const, then_block: const_block, else_block: branch_block },
            span,
        );
        self.switch_to(const_block);
        self.assign(MirPlace::local(digit), base_payload.clone(), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(step), span);

        self.switch_to(branch_block);
        let cur_pt = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: cur_pt, name: None, ty: point_ty, mutable: true, span });
        self.assign(MirPlace::local(cur_pt), MirOperand::Place(key.clone()), point_ty, span);
        let br_cond = self.fresh_block(span);
        let br_body = self.fresh_block(span);
        let br_step = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(br_cond), span);
        self.switch_to(br_cond);
        let more = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(rem)),
            zero.clone(),
            bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: br_body, else_block: done_digit },
            span,
        );
        self.switch_to(br_body);
        let mut next = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(next), span);
        if let Some(spec) = spec {
            for (axis_index, axis) in spec.axes.iter().enumerate() {
                if !matches!(self.types.get(axis.ty), Type::Primitive(Primitive::Bool)) {
                    continue;
                }
                self.switch_to(next);
                let arm = self.fresh_block(span);
                next = self.fresh_block(span);
                let axis_tag = i64::try_from(axis_index).ok()?.checked_add(3)?;
                let matches = self.binary_temp(
                    MirBinOp::Eq,
                    base_tag.clone(),
                    MirOperand::Constant(MirConstant::Int(axis_tag)),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: matches, then_block: arm, else_block: next },
                    span,
                );
                self.switch_to(arm);
                let mut field = MirPlace::local(cur_pt);
                field.projections.push(MirProjection::Field(axis.name));
                let yes = self.fresh_block(span);
                let no = self.fresh_block(span);
                let decode = self.fresh_block(span);
                let selected = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: selected, name: None, ty: inf, mutable: true, span });
                let pack = self.mapping_constant(&SpaceCount::from(CLOSURE_PACK_BASE), inf, span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: MirOperand::Place(field), then_block: yes, else_block: no },
                    span,
                );
                self.switch_to(yes);
                let yes_code = self.binary_temp(MirBinOp::Div, base_payload.clone(), pack.clone(), inf, span);
                self.assign(MirPlace::local(selected), yes_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(no);
                let no_code = self.binary_temp(MirBinOp::Mod, base_payload.clone(), pack, inf, span);
                self.assign(MirPlace::local(selected), no_code, inf, span);
                self.terminate_current(MirTerminatorKind::Goto(decode), span);
                self.switch_to(decode);
                let is_id_leaf = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(selected)),
                    zero.clone(),
                    bool_ty,
                    span,
                );
                let const_leaf = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_id_leaf, then_block: done_digit, else_block: const_leaf },
                    span,
                );
                self.switch_to(const_leaf);
                let next_ord = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(selected)),
                    one.clone(),
                    inf,
                    span,
                );
                let next_ord = self.assign_temp(MirValueKind::Operand(next_ord), inf, span);
                let next_pt = self.lower_space_lookup_operand(spec, next_ord.clone(), inf, point_ty, span)?;
                self.assign(MirPlace::local(cur_idx), next_ord, inf, span);
                self.assign(MirPlace::local(cur_pt), next_pt, point_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(br_step), span);
            }
        }
        self.switch_to(next);
        self.mapping_trap(span);

        self.switch_to(br_step);
        let next_rem = self.binary_temp(MirBinOp::Sub, MirOperand::Place(MirPlace::local(rem)), one, inf, span);
        self.assign(MirPlace::local(rem), next_rem, inf, span);
        self.terminate_current(MirTerminatorKind::Goto(br_cond), span);

        self.switch_to(done_digit);
        self.assign(MirPlace::local(digit), MirOperand::Place(MirPlace::local(cur_idx)), inf, span);
        self.terminate_current(MirTerminatorKind::Goto(step), span);
        Some(())
    }
}

#[cfg(test)]
#[path = "space_mapping_power_test.rs"]
mod tests;
