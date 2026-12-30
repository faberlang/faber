//! Exact entry-time extent keys for signed integer range locksteps.

use super::*;

impl FunctionBuilder<'_> {
    /// Trap before iteration if any source has a different exact extent.
    pub(super) fn guard_lockstep_extent_keys(&mut self, keys: &[(MirLocalId, MirLocalId)], span: Span) {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        for key in &keys[1..] {
            let q = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(keys[0].0)),
                MirOperand::Place(MirPlace::local(key.0)),
                boolean,
                span,
            );
            let bit = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(keys[0].1)),
                MirOperand::Place(MirPlace::local(key.1)),
                boolean,
                span,
            );
            let equal = self.binary_temp(MirBinOp::And, q, bit, boolean, span);
            let ok = self.fresh_block(span);
            let mismatch = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: equal, then_block: ok, else_block: mismatch },
                span,
            );
            self.switch_to(mismatch);
            let numquam = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            self.context.diagnostics.lockstep_length_mismatch,
                        ))],
                        return_ty: numquam,
                    },
                },
                span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, span);
            self.switch_to(ok);
        }
    }

    /// Return a key for the count: -1 means empty; otherwise `(q, r)` is
    /// `count - 1 = 2*q + r`. This represents the inclusive full i64 carrier
    /// (2^64 members) without needing an integer wider than the carrier.
    pub(super) fn lockstep_extent_key(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        kind: HirRangeKind,
        ascending_only: bool,
        span: Span,
    ) -> (MirLocalId, MirLocalId) {
        let number = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let local = |this: &mut Self| {
            let id = this.next_local_id();
            this.storage
                .locals
                .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span });
            id
        };
        let low = local(self);
        let high = local(self);
        let magnitude = local(self);
        let quotient = local(self);
        let bit = local(self);
        let place = |id| MirOperand::Place(MirPlace::local(id));
        let integer = |n| MirOperand::Constant(MirConstant::Int(n));
        self.assign(MirPlace::local(quotient), integer(-1), number, span);
        self.assign(MirPlace::local(bit), integer(0), number, span);

        let up = self.fresh_block(span);
        let ordered = self.fresh_block(span);
        let done = self.fresh_block(span);
        if ascending_only {
            self.terminate_current(MirTerminatorKind::Goto(up), span);
        } else {
            let down = self.fresh_block(span);
            let positive = self.binary_temp(MirBinOp::Gt, place(step), integer(0), boolean, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: positive, then_block: up, else_block: down },
                span,
            );
            self.switch_to(down);
            self.assign(MirPlace::local(low), place(end), number, span);
            self.assign(MirPlace::local(high), place(start), number, span);
            let abs = self.binary_temp(MirBinOp::Sub, integer(0), place(step), number, span);
            self.assign(MirPlace::local(magnitude), abs, number, span);
            self.terminate_current(MirTerminatorKind::Goto(ordered), span);
        }
        self.switch_to(up);
        self.assign(MirPlace::local(low), place(start), number, span);
        self.assign(MirPlace::local(high), place(end), number, span);
        self.assign(MirPlace::local(magnitude), place(step), number, span);
        self.terminate_current(MirTerminatorKind::Goto(ordered), span);
        self.switch_to(ordered);
        let nonempty_op = match kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let nonempty = self.binary_temp(nonempty_op, place(low), place(high), boolean, span);
        let calculate = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonempty, then_block: calculate, else_block: done },
            span,
        );
        self.switch_to(calculate);
        if matches!(kind, HirRangeKind::Exclusive) {
            // Only the distance matters: reduce it by one for a half-open range.
            let adjusted = self.binary_temp(MirBinOp::Sub, place(high), integer(1), number, span);
            self.assign(MirPlace::local(high), adjusted, number, span);
        }
        // distance = 2*half + parity. Each half endpoint and their difference
        // fits i64, even when the original unsigned distance is u64::MAX.
        // Subtract the low bit before dividing: signed division truncates toward
        // zero, whereas the decomposition requires floor division for negatives.
        let high_bit = self.binary_temp(MirBinOp::BitAnd, place(high), integer(1), number, span);
        let low_bit = self.binary_temp(MirBinOp::BitAnd, place(low), integer(1), number, span);
        let high_even = self.binary_temp(MirBinOp::Sub, place(high), high_bit.clone(), number, span);
        let low_even = self.binary_temp(MirBinOp::Sub, place(low), low_bit.clone(), number, span);
        let high_half = self.binary_temp(MirBinOp::Div, high_even, integer(2), number, span);
        let low_half = self.binary_temp(MirBinOp::Div, low_even, integer(2), number, span);
        let half = self.binary_temp(MirBinOp::Sub, high_half, low_half, number, span);
        let parity = self.binary_temp(MirBinOp::BitXor, high_bit.clone(), low_bit.clone(), number, span);
        let borrow = self.binary_temp(MirBinOp::Lt, high_bit, low_bit, boolean, span);
        let borrow_block = self.fresh_block(span);
        let no_borrow = self.fresh_block(span);
        let halves_ready = self.fresh_block(span);
        let half_local = local(self);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: borrow, then_block: borrow_block, else_block: no_borrow },
            span,
        );
        self.switch_to(borrow_block);
        let adjusted = self.binary_temp(MirBinOp::Sub, half.clone(), integer(1), number, span);
        self.assign(MirPlace::local(half_local), adjusted, number, span);
        self.terminate_current(MirTerminatorKind::Goto(halves_ready), span);
        self.switch_to(no_borrow);
        self.assign(MirPlace::local(half_local), half, number, span);
        self.terminate_current(MirTerminatorKind::Goto(halves_ready), span);
        self.switch_to(halves_ready);
        let q = self.binary_temp(MirBinOp::Div, place(half_local), place(magnitude), number, span);
        let rem = self.binary_temp(MirBinOp::Mod, place(half_local), place(magnitude), number, span);
        // (2*rem + parity >= magnitude), without doubling rem.
        let remaining = self.binary_temp(MirBinOp::Sub, place(magnitude), rem.clone(), number, span);
        let rem_plus_parity = self.binary_temp(MirBinOp::Add, rem, parity, number, span);
        let extra = self.binary_temp(MirBinOp::GtEq, rem_plus_parity, remaining, boolean, span);
        self.assign(MirPlace::local(quotient), q, number, span);
        let set_bit = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: extra, then_block: set_bit, else_block: done },
            span,
        );
        self.switch_to(set_bit);
        self.assign(MirPlace::local(bit), integer(1), number, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        (quotient, bit)
    }

    /// Exact entry-time extent key `(q, r)` for an ascending walk whose positive
    /// `step` remains in its wider carrier `step_ty`.
    pub(super) fn wide_lockstep_extent_key(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        step: MirLocalId,
        step_ty: MirType,
        kind: HirRangeKind,
        span: Span,
    ) -> (MirLocalId, MirLocalId) {
        let number = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let local = |this: &mut Self| {
            let id = this.next_local_id();
            this.storage
                .locals
                .push(MirLocalDecl { id, name: None, ty: number, mutable: true, span });
            id
        };
        let quotient = local(self);
        let bit = local(self);
        self.assign(
            MirPlace::local(quotient),
            MirOperand::Constant(MirConstant::Int(-1)),
            number,
            span,
        );
        self.assign(MirPlace::local(bit), MirOperand::Constant(MirConstant::Int(0)), number, span);

        let bias_max = self.wide_unsigned_over_signed_max(step_ty, number);
        let (start_wide, end_wide) = self.widen_range_pair(start, end, number, step_ty, bias_max, boolean, span);
        let nonempty_op = match kind {
            HirRangeKind::Exclusive => MirBinOp::Lt,
            HirRangeKind::Inclusive => MirBinOp::LtEq,
        };
        let nonempty = self.binary_temp(nonempty_op, start_wide.clone(), end_wide.clone(), boolean, span);
        let calculate = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: nonempty, then_block: calculate, else_block: done },
            span,
        );
        self.switch_to(calculate);
        let raw_dist = self.binary_temp(MirBinOp::Sub, end_wide, start_wide, step_ty, span);
        let dist = match kind {
            HirRangeKind::Exclusive => {
                let one_wide = self.convert_operand_to(
                    MirOperand::Constant(MirConstant::Int(1)),
                    number,
                    step_ty.semantic_id(),
                    span,
                );
                self.binary_temp(MirBinOp::Sub, raw_dist, one_wide, step_ty, span)
            }
            HirRangeKind::Inclusive => raw_dist,
        };
        let count_minus_one =
            self.binary_temp(MirBinOp::Div, dist, MirOperand::Place(MirPlace::local(step)), step_ty, span);
        let two_wide =
            self.convert_operand_to(MirOperand::Constant(MirConstant::Int(2)), number, step_ty.semantic_id(), span);
        let q_wide = self.binary_temp(MirBinOp::Div, count_minus_one.clone(), two_wide.clone(), step_ty, span);
        let r_wide = self.binary_temp(MirBinOp::Mod, count_minus_one, two_wide, step_ty, span);
        let q = self.convert_operand_to(q_wide, step_ty, number.semantic_id(), span);
        let r = self.convert_operand_to(r_wide, step_ty, number.semantic_id(), span);
        self.assign(MirPlace::local(quotient), q, number, span);
        self.assign(MirPlace::local(bit), r, number, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        (quotient, bit)
    }
}
