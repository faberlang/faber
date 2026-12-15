//! Exact entry-time cardinality checks for aligned range cursors.

use super::range_loop::RangeAdmission;
use super::{
    FunctionBuilder, HirRangeKind, MirBinOp, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirIntrinsic,
    MirLocalDecl, MirLocalId, MirOperand, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminatorKind,
    MirType, Primitive, RangeGuardParts, Span,
};

impl FunctionBuilder<'_> {
    // An unconditional break or return leaves the reserved increment block
    // without a predecessor. The false edge is structural only and never runs.
    pub(super) fn finish_lockstep_body_gate(
        &mut self,
        gate: MirBlockId,
        body: MirBlockId,
        increment: MirBlockId,
        span: Span,
    ) {
        let increment_used = self.blocks.iter().any(|block| {
            block
                .terminator
                .as_ref()
                .is_some_and(|term| radix_mir::visit::terminator_successors(&term.kind).contains(&increment))
        });
        self.switch_to(gate);
        self.terminate_current(
            if increment_used {
                MirTerminatorKind::Goto(body)
            } else {
                MirTerminatorKind::Branch {
                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                    then_block: body,
                    else_block: increment,
                }
            },
            span,
        );
    }

    fn preflight_local(&mut self, ty: MirType, span: Span) -> MirLocalId {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty, mutable: true, span });
        id
    }

    // Map signed values monotonically into [0, 2^64-1]. The signed subtraction
    // is only executed for negative values, where it is representable.
    fn range_order_key(
        &mut self,
        value: MirLocalId,
        signed: MirType,
        unsigned: MirType,
        boolean: MirType,
        span: Span,
    ) -> MirOperand {
        let result = self.preflight_local(unsigned, span);
        let negative = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        let neg = self.fresh_block(span);
        let pos = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: negative, then_block: neg, else_block: pos },
            span,
        );
        self.switch_to(neg);
        let shifted = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(MirConstant::Int(i64::MIN)),
            signed,
            span,
        );
        let shifted = self.range_nonnegative_to_unsigned(shifted, signed, unsigned, span);
        self.assign(MirPlace::local(result), shifted, unsigned, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(pos);
        let shifted =
            self.range_nonnegative_to_unsigned(MirOperand::Place(MirPlace::local(value)), signed, unsigned, span);
        let shifted = self.binary_temp(
            MirBinOp::Add,
            shifted,
            MirOperand::Constant(MirConstant::UInt(1u64 << 63)),
            unsigned,
            span,
        );
        self.assign(MirPlace::local(result), shifted, unsigned, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        MirOperand::Place(MirPlace::local(result))
    }

    fn range_nonnegative_to_unsigned(
        &mut self,
        value: MirOperand,
        signed: MirType,
        unsigned: MirType,
        span: Span,
    ) -> MirOperand {
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Cast,
                source_ty: signed,
                target_ty: unsigned,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            unsigned,
            span,
        )
    }

    // A cardinality is represented by (nonempty, count - 1). This represents
    // the inclusive full-carrier count 2^64 without overflowing or equating it
    // with the empty walk. Empty axes use (false, 0). A nonempty inclusive
    // range has count - 1 = distance / magnitude; an exclusive one has
    // count - 1 = (distance - 1) / magnitude. Admission proves distance > 0
    // for the exclusive case, and step validation proves magnitude > 0.
    fn range_cardinality(
        &mut self,
        index: MirLocalId,
        bound: MirLocalId,
        stride: MirLocalId,
        kind: HirRangeKind,
        ascending: bool,
        span: Span,
    ) -> (MirOperand, MirOperand) {
        let signed = MirType::semantic(self.types.primitive(Primitive::Int));
        let unsigned = MirType::semantic(self.types.primitive(Primitive::Unsigned));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let nonempty = self.preflight_local(boolean, span);
        let quotient = self.preflight_local(unsigned, span);
        self.assign(
            MirPlace::local(nonempty),
            MirOperand::Constant(MirConstant::Bool(false)),
            boolean,
            span,
        );
        self.assign(
            MirPlace::local(quotient),
            MirOperand::Constant(MirConstant::UInt(0)),
            unsigned,
            span,
        );
        let check = self.fresh_block(span);
        let present = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(check), span);
        self.lower_range_admission(
            RangeAdmission { cond_id: check, index, bound, step: stride, kind, ascending, body: present, exit: done },
            boolean,
            span,
        );
        self.switch_to(present);
        self.assign(
            MirPlace::local(nonempty),
            MirOperand::Constant(MirConstant::Bool(true)),
            boolean,
            span,
        );
        let low = self.preflight_local(signed, span);
        let high = self.preflight_local(signed, span);
        let magnitude = self.preflight_local(signed, span);
        let positive = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(stride)),
            MirOperand::Constant(MirConstant::Int(0)),
            boolean,
            span,
        );
        let up = self.fresh_block(span);
        let down = self.fresh_block(span);
        let oriented = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: positive, then_block: up, else_block: down },
            span,
        );
        self.switch_to(up);
        self.assign(MirPlace::local(low), MirOperand::Place(MirPlace::local(index)), signed, span);
        self.assign(MirPlace::local(high), MirOperand::Place(MirPlace::local(bound)), signed, span);
        self.assign(
            MirPlace::local(magnitude),
            MirOperand::Place(MirPlace::local(stride)),
            signed,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(oriented), span);
        self.switch_to(down);
        self.assign(MirPlace::local(low), MirOperand::Place(MirPlace::local(bound)), signed, span);
        self.assign(MirPlace::local(high), MirOperand::Place(MirPlace::local(index)), signed, span);
        let abs = self.binary_temp(
            MirBinOp::Sub,
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Place(MirPlace::local(stride)),
            signed,
            span,
        );
        self.assign(MirPlace::local(magnitude), abs, signed, span);
        self.terminate_current(MirTerminatorKind::Goto(oriented), span);
        self.switch_to(oriented);
        let low = self.range_order_key(low, signed, unsigned, boolean, span);
        let high = self.range_order_key(high, signed, unsigned, boolean, span);
        let mut distance = self.binary_temp(MirBinOp::Sub, high, low, unsigned, span);
        if matches!(kind, HirRangeKind::Exclusive) {
            distance = self.binary_temp(
                MirBinOp::Sub,
                distance,
                MirOperand::Constant(MirConstant::UInt(1)),
                unsigned,
                span,
            );
        }
        let magnitude =
            self.range_nonnegative_to_unsigned(MirOperand::Place(MirPlace::local(magnitude)), signed, unsigned, span);
        let count_minus_one = self.binary_temp(MirBinOp::Div, distance, magnitude, unsigned, span);
        self.assign(MirPlace::local(quotient), count_minus_one, unsigned, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        (
            MirOperand::Place(MirPlace::local(nonempty)),
            MirOperand::Place(MirPlace::local(quotient)),
        )
    }

    pub(super) fn preflight_dynamic_range_lengths(
        &mut self,
        axes: &[(MirLocalId, MirLocalId, MirLocalId, HirRangeKind, bool, Option<RangeGuardParts>)],
        span: Span,
    ) {
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut first: Option<(MirOperand, MirOperand)> = None;
        for (index, bound, stride, kind, ascending, _) in axes {
            let (nonempty, count) = self.range_cardinality(*index, *bound, *stride, *kind, *ascending, span);
            if let Some((first_nonempty, first_count)) = &first {
                let same_empty =
                    self.binary_temp(MirBinOp::Eq, first_nonempty.clone(), nonempty.clone(), boolean, span);
                let same_count = self.binary_temp(MirBinOp::Eq, first_count.clone(), count.clone(), boolean, span);
                let equal = self.binary_temp(MirBinOp::And, same_empty, same_count, boolean, span);
                let ok = self.fresh_block(span);
                let mismatch = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: equal, then_block: ok, else_block: mismatch },
                    span,
                );
                self.switch_to(mismatch);
                let message =
                    MirOperand::Constant(MirConstant::String(self.context.diagnostics.lockstep_length_mismatch));
                let never = MirType::semantic(self.types.primitive(Primitive::Never));
                self.append_stmt(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: never },
                    },
                    span,
                });
                self.terminate_current(MirTerminatorKind::Unreachable, span);
                self.switch_to(ok);
            } else {
                first = Some((nonempty, count));
            }
        }
    }
}
