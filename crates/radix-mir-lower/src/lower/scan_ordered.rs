//! Serial realization of the two-level scan. The current block, the preceding
//! blocks of its group, and the completed groups have separate accumulators.
use super::{FunctionBuilder, MirBinOp, MirConstant, MirOperand, MirPlace, MirTerminatorKind, MirType, Span};
use radix_hir::HirReductionOp;
use radix_mir::{
    MirTempId,
    abi::kernel_vocabulary::{SCAN_BLOCK_ELEMENTS, SCAN_GROUP_BLOCKS},
};
use radix_types::Primitive;

pub(super) struct ScanCarries {
    op: MirBinOp,
    identity: MirOperand,
    ty: MirType,
    integer: MirType,
    offset: MirTempId,
    block: MirTempId,
    within_group: MirTempId,
    before_group: MirTempId,
}

impl ScanCarries {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        op: HirReductionOp,
        identity: MirConstant,
        ty: MirType,
        integer: MirType,
        span: Span,
    ) -> Self {
        let identity = MirOperand::Constant(identity);
        let mut initialized = |ty, value| {
            let temp = builder.push_temp(ty, span);
            builder.assign(MirPlace::temp(temp), value, ty, span);
            temp
        };
        Self {
            op: if op == HirReductionOp::Sum {
                MirBinOp::Add
            } else {
                MirBinOp::Mul
            },
            ty,
            integer,
            offset: initialized(integer, int(0)),
            block: initialized(integer, int(0)),
            within_group: initialized(ty, identity.clone()),
            before_group: initialized(ty, identity.clone()),
            identity,
        }
    }

    pub(super) fn apply(&self, builder: &mut FunctionBuilder<'_>, prefix: MirOperand, span: Span) -> MirOperand {
        let carry = builder.binary_temp(
            self.op,
            MirOperand::Temp(self.before_group),
            MirOperand::Temp(self.within_group),
            self.ty,
            span,
        );
        // On an empty side the KIR schedule forwards the other side rather than
        // injecting an extra operation.
        let carry = self.first_side(builder, carry, span);
        builder.binary_temp(self.op, carry, prefix, self.ty, span)
    }

    fn first_side(&self, builder: &mut FunctionBuilder<'_>, combined: MirOperand, span: Span) -> MirOperand {
        // Carry expressions never evaluate the term again. Only the chosen
        // value is saved; forwarding preserves the exact bits of a carry.
        let result = builder.push_temp(self.ty, span);
        let first_group = builder.fresh_block(span);
        let later = builder.fresh_block(span);
        let first_block = builder.fresh_block(span);
        let both = builder.fresh_block(span);
        let join = builder.fresh_block(span);
        let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
        let within = builder.binary_temp(
            MirBinOp::Mod,
            MirOperand::Temp(self.block),
            int(SCAN_GROUP_BLOCKS as i64),
            self.integer,
            span,
        );
        let first = builder.binary_temp(MirBinOp::Eq, within, int(0), boolean, span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: first, then_block: first_block, else_block: later },
            span,
        );
        builder.switch_to(later);
        let first = builder.binary_temp(
            MirBinOp::Lt,
            MirOperand::Temp(self.block),
            int(SCAN_GROUP_BLOCKS as i64),
            boolean,
            span,
        );
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: first, then_block: first_group, else_block: both },
            span,
        );
        for (block, value) in [
            (first_block, MirOperand::Temp(self.before_group)),
            (first_group, MirOperand::Temp(self.within_group)),
            (both, combined),
        ] {
            builder.switch_to(block);
            builder.assign(MirPlace::temp(result), value, self.ty, span);
            builder.terminate_current(MirTerminatorKind::Goto(join), span);
        }
        builder.switch_to(join);
        MirOperand::Temp(result)
    }

    pub(super) fn advance(&self, builder: &mut FunctionBuilder<'_>, accumulator: MirTempId, span: Span) {
        let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
        // Track traversal ordinal independently of the output coordinate.
        let next = builder.binary_temp(MirBinOp::Add, MirOperand::Temp(self.offset), int(1), self.integer, span);
        builder.assign(MirPlace::temp(self.offset), next.clone(), self.integer, span);
        let within_block =
            builder.binary_temp(MirBinOp::Mod, next, int(SCAN_BLOCK_ELEMENTS as i64), self.integer, span);
        let boundary = builder.binary_temp(MirBinOp::Eq, within_block, int(0), boolean, span);
        let finish_block = builder.fresh_block(span);
        let finish_group = builder.fresh_block(span);
        let join = builder.fresh_block(span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: boundary, then_block: finish_block, else_block: join },
            span,
        );
        builder.switch_to(finish_block);
        let total = builder.binary_temp(
            self.op,
            MirOperand::Temp(self.within_group),
            MirOperand::Temp(accumulator),
            self.ty,
            span,
        );
        builder.assign(MirPlace::temp(self.within_group), total, self.ty, span);
        builder.assign(MirPlace::temp(accumulator), self.identity.clone(), self.ty, span);
        let block = builder.binary_temp(MirBinOp::Add, MirOperand::Temp(self.block), int(1), self.integer, span);
        builder.assign(MirPlace::temp(self.block), block.clone(), self.integer, span);
        let within_group = builder.binary_temp(MirBinOp::Mod, block, int(SCAN_GROUP_BLOCKS as i64), self.integer, span);
        let boundary = builder.binary_temp(MirBinOp::Eq, within_group, int(0), boolean, span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: boundary, then_block: finish_group, else_block: join },
            span,
        );
        builder.switch_to(finish_group);
        let total = builder.binary_temp(
            self.op,
            MirOperand::Temp(self.before_group),
            MirOperand::Temp(self.within_group),
            self.ty,
            span,
        );
        builder.assign(MirPlace::temp(self.before_group), total, self.ty, span);
        builder.assign(MirPlace::temp(self.within_group), self.identity.clone(), self.ty, span);
        builder.terminate_current(MirTerminatorKind::Goto(join), span);
        builder.switch_to(join);
    }
}

fn int(n: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(n))
}
