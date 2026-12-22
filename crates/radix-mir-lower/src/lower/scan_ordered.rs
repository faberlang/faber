//! Serial realization of the two-level scan. The current block, the preceding
//! blocks of its group, and the completed groups have separate accumulators.
use super::{
    FunctionBuilder, MirAggregateFields, MirAggregateKind, MirBinOp, MirCollectionOp, MirConstant, MirIntrinsic,
    MirOperand, MirPlace, MirTerminatorKind, MirType, Span, Type, TypeId,
};
use radix_hir::HirReductionOp;
use radix_mir::{
    MirTempId,
    abi::kernel_vocabulary::{SCAN_BLOCK_ELEMENTS, SCAN_GROUP_BLOCKS, SCAN_SUMMARY_SLOTS},
};
use radix_types::Primitive;

pub(super) struct ScanCarries {
    combine: ScanCombine,
    two_level: bool,
    integer: MirType,
    offset: MirTempId,
    block: MirTempId,
    within_group: MirTempId,
    before_group: MirTempId,
}

impl ScanCarries {
    pub(super) fn new(builder: &mut FunctionBuilder<'_>, combine: ScanCombine, integer: MirType, span: Span) -> Self {
        let identity = combine.identity();
        let ty = combine.ty;
        let mut initialized = |ty, value| {
            let temp = builder.push_temp(ty, span);
            builder.assign(MirPlace::temp(temp), value, ty, span);
            temp
        };
        Self {
            two_level: matches!(
                combine.op,
                HirReductionOp::Sum | HirReductionOp::Product | HirReductionOp::Count
            ),
            combine,
            integer,
            offset: initialized(integer, int(0)),
            block: initialized(integer, int(0)),
            within_group: initialized(ty, identity.clone()),
            before_group: initialized(ty, identity.clone()),
        }
    }

    pub(super) fn apply(&self, builder: &mut FunctionBuilder<'_>, prefix: MirOperand, span: Span) -> MirOperand {
        let within = MirOperand::Temp(self.within_group);
        let carry = if self.two_level {
            let combined = self
                .combine
                .apply(builder, MirOperand::Temp(self.before_group), within, span);
            // Forward the nonempty side without injecting an extra operation.
            self.first_side(builder, combined, span)
        } else {
            within
        };
        self.combine.apply(builder, carry, prefix, span)
    }

    fn first_side(&self, builder: &mut FunctionBuilder<'_>, combined: MirOperand, span: Span) -> MirOperand {
        // Carry expressions never evaluate the term again. Only the chosen
        // value is saved; forwarding preserves the exact bits of a carry.
        let result = builder.push_temp(self.combine.ty, span);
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
            builder.assign(MirPlace::temp(result), value, self.combine.ty, span);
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
        let join = builder.fresh_block(span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: boundary, then_block: finish_block, else_block: join },
            span,
        );
        builder.switch_to(finish_block);
        let total = self.combine.apply(
            builder,
            MirOperand::Temp(self.within_group),
            MirOperand::Temp(accumulator),
            span,
        );
        builder.assign(MirPlace::temp(self.within_group), total, self.combine.ty, span);
        builder.assign(MirPlace::temp(accumulator), self.combine.identity(), self.combine.ty, span);
        if !self.two_level {
            builder.terminate_current(MirTerminatorKind::Goto(join), span);
            builder.switch_to(join);
            return;
        }
        let block = builder.binary_temp(MirBinOp::Add, MirOperand::Temp(self.block), int(1), self.integer, span);
        builder.assign(MirPlace::temp(self.block), block.clone(), self.integer, span);
        let within_group = builder.binary_temp(MirBinOp::Mod, block, int(SCAN_GROUP_BLOCKS as i64), self.integer, span);
        let boundary = builder.binary_temp(MirBinOp::Eq, within_group, int(0), boolean, span);
        let finish_group = builder.fresh_block(span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: boundary, then_block: finish_group, else_block: join },
            span,
        );
        builder.switch_to(finish_group);
        let total = self.combine.apply(
            builder,
            MirOperand::Temp(self.before_group),
            MirOperand::Temp(self.within_group),
            span,
        );
        builder.assign(MirPlace::temp(self.before_group), total, self.combine.ty, span);
        builder.assign(
            MirPlace::temp(self.within_group),
            self.combine.identity(),
            self.combine.ty,
            span,
        );
        builder.terminate_current(MirTerminatorKind::Goto(join), span);
        builder.switch_to(join);
    }
}

fn int(n: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(n))
}

/// A key's last visited chunk, its prefix in that chunk, and the carry into
/// that chunk. The state is sparse; a missing key in a chunk contributes identity.
pub(super) struct GroupCarries {
    chunks: MirOperand,
    totals: MirOperand,
    carries: MirOperand,
    size: MirOperand,
    combine: ScanCombine,
}

impl GroupCarries {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        key_ty: TypeId,
        groups: i64,
        length: MirOperand,
        combine: ScanCombine,
        span: Span,
    ) -> Option<Self> {
        let integer = builder.types.primitive(Primitive::Int);
        let mut map = |value_ty| {
            let ty = builder.types.find_equal(&Type::Map(key_ty, value_ty))?;
            Some(builder.construct_temp(
                MirAggregateKind::Map,
                MirAggregateFields::Keyed(Vec::new()),
                MirType::semantic(ty),
                span,
            ))
        };
        let chunks = map(integer)?;
        let totals = map(combine.ty.semantic_id())?;
        let carries = map(combine.ty.semantic_id())?;
        let integer = MirType::semantic(integer);
        let slots = SCAN_SUMMARY_SLOTS as i64;
        let mut calc = |op, lhs, rhs| builder.binary_temp(op, lhs, rhs, integer, span);
        // ceil(length * groups / slots), without multiplying two full extents.
        let broad = calc(MirBinOp::Mul, length.clone(), int(groups / slots));
        let quotient = calc(MirBinOp::Div, length.clone(), int(slots));
        let remainder = calc(MirBinOp::Mod, length, int(slots));
        let whole = calc(MirBinOp::Mul, quotient, int(groups % slots));
        let tail = calc(MirBinOp::Mul, remainder, int(groups % slots));
        let round = calc(MirBinOp::Add, tail, int(slots - 1));
        let tail = calc(MirBinOp::Div, round, int(slots));
        let whole = calc(MirBinOp::Add, broad, whole);
        let size = calc(MirBinOp::Add, whole, tail);
        let minimum = int(SCAN_BLOCK_ELEMENTS as i64);
        let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
        let smaller = builder.binary_temp(MirBinOp::Lt, size.clone(), minimum.clone(), boolean, span);
        let size = choose(builder, smaller, minimum, size, integer, span);
        Some(Self { chunks, totals, carries, size, combine })
    }

    pub(super) fn begin(
        &self,
        builder: &mut FunctionBuilder<'_>,
        key: &MirOperand,
        ordinal: MirOperand,
        accumulator: MirTempId,
        span: Span,
    ) -> MirOperand {
        let integer = MirType::semantic(builder.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
        let chunk = builder.binary_temp(MirBinOp::Div, ordinal, self.size.clone(), integer, span);
        let found = builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Contains),
            vec![self.chunks.clone(), key.clone()],
            boolean,
            span,
        );
        let existing = builder.fresh_block(span);
        let new = builder.fresh_block(span);
        let same = builder.fresh_block(span);
        let later = builder.fresh_block(span);
        let done = builder.fresh_block(span);
        let carry = builder.push_temp(self.combine.ty, span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: found, then_block: existing, else_block: new },
            span,
        );
        builder.switch_to(new);
        builder.assign(MirPlace::temp(carry), self.combine.identity(), self.combine.ty, span);
        builder.assign(MirPlace::temp(accumulator), self.combine.identity(), self.combine.ty, span);
        builder.terminate_current(MirTerminatorKind::Goto(done), span);
        builder.switch_to(existing);
        let previous = builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![self.chunks.clone(), key.clone()],
            integer,
            span,
        );
        let value = self.get(builder, &self.totals, key, span);
        let prefix = self.get(builder, &self.carries, key, span);
        let is_same = builder.binary_temp(MirBinOp::Eq, chunk.clone(), previous.clone(), boolean, span);
        builder.terminate_current(
            MirTerminatorKind::Branch { condition: is_same, then_block: same, else_block: later },
            span,
        );
        builder.switch_to(same);
        builder.assign(MirPlace::temp(accumulator), value.clone(), self.combine.ty, span);
        builder.assign(MirPlace::temp(carry), prefix.clone(), self.combine.ty, span);
        builder.terminate_current(MirTerminatorKind::Goto(done), span);
        builder.switch_to(later);
        let finished = self.combine.apply(builder, prefix, value, span);
        let next = builder.binary_temp(MirBinOp::Add, previous, int(1), integer, span);
        let gap = builder.binary_temp(MirBinOp::Lt, next, chunk.clone(), boolean, span);
        // Applying the same identity again is idempotent, including IEEE signed zero.
        let empty = self
            .combine
            .apply(builder, finished.clone(), self.combine.identity(), span);
        let prefix = choose(builder, gap, empty, finished, self.combine.ty, span);
        builder.assign(MirPlace::temp(carry), prefix, self.combine.ty, span);
        builder.assign(MirPlace::temp(accumulator), self.combine.identity(), self.combine.ty, span);
        builder.terminate_current(MirTerminatorKind::Goto(done), span);
        builder.switch_to(done);
        self.put(builder, &self.chunks, key, chunk, span);
        let carry = MirOperand::Temp(carry);
        self.put(builder, &self.carries, key, carry.clone(), span);
        carry
    }

    fn get(&self, builder: &mut FunctionBuilder<'_>, map: &MirOperand, key: &MirOperand, span: Span) -> MirOperand {
        builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Index),
            vec![map.clone(), key.clone()],
            self.combine.ty,
            span,
        )
    }

    fn put(
        &self,
        builder: &mut FunctionBuilder<'_>,
        map: &MirOperand,
        key: &MirOperand,
        value: MirOperand,
        span: Span,
    ) {
        let vacuum = MirType::semantic(builder.types.primitive(Primitive::Void));
        builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::Put),
            vec![map.clone(), key.clone(), value],
            vacuum,
            span,
        );
    }

    pub(super) fn save(&self, builder: &mut FunctionBuilder<'_>, key: &MirOperand, total: MirOperand, span: Span) {
        self.put(builder, &self.totals, key, total, span);
    }
}

/// Serial prefix and carry stages combine at the accumulator's own width.
#[derive(Clone)]
pub(super) struct ScanCombine {
    op: HirReductionOp,
    ty: MirType,
    identity: MirConstant,
}

impl ScanCombine {
    pub(super) fn new(builder: &FunctionBuilder<'_>, op: HirReductionOp, ty: MirType) -> Option<Self> {
        use radix_types::NumericWidth;
        let extrema = matches!(op, HirReductionOp::Max | HirReductionOp::Min);
        let identity = match builder.normalized_type(ty.semantic_id()) {
            Type::Primitive(Primitive::Bool) => MirConstant::Bool(op == HirReductionOp::All),
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
                MirConstant::Float(if extrema {
                    f64::NAN
                } else if op == HirReductionOp::Product {
                    1.0
                } else {
                    0.0
                })
            }
            Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _) => {
                let width = radix_types::numeric_width::numerus_integer_width(builder.types, ty.semantic_id())?;
                let (min, max) = width.integer_range()?;
                let value = match op {
                    HirReductionOp::Max => min,
                    HirReductionOp::Min => max,
                    HirReductionOp::Product => 1,
                    _ => 0,
                };
                if min < 0 {
                    MirConstant::Int(i64::try_from(value).ok()?)
                } else {
                    MirConstant::UInt(u64::try_from(value).ok()?)
                }
            }
            _ => return None,
        };
        Some(Self { op, ty, identity })
    }

    pub(super) fn identity(&self) -> MirOperand {
        MirOperand::Constant(self.identity.clone())
    }

    pub(super) fn apply(
        &self,
        builder: &mut FunctionBuilder<'_>,
        left: MirOperand,
        right: MirOperand,
        span: Span,
    ) -> MirOperand {
        use HirReductionOp as Op;
        let op = match self.op {
            Op::Sum | Op::Count => MirBinOp::Add,
            Op::Product => MirBinOp::Mul,
            Op::All => MirBinOp::And,
            Op::Any => MirBinOp::Or,
            Op::Max | Op::Min => {
                let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
                let comparison = if self.op == Op::Max { MirBinOp::Gt } else { MirBinOp::Lt };
                let better = builder.binary_temp(comparison, right.clone(), left.clone(), boolean, span);
                let left_nan = builder.binary_temp(MirBinOp::NotEq, left.clone(), left.clone(), boolean, span);
                let right_number = builder.binary_temp(MirBinOp::Eq, right.clone(), right.clone(), boolean, span);
                let beats_nan = builder.binary_temp(MirBinOp::And, left_nan, right_number, boolean, span);
                let take = builder.binary_temp(MirBinOp::Or, better, beats_nan, boolean, span);
                return choose(builder, take, right, left, self.ty, span);
            }
            // Admission only builds combines for these closed operators.
            Op::ArgMax | Op::ArgMin | Op::First | Op::Param(_) => {
                builder
                    .errors
                    .push(super::MirError::not_yet(span, "ordered thread scan operator"));
                return self.identity();
            }
        };
        builder.binary_temp(op, left, right, self.ty, span)
    }
}

fn choose(
    builder: &mut FunctionBuilder<'_>,
    condition: MirOperand,
    yes: MirOperand,
    no: MirOperand,
    ty: MirType,
    span: Span,
) -> MirOperand {
    let result = builder.push_temp(ty, span);
    let then_block = builder.fresh_block(span);
    let else_block = builder.fresh_block(span);
    let join = builder.fresh_block(span);
    builder.terminate_current(MirTerminatorKind::Branch { condition, then_block, else_block }, span);
    for (block, value) in [(then_block, yes), (else_block, no)] {
        builder.switch_to(block);
        builder.assign(MirPlace::temp(result), value, ty, span);
        builder.terminate_current(MirTerminatorKind::Goto(join), span);
    }
    builder.switch_to(join);
    MirOperand::Temp(result)
}
