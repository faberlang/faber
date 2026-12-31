//! Integer shift lowering, including constant shift-count fast paths that elide
//! impossible negative-shift traps, range guards, selects, and dead branches.

use super::div_mod::ConstInt;
use super::proven_range::{proven_non_negative, proven_shift_within_width};
use super::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, int_constant,
    signed_max_constant, signed_min_constant, unsigned_max_constant, zero_constant,
};
use radix_lir::{BitOp, Block, CmpOp, Constant, ConvertOp, Inst, Op, TrapKind, Ty, ValId};
use radix_mir_core::{MirBinOp, MirIntRange};

const fn is_wrapping_policy(policy: ScalarPolicy) -> bool {
    matches!(
        policy,
        ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
    )
}

const fn is_exact_trapping_policy(policy: ScalarPolicy) -> bool {
    matches!(
        policy,
        ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
    )
}

const fn is_exact_saturating_policy(policy: ScalarPolicy) -> bool {
    matches!(
        policy,
        ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned
    )
}

fn shift_bit_op(base_op: MirBinOp, lhs_info: ScalarInfo) -> BitOp {
    if base_op == MirBinOp::Shl {
        BitOp::Shl
    } else if lhs_info.policy == ScalarPolicy::Bits || lhs_info.is_unsigned() {
        BitOp::LShr
    } else {
        BitOp::AShr
    }
}

impl FnLowerer<'_> {
    /// Widen left operands before shifting, so both the count limit and
    /// overflow roundtrip use the destination width.
    fn prepare_shift_lhs(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> (ValId, ScalarInfo) {
        if base_op == MirBinOp::Shl
            && lhs_info.bit_width < dst_info.bit_width
            && (lhs_info.is_signed_int() == dst_info.is_signed_int()
                || (!lhs_info.is_signed_int() && dst_info.is_signed_int()))
        {
            let lhs = self.fit_extend(insts, lhs, lhs_info, dst_info.ty);
            (lhs, dst_info)
        } else {
            (lhs, lhs_info)
        }
    }

    /// Lower a shift count: trap negative counts where MIR semantics trap,
    /// convert the count to the shifted value's width, and pin it to zero when
    /// the caller will select an oversized outcome instead of the masked
    /// [`BitOp`].
    ///
    /// WHY (the MIR evaluator is the authority): the exact-number routes
    /// (`radix-mir-values::exact_int`) and the raw-bits route (`bits_binop`)
    /// raise the shared `negative shift count` runner error — classified as
    /// the program-logic trap at the exit axis, so [`TrapKind::ProgramLogic`]
    /// is the existing coarse kind — while wrapping words never trap: their
    /// shifts are pure math on the representative, so a negative or oversized
    /// count shifts every bit out (left) or floors at the sign bit (right).
    /// The returned flag is always `count <u width` on the original count
    /// carrier (before any truncation), so wider oversized counts are never
    /// truncated into the masked-count contract. Callers select wrapping/bits
    /// defined results or the exact family's store policy from that flag.
    #[allow(clippy::too_many_arguments)]
    fn lower_shift_count(
        &mut self,
        count: ValId,
        count_info: ScalarInfo,
        count_proven: Option<MirIntRange>,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> (ValId, Option<ValId>) {
        // Wrapping words are the only shift family without a sign trap: the
        // MIR evaluator routes their negative counts into the same defined
        // oversized results as counts at or past the width.
        let wrapping = is_wrapping_policy(dst_info.policy);
        if count_info.count_can_be_negative() && !wrapping && !proven_non_negative(count_proven) {
            let zero = self.emit_const(&mut cursor.insts, zero_constant(count_info.ty));
            let negative = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(negative, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::SLt,
                    lhs: count,
                    rhs: zero,
                },
            });
            self.emit_message_trap_branch(
                cursor,
                completed_blocks,
                negative,
                radix_runtime_contract::trap::text::NEGATIVE_SHIFT_COUNT,
                radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
        }

        let proven_within = proven_shift_within_width(count_proven, lhs_info.bit_width);
        let within = if proven_within {
            None
        } else {
            // Compare on the original count carrier before any width conversion so
            // a wider oversized count (e.g. 259 into an i8 lhs) cannot Trunc into
            // the masked BitOp range. The unsigned compare also folds wrapping
            // negative counts into the oversized bucket.
            let width = i64::from(lhs_info.bit_width);
            let limit = self.emit_const(&mut cursor.insts, int_constant(count_info.ty, width));
            let flag = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(flag, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::ULt,
                    lhs: count,
                    rhs: limit,
                },
            });
            Some(flag)
        };

        let converted = if count_info.ty == lhs_info.ty {
            count
        } else {
            // Widen a narrower count in its own sign (zero for unsigned words
            // and raw-bits patterns). Truncating a wider count is exact for
            // every value admitted through `within`; oversized counts are
            // pinned below and never observe the truncated amount.
            let op = match (
                count_info.ty.int_bits(),
                lhs_info.ty.int_bits(),
                count_info.count_can_be_negative() && !proven_non_negative(count_proven),
            ) {
                (Some(from), Some(to), _) if from > to => ConvertOp::Trunc,
                (Some(from), Some(to), true) if from < to => ConvertOp::SExt,
                (Some(_), Some(_), false) => ConvertOp::ZExt,
                _ => ConvertOp::Trunc,
            };
            let converted = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(converted, lhs_info.ty)],
                op: Op::Convert {
                    op,
                    src: count,
                    dst: lhs_info.ty,
                },
            });
            converted
        };

        let Some(within_flag) = within else {
            return (converted, None);
        };

        // Pin the BitOp count to zero when oversized so a masked machine shift
        // cannot corrupt the selected oversized / store-policy result.
        let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
        let amount = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(amount, lhs_info.ty)],
            op: Op::Select {
                cond: within_flag,
                when_true: converted,
                when_false: zero,
            },
        });
        (amount, Some(within_flag))
    }

    /// Emit the saturating clamp value for an overflowing left shift:
    /// unsigned words map nonzero → MAX, zero → 0; signed words map
    /// negative → MIN, positive → MAX, zero → 0.
    fn emit_shl_saturate(
        &mut self,
        insts: &mut Vec<Inst>,
        lhs: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
    ) -> ValId {
        let zero = self.emit_const(insts, zero_constant(lhs_info.ty));
        if dst_info.is_unsigned() {
            let max = self.emit_const(insts, unsigned_max_constant(lhs_info.ty));
            let nonzero = self.emit_cmp(insts, CmpOp::Ne, lhs, zero);
            self.emit_select(insts, lhs_info.ty, nonzero, max, zero)
        } else {
            let min = self.emit_const(insts, signed_min_constant(lhs_info.ty));
            let max = self.emit_const(insts, signed_max_constant(lhs_info.ty));
            let is_neg = self.emit_cmp(insts, CmpOp::SLt, lhs, zero);
            let is_pos = self.emit_cmp(insts, CmpOp::SGt, lhs, zero);
            let pos_or_zero = self.emit_select(insts, lhs_info.ty, is_pos, max, zero);
            self.emit_select(insts, lhs_info.ty, is_neg, min, pos_or_zero)
        }
    }

    /// Emit the defined oversized outcome for non-trapping shifts (right shifts,
    /// wrapping/bits left shifts, and exact saturating left shifts).
    fn emit_oversized_shift(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> ValId {
        if base_op == MirBinOp::Shr && lhs_info.is_signed_int() {
            // Arithmetic right shift floors at the sign bit once the count
            // reaches the width; MIR's exact and wrapping routes agree on that
            // defined result.
            let floor = self.emit_const(
                insts,
                int_constant(lhs_info.ty, i64::from(lhs_info.bit_width.max(1)) - 1),
            );
            self.emit_bit(insts, BitOp::AShr, lhs_info.ty, lhs, floor)
        } else if is_exact_saturating_policy(dst_info.policy) && base_op == MirBinOp::Shl {
            self.emit_shl_saturate(insts, lhs, lhs_info, dst_info)
        } else {
            // Wrapping words, raw bits, and unsigned exact right shifts:
            // every bit moves out → zero.
            self.emit_const(insts, zero_constant(lhs_info.ty))
        }
    }

    fn canonicalize_shifted_if_needed(
        &mut self,
        base_op: MirBinOp,
        shifted: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> ValId {
        if (dst_info.policy == ScalarPolicy::Bits && lhs_info.ty == dst_info.ty)
            || (base_op == MirBinOp::Shl && is_wrapping_policy(dst_info.policy))
        {
            self.canonicalize(insts, shifted, dst_info)
        } else {
            shifted
        }
    }

    fn finish_shift_result(
        &mut self,
        base_op: MirBinOp,
        out: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> ValId {
        let exact_saturating = is_exact_saturating_policy(dst_info.policy);
        if base_op == MirBinOp::Shr
            && matches!(
                (lhs_info.ty.int_bits(), dst_info.ty.int_bits()),
                (Some(from), Some(to)) if from < to
            )
        {
            // Widen the selected right-shift result in the source signedness
            // after count classification and sign-floor have already run at
            // the source width.
            let widened = self.fit_extend(insts, out, lhs_info, dst_info.ty);
            if dst_info.policy == ScalarPolicy::Bits {
                self.canonicalize(insts, widened, dst_info)
            } else {
                widened
            }
        } else if matches!(
            (lhs_info.ty.int_bits(), dst_info.ty.int_bits()),
            (Some(from), Some(to)) if from > to
        ) {
            let trunc = self.emit_convert(insts, ConvertOp::Trunc, out, dst_info.ty);
            self.canonicalize(insts, trunc, dst_info)
        } else if exact_saturating && base_op == MirBinOp::Shl {
            // Saturating extremes above use carrier min/max and the carrier
            // roundtrip misses narrow-width overflow (signed[7] 60<<1); clamp
            // the final result to [MIN_w, MAX_w].
            self.clamp_to_width(insts, out, dst_info, false)
        } else {
            out
        }
    }

    /// Fast-path integer `MirBinOp::Shl | MirBinOp::Shr` when the shift count
    /// is a compile-time integer constant, before lowering `rhs_op`.
    ///
    /// Non-wrapping negative constants return `None` so they fall through to
    /// the dynamic path and preserve the `NEGATIVE_SHIFT_COUNT` trap message.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_const_shift(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs_const: Option<ConstInt>,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Option<(ValId, ScalarInfo)> {
        if !matches!(base_op, MirBinOp::Shl | MirBinOp::Shr) || lhs_info.ty.int_bits().is_none() {
            return None;
        }
        let c = rhs_const?;
        let wrapping = is_wrapping_policy(dst_info.policy);
        if matches!(c, ConstInt::Neg(_)) && !wrapping {
            return None;
        }

        let (lhs, lhs_info) =
            self.prepare_shift_lhs(base_op, lhs, lhs_info, dst_info, &mut cursor.insts);
        let shift_op = shift_bit_op(base_op, lhs_info);
        let exact_trapping = is_exact_trapping_policy(dst_info.policy);
        let exact_saturating = is_exact_saturating_policy(dst_info.policy);
        let width = u128::from(lhs_info.bit_width);
        let in_range_count = match c {
            ConstInt::Zero if width > 0 => Some(0_i64),
            ConstInt::Pos(k) if k < width => i64::try_from(k).ok(),
            _ => None,
        };

        if let Some(k) = in_range_count {
            if exact_trapping && base_op == MirBinOp::Shl {
                let shifted = if k == 0 {
                    lhs
                } else {
                    let count = self.emit_const(&mut cursor.insts, int_constant(lhs_info.ty, k));
                    let shifted =
                        self.emit_bit(&mut cursor.insts, shift_op, lhs_info.ty, lhs, count);
                    let round = self.shl_roundtrip_mismatch(
                        &mut cursor.insts,
                        lhs,
                        shifted,
                        count,
                        lhs_info,
                    );
                    self.emit_trap_branch(cursor, completed_blocks, round, TrapKind::StoreOverflow);
                    shifted
                };
                self.emit_range_trap(cursor, completed_blocks, shifted, dst_info);
                let out = self.canonicalize(&mut cursor.insts, shifted, dst_info);
                return Some((out, dst_info));
            }

            if k == 0 {
                let out = self.canonicalize_shifted_if_needed(
                    base_op,
                    lhs,
                    lhs_info,
                    dst_info,
                    &mut cursor.insts,
                );
                let out =
                    self.finish_shift_result(base_op, out, lhs_info, dst_info, &mut cursor.insts);
                return Some((out, dst_info));
            }

            let count = self.emit_const(&mut cursor.insts, int_constant(lhs_info.ty, k));
            let shifted = self.emit_bit(&mut cursor.insts, shift_op, lhs_info.ty, lhs, count);
            let shifted_val = self.canonicalize_shifted_if_needed(
                base_op,
                shifted,
                lhs_info,
                dst_info,
                &mut cursor.insts,
            );
            let out = if exact_saturating && base_op == MirBinOp::Shl {
                let round =
                    self.shl_roundtrip_mismatch(&mut cursor.insts, lhs, shifted, count, lhs_info);
                let sat = self.emit_shl_saturate(&mut cursor.insts, lhs, lhs_info, dst_info);
                self.emit_select(&mut cursor.insts, lhs_info.ty, round, sat, shifted_val)
            } else {
                shifted_val
            };
            let out = self.finish_shift_result(base_op, out, lhs_info, dst_info, &mut cursor.insts);
            return Some((out, dst_info));
        }

        // Oversized non-negative count (`k >= width`) or wrapping negative count.
        if exact_trapping && base_op == MirBinOp::Shl {
            let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
            let nonzero = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, lhs, zero);
            self.emit_trap_branch(cursor, completed_blocks, nonzero, TrapKind::StoreOverflow);
            let out = self.canonicalize(&mut cursor.insts, zero, dst_info);
            return Some((out, dst_info));
        }

        let oversized =
            self.emit_oversized_shift(base_op, lhs, lhs_info, dst_info, &mut cursor.insts);
        let out =
            self.finish_shift_result(base_op, oversized, lhs_info, dst_info, &mut cursor.insts);
        Some((out, dst_info))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_int_shift(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs: ValId,
        rhs_info: ScalarInfo,
        rhs_proven: Option<MirIntRange>,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let (lhs, lhs_info) =
            self.prepare_shift_lhs(base_op, lhs, lhs_info, dst_info, &mut cursor.insts);
        let shift_op = shift_bit_op(base_op, lhs_info);
        let (count, within) = self.lower_shift_count(
            rhs,
            rhs_info,
            rhs_proven,
            lhs_info,
            dst_info,
            cursor,
            completed_blocks,
        );
        let shifted = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(shifted, lhs_info.ty)],
            op: Op::Bit {
                op: shift_op,
                lhs,
                rhs: count,
            },
        });
        // Exact-family left shifts apply the destination store policy on
        // oversized counts: a nonzero lhs overflows the width, so trapping
        // numbers raise StoreOverflow and saturating numbers clamp to the
        // signed/unsigned extrema (zero stays zero). Right shifts and the
        // wrapping/bits families keep a defined oversized result instead.
        let exact_trapping = is_exact_trapping_policy(dst_info.policy);
        let exact_saturating = is_exact_saturating_policy(dst_info.policy);
        if exact_trapping && base_op == MirBinOp::Shl {
            let Some(within_flag) = within else {
                let round =
                    self.shl_roundtrip_mismatch(&mut cursor.insts, lhs, shifted, count, lhs_info);
                self.emit_trap_branch(cursor, completed_blocks, round, TrapKind::StoreOverflow);
                self.emit_range_trap(cursor, completed_blocks, shifted, dst_info);
                let out = self.canonicalize(&mut cursor.insts, shifted, dst_info);
                return Ok((out, dst_info));
            };
            let zero_flag = self.emit_const(&mut cursor.insts, Constant::I8(0));
            let oversized = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(oversized, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::Eq,
                    lhs: within_flag,
                    rhs: zero_flag,
                },
            });
            let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
            let nonzero = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(nonzero, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::Ne,
                    lhs,
                    rhs: zero,
                },
            });
            let overflow_wide = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(overflow_wide, Ty::I8)],
                op: Op::Bit {
                    op: BitOp::And,
                    lhs: oversized,
                    rhs: nonzero,
                },
            });
            let round =
                self.shl_roundtrip_mismatch(&mut cursor.insts, lhs, shifted, count, lhs_info);
            let in_range = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, round, within_flag);
            let overflow = self.emit_bit(
                &mut cursor.insts,
                BitOp::Or,
                Ty::I8,
                overflow_wide,
                in_range,
            );
            self.emit_trap_branch(cursor, completed_blocks, overflow, TrapKind::StoreOverflow);
            // Carrier roundtrip only sees carrier overflow; a narrow width
            // (e.g. signed[7] 60<<1=120 in I8) needs the width range trap.
            // Oversized counts pin shifted to lhs, which is already in width
            // range, so this cannot fire there.
            self.emit_range_trap(cursor, completed_blocks, shifted, dst_info);
            let out = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(out, lhs_info.ty)],
                op: Op::Select {
                    cond: within_flag,
                    when_true: shifted,
                    when_false: zero,
                },
            });
            let out = self.canonicalize(&mut cursor.insts, out, dst_info);
            return Ok((out, dst_info));
        }

        let shifted_val = self.canonicalize_shifted_if_needed(
            base_op,
            shifted,
            lhs_info,
            dst_info,
            &mut cursor.insts,
        );
        let out = if let Some(within_flag) = within {
            let oversized =
                self.emit_oversized_shift(base_op, lhs, lhs_info, dst_info, &mut cursor.insts);
            let mut cond = within_flag;
            if exact_saturating && base_op == MirBinOp::Shl {
                let round =
                    self.shl_roundtrip_mismatch(&mut cursor.insts, lhs, shifted, count, lhs_info);
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let xored = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, round, one);
                cond = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, within_flag, xored);
            }
            let out = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(out, lhs_info.ty)],
                op: Op::Select {
                    cond,
                    when_true: shifted_val,
                    when_false: oversized,
                },
            });
            out
        } else if exact_saturating && base_op == MirBinOp::Shl {
            let round =
                self.shl_roundtrip_mismatch(&mut cursor.insts, lhs, shifted, count, lhs_info);
            let sat = self.emit_shl_saturate(&mut cursor.insts, lhs, lhs_info, dst_info);
            self.emit_select(&mut cursor.insts, lhs_info.ty, round, sat, shifted_val)
        } else {
            shifted_val
        };
        let out = self.finish_shift_result(base_op, out, lhs_info, dst_info, &mut cursor.insts);
        Ok((out, dst_info))
    }
}

#[cfg(test)]
#[path = "shift_test.rs"]
mod shift_test;
