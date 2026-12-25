//! Integer division and remainder lowering, including constant power-of-two
//! strength reduction and division-by-zero / `MIN / -1` guard elision.

use super::wide_int_ops::widest_int_op_info;
use super::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, emit, int_constant, scalar,
    signed_max_constant, signed_min_constant, signed_neg_one_constant, zero_constant,
};
use radix_lir::{BitOp, Block, BlockHint, CmpOp, Inst, IntBinOp, Op, Term, TrapKind, Ty, ValId};
use radix_mir::{MirBinOp, MirConstant, MirOperand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConstInt {
    Zero,
    Pos(u128),
    Neg(i128),
}

pub(super) fn const_int_operand(op: &MirOperand) -> Option<ConstInt> {
    match op {
        MirOperand::Constant(MirConstant::Int(n)) => Some(if *n == 0 {
            ConstInt::Zero
        } else if *n > 0 {
            ConstInt::Pos(u128::from(n.cast_unsigned()))
        } else {
            ConstInt::Neg(i128::from(*n))
        }),
        MirOperand::Constant(MirConstant::UInt(n)) => Some(if *n == 0 {
            ConstInt::Zero
        } else {
            ConstInt::Pos(u128::from(*n))
        }),
        MirOperand::Constant(MirConstant::Magnus(digits)) => {
            if let Ok(v) = digits.parse::<i128>() {
                Some(if v == 0 {
                    ConstInt::Zero
                } else if v > 0 {
                    ConstInt::Pos(v.cast_unsigned())
                } else {
                    ConstInt::Neg(v)
                })
            } else if let Ok(u) = digits.parse::<u128>() {
                Some(if u == 0 {
                    ConstInt::Zero
                } else {
                    ConstInt::Pos(u)
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Mirror `lower_constant` / `lower_magnus_scalar_fallback` scalar info selection
/// without emitting an `Op::Const` instruction.
fn const_int_scalar_info(op: &MirOperand, expected: Option<ScalarInfo>) -> Option<ScalarInfo> {
    let MirOperand::Constant(c) = op else {
        return None;
    };
    match c {
        MirConstant::Int(n) => {
            let info = expected.unwrap_or(scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64));
            if info.is_unsigned() && info.bit_width == 128 {
                return None;
            }
            if !info.ty.is_float()
                && info.int_range().is_some_and(|(lo, hi)| {
                    let v = i128::from(*n);
                    v < lo || v > hi
                })
            {
                return Some(scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64));
            }
            let (lo, hi) = info.int_range()?;
            let v = i128::from(*n);
            (v >= lo && v <= hi).then_some(info)
        }
        MirConstant::UInt(n) => {
            let info = expected.unwrap_or(scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64));
            if info.is_unsigned() && info.bit_width == 128 {
                return Some(info);
            }
            let (lo, hi) = info.int_range()?;
            let v = i128::from(*n);
            (v >= lo && v <= hi).then_some(info)
        }
        MirConstant::Magnus(digits) => {
            if let Some(info) = expected
                && crate::wide::parse_magnus_for_i128(digits, info).is_some()
            {
                return Some(info);
            }
            if digits.parse::<i128>().is_ok() {
                Some(scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128))
            } else if digits.parse::<u128>().is_ok() {
                Some(scalar(Ty::I128, ScalarPolicy::TrappingUnsigned, 128))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Return `k` when `divisor` is a strictly positive power of two `2^k`
/// representable in `info`'s carrier (`k < cbits` unsigned, `k + 1 < cbits` signed).
fn pow2_divisor_shift(divisor: ConstInt, info: ScalarInfo) -> Option<u32> {
    let ConstInt::Pos(p) = divisor else {
        return None;
    };
    if !p.is_power_of_two() || !(info.is_unsigned() || info.is_signed_int()) {
        return None;
    }
    let cbits = info.ty.int_bits()?;
    let shift = p.trailing_zeros();
    let fits = if info.is_unsigned() {
        shift < cbits
    } else {
        shift + 1 < cbits
    };
    fits.then_some(shift)
}

impl FnLowerer<'_> {
    /// Attempt to strength-reduce integer `MirBinOp::Div | MirBinOp::Mod` by a
    /// strictly positive power-of-two constant `2^k` without emitting `Op::Const(rhs)`.
    ///
    /// WHY: Under two's-complement flooring semantics (`SDivFloor`/`SRemFloor`) and
    /// unsigned (`UDiv`/`URem`), dividing/modding by `2^k` equals `AShr`/`LShr` by `k`
    /// or `And` with `2^k - 1` for every integer (including negative signed values and
    /// `INT_MIN`), with no div-by-zero or `MIN / -1` case.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_pow2_div_mod(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs_op: &MirOperand,
        rhs_const: Option<ConstInt>,
        rhs_expected: Option<ScalarInfo>,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Option<(ValId, ScalarInfo)> {
        let c = rhs_const?;
        let rhs_info = const_int_scalar_info(rhs_op, rhs_expected)?;
        let op_info = widest_int_op_info(lhs_info, rhs_info, dst_info);
        let shift = pow2_divisor_shift(c, op_info)?;

        let lhs = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, op_info.ty);
        let lhs = self.canonicalize(&mut cursor.insts, lhs, op_info);
        let out = if shift == 0 {
            if base_op == MirBinOp::Mod {
                self.emit_const(&mut cursor.insts, zero_constant(op_info.ty))
            } else {
                lhs
            }
        } else if base_op == MirBinOp::Mod {
            let mask = (1u128 << shift) - 1;
            let mask_val = self.emit_const(
                &mut cursor.insts,
                emit::encode_constant(op_info.ty, mask.cast_signed()),
            );
            self.emit_bit(&mut cursor.insts, BitOp::And, op_info.ty, lhs, mask_val)
        } else {
            let shift_op = if op_info.is_unsigned() {
                BitOp::LShr
            } else {
                BitOp::AShr
            };
            let shift_val = self.emit_const(
                &mut cursor.insts,
                int_constant(op_info.ty, i64::from(shift)),
            );
            self.emit_bit(&mut cursor.insts, shift_op, op_info.ty, lhs, shift_val)
        };
        let out = self.finish_scalar_to_dst(cursor, completed_blocks, out, op_info, dst_info);
        Some((out, dst_info))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_int_div_mod(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        rhs: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        rhs_const: Option<ConstInt>,
        is_modular_div: bool,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let rhs_known_nonzero = matches!(rhs_const, Some(ConstInt::Pos(_) | ConstInt::Neg(_)));
        // WHY: Non-modular divisions rely on the built-in `TrapKind::DivisionByZero`
        // contract of `SDivFloor`/`SRemFloor`/`UDiv`/`URem`; only modular divisions
        // with a possibly-zero divisor need an explicit pre-check to carry the
        // `MODULUS_DIVISION_FAILED` diagnostic message.
        if is_modular_div && !rhs_known_nonzero {
            let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
            let is_zero = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(is_zero, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::Eq,
                    lhs: rhs,
                    rhs: zero,
                },
            });
            self.emit_message_trap_branch(
                cursor,
                completed_blocks,
                is_zero,
                radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED,
                radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::DivisionByZero,
            );
        }

        let iop = match (base_op, lhs_info.is_unsigned()) {
            (MirBinOp::Div, false) => IntBinOp::SDivFloor,
            (MirBinOp::Mod, false) => IntBinOp::SRemFloor,
            (MirBinOp::Div, true) => IntBinOp::UDiv,
            _ => IntBinOp::URem,
        };
        let rhs_may_be_neg_one = rhs_const.is_none_or(|c| matches!(c, ConstInt::Neg(-1)));
        if rhs_may_be_neg_one
            && matches!(
                dst_info.policy,
                ScalarPolicy::WrappingSigned | ScalarPolicy::SaturatingSigned
            )
        {
            // Guard signed `MIN / -1` (and `MIN % -1`) so wrapping yields `MIN` / `0`
            // and saturating yields `MAX` / `0` instead of trapping in `SDivFloor`.
            let min_val = self.emit_const(&mut cursor.insts, signed_min_constant(lhs_info.ty));
            let neg_one = self.emit_const(&mut cursor.insts, signed_neg_one_constant(lhs_info.ty));
            let is_min = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(is_min, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::Eq,
                    lhs,
                    rhs: min_val,
                },
            });
            let is_neg_one = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(is_neg_one, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::Eq,
                    lhs: rhs,
                    rhs: neg_one,
                },
            });
            let is_overflow = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(is_overflow, Ty::I8)],
                op: Op::Bit {
                    op: BitOp::And,
                    lhs: is_min,
                    rhs: is_neg_one,
                },
            });

            let ovf_bb = self.alloc_block();
            let normal_bb = self.alloc_block();
            let join_bb = self.alloc_block();

            let mut ovf_insts = Vec::new();
            let ovf_const = if base_op == MirBinOp::Mod {
                zero_constant(lhs_info.ty)
            } else if dst_info.policy == ScalarPolicy::WrappingSigned {
                signed_min_constant(lhs_info.ty)
            } else {
                signed_max_constant(lhs_info.ty)
            };
            let ovf_res = self.emit_const(&mut ovf_insts, ovf_const);
            self.extra_blocks.push(Block {
                id: ovf_bb,
                hint: BlockHint::Cold,
                params: vec![],
                insts: ovf_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![ovf_res],
                },
            });

            let norm_res = self.alloc_val();
            self.extra_blocks.push(Block {
                id: normal_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(norm_res, lhs_info.ty)],
                    op: Op::IntBin { op: iop, lhs, rhs },
                }],
                term: Term::Jump {
                    target: join_bb,
                    args: vec![norm_res],
                },
            });

            completed_blocks.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: is_overflow,
                    then_bb: ovf_bb,
                    then_args: vec![],
                    else_bb: normal_bb,
                    else_args: vec![],
                },
            });

            let joined = self.alloc_val();
            cursor.cur_bb_id = join_bb;
            cursor.cur_bb_params = vec![(joined, lhs_info.ty)];
            let joined =
                self.finish_scalar_to_dst(cursor, completed_blocks, joined, lhs_info, dst_info);
            Ok((joined, dst_info))
        } else {
            let out = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(out, lhs_info.ty)],
                op: Op::IntBin { op: iop, lhs, rhs },
            });
            let out = self.finish_scalar_to_dst(cursor, completed_blocks, out, lhs_info, dst_info);
            Ok((out, dst_info))
        }
    }
}

#[cfg(test)]
#[path = "pow2_div_test.rs"]
mod pow2_div_test;
