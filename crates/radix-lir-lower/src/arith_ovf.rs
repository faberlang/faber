//! Overflow-elision proof for trapping integer `Add`, `Sub`, and `Mul`.
//!
//! WHY: Widened arithmetic such as `i64 * 3 -> i128`, `i64 * i64 -> i128`,
//! `u64 * u64 -> u128`, and `u64 - u64 -> i128` cannot overflow the widened
//! carrier, so emitting `Op::IntBinOvf` and a cold trap block only bloats LIR
//! and forces wide software overflow checks downstream.

use super::div_mod::{ConstInt, const_int_operand};
use super::proven_range::intersect_i128;
use super::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, StoreTrapInfo};
use radix_lir::{Block, Inst, IntBinOp, IntOvfOp, Op, Ty, ValId};
use radix_mir_core::{MirBinOp, MirIntRange, MirOperand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactBound {
    /// Non-negative endpoint in `[0, u128::MAX]`.
    NonNeg(u128),
    /// Strictly negative endpoint in `[i128::MIN, -1]`.
    Neg(i128),
}

impl ExactBound {
    const fn from_i128(v: i128) -> Self {
        if v < 0 {
            Self::Neg(v)
        } else {
            Self::NonNeg(v.cast_unsigned())
        }
    }

    const fn from_const(c: ConstInt) -> Self {
        match c {
            ConstInt::Zero => Self::NonNeg(0),
            ConstInt::Pos(u) => Self::NonNeg(u),
            ConstInt::Neg(i) => Self::from_i128(i),
        }
    }

    fn as_i128(self) -> Option<i128> {
        match self {
            Self::Neg(i) => Some(i),
            Self::NonNeg(u) => i128::try_from(u).ok(),
        }
    }

    const fn as_u128(self) -> Option<u128> {
        match self {
            Self::NonNeg(u) => Some(u),
            Self::Neg(_) => None,
        }
    }
}

fn operand_bounds(
    info: ScalarInfo,
    constant: Option<ConstInt>,
    proven: Option<MirIntRange>,
) -> Option<(ExactBound, ExactBound)> {
    if !(info.is_signed_int() || info.is_unsigned() || info.is_raw_bits()) {
        return None;
    }
    if let Some(c) = constant {
        let b = ExactBound::from_const(c);
        return Some((b, b));
    }
    if (info.is_unsigned() || info.is_raw_bits()) && info.bit_width == 128 {
        if let Some(p) = proven
            && p.min >= 0
            && p.min <= p.max
        {
            return Some((
                ExactBound::NonNeg(p.min.cast_unsigned()),
                ExactBound::NonNeg(p.max.cast_unsigned()),
            ));
        }
        return Some((ExactBound::NonNeg(0), ExactBound::NonNeg(u128::MAX)));
    }
    let (lo, hi) = intersect_i128(info.int_range(), proven)?;
    Some((ExactBound::from_i128(lo), ExactBound::from_i128(hi)))
}

const fn unsigned_carrier_max(bits: u32) -> Option<u128> {
    match bits {
        1..=127 => Some((1u128 << bits) - 1),
        128 => Some(u128::MAX),
        _ => None,
    }
}

fn signed_corners_fit(
    op: MirBinOp,
    lhs: (ExactBound, ExactBound),
    rhs: (ExactBound, ExactBound),
    op_min: i128,
    op_max: i128,
) -> bool {
    let (Some(l_lo), Some(l_hi), Some(r_lo), Some(r_hi)) = (
        lhs.0.as_i128(),
        lhs.1.as_i128(),
        rhs.0.as_i128(),
        rhs.1.as_i128(),
    ) else {
        return false;
    };
    let in_range = |v: Option<i128>| v.is_some_and(|n| n >= op_min && n <= op_max);
    match op {
        MirBinOp::Add => in_range(l_lo.checked_add(r_lo)) && in_range(l_hi.checked_add(r_hi)),
        MirBinOp::Sub => in_range(l_lo.checked_sub(r_hi)) && in_range(l_hi.checked_sub(r_lo)),
        MirBinOp::Mul => {
            in_range(l_lo.checked_mul(r_lo))
                && in_range(l_lo.checked_mul(r_hi))
                && in_range(l_hi.checked_mul(r_lo))
                && in_range(l_hi.checked_mul(r_hi))
        }
        _ => false,
    }
}

fn unsigned_corners_fit(
    op: MirBinOp,
    lhs: (ExactBound, ExactBound),
    rhs: (ExactBound, ExactBound),
    op_max: u128,
) -> bool {
    let (Some(l_lo), Some(l_hi), Some(r_lo), Some(r_hi)) = (
        lhs.0.as_u128(),
        lhs.1.as_u128(),
        rhs.0.as_u128(),
        rhs.1.as_u128(),
    ) else {
        return false;
    };
    let in_range = |v: Option<u128>| v.is_some_and(|n| n <= op_max);
    match op {
        MirBinOp::Add => in_range(l_lo.checked_add(r_lo)) && in_range(l_hi.checked_add(r_hi)),
        MirBinOp::Sub => in_range(l_lo.checked_sub(r_hi)) && in_range(l_hi.checked_sub(r_lo)),
        MirBinOp::Mul => {
            in_range(l_lo.checked_mul(r_lo))
                && in_range(l_lo.checked_mul(r_hi))
                && in_range(l_hi.checked_mul(r_lo))
                && in_range(l_hi.checked_mul(r_hi))
        }
        _ => false,
    }
}

/// Return `true` iff `op` over the pre-widening operand intervals provably fits
/// strictly inside `op_info`'s full-width carrier without overflowing.
///
/// EDGE: Narrow sub-carrier targets (e.g. `i5` in `Ty::I8`) always return `false`
/// so their checked overflow diagnostics stay intact.
#[cfg(test)]
pub(super) fn arith_cannot_overflow(
    op: MirBinOp,
    lhs_info: ScalarInfo,
    lhs_const: Option<ConstInt>,
    rhs_info: ScalarInfo,
    rhs_const: Option<ConstInt>,
    op_info: ScalarInfo,
) -> bool {
    arith_cannot_overflow_with_proven(
        op, lhs_info, lhs_const, None, rhs_info, rhs_const, None, op_info,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn arith_cannot_overflow_with_proven(
    op: MirBinOp,
    lhs_info: ScalarInfo,
    lhs_const: Option<ConstInt>,
    lhs_proven: Option<MirIntRange>,
    rhs_info: ScalarInfo,
    rhs_const: Option<ConstInt>,
    rhs_proven: Option<MirIntRange>,
    op_info: ScalarInfo,
) -> bool {
    if !matches!(op, MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul) {
        return false;
    }
    let Some(carrier_bits) = op_info.ty.int_bits() else {
        return false;
    };
    if u32::from(op_info.bit_width) != carrier_bits {
        return false;
    }
    let Some(lhs_bounds) = operand_bounds(lhs_info, lhs_const, lhs_proven) else {
        return false;
    };
    let Some(rhs_bounds) = operand_bounds(rhs_info, rhs_const, rhs_proven) else {
        return false;
    };
    if op_info.is_signed_int() {
        let Some((op_min, op_max)) = op_info.int_range() else {
            return false;
        };
        signed_corners_fit(op, lhs_bounds, rhs_bounds, op_min, op_max)
    } else if op_info.is_unsigned() {
        let Some(op_max) = unsigned_carrier_max(carrier_bits) else {
            return false;
        };
        unsigned_corners_fit(op, lhs_bounds, rhs_bounds, op_max)
    } else {
        false
    }
}

impl FnLowerer<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_trapping_add_sub_mul(
        &mut self,
        base_op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        lhs: ValId,
        orig_lhs_info: ScalarInfo,
        rhs: ValId,
        orig_rhs_info: ScalarInfo,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
        store_trap: Option<&StoreTrapInfo>,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let res = if store_trap.is_none()
            && arith_cannot_overflow_with_proven(
                base_op,
                orig_lhs_info,
                const_int_operand(lhs_op),
                self.proven_operand_range(lhs_op),
                orig_rhs_info,
                const_int_operand(rhs_op),
                self.proven_operand_range(rhs_op),
                op_info,
            ) {
            let bin_op = match base_op {
                MirBinOp::Add => IntBinOp::Add,
                MirBinOp::Sub => IntBinOp::Sub,
                _ => IntBinOp::Mul,
            };
            let res = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(res, op_info.ty)],
                op: Op::IntBin {
                    op: bin_op,
                    lhs,
                    rhs,
                },
            });
            res
        } else {
            let unsigned = op_info.is_unsigned();
            let ovf_op = match (base_op, unsigned) {
                (MirBinOp::Add, false) => IntOvfOp::SAddOvf,
                (MirBinOp::Sub, false) => IntOvfOp::SSubOvf,
                (MirBinOp::Mul, false) => IntOvfOp::SMulOvf,
                (MirBinOp::Add, true) => IntOvfOp::UAddOvf,
                (MirBinOp::Sub, true) => IntOvfOp::USubOvf,
                _ => IntOvfOp::UMulOvf,
            };
            let (res, ovf) = if matches!(ovf_op, IntOvfOp::SMulOvf | IntOvfOp::UMulOvf) {
                self.emit_mul_ovf(&mut cursor.insts, op_info.ty, lhs, rhs, unsigned)?
            } else {
                let res = self.alloc_val();
                let ovf = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(res, op_info.ty), (ovf, Ty::I8)],
                    op: Op::IntBinOvf {
                        op: ovf_op,
                        lhs,
                        rhs,
                    },
                });
                (res, ovf)
            };
            self.emit_fused_arith_store_trap_branch(
                cursor,
                completed_blocks,
                ovf,
                base_op,
                lhs,
                rhs,
                op_info,
                store_trap,
            );
            res
        };
        let res = self.finish_scalar_to_dst_with_store(
            cursor,
            completed_blocks,
            res,
            op_info,
            dst_info,
            store_trap.map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store),
        );
        Ok((res, dst_info))
    }
}

#[cfg(test)]
#[path = "arith_ovf_test.rs"]
mod arith_ovf_test;
