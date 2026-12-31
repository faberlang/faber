//! Integer division and remainder lowering, including constant power-of-two
//! strength reduction and division-by-zero / `MIN / -1` guard elision.

use super::proven_range::{proven_nonzero, proven_not_neg_one, proven_pos_div_mod_range};
use super::wide_int_ops::widest_int_op_info;
use super::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, emit, int_constant, scalar,
    signed_max_constant, signed_min_constant, signed_neg_one_constant, zero_constant,
};
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, ConvertOp, Inst, IntBinOp, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir_core::{MirBinOp, MirConstant, MirIntRange, MirOperand};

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

/// Choose the expected scalar hint for a `div`/`mod` operand so a non-negative
/// constant does not inherit a signed destination policy against an unsigned
/// peer (for example `u128 / 2 -> i8` or `u128 % 10 -> i128`).
pub(super) fn div_mod_const_hint(
    const_val: Option<ConstInt>,
    peer_info: Option<ScalarInfo>,
    dst_info: ScalarInfo,
) -> Option<ScalarInfo> {
    if matches!(const_val, Some(ConstInt::Pos(_) | ConstInt::Zero))
        && let Some(peer) = peer_info
        && peer.is_unsigned()
    {
        return Some(peer);
    }
    Some(dst_info)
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
                return (*n >= 0).then_some(info);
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
            if !info.ty.is_float()
                && info.int_range().is_some_and(|(lo, hi)| {
                    let v = i128::from(*n);
                    v < lo || v > hi
                })
            {
                return Some(scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64));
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

/// Closed integer interval spanning the full `i128::MIN..=u128::MAX` domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntRange {
    Signed(i128, i128),
    Unsigned(u128, u128),
}

impl IntRange {
    fn fits_in(self, dst: IntRange) -> bool {
        match (self, dst) {
            (IntRange::Signed(slo, shi), IntRange::Signed(dlo, dhi)) => slo >= dlo && shi <= dhi,
            (IntRange::Unsigned(slo, shi), IntRange::Unsigned(dlo, dhi)) => {
                slo >= dlo && shi <= dhi
            }
            (IntRange::Signed(slo, shi), IntRange::Unsigned(dlo, dhi)) => {
                slo >= 0 && shi >= 0 && slo.cast_unsigned() >= dlo && shi.cast_unsigned() <= dhi
            }
            (IntRange::Unsigned(slo, shi), IntRange::Signed(dlo, dhi)) => {
                dhi >= 0 && (dlo < 0 || slo >= dlo.cast_unsigned()) && shi <= dhi.cast_unsigned()
            }
        }
    }

    const fn is_non_negative(self) -> bool {
        match self {
            IntRange::Signed(lo, _) => lo >= 0,
            IntRange::Unsigned(..) => true,
        }
    }
}

/// Exact mathematical range of an integer or raw-bits scalar, including `u128`
/// and sub-carrier `bit_width` types.
fn scalar_int_range(info: ScalarInfo) -> Option<IntRange> {
    let w = u32::from(info.bit_width);
    if w == 0 || w > 128 {
        return None;
    }
    if info.is_signed_int() {
        if w == 128 {
            Some(IntRange::Signed(i128::MIN, i128::MAX))
        } else {
            let min = -1i128 << (w - 1);
            let max = (1i128 << (w - 1)) - 1;
            Some(IntRange::Signed(min, max))
        }
    } else if info.is_unsigned() || info.is_raw_bits() {
        if w == 128 {
            Some(IntRange::Unsigned(0, u128::MAX))
        } else {
            Some(IntRange::Unsigned(0, (1u128 << w) - 1))
        }
    } else {
        None
    }
}

/// Proven mathematical output range of `Div` or `Mod` by a strictly positive
/// constant divisor `d > 0` executing in `op_info`'s carrier.
fn pos_const_div_mod_range(
    base_op: MirBinOp,
    lhs_info: ScalarInfo,
    op_info: ScalarInfo,
    d: u128,
) -> Option<IntRange> {
    if d == 0 || op_info.is_raw_bits() {
        return None;
    }
    let op_range = scalar_int_range(op_info)?;
    if !IntRange::Unsigned(d, d).fits_in(op_range) {
        return None;
    }
    match base_op {
        MirBinOp::Mod => Some(IntRange::Unsigned(0, d - 1)),
        MirBinOp::Div => {
            if lhs_info.is_raw_bits() || (lhs_info.is_signed_int() && op_info.is_unsigned()) {
                return None;
            }
            let lhs_range = scalar_int_range(lhs_info)?;
            if lhs_info.is_unsigned() && op_info.is_signed_int() && !lhs_range.fits_in(op_range) {
                return None;
            }
            match lhs_range {
                IntRange::Unsigned(lo, hi) => Some(IntRange::Unsigned(lo / d, hi / d)),
                IntRange::Signed(lo, hi) => {
                    let sd = i128::try_from(d).ok()?;
                    Some(IntRange::Signed(lo.div_euclid(sd), hi.div_euclid(sd)))
                }
            }
        }
        _ => None,
    }
}

/// Choose a `<= 64`-bit signed/unsigned carrier for a non-zero, non-`-1` constant
/// divisor so `i64 / 3 -> i128` avoids emitting a `Ty::I128` constant or division.
fn narrow_div_const_info(c: ConstInt, lhs_info: ScalarInfo) -> Option<(ScalarInfo, i128)> {
    let val = match c {
        ConstInt::Zero | ConstInt::Neg(-1) => return None,
        ConstInt::Pos(p) if lhs_info.is_unsigned() => i128::from(u64::try_from(p).ok()?),
        ConstInt::Pos(p) => i128::from(i64::try_from(p).ok()?),
        ConstInt::Neg(n) if lhs_info.is_signed_int() => i128::from(i64::try_from(n).ok()?),
        ConstInt::Neg(_) => return None,
    };
    if lhs_info
        .int_range()
        .is_some_and(|(lo, hi)| val >= lo && val <= hi)
    {
        return Some((lhs_info, val));
    }
    let policy = if lhs_info.is_unsigned() {
        ScalarPolicy::TrappingUnsigned
    } else {
        ScalarPolicy::TrappingSigned
    };
    Some((scalar(Ty::I64, policy, 64), val))
}

/// Return `true` when `info` is a non-raw, non-float, non-bool integer fitting in `<= 64` bits.
fn is_narrow_int_info(info: ScalarInfo) -> bool {
    !info.is_raw_bits()
        && !info.ty.is_float()
        && info.policy != ScalarPolicy::Bool
        && (info.is_unsigned() || info.is_signed_int())
        && info.ty.int_bits().is_some_and(|b| b <= 64)
}

impl FnLowerer<'_> {
    #[allow(clippy::too_many_arguments)]
    fn try_finish_proven_div_mod(
        &mut self,
        cursor: &mut BlockCursor,
        out: ValId,
        base_op: MirBinOp,
        lhs_info: ScalarInfo,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
        rhs_const: Option<ConstInt>,
        lhs_proven: Option<MirIntRange>,
        rhs_proven: Option<MirIntRange>,
    ) -> Option<ValId> {
        let dst_range = scalar_int_range(dst_info)?;
        let result_range = if let Some(ConstInt::Pos(d)) = rhs_const {
            pos_const_div_mod_range(base_op, lhs_info, op_info, d)?
        } else {
            let (lo, hi) =
                proven_pos_div_mod_range(base_op, lhs_info, op_info, lhs_proven, rhs_proven)?;
            if lo >= 0 {
                IntRange::Unsigned(lo.cast_unsigned(), hi.cast_unsigned())
            } else {
                IntRange::Signed(lo, hi)
            }
        };
        if !result_range.fits_in(dst_range) {
            return None;
        }
        if op_info.ty == dst_info.ty {
            return Some(out);
        }
        let (Some(op_bits), Some(dst_bits)) = (op_info.ty.int_bits(), dst_info.ty.int_bits())
        else {
            return None;
        };
        let conv = if op_bits > dst_bits {
            ConvertOp::Trunc
        } else if op_bits < dst_bits {
            if result_range.is_non_negative() {
                ConvertOp::ZExt
            } else {
                ConvertOp::SExt
            }
        } else {
            return Some(out);
        };
        Some(self.emit_convert(&mut cursor.insts, conv, out, dst_info.ty))
    }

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
        if !matches!(base_op, MirBinOp::Div | MirBinOp::Mod) {
            return None;
        }
        if let Some(res) = self.try_lower_pow2_const_div_mod(
            base_op,
            lhs,
            lhs_info,
            rhs_op,
            rhs_const,
            rhs_expected,
            dst_info,
            cursor,
            completed_blocks,
        ) {
            return Some(res);
        }
        self.try_lower_narrow_div_mod(
            base_op,
            lhs,
            lhs_info,
            rhs_op,
            rhs_const,
            dst_info,
            cursor,
            completed_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_lower_pow2_const_div_mod(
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
        let out = self
            .try_finish_proven_div_mod(
                cursor,
                out,
                base_op,
                lhs_info,
                op_info,
                dst_info,
                Some(c),
                None,
                None,
            )
            .unwrap_or_else(|| {
                self.finish_scalar_to_dst(cursor, completed_blocks, out, op_info, dst_info)
            });
        Some((out, dst_info))
    }

    /// Execute widened `Div`/`Mod` (`dst_info.ty == Ty::I128`) directly at a native
    /// `<= 64`-bit carrier width when both operands fit in that carrier and signed
    /// `MIN / -1` (or `MIN % -1`) is mathematically impossible.
    ///
    /// PERF: Avoids widening guarded `i64 / d` or `u64 / d` into software 128-bit
    /// `SDivFloor`/`SRemFloor`/`UDiv`/`URem` loops on targets without native `i128` div.
    #[allow(clippy::too_many_arguments)]
    fn try_lower_narrow_div_mod(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs_op: &MirOperand,
        rhs_const: Option<ConstInt>,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Option<(ValId, ScalarInfo)> {
        if dst_info.ty != Ty::I128
            || dst_info.is_raw_bits()
            || dst_info.ty.is_float()
            || dst_info.policy == ScalarPolicy::Bool
            || !is_narrow_int_info(lhs_info)
        {
            return None;
        }
        let rhs_proven = self.proven_operand_range(rhs_op);
        let (rhs_info, const_val) = if let Some(c) = rhs_const {
            let (info, val) = narrow_div_const_info(c, lhs_info)?;
            (info, Some(val))
        } else {
            let info = self.peek_operand_info(rhs_op, &cursor.block_vals)?;
            if !is_narrow_int_info(info) {
                return None;
            }
            (info, None)
        };
        let narrow_info = widest_int_op_info(lhs_info, rhs_info, lhs_info);
        if narrow_info.ty == Ty::I128 || narrow_info.ty.int_bits().is_none_or(|b| b > 64) {
            return None;
        }
        let rhs_known_not_neg_one = matches!(rhs_const, Some(c) if c != ConstInt::Neg(-1))
            || rhs_info.is_unsigned()
            || proven_not_neg_one(rhs_proven);
        if narrow_info.is_signed_int() && !rhs_known_not_neg_one {
            return None;
        }

        let rhs = if let Some(val) = const_val {
            self.emit_const(
                &mut cursor.insts,
                emit::encode_constant(narrow_info.ty, val),
            )
        } else {
            let (raw_rhs, raw_info) = self
                .lower_scalar_operand(rhs_op, cursor, completed_blocks, Some(narrow_info))
                .ok()?;
            let canon_rhs = self.canonicalize(&mut cursor.insts, raw_rhs, raw_info);
            self.widen_scalar(&mut cursor.insts, canon_rhs, raw_info, narrow_info.ty)
        };
        let canon_lhs = self.canonicalize(&mut cursor.insts, lhs, lhs_info);
        let lhs = self.widen_scalar(&mut cursor.insts, canon_lhs, lhs_info, narrow_info.ty);

        let is_modular_div = [lhs_info.policy, rhs_info.policy, dst_info.policy]
            .into_iter()
            .any(|p| {
                matches!(
                    p,
                    ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
                )
            });
        let rhs_known_nonzero = matches!(rhs_const, Some(ConstInt::Pos(_) | ConstInt::Neg(_)))
            || proven_nonzero(rhs_proven);
        self.emit_modular_div_zero_check(
            is_modular_div && !rhs_known_nonzero,
            rhs,
            narrow_info.ty,
            cursor,
            completed_blocks,
        );

        let iop = match (base_op, narrow_info.is_unsigned()) {
            (MirBinOp::Div, false) => IntBinOp::SDivFloor,
            (MirBinOp::Mod, false) => IntBinOp::SRemFloor,
            (MirBinOp::Div, true) => IntBinOp::UDiv,
            _ => IntBinOp::URem,
        };
        let out = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out, narrow_info.ty)],
            op: Op::IntBin { op: iop, lhs, rhs },
        });
        let out = self
            .try_finish_proven_div_mod(
                cursor,
                out,
                base_op,
                lhs_info,
                narrow_info,
                dst_info,
                rhs_const,
                None,
                rhs_proven,
            )
            .unwrap_or_else(|| {
                if dst_info.bit_width == 128
                    && (narrow_info.is_unsigned() || dst_info.is_signed_int())
                {
                    let conv = if narrow_info.is_unsigned() {
                        ConvertOp::ZExt
                    } else {
                        ConvertOp::SExt
                    };
                    self.emit_convert(&mut cursor.insts, conv, out, dst_info.ty)
                } else {
                    self.finish_scalar_to_dst(cursor, completed_blocks, out, narrow_info, dst_info)
                }
            });
        Some((out, dst_info))
    }

    fn emit_modular_div_zero_check(
        &mut self,
        needed: bool,
        rhs: ValId,
        ty: Ty,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) {
        if !needed {
            return;
        }
        let zero = self.emit_const(&mut cursor.insts, zero_constant(ty));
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_int_div_mod(
        &mut self,
        base_op: MirBinOp,
        lhs: ValId,
        rhs: ValId,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        rhs_const: Option<ConstInt>,
        lhs_proven: Option<MirIntRange>,
        rhs_proven: Option<MirIntRange>,
        is_modular_div: bool,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let rhs_known_nonzero = matches!(rhs_const, Some(ConstInt::Pos(_) | ConstInt::Neg(_)))
            || proven_nonzero(rhs_proven);
        // WHY: Non-modular divisions rely on the built-in `TrapKind::DivisionByZero`
        // contract of `SDivFloor`/`SRemFloor`/`UDiv`/`URem`; only modular divisions
        // with a possibly-zero divisor need an explicit pre-check to carry the
        // `MODULUS_DIVISION_FAILED` diagnostic message.
        self.emit_modular_div_zero_check(
            is_modular_div && !rhs_known_nonzero,
            rhs,
            lhs_info.ty,
            cursor,
            completed_blocks,
        );

        let iop = match (base_op, lhs_info.is_unsigned()) {
            (MirBinOp::Div, false) => IntBinOp::SDivFloor,
            (MirBinOp::Mod, false) => IntBinOp::SRemFloor,
            (MirBinOp::Div, true) => IntBinOp::UDiv,
            _ => IntBinOp::URem,
        };
        let rhs_may_be_neg_one = rhs_const.is_none_or(|c| matches!(c, ConstInt::Neg(-1)))
            && !proven_not_neg_one(rhs_proven);
        let lhs_may_be_min = match scalar_int_range(lhs_info) {
            Some(IntRange::Signed(min, _)) => lhs_proven.is_none_or(|r| r.min <= min),
            _ => true,
        };
        if rhs_may_be_neg_one
            && lhs_may_be_min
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
            let out = self
                .try_finish_proven_div_mod(
                    cursor, out, base_op, lhs_info, lhs_info, dst_info, rhs_const, lhs_proven,
                    rhs_proven,
                )
                .unwrap_or_else(|| {
                    self.finish_scalar_to_dst(cursor, completed_blocks, out, lhs_info, dst_info)
                });
            Ok((out, dst_info))
        }
    }
}

#[cfg(test)]
#[path = "pow2_div_test.rs"]
mod pow2_div_test;
