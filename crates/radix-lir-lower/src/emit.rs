//! Expansions that stay inside schema 1: narrow widths, overflow multiply, compares, converts.

use super::{
    Block, BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, carrier_ty, refuse,
    zero_constant,
};
use crate::aggregate::LoweredValue;
use radix_lir::{
    BitOp, BlockHint, BlockId, CmpOp, Constant, ConvertOp, Inst, IntOvfOp, Op, RoundingMode,
    SwitchCase, Term, TrapKind, Ty, ValId,
};
use radix_mir::{
    MirBinOp, MirBlockId, MirCallee, MirConstant, MirConversionFlavor, MirFunctionId, MirIntrinsic,
    MirOperand, MirPlace, MirRuntimeCall, MirSwitchCase,
};

impl FnLowerer<'_> {
    pub(super) fn emit_tagged(&mut self, insts: &mut Vec<Inst>, ty: Ty, op: Op) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, ty)],
            op,
        });
        v
    }

    pub(super) fn emit_cmp(
        &mut self,
        insts: &mut Vec<Inst>,
        op: CmpOp,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        self.emit_tagged(insts, Ty::I8, Op::Cmp { op, lhs, rhs })
    }

    pub(super) fn emit_bit(
        &mut self,
        insts: &mut Vec<Inst>,
        op: BitOp,
        ty: Ty,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        self.emit_tagged(insts, ty, Op::Bit { op, lhs, rhs })
    }

    pub(super) fn emit_select(
        &mut self,
        insts: &mut Vec<Inst>,
        ty: Ty,
        cond: ValId,
        when_true: ValId,
        when_false: ValId,
    ) -> ValId {
        self.emit_tagged(
            insts,
            ty,
            Op::Select {
                cond,
                when_true,
                when_false,
            },
        )
    }

    pub(super) fn emit_convert(
        &mut self,
        insts: &mut Vec<Inst>,
        op: ConvertOp,
        src: ValId,
        dst: Ty,
    ) -> ValId {
        self.emit_tagged(insts, dst, Op::Convert { op, src, dst })
    }

    /// Mask unsigned/bits or sign-extend signed into the carrier.
    pub(super) fn canonicalize(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
    ) -> ValId {
        let Some(cbits) = info.ty.int_bits() else {
            return val;
        };
        let width = u32::from(info.bit_width);
        if width == 0
            || width >= cbits
            || matches!(info.policy, ScalarPolicy::Bool | ScalarPolicy::Float)
        {
            return val;
        }
        if info.is_signed_int() {
            let k = self.emit_const(
                insts,
                super::int_constant(info.ty, i64::from(cbits - width)),
            );
            let shifted = self.emit_bit(insts, BitOp::Shl, info.ty, val, k);
            self.emit_bit(insts, BitOp::AShr, info.ty, shifted, k)
        } else {
            let mask = (1i128 << width) - 1;
            let mask_c = encode_constant(info.ty, mask);
            let m = self.emit_const(insts, mask_c);
            self.emit_bit(insts, BitOp::And, info.ty, val, m)
        }
    }

    pub(super) fn emit_mul_ovf(
        &mut self,
        insts: &mut Vec<Inst>,
        ty: Ty,
        lhs: ValId,
        rhs: ValId,
        unsigned: bool,
    ) -> Result<(ValId, ValId), LowerError> {
        let op = if unsigned {
            IntOvfOp::UMulOvf
        } else {
            IntOvfOp::SMulOvf
        };
        let prod = self.alloc_val();
        let ovf = self.alloc_val();
        insts.push(Inst {
            results: vec![(prod, ty), (ovf, Ty::I8)],
            op: Op::IntBinOvf { op, lhs, rhs },
        });
        Ok((prod, ovf))
    }

    /// Saturating multiply: overflow select, then a width clamp when the carrier is wider.
    pub(super) fn emit_sat_mul(
        &mut self,
        insts: &mut Vec<Inst>,
        lhs: ValId,
        rhs: ValId,
        info: ScalarInfo,
    ) -> Result<ValId, LowerError> {
        let (prod, ovf) = self.emit_mul_ovf(insts, info.ty, lhs, rhs, info.is_unsigned())?;
        let clamped = if info.is_unsigned() || info.is_raw_bits() {
            let max = self.emit_const(insts, width_max_constant(info));
            self.emit_select(insts, info.ty, ovf, max, prod)
        } else {
            let zero = self.emit_const(insts, zero_constant(info.ty));
            let xored = self.emit_bit(insts, BitOp::Xor, info.ty, lhs, rhs);
            let neg = self.emit_cmp(insts, CmpOp::SLt, xored, zero);
            let min = self.emit_const(insts, width_min_constant(info));
            let max = self.emit_const(insts, width_max_constant(info));
            let clamp = self.emit_select(insts, info.ty, neg, min, max);
            self.emit_select(insts, info.ty, ovf, clamp, prod)
        };
        Ok(self.clamp_to_width(insts, clamped, info, false))
    }

    /// Clamp a carrier result into `[MIN_w, MAX_w]`. `already_canonical` skips a second mask.
    pub(super) fn clamp_to_width(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
        _already: bool,
    ) -> ValId {
        let Some(cbits) = info.ty.int_bits() else {
            return val;
        };
        if u32::from(info.bit_width) >= cbits {
            return val;
        }
        let min = self.emit_const(insts, width_min_constant(info));
        let max = self.emit_const(insts, width_max_constant(info));
        let (lt_op, gt_op) = if info.is_signed_int() {
            (CmpOp::SLt, CmpOp::SGt)
        } else {
            (CmpOp::ULt, CmpOp::UGt)
        };
        let below = self.emit_cmp(insts, lt_op, val, min);
        let above = self.emit_cmp(insts, gt_op, val, max);
        let raised = self.emit_select(insts, info.ty, below, min, val);
        self.emit_select(insts, info.ty, above, max, raised)
    }

    pub(super) fn emit_range_trap(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        info: ScalarInfo,
    ) {
        let Some(cbits) = info.ty.int_bits() else {
            return;
        };
        if u32::from(info.bit_width) >= cbits {
            return;
        }
        let min = self.emit_const(&mut cursor.insts, width_min_constant(info));
        let max = self.emit_const(&mut cursor.insts, width_max_constant(info));
        let (lt_op, gt_op) = if info.is_signed_int() {
            (CmpOp::SLt, CmpOp::SGt)
        } else {
            (CmpOp::ULt, CmpOp::UGt)
        };
        let below = self.emit_cmp(&mut cursor.insts, lt_op, val, min);
        let above = self.emit_cmp(&mut cursor.insts, gt_op, val, max);
        let out = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
        self.emit_trap_branch(cursor, completed, out, TrapKind::StoreOverflow);
    }

    pub(super) fn fit_extend(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        from: ScalarInfo,
        to_ty: Ty,
    ) -> ValId {
        if from.ty == to_ty {
            return val;
        }
        let op = match (from.ty.int_bits(), to_ty.int_bits(), from.is_signed_int()) {
            (Some(a), Some(b), true) if a < b => ConvertOp::SExt,
            (Some(a), Some(b), _) if a < b => ConvertOp::ZExt,
            (Some(a), Some(b), _) if a > b => ConvertOp::Trunc,
            _ => return val,
        };
        self.emit_convert(insts, op, val, to_ty)
    }

    /// Widen a scalar to a wider carrier without ever truncating or demoting.
    pub(super) fn widen_scalar(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        from: ScalarInfo,
        to_ty: Ty,
    ) -> ValId {
        if from.ty == to_ty {
            return val;
        }
        if from.ty == Ty::F32 && to_ty == Ty::F64 {
            return self.emit_convert(insts, ConvertOp::FloatPromote, val, Ty::F64);
        }
        if let (Some(a), Some(b)) = (from.ty.int_bits(), to_ty.int_bits())
            && a < b
        {
            let op = if from.is_signed_int() {
                ConvertOp::SExt
            } else {
                ConvertOp::ZExt
            };
            return self.emit_convert(insts, op, val, to_ty);
        }
        val
    }

    /// Apply `dst_info`'s store policy at `op_info`'s width before narrowing to `dst_info.ty`,
    /// or widen if `op_info.ty` is narrower than `dst_info.ty`.
    pub(super) fn finish_scalar_to_dst(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
    ) -> ValId {
        if op_info.ty == dst_info.ty {
            if op_info.is_signed_int() != dst_info.is_signed_int() && op_info.ty.is_int() {
                let zero = self.emit_const(&mut cursor.insts, zero_constant(op_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, zero);
                match dst_info.policy {
                    ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                        self.emit_trap_branch(cursor, completed, neg, TrapKind::StoreOverflow);
                    }
                    ScalarPolicy::SaturatingUnsigned => {
                        let clamped =
                            self.emit_select(&mut cursor.insts, dst_info.ty, neg, zero, val);
                        return self.clamp_to_width(&mut cursor.insts, clamped, dst_info, false);
                    }
                    ScalarPolicy::SaturatingSigned => {
                        let max = self.emit_const(&mut cursor.insts, width_max_constant(dst_info));
                        let clamped =
                            self.emit_select(&mut cursor.insts, dst_info.ty, neg, max, val);
                        return self.clamp_to_width(&mut cursor.insts, clamped, dst_info, false);
                    }
                    _ => {}
                }
            }
            return match dst_info.policy {
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                    self.emit_range_trap(cursor, completed, val, dst_info);
                    self.canonicalize(&mut cursor.insts, val, dst_info)
                }
                ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                    self.clamp_to_width(&mut cursor.insts, val, dst_info, false)
                }
                ScalarPolicy::WrappingSigned
                | ScalarPolicy::WrappingUnsigned
                | ScalarPolicy::Bits => self.canonicalize(&mut cursor.insts, val, dst_info),
                ScalarPolicy::Float | ScalarPolicy::Bool => val,
            };
        }

        if op_info.ty == Ty::F64 && dst_info.ty == Ty::F32 {
            return self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, val, Ty::F32);
        }
        if op_info.ty == Ty::F32 && dst_info.ty == Ty::F64 {
            return self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, val, Ty::F64);
        }

        let (Some(op_bits), Some(dst_bits)) = (op_info.ty.int_bits(), dst_info.ty.int_bits())
        else {
            return val;
        };

        if op_bits < dst_bits {
            let widened = self.widen_scalar(&mut cursor.insts, val, op_info, dst_info.ty);
            if op_info.is_signed_int() && dst_info.is_unsigned() {
                let zero = self.emit_const(&mut cursor.insts, zero_constant(dst_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, widened, zero);
                match dst_info.policy {
                    ScalarPolicy::TrappingUnsigned => {
                        self.emit_trap_branch(cursor, completed, neg, TrapKind::StoreOverflow);
                    }
                    ScalarPolicy::SaturatingUnsigned => {
                        let clamped =
                            self.emit_select(&mut cursor.insts, dst_info.ty, neg, zero, widened);
                        return self.clamp_to_width(&mut cursor.insts, clamped, dst_info, false);
                    }
                    _ => {}
                }
            }
            return self.finish_scalar_to_dst(
                cursor,
                completed,
                widened,
                ScalarInfo {
                    ty: dst_info.ty,
                    policy: dst_info.policy,
                    bit_width: dst_info.bit_width,
                },
                dst_info,
            );
        }

        // `op_bits > dst_bits`: enforce `dst_info` range/saturation at `op_info.ty` before truncating.
        let Some((lo, hi)) = dst_info.int_range() else {
            return self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val, dst_info.ty);
        };
        match dst_info.policy {
            ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                let oob = if op_info.is_unsigned() {
                    let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                    self.emit_cmp(&mut cursor.insts, CmpOp::UGt, val, hi_c)
                } else {
                    let lo_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, lo));
                    let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                    let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, lo_c);
                    let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val, hi_c);
                    self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above)
                };
                self.emit_trap_branch(cursor, completed, oob, TrapKind::StoreOverflow);
                let narrowed =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val, dst_info.ty);
                self.canonicalize(&mut cursor.insts, narrowed, dst_info)
            }
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                let clamped = if op_info.is_unsigned() {
                    let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                    let above = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, val, hi_c);
                    self.emit_select(&mut cursor.insts, op_info.ty, above, hi_c, val)
                } else {
                    let lo_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, lo));
                    let hi_c = self.emit_const(&mut cursor.insts, encode_constant(op_info.ty, hi));
                    let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, lo_c);
                    let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val, hi_c);
                    let raised = self.emit_select(&mut cursor.insts, op_info.ty, below, lo_c, val);
                    self.emit_select(&mut cursor.insts, op_info.ty, above, hi_c, raised)
                };
                self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, clamped, dst_info.ty)
            }
            ScalarPolicy::WrappingSigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::Bits
            | ScalarPolicy::Bool => {
                let narrowed =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val, dst_info.ty);
                self.canonicalize(&mut cursor.insts, narrowed, dst_info)
            }
            ScalarPolicy::Float => val,
        }
    }

    pub(super) fn lower_relu(
        &mut self,
        insts: &mut Vec<Inst>,
        src: ValId,
        info: ScalarInfo,
    ) -> Result<ValId, LowerError> {
        match info.policy {
            ScalarPolicy::Float => {
                let zero = self.emit_const(insts, zero_constant(info.ty));
                let pos = self.emit_cmp(insts, CmpOp::FGt, src, zero);
                Ok(self.emit_select(insts, info.ty, pos, src, zero))
            }
            ScalarPolicy::TrappingSigned
            | ScalarPolicy::WrappingSigned
            | ScalarPolicy::SaturatingSigned => {
                let zero = self.emit_const(insts, zero_constant(info.ty));
                let pos = self.emit_cmp(insts, CmpOp::SGt, src, zero);
                Ok(self.emit_select(insts, info.ty, pos, src, zero))
            }
            ScalarPolicy::TrappingUnsigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::SaturatingUnsigned
            | ScalarPolicy::Bits
            | ScalarPolicy::Bool => Ok(src),
        }
    }

    pub(super) fn lower_cmp(
        &mut self,
        op: MirBinOp,
        mut lhs: ValId,
        mut rhs: ValId,
        lhs_info: ScalarInfo,
        rhs_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        if lhs_info.ty.is_float() || rhs_info.ty.is_float() {
            if !lhs_info.ty.is_float() || !rhs_info.ty.is_float() {
                return Err(refuse("mixed-int-float-cmp", &self.name));
            }
            if lhs_info.ty != rhs_info.ty {
                if lhs_info.ty == Ty::F32 {
                    lhs = self.emit_convert(insts, ConvertOp::FloatPromote, lhs, Ty::F64);
                }
                if rhs_info.ty == Ty::F32 {
                    rhs = self.emit_convert(insts, ConvertOp::FloatPromote, rhs, Ty::F64);
                }
            }
            let cmp = match op {
                MirBinOp::Eq => CmpOp::FEq,
                MirBinOp::NotEq => CmpOp::FNe,
                MirBinOp::Lt => CmpOp::FLt,
                MirBinOp::Gt => CmpOp::FGt,
                MirBinOp::LtEq => CmpOp::FLe,
                MirBinOp::GtEq => CmpOp::FGe,
                _ => return Err(refuse("cmp-op", &self.name)),
            };
            return Ok(self.emit_cmp(insts, cmp, lhs, rhs));
        }
        let mixed = lhs_info.is_signed_int() != rhs_info.is_signed_int();
        if mixed {
            return self.cmp_mixed_sign(op, lhs, rhs, lhs_info, rhs_info, insts);
        }
        let wide = lhs_info.bit_width.max(rhs_info.bit_width);
        let Some(ty) = carrier_ty(wide) else {
            return Err(refuse("wide-int-width", &self.name));
        };
        lhs = self.fit_extend(insts, lhs, lhs_info, ty);
        rhs = self.fit_extend(insts, rhs, rhs_info, ty);
        let unsigned = lhs_info.is_unsigned()
            || lhs_info.is_raw_bits()
            || lhs_info.policy == ScalarPolicy::Bool;
        let cmp = match (op, unsigned) {
            (MirBinOp::Eq, _) => CmpOp::Eq,
            (MirBinOp::NotEq, _) => CmpOp::Ne,
            (MirBinOp::Lt, false) => CmpOp::SLt,
            (MirBinOp::Gt, false) => CmpOp::SGt,
            (MirBinOp::LtEq, false) => CmpOp::SLe,
            (MirBinOp::GtEq, false) => CmpOp::SGe,
            (MirBinOp::Lt, true) => CmpOp::ULt,
            (MirBinOp::Gt, true) => CmpOp::UGt,
            (MirBinOp::LtEq, true) => CmpOp::ULe,
            (MirBinOp::GtEq, true) => CmpOp::UGe,
            _ => return Err(refuse("cmp-op", &self.name)),
        };
        Ok(self.emit_cmp(insts, cmp, lhs, rhs))
    }

    fn cmp_mixed_sign(
        &mut self,
        op: MirBinOp,
        lhs: ValId,
        rhs: ValId,
        lhs_info: ScalarInfo,
        rhs_info: ScalarInfo,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        let (signed, unsigned, s_info, u_info, signed_on_left) = if lhs_info.is_signed_int() {
            (lhs, rhs, lhs_info, rhs_info, true)
        } else {
            (rhs, lhs, rhs_info, lhs_info, false)
        };
        let wide_bits = s_info.bit_width.max(u_info.bit_width);
        let Some(ty) = carrier_ty(wide_bits) else {
            return Err(refuse("wide-int-width", &self.name));
        };
        let s_w = self.fit_extend(insts, signed, s_info, ty);
        let u_w = self.fit_extend(insts, unsigned, u_info, ty);
        let zero_s = self.emit_const(insts, zero_constant(s_info.ty));
        let neg = self.emit_cmp(insts, CmpOp::SLt, signed, zero_s);
        let one = self.emit_const(insts, Constant::I8(1));
        let zero_b = self.emit_const(insts, Constant::I8(0));
        let pos_eq = self.emit_cmp(insts, CmpOp::Eq, s_w, u_w);
        let pos_ne = self.emit_cmp(insts, CmpOp::Ne, s_w, u_w);
        let pos_lt = self.emit_cmp(insts, CmpOp::ULt, s_w, u_w);
        let pos_gt = self.emit_cmp(insts, CmpOp::UGt, s_w, u_w);
        let pos_le = self.emit_cmp(insts, CmpOp::ULe, s_w, u_w);
        let pos_ge = self.emit_cmp(insts, CmpOp::UGe, s_w, u_w);
        // Predicates are expressed as signed ? unsigned.
        let (neg_val, pos_val) = match op {
            MirBinOp::Eq => (zero_b, pos_eq),
            MirBinOp::NotEq => (one, pos_ne),
            MirBinOp::Lt => (one, pos_lt),
            MirBinOp::Gt => (zero_b, pos_gt),
            MirBinOp::LtEq => (one, pos_le),
            MirBinOp::GtEq => (zero_b, pos_ge),
            _ => return Err(refuse("cmp-op", &self.name)),
        };
        let mut as_signed_left = self.emit_select(insts, Ty::I8, neg, neg_val, pos_val);
        if !signed_on_left {
            // Unsigned ? signed is the swapped predicate.
            as_signed_left = match op {
                MirBinOp::Eq | MirBinOp::NotEq => as_signed_left,
                MirBinOp::Lt => {
                    self.cmp_mixed_sign(MirBinOp::Gt, rhs, lhs, rhs_info, lhs_info, insts)?
                }
                MirBinOp::Gt => {
                    self.cmp_mixed_sign(MirBinOp::Lt, rhs, lhs, rhs_info, lhs_info, insts)?
                }
                MirBinOp::LtEq => {
                    self.cmp_mixed_sign(MirBinOp::GtEq, rhs, lhs, rhs_info, lhs_info, insts)?
                }
                MirBinOp::GtEq => {
                    self.cmp_mixed_sign(MirBinOp::LtEq, rhs, lhs, rhs_info, lhs_info, insts)?
                }
                _ => return Err(refuse("cmp-op", &self.name)),
            };
        }
        Ok(as_signed_left)
    }

    pub(super) fn lower_switch(
        &mut self,
        value: &MirOperand,
        cases: &[MirSwitchCase],
        default: MirBlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let (mut scrut, info) = self.lower_scalar_operand(value, cursor, completed, None)?;
        let default_bb = self.resolve_block(default)?;
        if info.ty.is_float() {
            return self.float_switch(scrut, info, cases, default_bb, cursor);
        }
        if info.bit_width > 64 {
            return Err(refuse("wide-int-switch", &self.name));
        }
        if (info.is_unsigned() || info.is_raw_bits()) && info.ty != Ty::I64 {
            scrut = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, scrut, Ty::I64);
        }
        let mut lir_cases = Vec::new();
        for case in cases {
            let raw = match &case.value {
                MirConstant::Int(n) => i128::from(*n),
                MirConstant::UInt(n) => i128::from(*n),
                MirConstant::Bool(b) => i128::from(*b),
                MirConstant::Float(_) => {
                    return Err(refuse("non-int-switch-case", &self.name));
                }
                other => return Err(refuse(switch_constant_kind(other), &self.name)),
            };
            if let Some((lo, hi)) = info.int_range()
                && (raw < lo || raw > hi)
            {
                continue;
            }
            let value = i64::try_from(raw).unwrap_or(i64::MAX);
            lir_cases.push(SwitchCase {
                value,
                target: self.resolve_block(case.target)?,
                args: vec![],
            });
        }
        Ok(Term::Switch {
            val: scrut,
            cases: lir_cases,
            default_bb,
            default_args: vec![],
        })
    }

    fn float_switch(
        &mut self,
        scrut: ValId,
        info: ScalarInfo,
        cases: &[MirSwitchCase],
        default_bb: BlockId,
        _cursor: &mut BlockCursor,
    ) -> Result<Term, LowerError> {
        if cases.is_empty() {
            return Ok(Term::Jump {
                target: default_bb,
                args: vec![],
            });
        }
        let mut next = default_bb;
        for case in cases.iter().rev() {
            let MirConstant::Float(bits) = case.value else {
                return Err(refuse(switch_constant_kind(&case.value), &self.name));
            };
            let bb = self.alloc_block();
            let mut insts = Vec::new();
            let c = if info.ty == Ty::F32 {
                self.emit_const(&mut insts, Constant::F32(bits as f32))
            } else {
                self.emit_const(&mut insts, Constant::F64(bits))
            };
            let eq = self.emit_cmp(&mut insts, CmpOp::FEq, scrut, c);
            let target = self.resolve_block(case.target)?;
            self.extra_blocks.push(Block {
                id: bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts,
                term: Term::Branch {
                    cond: eq,
                    then_bb: target,
                    then_args: vec![],
                    else_bb: next,
                    else_args: vec![],
                },
            });
            next = bb;
        }
        Ok(Term::Jump {
            target: next,
            args: vec![],
        })
    }

    pub(super) fn lower_runtime(
        &mut self,
        destination: &Option<MirPlace>,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match &call.intrinsic {
            MirIntrinsic::Assert => self.lower_assert(&call.args, cursor, completed),
            MirIntrinsic::Convert(conv) => {
                self.lower_convert(destination, conv, &call.args, cursor, completed)
            }
            MirIntrinsic::Panic | MirIntrinsic::Abort => {
                self.lower_panic(&call.args, cursor, completed)
            }
            MirIntrinsic::TypeCheck(op) => {
                self.lower_type_check(destination, op, &call.args, cursor, completed)
            }
            MirIntrinsic::FormatString { template } => {
                self.lower_format_string(destination, *template, &call.args, cursor, completed)
            }
            MirIntrinsic::FormatValue { spec } => {
                self.lower_format_value(destination, *spec, &call.args, cursor, completed)
            }
            MirIntrinsic::ChannelOpen => {
                self.lower_channel_open(destination, &call.args, cursor, completed)
            }
            MirIntrinsic::ChannelSetOpener => {
                self.lower_channel_set_opener(&call.args, cursor, completed)
            }
            MirIntrinsic::Channel(op) => self.lower_channel_op(op, &call.args, cursor, completed),
            MirIntrinsic::Collection(op) => self.lower_collection_op(
                destination,
                op,
                &call.args,
                call.return_ty,
                cursor,
                completed,
            ),
            other => Err(refuse(intrinsic_family(other), &self.name)),
        }
    }

    fn lower_assert(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if args.is_empty() || args.len() > 2 {
            return Err(refuse("runtime-call-assert", &self.name));
        }
        if args.len() == 2 && !matches!(args[1], MirOperand::Constant(MirConstant::String(_))) {
            return Err(refuse("runtime-call-assert", &self.name));
        }
        let (cond, _) = self.lower_scalar_operand(
            args.first()
                .ok_or_else(|| refuse("runtime-call-assert", &self.name))?,
            cursor,
            completed,
            None,
        )?;
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let fail = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, cond, zero);
        self.emit_trap_branch(cursor, completed, fail, TrapKind::ProgramLogic);
        Ok(())
    }

    fn lower_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &radix_mir::MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if self.try_lower_handle_convert(destination, conv, args, cursor, completed)? {
            return Ok(());
        }
        if conv.recovery.is_some()
            || conv.recovery_block.is_some()
            || !conv.struct_defaults.is_empty()
            || matches!(conv.flavor, MirConversionFlavor::Shaped)
        {
            return Err(refuse("runtime-call-convert", &self.name));
        }
        let Some(src_info) = super::classify_type(self.types, conv.source_ty, &self.name)? else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let Some(dst_info) = super::classify_type(self.types, conv.target_ty, &self.name)? else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let Some(arg) = args.first() else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let (src, _) = self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        let val = if !src_info.ty.is_float() && !dst_info.ty.is_float() {
            self.finish_scalar_to_dst(cursor, completed, src, src_info, dst_info)
        } else {
            let val = self.emit_scalar_convert(&mut cursor.insts, src, src_info, dst_info, conv)?;
            if matches!(
                dst_info.policy,
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
            ) {
                self.emit_range_trap(cursor, completed, val, dst_info);
            }
            val
        };
        if let Some(dest) = destination {
            let resolved = self.resolve_place_typed(dest, cursor, completed)?;
            self.write_resolved_place(
                resolved,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    fn emit_scalar_convert(
        &mut self,
        insts: &mut Vec<Inst>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        conv: &radix_mir::MirConversion,
    ) -> Result<ValId, LowerError> {
        if src_info.ty.is_float() && dst_info.ty.is_float() {
            let op = if src_info.ty == Ty::F32 && dst_info.ty == Ty::F64 {
                ConvertOp::FloatPromote
            } else if src_info.ty == Ty::F64 && dst_info.ty == Ty::F32 {
                ConvertOp::FloatDemote
            } else {
                return Ok(src);
            };
            return Ok(self.emit_convert(insts, op, src, dst_info.ty));
        }
        if !src_info.ty.is_float() && dst_info.ty.is_float() {
            let op = if src_info.is_signed_int() {
                ConvertOp::SIntToFloat
            } else {
                ConvertOp::UIntToFloat
            };
            let widened = if src_info.ty == Ty::I64 || src_info.ty == Ty::I32 {
                src
            } else {
                self.fit_extend(insts, src, src_info, Ty::I32)
            };
            return Ok(self.emit_convert(insts, op, widened, dst_info.ty));
        }
        if src_info.ty.is_float() && !dst_info.ty.is_float() {
            let names = self.param_names(&conv.params)?;
            let mode = rounding_from_params(&names)
                .map_err(|()| refuse("runtime-call-convert", &self.name))?;
            let op = if dst_info.is_signed_int() {
                ConvertOp::FloatToSInt(mode)
            } else {
                ConvertOp::FloatToUInt(mode)
            };
            let carrier = if dst_info.ty.int_bits().unwrap_or(32) < 32 {
                Ty::I32
            } else {
                dst_info.ty
            };
            let wide = self.emit_convert(insts, op, src, carrier);
            let narrowed = if carrier == dst_info.ty {
                wide
            } else {
                self.emit_convert(insts, ConvertOp::Trunc, wide, dst_info.ty)
            };
            return Ok(self.finish_int_policy(insts, narrowed, dst_info));
        }
        let extended = self.fit_extend(insts, src, src_info, dst_info.ty);
        Ok(self.finish_int_policy(insts, extended, dst_info))
    }

    fn finish_int_policy(&mut self, insts: &mut Vec<Inst>, val: ValId, info: ScalarInfo) -> ValId {
        match info.policy {
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                self.clamp_to_width(insts, val, info, false)
            }
            _ => self.canonicalize(insts, val, info),
        }
    }

    fn param_names(&self, params: &[radix_lexer::Symbol]) -> Result<Vec<String>, LowerError> {
        if params.is_empty() {
            return Ok(Vec::new());
        }
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        Ok(params
            .iter()
            .map(|sym| interner.resolve(*sym).to_owned())
            .collect())
    }

    /// In-range left-shift overflow: `(shifted >> count) != lhs`.
    pub(super) fn shl_roundtrip_mismatch(
        &mut self,
        insts: &mut Vec<Inst>,
        lhs: ValId,
        shifted: ValId,
        count: ValId,
        info: ScalarInfo,
    ) -> ValId {
        let op = if info.is_signed_int() {
            BitOp::AShr
        } else {
            BitOp::LShr
        };
        let back = self.emit_bit(insts, op, info.ty, shifted, count);
        self.emit_cmp(insts, CmpOp::Ne, back, lhs)
    }
}

pub(super) fn encode_constant(ty: Ty, value: i128) -> Constant {
    let cbits = ty.int_bits().unwrap_or(64);
    let shift = 128 - cbits;
    let signed = (value << shift) >> shift;
    match ty {
        Ty::I8 => Constant::I8(i8::try_from(signed).unwrap_or(0)),
        Ty::I16 => Constant::I16(i16::try_from(signed).unwrap_or(0)),
        Ty::I32 => Constant::I32(i32::try_from(signed).unwrap_or(0)),
        Ty::I64 => Constant::I64(i64::try_from(signed).unwrap_or(0)),
        Ty::I128 => Constant::I128(signed),
        _ => zero_constant(ty),
    }
}

pub(super) fn width_min_constant(info: ScalarInfo) -> Constant {
    if info.is_signed_int() {
        let w = u32::from(info.bit_width.max(1));
        encode_constant(info.ty, -1i128 << (w - 1))
    } else {
        zero_constant(info.ty)
    }
}

pub(super) fn width_max_constant(info: ScalarInfo) -> Constant {
    let w = u32::from(info.bit_width);
    if info.is_signed_int() {
        if w >= 128 {
            Constant::I128(i128::MAX)
        } else {
            encode_constant(info.ty, (1i128 << (w - 1)) - 1)
        }
    } else if w >= 128 {
        Constant::I128(-1)
    } else if w == 64 && info.ty == Ty::I64 {
        Constant::I64(-1)
    } else {
        encode_constant(info.ty, (1i128 << w) - 1)
    }
}

pub(super) fn constant_in_range(
    info: ScalarInfo,
    value: i128,
    feature: &'static str,
    name: &str,
) -> Result<Constant, LowerError> {
    if info.is_unsigned() && info.bit_width == 128 {
        if value < 0 {
            return Err(LowerError::Unsupported {
                feature,
                context: format!("{name} value {value} is negative for u128"),
            });
        }
        return Ok(Constant::I128(value));
    }
    let Some((lo, hi)) = info.int_range() else {
        return Err(refuse(feature, name));
    };
    if value < lo || value > hi {
        return Err(LowerError::Unsupported {
            feature,
            context: format!("{name} value {value} not in [{lo}, {hi}]"),
        });
    }
    Ok(encode_constant(info.ty, value))
}

pub(super) fn resolve_callee(
    callee: &MirCallee,
    def_index: &std::collections::HashMap<radix_hir::DefId, MirFunctionId>,
    try_call: bool,
    name: &str,
) -> Result<MirFunctionId, LowerError> {
    match callee {
        MirCallee::Function(id) => Ok(*id),
        MirCallee::Definition { source, type_args } => {
            if !type_args.is_empty() {
                return Err(refuse("generic-definition-call", name));
            }
            def_index
                .get(source)
                .copied()
                .ok_or_else(|| refuse("external-definition-call", name))
        }
        MirCallee::Closure(_) => Err(refuse(
            if try_call {
                "closure-try-call"
            } else {
                "closure-call"
            },
            name,
        )),
        MirCallee::Value(_) => Err(refuse(
            if try_call {
                "indirect-try-call"
            } else {
                "indirect-call"
            },
            name,
        )),
    }
}

pub(super) fn intrinsic_family(intrinsic: &MirIntrinsic) -> &'static str {
    match intrinsic {
        MirIntrinsic::Collection(_) => "runtime-call-collection",
        MirIntrinsic::FormatString { .. } | MirIntrinsic::FormatValue { .. } => {
            "runtime-call-format"
        }
        MirIntrinsic::Panic | MirIntrinsic::Abort => "runtime-call-panic",
        MirIntrinsic::Provider(_) => "runtime-call-provider",
        MirIntrinsic::Pow => "runtime-call-pow",
        MirIntrinsic::Atomic(_) => "runtime-call-atomic",
        MirIntrinsic::Convert(_) => "runtime-call-convert",
        MirIntrinsic::Assert => "runtime-call-assert",
        MirIntrinsic::DeviceBlock(_) => "runtime-call-device",
        MirIntrinsic::CharClassification(_) => "runtime-call-char",
        MirIntrinsic::TextBytesView => "runtime-call-text",
        MirIntrinsic::ChannelOpen | MirIntrinsic::ChannelSetOpener | MirIntrinsic::Channel(_) => {
            "runtime-call-channel"
        }
        MirIntrinsic::ReadAll => "runtime-call-read",
        MirIntrinsic::Suspend => "runtime-call-suspend",
        MirIntrinsic::GpuBuiltin(_) => "runtime-call-gpu",
        MirIntrinsic::CursorStream(_) => "runtime-call-cursor",
        MirIntrinsic::Gradient(_) => "runtime-call-gradient",
        MirIntrinsic::TypeCheck(_) => "runtime-call-type-check",
        MirIntrinsic::TensorShapeCheck(_)
        | MirIntrinsic::TensorShapeSize(_)
        | MirIntrinsic::TensorEdgePolicy(_)
        | MirIntrinsic::TensorLift(_)
        | MirIntrinsic::TensorPermute(_)
        | MirIntrinsic::ScaledContraction(_)
        | MirIntrinsic::RoutedContraction(_) => "runtime-call-tensor",
        MirIntrinsic::ThreadReduce(_) => "runtime-call-thread",
        MirIntrinsic::Scan(_) => "runtime-call-scan",
        MirIntrinsic::Duplicate => "runtime-call-duplicate",
        MirIntrinsic::VectorOp(_) => "runtime-call-vector",
        MirIntrinsic::EligibilityScope(_) => "runtime-call-eligibility",
        MirIntrinsic::Complex(_) => "runtime-call-complex",
        MirIntrinsic::WordBit(_) => "runtime-call-word-bit",
        MirIntrinsic::ShapedCompare(_) => "runtime-call-shaped",
        MirIntrinsic::HostLaneLaunch(_) => "runtime-call-host-lane",
    }
}

pub(super) fn switch_constant_kind(c: &MirConstant) -> &'static str {
    match c {
        MirConstant::String(_) => "switch-string",
        MirConstant::Ascii(_) => "switch-ascii",
        MirConstant::Bytes(_) => "switch-bytes",
        MirConstant::Regex { .. } => "switch-regex",
        MirConstant::Nil => "switch-nil",
        MirConstant::Unit => "switch-unit",
        MirConstant::Magnus(_) => "switch-magnus",
        MirConstant::Decimal { .. } => "switch-decimal",
        MirConstant::Function(_) => "switch-function",
        MirConstant::ShapeSize { .. } => "switch-shape-size",
        MirConstant::Int(_)
        | MirConstant::UInt(_)
        | MirConstant::Bool(_)
        | MirConstant::Float(_) => "non-int-switch-case",
        MirConstant::Rational { .. } => "rational-switch-case",
    }
}

pub(super) fn rounding_from_params(names: &[String]) -> Result<RoundingMode, ()> {
    if names.is_empty() {
        return Ok(RoundingMode::Trunc);
    }
    if names.len() == 1 {
        return RoundingMode::from_name(&names[0]).ok_or(());
    }
    Err(())
}
