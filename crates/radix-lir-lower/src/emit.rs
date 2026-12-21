//! Expansions that stay inside schema 1: narrow widths, overflow multiply, compares, converts.

use super::{
    Block, BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy,
    StoreTrapInfo, carrier_ty, refuse, zero_constant,
};
use crate::aggregate::LoweredValue;
use crate::layout::{HandleKind, ValueRepr, peel_aliases};
use radix_abi::TRAP_KIND_ABORT;
use radix_hir::HirStoreSite;
use radix_lir::{
    BitOp, BlockHint, BlockId, CmpOp, Constant, ConvertOp, FloatBinOp, Inst, IntBinOp, IntOvfOp,
    Op, RoundingMode, SwitchCase, Term, TrapKind, Ty, ValId,
};
use radix_mir::{
    MirBinOp, MirBlockId, MirConstant, MirConversionFlavor, MirIntrinsic, MirOperand, MirPlace,
    MirRuntimeCall, MirSwitchCase,
};
use radix_types::{FloatFormat, FloatPolicy, IntPolicy, NumericWidth, Primitive, Type, TypeId};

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
        self.emit_range_trap_with_store(
            cursor,
            completed,
            val,
            info,
            info,
            ScalarOverflowTrap::Bare,
        );
    }

    pub(super) fn emit_range_trap_with_store(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        val_info: ScalarInfo,
        dst_info: ScalarInfo,
        store_trap: ScalarOverflowTrap<'_>,
    ) {
        let Some(cbits) = dst_info.ty.int_bits() else {
            return;
        };
        if u32::from(dst_info.bit_width) >= cbits {
            return;
        }
        let min = self.emit_const(&mut cursor.insts, width_min_constant(dst_info));
        let max = self.emit_const(&mut cursor.insts, width_max_constant(dst_info));
        let (lt_op, gt_op) = if dst_info.is_signed_int() {
            (CmpOp::SLt, CmpOp::SGt)
        } else {
            (CmpOp::ULt, CmpOp::UGt)
        };
        let below = self.emit_cmp(&mut cursor.insts, lt_op, val, min);
        let above = self.emit_cmp(&mut cursor.insts, gt_op, val, max);
        let out = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
        self.emit_store_trap_branch(cursor, completed, out, val, val_info, store_trap);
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
        self.finish_scalar_to_dst_with_store(
            cursor,
            completed,
            val,
            op_info,
            dst_info,
            ScalarOverflowTrap::Bare,
        )
    }

    pub(super) fn finish_scalar_to_dst_with_store(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
        store_trap: ScalarOverflowTrap<'_>,
    ) -> ValId {
        if op_info.ty == dst_info.ty {
            if op_info.is_signed_int() != dst_info.is_signed_int() && op_info.ty.is_int() {
                let zero = self.emit_const(&mut cursor.insts, zero_constant(op_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, zero);
                match dst_info.policy {
                    ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                        self.emit_store_trap_branch(
                            cursor, completed, neg, val, op_info, store_trap,
                        );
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
                    self.emit_range_trap_with_store(
                        cursor, completed, val, op_info, dst_info, store_trap,
                    );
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
                        let widened_signed = ScalarInfo {
                            ty: dst_info.ty,
                            policy: ScalarPolicy::TrappingSigned,
                            bit_width: op_info.bit_width,
                        };
                        self.emit_store_trap_branch(
                            cursor,
                            completed,
                            neg,
                            widened,
                            widened_signed,
                            store_trap,
                        );
                    }
                    ScalarPolicy::SaturatingUnsigned => {
                        let clamped =
                            self.emit_select(&mut cursor.insts, dst_info.ty, neg, zero, widened);
                        return self.clamp_to_width(&mut cursor.insts, clamped, dst_info, false);
                    }
                    _ => {}
                }
            }
            return self.finish_scalar_to_dst_with_store(
                cursor,
                completed,
                widened,
                ScalarInfo {
                    ty: dst_info.ty,
                    policy: dst_info.policy,
                    bit_width: dst_info.bit_width,
                },
                dst_info,
                store_trap,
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
                self.emit_store_trap_branch(cursor, completed, oob, val, op_info, store_trap);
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
            return self.wide_cmp_scalars(op, lhs, lhs_info, rhs, rhs_info, insts);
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
            return self.wide_cmp_scalars(op, lhs, lhs_info, rhs, rhs_info, insts);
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
        if let Some(term) =
            self.try_lower_numeric_switch(value, cases, default, cursor, completed)?
        {
            return Ok(term);
        }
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
            MirIntrinsic::Panic | MirIntrinsic::Abort => self.lower_panic(
                &call.args,
                matches!(call.intrinsic, MirIntrinsic::Abort),
                cursor,
                completed,
            ),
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
            MirIntrinsic::Provider(provider) => self.lower_provider(
                destination,
                provider,
                &call.args,
                call.return_ty,
                cursor,
                completed,
            ),
            MirIntrinsic::Collection(op) => self.lower_collection_op(
                destination,
                op,
                &call.args,
                call.return_ty,
                cursor,
                completed,
            ),
            MirIntrinsic::ReadAll => self.lower_read_all(destination, cursor, completed),
            MirIntrinsic::CharClassification(kind) => {
                self.lower_char_classification(destination, *kind, &call.args, cursor, completed)
            }
            MirIntrinsic::TextBytesView => {
                self.lower_text_bytes_view(destination, &call.args, cursor, completed)
            }
            MirIntrinsic::Duplicate => {
                self.lower_duplicate(destination, &call.args, cursor, completed)
            }
            MirIntrinsic::Pow => self.lower_pow(destination, &call.args, cursor, completed),
            MirIntrinsic::WordBit(op) => self.lower_word_bit(
                destination,
                *op,
                call.return_ty,
                &call.args,
                cursor,
                completed,
            ),
            MirIntrinsic::ShapedCompare(cmp) => {
                self.lower_shaped_compare(destination, cmp, &call.args, cursor, completed)
            }
            MirIntrinsic::Complex(op) => self.lower_complex_intrinsic(
                destination,
                *op,
                call.return_ty,
                &call.args,
                cursor,
                completed,
            ),
            MirIntrinsic::Suspend => self.lower_suspend(destination, &call.args, cursor, completed),
            MirIntrinsic::CursorStream(stream) => {
                self.lower_cursor_stream(destination, stream, &call.args, cursor, completed)
            }
            MirIntrinsic::EligibilityScope(op) => self.lower_eligibility_scope(*op, cursor),
            MirIntrinsic::Atomic(op) => {
                self.lower_atomic(destination, *op, &call.args, cursor, completed)
            }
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
        if let Some(msg_arg) = args.get(1) {
            let is_text = matches!(msg_arg, MirOperand::Constant(MirConstant::String(_)))
                || matches!(
                    self.peek_operand_repr(msg_arg, &cursor.block_vals),
                    Some(ValueRepr::Handle(HandleKind::Text))
                );
            if !is_text {
                return Err(refuse("runtime-call-assert", &self.name));
            }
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

        let fail_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        let prev_id = cursor.cur_bb_id;
        let prev_params = std::mem::take(&mut cursor.cur_bb_params);
        let prev_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: prev_id,
            params: prev_params,
            hint: BlockHint::Normal,
            insts: prev_insts,
            term: Term::Branch {
                cond: fail,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });

        let mut fail_cursor = BlockCursor {
            cur_bb_id: fail_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let msg_ptr = match args.get(1) {
            Some(msg_arg) => {
                match self.lower_typed_operand(msg_arg, &mut fail_cursor, completed, None)? {
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    } => ptr,
                    _ => return Err(refuse("runtime-call-assert", &self.name)),
                }
            }
            None => {
                let data_id = self
                    .data
                    .intern_text(radix_runtime_contract::trap::text::ASSERTION_FAILED);
                self.emit_data_addr(&mut fail_cursor.insts, data_id)
            }
        };
        let import = self.imports.trap();
        let kind_val = self.emit_const(&mut fail_cursor.insts, Constant::I32(TRAP_KIND_ABORT));
        self.call_rt_import_void(&mut fail_cursor.insts, import, &[msg_ptr, kind_val]);
        self.extra_blocks.push(Block {
            id: fail_cursor.cur_bb_id,
            params: fail_cursor.cur_bb_params,
            hint: BlockHint::Cold,
            insts: fail_cursor.insts,
            term: Term::Trap {
                kind: TrapKind::ProgramLogic,
                site: 0,
            },
        });

        cursor.cur_bb_id = cont_bb;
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
        if self.try_lower_wide_convert(destination, conv, args, cursor, completed)? {
            return Ok(());
        }
        if self.try_lower_numeric_convert(destination, conv, args, cursor, completed)? {
            return Ok(());
        }
        if self.try_lower_extended_convert(destination, conv, args, cursor, completed)? {
            return Ok(());
        }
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
        let target_ty = conv.target_ty.semantic_id();
        let resolved_target = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        let source_ty = conv.source_ty.semantic_id();
        let resolved_source = peel_aliases(self.mir_ctx, source_ty).unwrap_or(source_ty);
        let Some(src_info) = super::classify_type(
            self.types,
            radix_mir::MirType::semantic(resolved_source),
            &self.name,
        )?
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let Some(dst_info) = super::classify_type(
            self.types,
            radix_mir::MirType::semantic(resolved_target),
            &self.name,
        )?
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let Some(arg) = args.first() else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let (src, _) = self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        let store_trap_info = conv.store.as_ref().map(|site| StoreTrapInfo {
            suffix: self.store_trap_suffix(site, resolved_target, dst_info, true),
            unsigned_slot: dst_info.is_unsigned(),
        });
        let overflow_trap = match store_trap_info.as_ref() {
            Some(info) => ScalarOverflowTrap::Store(info),
            None => ScalarOverflowTrap::ConversionOutOfRange,
        };
        let val = if !src_info.ty.is_float() && !dst_info.ty.is_float() {
            if let Type::RangedInt { policy, lo, hi, .. } = *self.types.get(resolved_target) {
                self.finish_ranged_int_store(
                    cursor,
                    completed,
                    src,
                    src_info,
                    dst_info,
                    policy,
                    lo,
                    hi,
                    overflow_trap,
                )?
            } else {
                self.finish_scalar_to_dst_with_store(
                    cursor,
                    completed,
                    src,
                    src_info,
                    dst_info,
                    overflow_trap,
                )
            }
        } else if let Type::RangedInt { policy, lo, hi, .. } = *self.types.get(resolved_target) {
            self.lower_float_to_ranged_int(
                cursor,
                completed,
                src,
                src_info,
                dst_info,
                policy,
                lo,
                hi,
                resolved_target,
                conv,
                overflow_trap,
            )?
        } else {
            let val = self.emit_scalar_convert(&mut cursor.insts, src, src_info, dst_info, conv)?;
            if matches!(
                dst_info.policy,
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
            ) {
                self.emit_range_trap_with_store(
                    cursor,
                    completed,
                    val,
                    dst_info,
                    dst_info,
                    overflow_trap,
                );
                val
            } else if dst_info.ty.is_float() {
                let (raw_val, raw_info) = if src_info.ty.is_float() {
                    (src, src_info)
                } else {
                    (val, dst_info)
                };
                self.apply_float_policy_or_range(
                    cursor, completed, raw_val, raw_info, val, dst_info, target_ty, conv,
                )?
            } else {
                val
            }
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

    fn emit_i128_bin(
        &mut self,
        insts: &mut Vec<Inst>,
        op: IntBinOp,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        self.emit_tagged(insts, Ty::I128, Op::IntBin { op, lhs, rhs })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_float_to_ranged_int(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
        resolved_target: TypeId,
        conv: &radix_mir::MirConversion,
        overflow_trap: ScalarOverflowTrap<'_>,
    ) -> Result<ValId, LowerError> {
        const MIN_I128_F: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0;
        const MAX_I128_EXCL_F: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
        let names = self.param_names(&conv.params)?;
        let mode = rounding_from_params(&names)
            .map_err(|()| refuse("runtime-call-convert", &self.name))?;
        let f = if src_info.ty == Ty::F32 {
            self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, src, Ty::F64)
        } else {
            src
        };
        let min_f = self.emit_const(&mut cursor.insts, Constant::F64(MIN_I128_F));
        let max_f = self.emit_const(&mut cursor.insts, Constant::F64(MAX_I128_EXCL_F));
        let zero_f = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
        let ge_min = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, f, min_f);
        let lt_max = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, f, max_f);
        let in_i128 = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_min, lt_max);
        let safe_f = self.emit_select(&mut cursor.insts, Ty::F64, in_i128, f, zero_f);
        if policy == IntPolicy::Trapping {
            // Guard NaN, ±Inf, and |f| outside [-2^127, 2^127) before `FloatToSInt` so ranged
            // stores report `StoreOverflow` (never a hardware `ConversionFailed` trap).
            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
            let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_i128, one);
            if let Some(site) = conv.store.as_ref() {
                let suffix = self.store_trap_suffix(site, resolved_target, dst_info, false);
                self.emit_float_store_trap_branch(cursor, completed, oob, src, src_info, &suffix);
            } else {
                let mut trap_insts = Vec::new();
                let status = self.emit_const(&mut trap_insts, Constant::I32(6));
                let import = self.imports.trap_conversion_status();
                self.call_rt_import_void(&mut trap_insts, import, &[status]);
                self.emit_cold_trap_branch(
                    cursor,
                    completed,
                    oob,
                    trap_insts,
                    TrapKind::ConversionFailed,
                );
            }
        }
        let mut v128 = self.emit_convert(
            &mut cursor.insts,
            ConvertOp::FloatToSInt(mode),
            safe_f,
            Ty::I128,
        );
        if policy != IntPolicy::Trapping {
            let below = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, f, min_f);
            let above = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, f, max_f);
            let min_c = self.emit_const(&mut cursor.insts, Constant::I128(i128::MIN));
            let max_c = self.emit_const(&mut cursor.insts, Constant::I128(i128::MAX));
            v128 = self.emit_select(&mut cursor.insts, Ty::I128, below, min_c, v128);
            v128 = self.emit_select(&mut cursor.insts, Ty::I128, above, max_c, v128);
        }
        let i128_info = super::scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);
        self.finish_ranged_int_store(
            cursor,
            completed,
            v128,
            i128_info,
            dst_info,
            policy,
            lo,
            hi,
            overflow_trap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_ranged_int_store(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
        store_trap: ScalarOverflowTrap<'_>,
    ) -> Result<ValId, LowerError> {
        let v128 = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::I128);
        let src_u128 = src_info.ty == Ty::I128 && src_info.is_unsigned();
        let val_info = super::scalar(
            Ty::I128,
            if src_u128 {
                ScalarPolicy::TrappingUnsigned
            } else {
                ScalarPolicy::TrappingSigned
            },
            128,
        );
        let lo_c = self.emit_const(&mut cursor.insts, Constant::I128(lo));
        let hi_c = self.emit_const(&mut cursor.insts, Constant::I128(hi));
        let result_128 = if policy == IntPolicy::Wrapping {
            self.wrap_ranged_int_i128(&mut cursor.insts, v128, src_u128, lo, hi)
        } else {
            let (below, above) = if src_u128 {
                let b = if lo <= 0 {
                    self.emit_const(&mut cursor.insts, Constant::I8(0))
                } else {
                    self.emit_cmp(&mut cursor.insts, CmpOp::ULt, v128, lo_c)
                };
                let a = if hi < 0 {
                    self.emit_const(&mut cursor.insts, Constant::I8(1))
                } else {
                    self.emit_cmp(&mut cursor.insts, CmpOp::UGt, v128, hi_c)
                };
                (b, a)
            } else {
                (
                    self.emit_cmp(&mut cursor.insts, CmpOp::SLt, v128, lo_c),
                    self.emit_cmp(&mut cursor.insts, CmpOp::SGt, v128, hi_c),
                )
            };
            if policy == IntPolicy::Trapping {
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
                self.emit_store_trap_branch(cursor, completed, oob, v128, val_info, store_trap);
                v128
            } else {
                let raised = self.emit_select(&mut cursor.insts, Ty::I128, below, lo_c, v128);
                self.emit_select(&mut cursor.insts, Ty::I128, above, hi_c, raised)
            }
        };
        let narrowed = if dst_info.ty == Ty::I128 {
            result_128
        } else {
            self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, result_128, dst_info.ty)
        };
        Ok(self.canonicalize(&mut cursor.insts, narrowed, dst_info))
    }

    fn wrap_ranged_int_i128(
        &mut self,
        insts: &mut Vec<Inst>,
        v128: ValId,
        src_u128: bool,
        lo: i128,
        hi: i128,
    ) -> ValId {
        if hi < lo {
            return v128;
        }
        let Some(uspan) = hi.abs_diff(lo).checked_add(1) else {
            // Full 128-bit span `[i128::MIN, i128::MAX]`: every `i128` value is already in range.
            return v128;
        };
        let lo_c = self.emit_const(insts, Constant::I128(lo));
        if uspan == 1 {
            return lo_c;
        }
        let span_c = self.emit_const(insts, Constant::I128(uspan.cast_signed()));
        let zero_c = self.emit_const(insts, Constant::I128(0));
        if let Ok(span) = i128::try_from(uspan)
            && !src_u128
        {
            // Both `val_mod` and `lo_mod` lie in `[0, span - 1]`, so their difference
            // cannot overflow `i128` for any `span ∈ [2, i128::MAX]`.
            let val_mod = self.emit_i128_bin(insts, IntBinOp::SRemFloor, v128, span_c);
            let lo_mod_c = self.emit_const(insts, Constant::I128(lo.rem_euclid(span)));
            let diff = self.emit_i128_bin(insts, IntBinOp::Sub, val_mod, lo_mod_c);
            let neg = self.emit_cmp(insts, CmpOp::SLt, diff, zero_c);
            let adj = self.emit_select(insts, Ty::I128, neg, span_c, zero_c);
            let rem = self.emit_i128_bin(insts, IntBinOp::Add, diff, adj);
            return self.emit_i128_bin(insts, IntBinOp::Add, rem, lo_c);
        }
        // Full-width / wide-span or unsigned-128 input: reduce in order-preserving `u128`.
        let (v_ord, lo_mod) = if src_u128 {
            let lm = if lo >= 0 {
                lo.cast_unsigned() % uspan
            } else {
                let r = lo.unsigned_abs() % uspan;
                if r == 0 { 0 } else { uspan - r }
            };
            (v128, lm)
        } else {
            let sign_bit = self.emit_const(insts, Constant::I128(i128::MIN));
            let shifted = self.emit_bit(insts, BitOp::Xor, Ty::I128, v128, sign_bit);
            (shifted, (lo ^ i128::MIN).cast_unsigned() % uspan)
        };
        let val_mod = self.emit_i128_bin(insts, IntBinOp::URem, v_ord, span_c);
        let lo_mod_c = self.emit_const(insts, Constant::I128(lo_mod.cast_signed()));
        let needs_wrap = self.emit_cmp(insts, CmpOp::ULt, val_mod, lo_mod_c);
        let wrap_adj = self.emit_select(insts, Ty::I128, needs_wrap, span_c, zero_c);
        let rem_a = self.emit_i128_bin(insts, IntBinOp::Sub, val_mod, lo_mod_c);
        let rem = self.emit_i128_bin(insts, IntBinOp::Add, rem_a, wrap_adj);
        self.emit_i128_bin(insts, IntBinOp::Add, rem, lo_c)
    }

    pub(crate) fn store_target_marker(&self, target_ty: TypeId, dst_info: ScalarInfo) -> String {
        let resolved = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        match self.types.get(resolved) {
            Type::SizedNumeric(Primitive::Int | Primitive::Float, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::PolicyFloat(_, width) => width.faber_marker().into_owned(),
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                if let Some(excl_hi) = hi.checked_add(1) {
                    format!("{}<{}, {lo}‥{excl_hi}>", policy.word(), width.rust_type())
                } else {
                    format!("{}<{}, {lo}…{hi}>", policy.word(), width.rust_type())
                }
            }
            Type::Primitive(Primitive::Int) => NumericWidth::I64.faber_marker().into_owned(),
            Type::Primitive(Primitive::Float) => NumericWidth::F64.faber_marker().into_owned(),
            _ => match dst_info.ty {
                Ty::F32 => NumericWidth::F32.faber_marker().into_owned(),
                Ty::F64 => NumericWidth::F64.faber_marker().into_owned(),
                _ if dst_info.is_unsigned() => NumericWidth::UnsignedBits(dst_info.bit_width)
                    .faber_marker()
                    .into_owned(),
                _ => NumericWidth::SignedBits(dst_info.bit_width)
                    .faber_marker()
                    .into_owned(),
            },
        }
    }

    pub(super) fn store_trap_suffix(
        &self,
        site: &HirStoreSite,
        target_ty: TypeId,
        dst_info: ScalarInfo,
        integer_overflow: bool,
    ) -> String {
        let slot = site
            .slot
            .and_then(|sym| self.interner.map(|interner| interner.resolve(sym)));
        let ty_marker = self.store_target_marker(target_ty, dst_info);
        let mut suffix = radix_mir::store_trap::store_trap_suffix(site, slot, &ty_marker, false);
        if integer_overflow {
            suffix.push_str(" (integer overflow)");
        }
        suffix
    }

    /// Exact IEEE floating-point negation (flips only the sign bit so `- (+0.0) == -0.0`).
    pub(crate) fn emit_float_neg(&mut self, insts: &mut Vec<Inst>, val: ValId, ty: Ty) -> ValId {
        let (int_ty, sign_bit) = if ty == Ty::F32 {
            (Ty::I32, Constant::I32(i32::MIN))
        } else {
            (Ty::I64, Constant::I64(i64::MIN))
        };
        let bits = self.emit_convert(insts, ConvertOp::Bitcast, val, int_ty);
        let mask = self.emit_const(insts, sign_bit);
        let flipped = self.emit_bit(insts, BitOp::Xor, int_ty, bits, mask);
        self.emit_convert(insts, ConvertOp::Bitcast, flipped, ty)
    }

    fn emit_ranged_float_out_of_range(
        &mut self,
        insts: &mut Vec<Inst>,
        val_f64: ValId,
        lo_bits: u64,
        hi_bits: u64,
        hi_inclusive: bool,
    ) -> ValId {
        let lo_c = self.emit_const(insts, Constant::F64(f64::from_bits(lo_bits)));
        let hi_c = self.emit_const(insts, Constant::F64(f64::from_bits(hi_bits)));
        let above_lo = self.emit_cmp(insts, CmpOp::FGe, val_f64, lo_c);
        let hi_cc = if hi_inclusive { CmpOp::FLe } else { CmpOp::FLt };
        let below_hi = self.emit_cmp(insts, hi_cc, val_f64, hi_c);
        let in_range = self.emit_bit(insts, BitOp::And, Ty::I8, above_lo, below_hi);
        let one = self.emit_const(insts, Constant::I8(1));
        self.emit_bit(insts, BitOp::Xor, Ty::I8, in_range, one)
    }

    fn emit_non_finite_float_check(&mut self, insts: &mut Vec<Inst>, val_f64: ValId) -> ValId {
        let pos_inf = self.emit_const(insts, Constant::F64(f64::INFINITY));
        let neg_inf = self.emit_const(insts, Constant::F64(f64::NEG_INFINITY));
        let is_pos_inf = self.emit_cmp(insts, CmpOp::FEq, val_f64, pos_inf);
        let is_neg_inf = self.emit_cmp(insts, CmpOp::FEq, val_f64, neg_inf);
        let is_nan = self.emit_cmp(insts, CmpOp::FNe, val_f64, val_f64);
        let is_inf = self.emit_bit(insts, BitOp::Or, Ty::I8, is_pos_inf, is_neg_inf);
        self.emit_bit(insts, BitOp::Or, Ty::I8, is_inf, is_nan)
    }

    /// Clamp a non-NaN `f64` into `[lo, hi_clamp]` using explicit `<` / `>` comparisons
    /// so `-0.0` is preserved when it already lies in range.
    pub(super) fn emit_clamp_float_range(
        &mut self,
        insts: &mut Vec<Inst>,
        val_f64: ValId,
        lo: f64,
        hi_clamp: f64,
    ) -> ValId {
        let lo_c = self.emit_const(insts, Constant::F64(lo));
        let hi_c = self.emit_const(insts, Constant::F64(hi_clamp));
        let below = self.emit_cmp(insts, CmpOp::FLt, val_f64, lo_c);
        let raised = self.emit_select(insts, Ty::F64, below, lo_c, val_f64);
        let above = self.emit_cmp(insts, CmpOp::FGt, raised, hi_c);
        self.emit_select(insts, Ty::F64, above, hi_c, raised)
    }

    fn float_policy_trap_suffix(&self, conv: &radix_mir::MirConversion, display: &str) -> String {
        if let Some(site) = conv.store.as_ref() {
            let slot = site
                .slot
                .and_then(|sym| self.interner.map(|interner| interner.resolve(sym)));
            radix_mir::store_trap::store_trap_suffix(site, slot, display, false)
        } else {
            format!(" does not fit in `{display}`")
        }
    }

    /// Returns the failure condition (`i8` 0/1) if `target_ty` enforces a float policy or range.
    pub(crate) fn float_policy_or_range_failure(
        &mut self,
        insts: &mut Vec<Inst>,
        val_f64: ValId,
        target_ty: TypeId,
    ) -> Option<ValId> {
        let resolved = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        if let Some((policy, _width, lo, hi, hi_inclusive)) =
            self.types.ranged_float_parts(resolved)
        {
            return Some(match policy {
                FloatPolicy::Trapping => {
                    self.emit_ranged_float_out_of_range(insts, val_f64, lo, hi, hi_inclusive)
                }
                FloatPolicy::Saturating => self.emit_cmp(insts, CmpOp::FNe, val_f64, val_f64),
            });
        }
        match self.types.get(resolved) {
            Type::PolicyFloat(FloatPolicy::Trapping, _) => {
                Some(self.emit_non_finite_float_check(insts, val_f64))
            }
            Type::PolicyFloat(FloatPolicy::Saturating, width) if width.float_format().is_some() => {
                Some(self.emit_cmp(insts, CmpOp::FNe, val_f64, val_f64))
            }
            _ => None,
        }
    }

    /// Clamp a non-NaN `f64` to the bounds of a saturating or ranged-saturating float target.
    pub(crate) fn emit_float_policy_clamp(
        &mut self,
        insts: &mut Vec<Inst>,
        val_f64: ValId,
        target_ty: TypeId,
    ) -> ValId {
        let resolved = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        if let Some((FloatPolicy::Saturating, width, lo, hi, hi_inclusive)) =
            self.types.ranged_float_parts(resolved)
        {
            let hi_clamp = ranged_float_clamp_upper(width, hi, hi_inclusive);
            return self.emit_clamp_float_range(insts, val_f64, f64::from_bits(lo), hi_clamp);
        }
        if let Type::PolicyFloat(FloatPolicy::Saturating, width) = self.types.get(resolved)
            && let Some(format) = width.float_format()
        {
            return self.emit_clamp_float_range(
                insts,
                val_f64,
                format.min_finite(),
                format.max_finite(),
            );
        }
        val_f64
    }

    /// Enforce float finiteness, saturation clamping, and range checks on stores and conversions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_float_policy_or_range(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        raw_val: ValId,
        raw_info: ScalarInfo,
        stored_val: ValId,
        stored_info: ScalarInfo,
        target_ty: TypeId,
        conv: &radix_mir::MirConversion,
    ) -> Result<ValId, LowerError> {
        let resolved = peel_aliases(self.mir_ctx, target_ty).unwrap_or(target_ty);
        let f64_info = super::scalar(Ty::F64, ScalarPolicy::Float, 64);
        if let Some((policy, width, lo, hi, hi_inclusive)) = self.types.ranged_float_parts(resolved)
        {
            let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
            let suffix = self.float_policy_trap_suffix(conv, &display);
            let val_f64 = if stored_info.ty == Ty::F32 {
                self.emit_convert(
                    &mut cursor.insts,
                    ConvertOp::FloatPromote,
                    stored_val,
                    Ty::F64,
                )
            } else {
                stored_val
            };
            return Ok(match policy {
                FloatPolicy::Trapping => {
                    let failed = self.emit_ranged_float_out_of_range(
                        &mut cursor.insts,
                        val_f64,
                        lo,
                        hi,
                        hi_inclusive,
                    );
                    self.emit_float_store_trap_branch(
                        cursor, completed, failed, val_f64, f64_info, &suffix,
                    );
                    stored_val
                }
                FloatPolicy::Saturating => {
                    let is_nan = self.emit_cmp(&mut cursor.insts, CmpOp::FNe, val_f64, val_f64);
                    self.emit_float_store_trap_branch(
                        cursor, completed, is_nan, val_f64, f64_info, &suffix,
                    );
                    let hi_clamp = ranged_float_clamp_upper(width, hi, hi_inclusive);
                    let clamped = self.emit_clamp_float_range(
                        &mut cursor.insts,
                        val_f64,
                        f64::from_bits(lo),
                        hi_clamp,
                    );
                    if stored_info.ty == Ty::F32 {
                        self.emit_convert(
                            &mut cursor.insts,
                            ConvertOp::FloatDemote,
                            clamped,
                            Ty::F32,
                        )
                    } else {
                        clamped
                    }
                }
            });
        }
        match self.types.get(resolved) {
            Type::PolicyFloat(FloatPolicy::Trapping, width) => {
                let width = *width;
                let val_f64 = if stored_info.ty == Ty::F32 {
                    self.emit_convert(
                        &mut cursor.insts,
                        ConvertOp::FloatPromote,
                        stored_val,
                        Ty::F64,
                    )
                } else {
                    stored_val
                };
                let failed = self.emit_non_finite_float_check(&mut cursor.insts, val_f64);
                let is_non_native = width
                    .float_format()
                    .is_some_and(|fmt| fmt != FloatFormat::F32 && fmt != FloatFormat::F64);
                if let Some(site) = conv.store.as_ref() {
                    let slot = site
                        .slot
                        .and_then(|sym| self.interner.map(|interner| interner.resolve(sym)));
                    let suffix = radix_mir::store_trap::store_trap_suffix(
                        site,
                        slot,
                        &width.faber_marker(),
                        false,
                    );
                    self.emit_float_store_trap_branch(
                        cursor, completed, failed, raw_val, raw_info, &suffix,
                    );
                } else if is_non_native {
                    let suffix = format!(
                        " -> {}",
                        width.float_format().map_or_else(
                            || width.faber_marker().into_owned(),
                            |f| f.format_spelling("float")
                        )
                    );
                    self.emit_float_store_trap_branch(
                        cursor, completed, failed, raw_val, raw_info, &suffix,
                    );
                } else {
                    self.emit_trap_branch(cursor, completed, failed, TrapKind::ConversionFailed);
                }
                Ok(stored_val)
            }
            Type::PolicyFloat(FloatPolicy::Saturating, width) => {
                let Some(format) = width.float_format() else {
                    return Ok(stored_val);
                };
                let display = format!("saturating<{}>", width.faber_spelling("float"));
                let suffix = self.float_policy_trap_suffix(conv, &display);
                let val_f64 = if stored_info.ty == Ty::F32 {
                    self.emit_convert(
                        &mut cursor.insts,
                        ConvertOp::FloatPromote,
                        stored_val,
                        Ty::F64,
                    )
                } else {
                    stored_val
                };
                let is_nan = self.emit_cmp(&mut cursor.insts, CmpOp::FNe, val_f64, val_f64);
                self.emit_float_store_trap_branch(
                    cursor, completed, is_nan, val_f64, f64_info, &suffix,
                );
                let clamped = self.emit_clamp_float_range(
                    &mut cursor.insts,
                    val_f64,
                    format.min_finite(),
                    format.max_finite(),
                );
                Ok(if stored_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, clamped, Ty::F32)
                } else {
                    clamped
                })
            }
            _ => Ok(stored_val),
        }
    }

    fn lower_float_to_non_trapping_int(
        &mut self,
        insts: &mut Vec<Inst>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        mode: RoundingMode,
    ) -> ValId {
        let f = if src_info.ty == Ty::F32 {
            self.emit_convert(insts, ConvertOp::FloatPromote, src, Ty::F64)
        } else {
            src
        };
        let zero_f = self.emit_const(insts, Constant::F64(0.0));
        let is_nan = self.emit_cmp(insts, CmpOp::FNe, f, f);
        match dst_info.policy {
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                let Some((lo_i128, hi_i128)) = dst_info.int_range() else {
                    return self.emit_const(insts, zero_constant(dst_info.ty));
                };
                #[allow(clippy::cast_precision_loss)]
                let lo_f = self.emit_const(insts, Constant::F64(lo_i128 as f64));
                #[allow(clippy::cast_precision_loss)]
                let hi_excl_f = self.emit_const(insts, Constant::F64((hi_i128 as f64) + 1.0));
                let ge_lo = self.emit_cmp(insts, CmpOp::FGe, f, lo_f);
                let lt_hi = self.emit_cmp(insts, CmpOp::FLt, f, hi_excl_f);
                let in_range = self.emit_bit(insts, BitOp::And, Ty::I8, ge_lo, lt_hi);
                let safe_f = self.emit_select(insts, Ty::F64, in_range, f, zero_f);
                let converted = if dst_info.bit_width < 64 {
                    // Widen to i64 so fractional values near width edges (e.g. `255.6` with
                    // `ceil` -> `256`) never trap inside `FloatToSInt`, then clamp cleanly.
                    let wide =
                        self.emit_convert(insts, ConvertOp::FloatToSInt(mode), safe_f, Ty::I64);
                    let lo_i64 = self.emit_const(insts, encode_constant(Ty::I64, lo_i128));
                    let hi_i64 = self.emit_const(insts, encode_constant(Ty::I64, hi_i128));
                    let below = self.emit_cmp(insts, CmpOp::SLt, wide, lo_i64);
                    let raised = self.emit_select(insts, Ty::I64, below, lo_i64, wide);
                    let above = self.emit_cmp(insts, CmpOp::SGt, raised, hi_i64);
                    let clamped = self.emit_select(insts, Ty::I64, above, hi_i64, raised);
                    if dst_info.ty == Ty::I64 {
                        clamped
                    } else {
                        self.emit_convert(insts, ConvertOp::Trunc, clamped, dst_info.ty)
                    }
                } else {
                    let op = if dst_info.is_signed_int() {
                        ConvertOp::FloatToSInt(mode)
                    } else {
                        ConvertOp::FloatToUInt(mode)
                    };
                    self.emit_convert(insts, op, safe_f, dst_info.ty)
                };
                let below_lo = self.emit_cmp(insts, CmpOp::FLt, f, lo_f);
                let above_hi = self.emit_cmp(insts, CmpOp::FGe, f, hi_excl_f);
                let min_v = self.emit_const(insts, width_min_constant(dst_info));
                let max_v = self.emit_const(insts, width_max_constant(dst_info));
                let zero_v = self.emit_const(insts, zero_constant(dst_info.ty));
                let res = self.emit_select(insts, dst_info.ty, below_lo, min_v, converted);
                let res = self.emit_select(insts, dst_info.ty, above_hi, max_v, res);
                let res = self.emit_select(insts, dst_info.ty, is_nan, zero_v, res);
                self.canonicalize(insts, res, dst_info)
            }
            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned => {
                // Mirror CLIF `float_wrap_word_residue` without trapping instructions.
                let f_bits = self.emit_convert(insts, ConvertOp::Bitcast, f, Ty::I64);
                let abs_mask = self.emit_const(insts, Constant::I64(i64::MAX));
                let abs_bits = self.emit_bit(insts, BitOp::And, Ty::I64, f_bits, abs_mask);
                let abs_f = self.emit_convert(insts, ConvertOp::Bitcast, abs_bits, Ty::F64);

                let two_63 = self.emit_const(insts, Constant::F64(9_223_372_036_854_775_808.0));
                let two_64 = self.emit_const(insts, Constant::F64(18_446_744_073_709_551_616.0));
                let two_116 = self.emit_const(insts, Constant::F64(2.0_f64.powi(116)));
                let pos_inf = self.emit_const(insts, Constant::F64(f64::INFINITY));
                let neg_inf = self.emit_const(insts, Constant::F64(f64::NEG_INFINITY));

                // Small finite path: |f| < 2^63 (all f64 values near ±2^63 are exact integers).
                let is_small = self.emit_cmp(insts, CmpOp::FLt, abs_f, two_63);
                let safe_small = self.emit_select(insts, Ty::F64, is_small, f, zero_f);
                let small_i64 =
                    self.emit_convert(insts, ConvertOp::FloatToSInt(mode), safe_small, Ty::I64);

                // Medium finite path: 2^63 <= |f| < 2^116 (already exact integers).
                let ge_63 = self.emit_cmp(insts, CmpOp::FGe, abs_f, two_63);
                let lt_116 = self.emit_cmp(insts, CmpOp::FLt, abs_f, two_116);
                let is_med = self.emit_bit(insts, BitOp::And, Ty::I8, ge_63, lt_116);
                let safe_med = self.emit_select(insts, Ty::F64, is_med, f, zero_f);
                let q_f = self.emit_tagged(
                    insts,
                    Ty::F64,
                    Op::FloatBin {
                        op: FloatBinOp::Div,
                        lhs: safe_med,
                        rhs: two_64,
                    },
                );
                let q_i = self.emit_convert(
                    insts,
                    ConvertOp::FloatToSInt(RoundingMode::Trunc),
                    q_f,
                    Ty::I64,
                );
                let q_trunc = self.emit_convert(insts, ConvertOp::SIntToFloat, q_i, Ty::F64);
                let multiple = self.emit_tagged(
                    insts,
                    Ty::F64,
                    Op::FloatBin {
                        op: FloatBinOp::Mul,
                        lhs: q_trunc,
                        rhs: two_64,
                    },
                );
                let res = self.emit_tagged(
                    insts,
                    Ty::F64,
                    Op::FloatBin {
                        op: FloatBinOp::Sub,
                        lhs: safe_med,
                        rhs: multiple,
                    },
                );
                let res_neg = self.emit_cmp(insts, CmpOp::FLt, res, zero_f);
                let res_pos = self.emit_tagged(
                    insts,
                    Ty::F64,
                    Op::FloatBin {
                        op: FloatBinOp::Add,
                        lhs: res,
                        rhs: two_64,
                    },
                );
                let res = self.emit_select(insts, Ty::F64, res_neg, res_pos, res);
                let med_word = self.emit_convert(
                    insts,
                    ConvertOp::FloatToUInt(RoundingMode::Trunc),
                    res,
                    Ty::I64,
                );

                // Huge finite (|f| >= 2^116) is an exact multiple of 2^64 -> residue 0.
                // Non-finite matches CLIF `fcvt_to_sint_sat`.
                let zero_i64 = self.emit_const(insts, Constant::I64(0));
                let is_pos_inf = self.emit_cmp(insts, CmpOp::FEq, f, pos_inf);
                let is_neg_inf = self.emit_cmp(insts, CmpOp::FEq, f, neg_inf);
                let i64_max = self.emit_const(insts, Constant::I64(i64::MAX));
                let i64_min = self.emit_const(insts, Constant::I64(i64::MIN));
                let word = self.emit_select(insts, Ty::I64, is_med, med_word, zero_i64);
                let word = self.emit_select(insts, Ty::I64, is_small, small_i64, word);
                let word = self.emit_select(insts, Ty::I64, is_pos_inf, i64_max, word);
                let word = self.emit_select(insts, Ty::I64, is_neg_inf, i64_min, word);
                let word = self.emit_select(insts, Ty::I64, is_nan, zero_i64, word);
                let narrowed = if dst_info.ty == Ty::I64 {
                    word
                } else {
                    self.emit_convert(insts, ConvertOp::Trunc, word, dst_info.ty)
                };
                self.canonicalize(insts, narrowed, dst_info)
            }
            _ => self.emit_const(insts, zero_constant(dst_info.ty)),
        }
    }

    pub(super) fn emit_scalar_convert(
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
            if matches!(
                dst_info.policy,
                ScalarPolicy::SaturatingSigned
                    | ScalarPolicy::SaturatingUnsigned
                    | ScalarPolicy::WrappingSigned
                    | ScalarPolicy::WrappingUnsigned
            ) && dst_info.ty.int_bits().is_some_and(|b| b <= 64)
            {
                return Ok(
                    self.lower_float_to_non_trapping_int(insts, src, src_info, dst_info, mode)
                );
            }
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

    pub(crate) fn param_names(
        &self,
        params: &[radix_lexer::Symbol],
    ) -> Result<Vec<String>, LowerError> {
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
        return match names[0].as_str() {
            "half_even" => Ok(RoundingMode::HalfEven),
            other => RoundingMode::from_name(other).ok_or(()),
        };
    }
    Err(())
}

/// Inclusive upper clamp bound for a saturating ranged float at `width`.
fn ranged_float_clamp_upper(width: NumericWidth, hi_bits: u64, hi_inclusive: bool) -> f64 {
    let hi = f64::from_bits(hi_bits);
    if hi_inclusive {
        return hi;
    }
    if let Some(format) = width.float_format() {
        return format.next_below(hi).unwrap_or(format.min_finite());
    }
    hi.next_down()
}
