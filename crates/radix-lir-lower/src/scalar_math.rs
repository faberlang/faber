//! Scalar float/math collection operations, `faber-rt-v1` math import accessors,
//! and decimal conversion lowering with recovery-block priority.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{AggregateLayoutKind, HandleKind, ImportTable, ValueRepr};
use crate::numerics::{
    any_float_format, decimal_format_of_type, float_policy_of_type, pack_float_format,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_abi::{
    SYMBOL_APPROX_INT, SYMBOL_FLOAT_ATAN2, SYMBOL_FLOAT_FMA, SYMBOL_FLOAT_HYPOT,
    SYMBOL_FLOAT_LDEXP, SYMBOL_FLOAT_SINCOS, SYMBOL_MATH_F64,
};
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, FloatBinOp, ImportId, Inst, IntBinOp,
    MemFlags, Op, RoundingMode, Term, TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirCollectionOp, MirConstant, MirConversion, MirOperand, MirPlace, MirPlaceBase, MirType,
};
use radix_types::{DecimalFormat, FloatFormat, FloatPolicy, MirMathFunction, Type, TypeId};

fn i64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I64,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 64,
    }
}

fn bool_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::Bool,
        bit_width: 1,
    }
}

fn f64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::F64,
        policy: ScalarPolicy::Float,
        bit_width: 64,
    }
}

// ---------------------------------------------------------------------------
// `ImportTable` accessors for `faber-rt-v1` scalar math symbols
// ---------------------------------------------------------------------------

impl ImportTable {
    pub(crate) fn math_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_MATH_F64, vec![Ty::I32, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_atan2(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_ATAN2, vec![Ty::F64, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_hypot(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_HYPOT, vec![Ty::F64, Ty::F64], vec![Ty::F64])
    }
    pub(crate) fn float_sincos(&mut self) -> ImportId {
        self.intern(SYMBOL_FLOAT_SINCOS, vec![Ty::F64, Ty::Ptr], vec![Ty::F64])
    }
    pub(crate) fn float_ldexp(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FLOAT_LDEXP,
            vec![Ty::F64, Ty::I64, Ty::I8, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn float_fma(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FLOAT_FMA,
            vec![Ty::F64, Ty::F64, Ty::F64, Ty::I32],
            vec![Ty::F64],
        )
    }
    pub(crate) fn approx_int(&mut self) -> ImportId {
        self.intern(SYMBOL_APPROX_INT, vec![Ty::I64, Ty::I64], vec![Ty::I8])
    }
}

// ---------------------------------------------------------------------------
// Scalar math, rounding, multi-arg math, and approximate equality lowering
// ---------------------------------------------------------------------------

impl FnLowerer<'_> {
    fn emit_float_abs(&mut self, insts: &mut Vec<Inst>, val: ValId, ty: Ty) -> ValId {
        if ty == Ty::F32 {
            let bits = self.emit_convert(insts, ConvertOp::Bitcast, val, Ty::I32);
            let mask = self.emit_const(insts, Constant::I32(i32::MAX));
            let cleared = self.emit_bit(insts, BitOp::And, Ty::I32, bits, mask);
            self.emit_convert(insts, ConvertOp::Bitcast, cleared, Ty::F32)
        } else {
            self.emit_fabs(insts, val)
        }
    }

    pub(crate) fn scalar_to_f64(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
    ) -> ValId {
        if info.ty.is_float() {
            self.widen_scalar(insts, val, info, Ty::F64)
        } else if info.is_unsigned() {
            self.emit_convert(insts, ConvertOp::UIntToFloat, val, Ty::F64)
        } else {
            self.emit_convert(insts, ConvertOp::SIntToFloat, val, Ty::F64)
        }
    }

    fn scalar_dst_type_id(&self, destination: &Option<MirPlace>, return_ty: MirType) -> TypeId {
        destination
            .as_ref()
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                MirPlaceBase::Temp(_) => None,
            })
            .unwrap_or_else(|| return_ty.semantic_id())
    }

    pub(crate) fn round_f64_to_target(
        &mut self,
        val_f64: ValId,
        dst_ty_id: TypeId,
        insts: &mut Vec<Inst>,
    ) -> (ValId, ScalarInfo) {
        let dst_fmt = any_float_format(self.types, dst_ty_id);
        if let Some(fmt) = dst_fmt
            && fmt != FloatFormat::F32
            && fmt != FloatFormat::F64
        {
            let pf = self.emit_const(insts, Constant::I32(pack_float_format(fmt)));
            let imp = self.imports.param_float_round();
            let rounded = self.call_rt_import_val(insts, imp, &[val_f64, pf], Ty::F64);
            return (rounded, f64_info());
        }
        let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
            .ok()
            .filter(|s| s.ty.is_float())
            .unwrap_or_else(f64_info);
        let out = if dst_info.ty == Ty::F32 {
            self.emit_convert(insts, ConvertOp::FloatDemote, val_f64, Ty::F32)
        } else {
            val_f64
        };
        (out, dst_info)
    }

    fn store_scalar_into_addr(
        &mut self,
        insts: &mut Vec<Inst>,
        addr: ValId,
        offset: u32,
        val: ValId,
    ) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: i32::try_from(offset).unwrap_or(0),
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn scalar_math_opcode(func: MirMathFunction) -> Option<i32> {
        match func {
            MirMathFunction::Abs => None,
            MirMathFunction::Exp => Some(0),
            MirMathFunction::Ln => Some(1),
            MirMathFunction::Log10 => Some(2),
            MirMathFunction::Sin => Some(3),
            MirMathFunction::Cos => Some(4),
            MirMathFunction::Tan => Some(5),
            MirMathFunction::Cbrt => Some(6),
            MirMathFunction::Asin => Some(7),
            MirMathFunction::Acos => Some(8),
            MirMathFunction::Atan => Some(9),
            MirMathFunction::Sinh => Some(10),
            MirMathFunction::Cosh => Some(11),
            MirMathFunction::Tanh => Some(12),
            MirMathFunction::Asinh => Some(13),
            MirMathFunction::Acosh => Some(14),
            MirMathFunction::Atanh => Some(15),
            MirMathFunction::Exp2 => Some(16),
            MirMathFunction::Log2 => Some(17),
            MirMathFunction::Expm1 => Some(18),
            MirMathFunction::Log1p => Some(19),
            MirMathFunction::Sqrt => Some(20),
            MirMathFunction::Rsqrt => Some(21),
            MirMathFunction::Sign => Some(22),
            MirMathFunction::Floor => Some(23),
            MirMathFunction::Ceiling => Some(24),
            MirMathFunction::Round => Some(25),
            MirMathFunction::Truncate => Some(26),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_scalar_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        val: ValId,
        info: ScalarInfo,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Absolute if !info.ty.is_float() => {
                if info.is_signed_int() {
                    let src_bits = info.ty.int_bits().unwrap_or(64);
                    let dst_bits = destination
                        .as_ref()
                        .and_then(|place| match place.base {
                            MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                            MirPlaceBase::Temp(_) => None,
                        })
                        .and_then(|ty| crate::classify_scalar_type(self.types, ty, &self.name).ok())
                        .and_then(|s| s.ty.int_bits())
                        .unwrap_or(src_bits);
                    let work_ty = if dst_bits > src_bits {
                        if dst_bits > 64 { Ty::I128 } else { Ty::I64 }
                    } else if src_bits < 64 {
                        Ty::I64
                    } else {
                        Ty::I128
                    };
                    let work_val = if info.ty == work_ty {
                        val
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::SExt, val, work_ty)
                    };
                    let work_info = ScalarInfo {
                        ty: work_ty,
                        policy: ScalarPolicy::TrappingSigned,
                        bit_width: if work_ty == Ty::I128 { 128 } else { 64 },
                    };
                    if info.ty == Ty::I128 {
                        // Narrower signed values widen into a larger carrier above, so only
                        // `i128::MIN` can overflow negation when taking its absolute value.
                        let min_val = self.emit_const(&mut cursor.insts, Constant::I128(i128::MIN));
                        let is_min = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, work_val, min_val);
                        self.emit_trap_branch(cursor, completed, is_min, TrapKind::StoreOverflow);
                    }
                    let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(work_ty));
                    let is_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, work_val, zero);
                    let negated = self.emit_tagged(
                        &mut cursor.insts,
                        work_ty,
                        Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: zero,
                            rhs: work_val,
                        },
                    );
                    let out =
                        self.emit_select(&mut cursor.insts, work_ty, is_neg, negated, work_val);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, work_info),
                        cursor,
                        completed,
                    )
                } else {
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(val, info),
                        cursor,
                        completed,
                    )
                }
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                let [_, rhs_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let (rhs, rhs_info) =
                    self.lower_scalar_operand(rhs_op, cursor, completed, Some(info))?;
                let (out, out_info) = if info.ty.is_float() || rhs_info.ty.is_float() {
                    let (a, b, op_info) = if info.ty == Ty::F32 && rhs_info.ty == Ty::F32 {
                        (val, rhs, info)
                    } else {
                        (
                            self.emit_lift_to_f64(&mut cursor.insts, val, info),
                            self.emit_lift_to_f64(&mut cursor.insts, rhs, rhs_info),
                            ScalarInfo {
                                ty: Ty::F64,
                                policy: ScalarPolicy::Float,
                                bit_width: 64,
                            },
                        )
                    };
                    let res = self.lower_scalar_float_minmax(
                        &mut cursor.insts,
                        matches!(op, MirCollectionOp::Minimum),
                        a,
                        b,
                        op_info,
                    );
                    (res, op_info)
                } else {
                    let cmp_op = match (op, info.is_signed_int()) {
                        (MirCollectionOp::Minimum, true) => CmpOp::SLt,
                        (MirCollectionOp::Maximum, true) => CmpOp::SGt,
                        (MirCollectionOp::Minimum, false) => CmpOp::ULt,
                        _ => CmpOp::UGt,
                    };
                    let take_lhs = self.emit_cmp(&mut cursor.insts, cmp_op, val, rhs);
                    (
                        self.emit_select(&mut cursor.insts, info.ty, take_lhs, val, rhs),
                        info,
                    )
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, out_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Compare => {
                self.lower_scalar_compare(destination, val, info, args, cursor, completed)
            }
            MirCollectionOp::Signum if !info.ty.is_float() => {
                let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(info.ty));
                let one = self.emit_const(&mut cursor.insts, crate::int_constant(info.ty, 1));
                let pos = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val, zero);
                let pos_or_zero = self.emit_select(&mut cursor.insts, info.ty, pos, one, zero);
                let out = if info.is_signed_int() {
                    let neg_one =
                        self.emit_const(&mut cursor.insts, crate::int_constant(info.ty, -1));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, zero);
                    self.emit_select(&mut cursor.insts, info.ty, neg, neg_one, pos_or_zero)
                } else {
                    pos_or_zero
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, info),
                    cursor,
                    completed,
                )
            }
            _ => self.lower_scalar_math_collection_op(
                destination,
                op,
                val,
                info,
                args,
                return_ty,
                cursor,
                completed,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scalar_math_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        val: ValId,
        info: ScalarInfo,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Absolute if info.ty.is_float() => {
                let out = self.emit_float_abs(&mut cursor.insts, val, info.ty);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Signum if info.ty.is_float() => {
                let v64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let code = self.emit_const(&mut cursor.insts, Constant::I32(22));
                let imp = self.imports.math_f64();
                let res64 = self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::ScalarMath(func) => {
                let v64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let res64 = if let Some(opcode) = Self::scalar_math_opcode(*func) {
                    let code = self.emit_const(&mut cursor.insts, Constant::I32(opcode));
                    let imp = self.imports.math_f64();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64)
                } else {
                    self.emit_fabs(&mut cursor.insts, v64)
                };
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Round
            | MirCollectionOp::Truncate
                if info.ty.is_float() =>
            {
                let opcode = match op {
                    MirCollectionOp::Floor => 23,
                    MirCollectionOp::Ceiling => 24,
                    MirCollectionOp::Round => 25,
                    _ => 26,
                };
                let v64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let code = self.emit_const(&mut cursor.insts, Constant::I32(opcode));
                let imp = self.imports.math_f64();
                let rounded =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let is_float_dst = any_float_format(self.types, dst_ty_id).is_some()
                    || crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                        .is_ok_and(|s| s.ty.is_float());
                if is_float_dst {
                    let (out, dst_info) =
                        self.round_f64_to_target(rounded, dst_ty_id, &mut cursor.insts);
                    return self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, dst_info),
                        cursor,
                        completed,
                    );
                }
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| !s.ty.is_float())
                    .unwrap_or_else(i64_info);
                let (lo_f, hi_excl_f) = if dst_info.bit_width == 128 {
                    if dst_info.is_unsigned() {
                        (
                            0.0_f64,
                            340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64,
                        )
                    } else {
                        (
                            -170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64,
                            170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64,
                        )
                    }
                } else if let Some((lo, hi)) = dst_info.int_range() {
                    if dst_info.bit_width == 64 && dst_info.is_unsigned() {
                        (0.0_f64, 18_446_744_073_709_551_616.0_f64)
                    } else if dst_info.bit_width == 64 {
                        (
                            -9_223_372_036_854_775_808.0_f64,
                            9_223_372_036_854_775_808.0_f64,
                        )
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        (lo as f64, (hi + 1) as f64)
                    }
                } else if dst_info.is_unsigned() {
                    (0.0_f64, 18_446_744_073_709_551_616.0_f64)
                } else {
                    (
                        -9_223_372_036_854_775_808.0_f64,
                        9_223_372_036_854_775_808.0_f64,
                    )
                };
                let lo_c = self.emit_const(&mut cursor.insts, Constant::F64(lo_f));
                let hi_excl_c = self.emit_const(&mut cursor.insts, Constant::F64(hi_excl_f));
                // Ordered comparisons reject NaN and both infinities in addition to out-of-range values.
                let ge_lo = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, rounded, lo_c);
                let lt_hi = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, rounded, hi_excl_c);
                let in_bounds = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_lo, lt_hi);
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_bounds, one);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::ConversionFailed);
                let mid_ty = if dst_info.bit_width == 128 {
                    Ty::I128
                } else {
                    Ty::I64
                };
                let mid_bits = if dst_info.bit_width == 128 { 128 } else { 64 };
                let (cvt_op, mid_info) = if dst_info.is_unsigned() {
                    (
                        ConvertOp::FloatToUInt(RoundingMode::Trunc),
                        ScalarInfo {
                            ty: mid_ty,
                            policy: ScalarPolicy::TrappingUnsigned,
                            bit_width: mid_bits,
                        },
                    )
                } else {
                    (
                        ConvertOp::FloatToSInt(RoundingMode::Trunc),
                        ScalarInfo {
                            ty: mid_ty,
                            policy: ScalarPolicy::TrappingSigned,
                            bit_width: mid_bits,
                        },
                    )
                };
                let int_val = self.emit_convert(&mut cursor.insts, cvt_op, rounded, mid_ty);
                let out = self.finish_scalar_to_dst(cursor, completed, int_val, mid_info, dst_info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Atan2 | MirCollectionOp::Hypot => {
                let [_, x_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let y64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (x_val, x_info) = self.lower_scalar_operand(x_op, cursor, completed, None)?;
                let x64 = self.scalar_to_f64(&mut cursor.insts, x_val, x_info);
                let imp = if matches!(op, MirCollectionOp::Atan2) {
                    self.imports.float_atan2()
                } else {
                    self.imports.float_hypot()
                };
                let res64 = self.call_rt_import_val(&mut cursor.insts, imp, &[y64, x64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Ldexp => {
                let [_, k_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let x64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (k_val, k_info) = self.lower_scalar_operand(k_op, cursor, completed, None)?;
                let k64 = if k_info.ty == Ty::I128 {
                    let clamped = if k_info.is_unsigned() {
                        let max_u64 = self
                            .emit_const(&mut cursor.insts, Constant::I128(i128::from(u64::MAX)));
                        let above = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, k_val, max_u64);
                        self.emit_select(&mut cursor.insts, Ty::I128, above, max_u64, k_val)
                    } else {
                        let min_i64 = self
                            .emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MIN)));
                        let max_i64 = self
                            .emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MAX)));
                        let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, k_val, min_i64);
                        let lo_clamped =
                            self.emit_select(&mut cursor.insts, Ty::I128, below, min_i64, k_val);
                        let above =
                            self.emit_cmp(&mut cursor.insts, CmpOp::SGt, lo_clamped, max_i64);
                        self.emit_select(&mut cursor.insts, Ty::I128, above, max_i64, lo_clamped)
                    };
                    self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, clamped, Ty::I64)
                } else {
                    self.widen_scalar(&mut cursor.insts, k_val, k_info, Ty::I64)
                };
                let unsigned_exp = self.emit_const(
                    &mut cursor.insts,
                    Constant::I8(i8::from(k_info.is_unsigned())),
                );
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let fmt = any_float_format(self.types, dst_ty_id).unwrap_or(FloatFormat::F64);
                let packed =
                    self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let imp = self.imports.float_ldexp();
                let res64 = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[x64, k64, unsigned_exp, packed],
                    Ty::F64,
                );
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| s.ty.is_float())
                    .unwrap_or_else(f64_info);
                let out = if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, res64, Ty::F32)
                } else {
                    res64
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Fma => {
                let [_, b_op, c_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let a64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (b_val, b_info) = self.lower_scalar_operand(b_op, cursor, completed, None)?;
                let b64 = self.scalar_to_f64(&mut cursor.insts, b_val, b_info);
                let (c_val, c_info) = self.lower_scalar_operand(c_op, cursor, completed, None)?;
                let c64 = self.scalar_to_f64(&mut cursor.insts, c_val, c_info);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let fmt = any_float_format(self.types, dst_ty_id).unwrap_or(FloatFormat::F64);
                let packed =
                    self.emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                let imp = self.imports.float_fma();
                let res64 = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[a64, b64, c64, packed],
                    Ty::F64,
                );
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| s.ty.is_float())
                    .unwrap_or_else(f64_info);
                let out = if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, res64, Ty::F32)
                } else {
                    res64
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::SinCos if info.ty.is_float() => {
                let x64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let cos_slot = self.alloc_layout_slot(8, 8);
                let cos_addr = self.emit_stack_addr(&mut cursor.insts, cos_slot);
                let imp = self.imports.float_sincos();
                let sin_v =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[x64, cos_addr], Ty::F64);
                let cos_v = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(cos_v, Ty::F64)],
                    op: Op::Load {
                        addr: cos_addr,
                        offset: 0,
                        ty: Ty::F64,
                        flags: MemFlags::natural(),
                    },
                });
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                let ResolvedPlace::Physical { addr, layout, .. } = dst else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let AggregateLayoutKind::Tuple(members) = &layout.kind else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let [m_sin, m_cos] = members.as_slice() else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let (sin_ty, cos_ty) = match self.types.get(return_ty.semantic_id()) {
                    Type::Tuple(tys) => match tys.as_slice() {
                        [a, b] => (*a, *b),
                        _ => (return_ty.semantic_id(), return_ty.semantic_id()),
                    },
                    _ => (return_ty.semantic_id(), return_ty.semantic_id()),
                };
                let (sin_out, _) = self.round_f64_to_target(sin_v, sin_ty, &mut cursor.insts);
                let (cos_out, _) = self.round_f64_to_target(cos_v, cos_ty, &mut cursor.insts);
                self.store_scalar_into_addr(&mut cursor.insts, addr, m_sin.offset, sin_out);
                self.store_scalar_into_addr(&mut cursor.insts, addr, m_cos.offset, cos_out);
                Ok(())
            }
            MirCollectionOp::Approximate => {
                let eq = match args {
                    [_, right, tolerance] => {
                        let (r_val, r_info) =
                            self.lower_scalar_operand(right, cursor, completed, None)?;
                        let (t_val, t_info) =
                            self.lower_scalar_operand(tolerance, cursor, completed, None)?;
                        let a = self.scalar_to_f64(&mut cursor.insts, val, info);
                        let b = self.scalar_to_f64(&mut cursor.insts, r_val, r_info);
                        let t = self.scalar_to_f64(&mut cursor.insts, t_val, t_info);
                        let diff = self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                        let dist = self.emit_fabs(&mut cursor.insts, diff);
                        self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, t)
                    }
                    [_, right, relative, absolute, negated] => {
                        let (neg_val, neg_info) = self.lower_scalar_operand(
                            negated,
                            cursor,
                            completed,
                            Some(bool_info()),
                        )?;
                        let default_tolerance = matches!(
                            (relative, absolute),
                            (
                                MirOperand::Constant(MirConstant::Float(rel)),
                                MirOperand::Constant(MirConstant::Float(abs)),
                            ) if (*rel - 1e-9).abs() == 0.0 && *abs == 0.0
                        );
                        let (r_val, r_info) =
                            self.lower_scalar_operand(right, cursor, completed, None)?;
                        let equal = if default_tolerance
                            && !info.ty.is_float()
                            && !r_info.ty.is_float()
                        {
                            let needs_wide = info.ty == Ty::I128
                                || r_info.ty == Ty::I128
                                || (info.bit_width == 64 && info.is_unsigned())
                                || (r_info.bit_width == 64 && r_info.is_unsigned());
                            if needs_wide {
                                let a = self.widen_scalar(&mut cursor.insts, val, info, Ty::I128);
                                let b =
                                    self.widen_scalar(&mut cursor.insts, r_val, r_info, Ty::I128);
                                let a_u128 = info.ty == Ty::I128 && info.is_unsigned();
                                let b_u128 = r_info.ty == Ty::I128 && r_info.is_unsigned();
                                let zero = self.emit_const(&mut cursor.insts, Constant::I128(0));
                                let scale = self
                                    .emit_const(&mut cursor.insts, Constant::I128(1_000_000_000));
                                // Exact overflow-free integer check:
                                // `10^9 * |a - b| <= max(|a|, |b|)` iff `|a - b| <= max(|a|, |b|) / 10^9`.
                                let (dist, larger, sign_mismatch) = if a_u128 || b_u128 {
                                    let opp_sign = if a_u128 && b_u128 {
                                        self.emit_const(&mut cursor.insts, Constant::I8(0))
                                    } else if a_u128 {
                                        self.emit_cmp(&mut cursor.insts, CmpOp::SLt, b, zero)
                                    } else {
                                        self.emit_cmp(&mut cursor.insts, CmpOp::SLt, a, zero)
                                    };
                                    let a_lt_b = self.emit_cmp(&mut cursor.insts, CmpOp::ULt, a, b);
                                    let hi =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, b, a);
                                    let lo =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, a, b);
                                    let dist = self.emit_tagged(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        Op::IntBin {
                                            op: IntBinOp::Sub,
                                            lhs: hi,
                                            rhs: lo,
                                        },
                                    );
                                    (dist, hi, opp_sign)
                                } else {
                                    let a_lt_b = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, a, b);
                                    let hi =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, b, a);
                                    let lo =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, a, b);
                                    // `hi >= lo` in signed i128 => `hi - lo` is exact unsigned u128 distance.
                                    let dist = self.emit_tagged(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        Op::IntBin {
                                            op: IntBinOp::Sub,
                                            lhs: hi,
                                            rhs: lo,
                                        },
                                    );
                                    let abs_u128 =
                                        |this: &mut Self, insts: &mut Vec<Inst>, x: ValId| {
                                            let is_neg = this.emit_cmp(insts, CmpOp::SLt, x, zero);
                                            let nx = this.emit_tagged(
                                                insts,
                                                Ty::I128,
                                                Op::IntBin {
                                                    op: IntBinOp::Sub,
                                                    lhs: zero,
                                                    rhs: x,
                                                },
                                            );
                                            this.emit_select(insts, Ty::I128, is_neg, nx, x)
                                        };
                                    let abs_a = abs_u128(self, &mut cursor.insts, a);
                                    let abs_b = abs_u128(self, &mut cursor.insts, b);
                                    let abs_lt =
                                        self.emit_cmp(&mut cursor.insts, CmpOp::ULt, abs_a, abs_b);
                                    let larger = self.emit_select(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        abs_lt,
                                        abs_b,
                                        abs_a,
                                    );
                                    let no_mismatch =
                                        self.emit_const(&mut cursor.insts, Constant::I8(0));
                                    (dist, larger, no_mismatch)
                                };
                                let limit = self.emit_tagged(
                                    &mut cursor.insts,
                                    Ty::I128,
                                    Op::IntBin {
                                        op: IntBinOp::UDiv,
                                        lhs: larger,
                                        rhs: scale,
                                    },
                                );
                                let within =
                                    self.emit_cmp(&mut cursor.insts, CmpOp::ULe, dist, limit);
                                let zero_i8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
                                self.emit_select(
                                    &mut cursor.insts,
                                    Ty::I8,
                                    sign_mismatch,
                                    zero_i8,
                                    within,
                                )
                            } else {
                                let a = self.widen_scalar(&mut cursor.insts, val, info, Ty::I64);
                                let b =
                                    self.widen_scalar(&mut cursor.insts, r_val, r_info, Ty::I64);
                                let imp = self.imports.approx_int();
                                self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I8)
                            }
                        } else {
                            let (rel_val, rel_info) =
                                self.lower_scalar_operand(relative, cursor, completed, None)?;
                            let (abs_val, abs_info) =
                                self.lower_scalar_operand(absolute, cursor, completed, None)?;
                            let mut a = self.scalar_to_f64(&mut cursor.insts, val, info);
                            let mut b = self.scalar_to_f64(&mut cursor.insts, r_val, r_info);
                            let mut rel = self.scalar_to_f64(&mut cursor.insts, rel_val, rel_info);
                            let mut abs = self.scalar_to_f64(&mut cursor.insts, abs_val, abs_info);
                            if info.ty == Ty::F32 && r_info.ty == Ty::F32 {
                                for v in [&mut a, &mut b, &mut rel, &mut abs] {
                                    let reduced = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::FloatDemote,
                                        *v,
                                        Ty::F32,
                                    );
                                    *v = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::FloatPromote,
                                        reduced,
                                        Ty::F64,
                                    );
                                }
                            }
                            let mag_a = self.emit_fabs(&mut cursor.insts, a);
                            let mag_b = self.emit_fabs(&mut cursor.insts, b);
                            let larger = self.emit_rust_fmax(&mut cursor.insts, mag_a, mag_b);
                            let scaled = self.emit_float_bin(
                                &mut cursor.insts,
                                FloatBinOp::Mul,
                                rel,
                                larger,
                            );
                            let limit = self.emit_rust_fmax(&mut cursor.insts, scaled, abs);
                            let diff =
                                self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                            let dist = self.emit_fabs(&mut cursor.insts, diff);
                            self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, limit)
                        };
                        let neg_i8 =
                            self.widen_scalar(&mut cursor.insts, neg_val, neg_info, Ty::I8);
                        self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, equal, neg_i8)
                    }
                    _ => return Err(refuse("runtime-call-collection", &self.name)),
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(eq, bool_info()),
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    // -----------------------------------------------------------------------
    // Decimal conversions with `recovery_block` priority and status traps
    // -----------------------------------------------------------------------

    fn emit_parse_status_failed(&mut self, insts: &mut Vec<Inst>) -> ValId {
        let imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(insts, imp, &[], Ty::I32);
        let zero = self.emit_const(insts, Constant::I32(0));
        self.emit_cmp(insts, CmpOp::Ne, status, zero)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_decimal_convert_with_recovery<F>(
        &mut self,
        failed: ValId,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        build_ok: F,
    ) -> Result<(), LowerError>
    where
        F: FnOnce(&mut Self, &mut BlockCursor, &mut Vec<Block>) -> Result<LoweredValue, LowerError>,
    {
        let ok_bb = self.alloc_block();
        let fail_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let saved_vals = cursor.block_vals.clone();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: ok_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: failed,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });
        let ok_val = build_ok(self, cursor, completed)?;
        self.write_optional_dest(destination, ok_val, cursor, completed)?;
        let ok_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: ok_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_done.cur_bb_params,
            insts: ok_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        let fail_term = if let Some(rec_bb) = conv.recovery_block {
            Term::Jump {
                target: self.resolve_block(rec_bb)?,
                args: vec![],
            }
        } else if let Some(rec_op) = &conv.recovery {
            let fb = self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
            let fb = match dst_repr {
                ValueRepr::Handle(HandleKind::Decimal) => {
                    let ptr = self.coerce_to_dec(fb, false, &mut cursor.insts)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Decimal,
                    }
                }
                ValueRepr::Handle(HandleKind::Inf) => {
                    let ptr = self.coerce_to_inf(fb, &mut cursor.insts)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Inf,
                    }
                }
                _ => fb,
            };
            self.write_optional_dest(destination, fb, cursor, completed)?;
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        } else {
            Term::Trap {
                kind: TrapKind::ConversionFailed,
                site: 0,
            }
        };
        let fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: fail_done.cur_bb_params,
            insts: fail_done.insts,
            term: fail_term,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_lower_decimal_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        src_val: LoweredValue,
        src_ty: TypeId,
        dst_ty: TypeId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let has_recovery = conv.recovery_block.is_some() || conv.recovery.is_some();
        let out = match (src_val, dst_repr) {
            // Decimal -> Decimal (including store check & parameterized decimal[W, S])
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Decimal),
            ) => {
                let fmt = decimal_format_of_type(self.types, dst_ty).unwrap_or(DecimalFormat::D64);
                let checked = if fmt == DecimalFormat::D64 {
                    let imp = self.imports.dec_store();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                } else {
                    let bits =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                    let scale =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                    let imp = self.imports.dec_store_ws();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, bits, scale], Ty::Ptr)
                };
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let failed = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, checked, null);
                if has_recovery {
                    self.emit_decimal_convert_with_recovery(
                        failed,
                        destination,
                        conv,
                        dst_repr,
                        cursor,
                        completed,
                        |_, _, _| {
                            Ok(LoweredValue::Handle {
                                ptr: checked,
                                kind: HandleKind::Decimal,
                            })
                        },
                    )?;
                    return Ok(true);
                }
                if conv.store.is_some() {
                    self.emit_dec_store_trap_branch(cursor, completed, failed, ptr, conv, fmt);
                } else {
                    // Mirror CLIF `convert.rs::convert_dec_store`: explicit `d64 -> d64`
                    // overflow reports `Failure::conversion("OutOfRange", "textus", "numerus")`
                    // (status 2: `text to integer conversion out of range`).
                    let s2 = self.emit_const(&mut cursor.insts, Constant::I32(2));
                    self.emit_conversion_failure(
                        failed,
                        crate::conversion_errors::ConversionFailureSource::Status(s2),
                        cursor,
                        completed,
                    )?;
                }
                LoweredValue::Handle {
                    ptr: checked,
                    kind: HandleKind::Decimal,
                }
            }
            // Int / Float / Text / Inf -> Decimal
            (src, ValueRepr::Handle(HandleKind::Decimal)) => {
                let fmt = decimal_format_of_type(self.types, dst_ty).unwrap_or(DecimalFormat::D64);
                let is_default = fmt == DecimalFormat::D64;
                let (ptr, fallible) = match src {
                    LoweredValue::Scalar(v, info) if info.ty.is_float() => {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                        let out = if is_default {
                            let imp = self.imports.dec_from_float();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[v64], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_float_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[v64, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Scalar(v, info) if matches!(info.policy, ScalarPolicy::Bits) => {
                        let raw = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                        let bits = self
                            .emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                        let scale = self
                            .emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                        let imp = self.imports.dec_from_bits_ws();
                        let out = self.call_rt_import_val(
                            &mut cursor.insts,
                            imp,
                            &[raw, bits, scale],
                            Ty::Ptr,
                        );
                        (out, false)
                    }
                    LoweredValue::Scalar(v, info) => {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                        let out = if is_default {
                            let imp = self.imports.dec_from_int();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[v64], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_int_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[v64, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Handle {
                        ptr: txt,
                        kind: HandleKind::Text,
                    } => {
                        let out = if is_default {
                            let imp = self.imports.dec_from_text();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[txt], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_text_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[txt, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    LoweredValue::Handle {
                        ptr: inf,
                        kind: HandleKind::Inf,
                    } => {
                        let txt_imp = self.imports.inf_text();
                        let txt =
                            self.call_rt_import_val(&mut cursor.insts, txt_imp, &[inf], Ty::Ptr);
                        let out = if is_default {
                            let imp = self.imports.dec_from_text();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[txt], Ty::Ptr)
                        } else {
                            let bits = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.bits())),
                            );
                            let scale = self.emit_const(
                                &mut cursor.insts,
                                Constant::I32(i32::from(fmt.scale())),
                            );
                            let imp = self.imports.dec_from_text_ws();
                            self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[txt, bits, scale],
                                Ty::Ptr,
                            )
                        };
                        (out, true)
                    }
                    _ => return Err(refuse("decimal-convert-src", &self.name)),
                };
                if fallible {
                    if has_recovery {
                        let failed = self.emit_parse_status_failed(&mut cursor.insts);
                        self.emit_decimal_convert_with_recovery(
                            failed,
                            destination,
                            conv,
                            dst_repr,
                            cursor,
                            completed,
                            |_, _, _| {
                                Ok(LoweredValue::Handle {
                                    ptr,
                                    kind: HandleKind::Decimal,
                                })
                            },
                        )?;
                        return Ok(true);
                    }
                    self.emit_decimal_status_failure(conv, cursor, completed)?;
                }
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                }
            }
            // Decimal -> Text
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Text),
            ) => {
                let imp = self.imports.dec_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: txt,
                    kind: HandleKind::Text,
                }
            }
            // Decimal -> Inf
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Handle(HandleKind::Inf),
            ) => {
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(self.conversion_rounding_mode(conv, 2)),
                );
                let imp = self.imports.inf_from_dec();
                let inf = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, mode], Ty::Ptr);
                if has_recovery {
                    let failed = self.emit_parse_status_failed(&mut cursor.insts);
                    self.emit_decimal_convert_with_recovery(
                        failed,
                        destination,
                        conv,
                        dst_repr,
                        cursor,
                        completed,
                        |_, _, _| {
                            Ok(LoweredValue::Handle {
                                ptr: inf,
                                kind: HandleKind::Inf,
                            })
                        },
                    )?;
                    return Ok(true);
                }
                self.emit_decimal_status_failure(conv, cursor, completed)?;
                LoweredValue::Handle {
                    ptr: inf,
                    kind: HandleKind::Inf,
                }
            }
            // Decimal -> Bits / Int / Float
            (
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                },
                ValueRepr::Scalar(dst_info),
            ) => {
                if matches!(dst_info.policy, ScalarPolicy::Bits) {
                    let fmt =
                        decimal_format_of_type(self.types, src_ty).unwrap_or(DecimalFormat::D64);
                    let bits =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.bits())));
                    let scale =
                        self.emit_const(&mut cursor.insts, Constant::I32(i32::from(fmt.scale())));
                    let imp = self.imports.dec_to_bits_ws();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[ptr, bits, scale],
                        Ty::I64,
                    );
                    let out =
                        self.finish_scalar_to_dst(cursor, completed, raw, i64_info(), *dst_info);
                    LoweredValue::Scalar(out, *dst_info)
                } else if dst_info.ty.is_float() {
                    let dst_fmt = any_float_format(self.types, dst_ty);
                    let is_non_native =
                        dst_fmt.is_some_and(|f| f != FloatFormat::F32 && f != FloatFormat::F64);
                    let rounded = if is_non_native {
                        let narrow = self.emit_const(&mut cursor.insts, Constant::I32(0));
                        let imp = self.imports.dec_to_float();
                        let f64_val = self.call_rt_import_val(
                            &mut cursor.insts,
                            imp,
                            &[ptr, narrow],
                            Ty::F64,
                        );
                        let fmt = dst_fmt.unwrap_or(FloatFormat::F64);
                        let pf = self
                            .emit_const(&mut cursor.insts, Constant::I32(pack_float_format(fmt)));
                        let policy = float_policy_of_type(self.types, dst_ty);
                        if matches!(policy, Some(FloatPolicy::Saturating)) {
                            let imp = self.imports.param_float_saturating_round();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
                        } else {
                            let imp = self.imports.param_float_round();
                            self.call_rt_import_val(&mut cursor.insts, imp, &[f64_val, pf], Ty::F64)
                        }
                    } else {
                        let narrow = self.emit_const(
                            &mut cursor.insts,
                            Constant::I32(i32::from(dst_info.ty == Ty::F32)),
                        );
                        let imp = self.imports.dec_to_float();
                        self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, narrow], Ty::F64)
                    };
                    let checked = self.apply_float_policy_or_range(
                        cursor,
                        completed,
                        rounded,
                        f64_info(),
                        rounded,
                        f64_info(),
                        dst_ty,
                        conv,
                    )?;
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed,
                        checked,
                        f64_info(),
                        *dst_info,
                    );
                    LoweredValue::Scalar(out, *dst_info)
                } else {
                    match self.lower_decimal_to_int_convert(
                        ptr,
                        conv,
                        *dst_info,
                        has_recovery,
                        destination,
                        dst_repr,
                        cursor,
                        completed,
                    )? {
                        Some(val) => val,
                        None => return Ok(true),
                    }
                }
            }
            _ => return Err(refuse("decimal-convert", &self.name)),
        };
        self.write_optional_dest(destination, out, cursor, completed)?;
        Ok(true)
    }

    /// Mirror CLIF `convert.rs:4897-4965` (`convert_dec_int`) for `d64 -> int`:
    /// - `Wrapping*`: pass `(i64::MIN, i64::MAX)` and truncate/canonicalize to `dst_info`.
    /// - `Saturating*`: pass `(lo, hi)`, clamp status-4 (`out of range`) via `dec_compare`,
    ///   and suppress the status-4 failure.
    /// - `Trapping*`: pass `(lo, hi)` and route nonzero status through recovery / error channel / exit 65.
    #[allow(clippy::too_many_arguments)]
    fn lower_decimal_to_int_convert(
        &mut self,
        ptr: ValId,
        conv: &MirConversion,
        dst_info: ScalarInfo,
        has_recovery: bool,
        destination: &Option<MirPlace>,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        let is_wrap = matches!(
            dst_info.policy,
            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
        );
        let is_sat = matches!(
            dst_info.policy,
            ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned
        );
        let (lo_i, hi_i) = if is_wrap {
            (i64::MIN, i64::MAX)
        } else {
            dst_info.int_range().map_or((i64::MIN, i64::MAX), |(l, h)| {
                (
                    i64::try_from(l).unwrap_or(i64::MIN),
                    i64::try_from(h).unwrap_or(i64::MAX),
                )
            })
        };
        let mode = self.emit_const(
            &mut cursor.insts,
            Constant::I32(self.conversion_rounding_mode(conv, 2)),
        );
        let lo = self.emit_const(&mut cursor.insts, Constant::I64(lo_i));
        let hi = self.emit_const(&mut cursor.insts, Constant::I64(hi_i));
        let imp = self.imports.dec_to_int();
        let raw = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, mode, lo, hi], Ty::I64);
        let status_imp = self.imports.numeric_parse_status();
        let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let not_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);

        let (result_i64, failed) = if is_sat {
            let status_4 = self.emit_const(&mut cursor.insts, Constant::I32(4));
            let out_of_range = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, status, status_4);
            let low_dec_imp = self.imports.dec_int();
            let low_dec = self.call_rt_import_val(&mut cursor.insts, low_dec_imp, &[lo], Ty::Ptr);
            let cmp_imp = self.imports.dec_compare();
            let order =
                self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[ptr, low_dec], Ty::I32);
            let negative = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, order, zero);
            let bound = self.emit_select(&mut cursor.insts, Ty::I64, negative, lo, hi);
            let saturated = self.emit_select(&mut cursor.insts, Ty::I64, out_of_range, bound, raw);
            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
            let not_oor = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, out_of_range, one);
            let real_fail = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, not_zero, not_oor);
            (saturated, real_fail)
        } else {
            (raw, not_zero)
        };

        let finish_policy = |this: &mut Self, cur: &mut BlockCursor, comp: &mut Vec<Block>| {
            if is_wrap {
                let narrowed = if dst_info.ty == Ty::I64 {
                    result_i64
                } else {
                    this.emit_convert(&mut cur.insts, ConvertOp::Trunc, result_i64, dst_info.ty)
                };
                this.canonicalize(&mut cur.insts, narrowed, dst_info)
            } else {
                this.finish_scalar_to_dst(cur, comp, result_i64, i64_info(), dst_info)
            }
        };

        if has_recovery {
            self.emit_branch_with_recovery(
                failed,
                destination,
                conv,
                dst_repr,
                cursor,
                completed,
                |this, cur, comp| {
                    Ok((
                        LoweredValue::Scalar(finish_policy(this, cur, comp), dst_info),
                        None,
                    ))
                },
            )?;
            return Ok(None);
        }

        if conv.store.is_none() && self.is_conversion_error_channel() {
            self.emit_conversion_failure(
                failed,
                crate::conversion_errors::ConversionFailureSource::Status(status),
                cursor,
                completed,
            )?;
        } else {
            self.emit_conversion_status_trap_branch(cursor, completed, failed, status);
        }
        let out = finish_policy(self, cursor, completed);
        Ok(Some(LoweredValue::Scalar(out, dst_info)))
    }
}
