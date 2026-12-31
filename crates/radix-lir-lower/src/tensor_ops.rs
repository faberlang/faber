//! Tensor collection ops, elementwise lifts, arithmetic, comparisons, and contractions.
//!
//! Op codes mirror `crates/radix-mir-clif/src/lower/collections/tensor_ops.rs` verbatim.

use crate::aggregate::LoweredValue;
use crate::layout::{HandleKind, ValueRepr};
use crate::tensor::{
    DENSE_KIND_F32, DENSE_KIND_F64, TENSOR_KIND_CF32, TENSOR_KIND_CF64, TENSOR_KIND_WIDE_I128,
    TensorZeroHandleFailure, complex_sum_kind_code, element_is_decimal, is_unsigned_int_type,
    is_wide_tensor_element, optional_tensor_kind_code, packed_tensor_kind_code, resolve_type,
    tensor_elem_tag, tensor_element_type, tensor_kind_code, tensor_store_kind_code,
};
use crate::{Block, BlockCursor, FnLowerer, LowerError, refuse};
use radix_lir::{BitOp, BlockHint, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, Term, Ty};
use radix_mir_core::{
    MirBinOp, MirCollectionOp, MirConstant, MirIntrinsic, MirLiftOp, MirOperand, MirPlace,
    MirRuntimeCall, MirShapedCompare, MirType, MirUnOp,
};
use radix_runtime_contract::scaled_contraction::{QUOTIENT_GROUP_WIDTH, ScaledOrientationCode};
use radix_types::routed_contraction::RoutedContraction;
use radix_types::scaled_contraction::{GroupWidth, ScaledContraction, ScaledOrientation};
use radix_types::vocabulary::{MirBinaryMathFunction, MirMathFunction};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

pub(crate) fn tensor_lift_op_code(op: MirLiftOp) -> Option<i64> {
    match op {
        MirLiftOp::Add => Some(0),
        MirLiftOp::Sub => Some(1),
        MirLiftOp::Mul => Some(2),
        MirLiftOp::Div => Some(3),
        MirLiftOp::Mod => Some(4),
        MirLiftOp::Neg => Some(5),
        MirLiftOp::TrueDiv => Some(6),
        MirLiftOp::Max => Some(7),
        MirLiftOp::Min => Some(8),
        MirLiftOp::Eq => Some(11),
        MirLiftOp::NotEq => Some(12),
        MirLiftOp::Lt => Some(13),
        MirLiftOp::Gt => Some(14),
        MirLiftOp::LtEq => Some(15),
        MirLiftOp::GtEq => Some(16),
        MirLiftOp::Not => Some(17),
        MirLiftOp::And => Some(18),
        MirLiftOp::Or => Some(19),
        MirLiftOp::Coalesce => Some(20),
        _ => None,
    }
}

pub(crate) fn tensor_unary_op_code(op: MirCollectionOp) -> Option<i64> {
    match op {
        MirCollectionOp::TensorMath(function) => Some(match function {
            MirMathFunction::Abs => 0,
            MirMathFunction::Sqrt => 1,
            MirMathFunction::Rsqrt => return None,
            MirMathFunction::Cbrt => 2,
            MirMathFunction::Exp => 3,
            MirMathFunction::Ln => 4,
            MirMathFunction::Log10 => 5,
            MirMathFunction::Sin => 6,
            MirMathFunction::Cos => 7,
            MirMathFunction::Tan => 8,
            MirMathFunction::Asin => 9,
            MirMathFunction::Acos => 10,
            MirMathFunction::Atan => 11,
            MirMathFunction::Sinh => 12,
            MirMathFunction::Cosh => 13,
            MirMathFunction::Tanh => 14,
            MirMathFunction::Asinh => 15,
            MirMathFunction::Acosh => 16,
            MirMathFunction::Atanh => 17,
            MirMathFunction::Exp2 => 18,
            MirMathFunction::Log2 => 19,
            MirMathFunction::Expm1 => 20,
            MirMathFunction::Log1p => 21,
            MirMathFunction::Sign => 22,
            MirMathFunction::Floor => 23,
            MirMathFunction::Ceiling => 24,
            MirMathFunction::Round => 25,
            MirMathFunction::Truncate => 26,
        }),
        MirCollectionOp::TensorRelu => Some(100),
        MirCollectionOp::TensorGelu => Some(101),
        _ => None,
    }
}

pub(crate) fn tensor_binary_op_code(function: MirBinaryMathFunction) -> i64 {
    match function {
        MirBinaryMathFunction::Atan2 => 0,
        MirBinaryMathFunction::Hypot => 1,
    }
}

pub(crate) fn tensor_row_op_code(op: MirCollectionOp, arg_count: usize) -> Option<i64> {
    match op {
        MirCollectionOp::TensorSoftmax if arg_count == 1 => Some(0),
        MirCollectionOp::TensorCausalMaskedSoftmax if arg_count == 1 => Some(1),
        MirCollectionOp::TensorRmsNorm if arg_count == 4 => Some(2),
        MirCollectionOp::TensorLayerNorm if (3..=5).contains(&arg_count) => Some(3),
        MirCollectionOp::TensorCruxEntropia if arg_count == 2 => Some(4),
        MirCollectionOp::TensorNorm if arg_count == 1 => Some(5),
        MirCollectionOp::TensorGather if arg_count == 2 => Some(6),
        MirCollectionOp::TensorRope if arg_count == 4 => Some(7),
        MirCollectionOp::TensorRopeHalf if arg_count == 4 => Some(8),
        MirCollectionOp::TensorSumAxis if arg_count == 2 => Some(9),
        MirCollectionOp::TensorIndexedGather if arg_count == 3 => Some(10),
        MirCollectionOp::TensorIndexedScatter if arg_count == 5 => Some(11),
        _ => None,
    }
}

fn scaled_float_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve_type(table, element) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(DENSE_KIND_F32),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::Primitive(Primitive::Float) => Some(DENSE_KIND_F64),
        _ => None,
    }
}

fn binop_to_lift(op: MirBinOp) -> Option<MirLiftOp> {
    match op {
        MirBinOp::Add => Some(MirLiftOp::Add),
        MirBinOp::Sub => Some(MirLiftOp::Sub),
        MirBinOp::Mul => Some(MirLiftOp::Mul),
        MirBinOp::Div => Some(MirLiftOp::Div),
        MirBinOp::Mod => Some(MirLiftOp::Mod),
        MirBinOp::Eq => Some(MirLiftOp::Eq),
        MirBinOp::NotEq => Some(MirLiftOp::NotEq),
        MirBinOp::Lt => Some(MirLiftOp::Lt),
        MirBinOp::Gt => Some(MirLiftOp::Gt),
        MirBinOp::LtEq => Some(MirLiftOp::LtEq),
        MirBinOp::GtEq => Some(MirLiftOp::GtEq),
        MirBinOp::And => Some(MirLiftOp::And),
        MirBinOp::Or => Some(MirLiftOp::Or),
        _ => None,
    }
}

fn is_tensor_collection_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorCreate
            | MirCollectionOp::TensorFromFlat
            | MirCollectionOp::TensorFlatten
            | MirCollectionOp::TensorGet
            | MirCollectionOp::TensorSet
            | MirCollectionOp::TensorFill
            | MirCollectionOp::TensorCopyInto
            | MirCollectionOp::TensorSliceView
            | MirCollectionOp::TensorReshape
            | MirCollectionOp::TensorExpand
            | MirCollectionOp::TensorShift
            | MirCollectionOp::TensorTranspose
            | MirCollectionOp::TensorMean
            | MirCollectionOp::TensorMaterialize
            | MirCollectionOp::TensorSliceNd
            | MirCollectionOp::TensorSlice
            | MirCollectionOp::TensorShape
            | MirCollectionOp::TensorRank
            | MirCollectionOp::TensorMax
            | MirCollectionOp::TensorMin
            | MirCollectionOp::TensorMatMul
            | MirCollectionOp::TensorTopk
            | MirCollectionOp::TensorLdexp
            | MirCollectionOp::TensorFma
            | MirCollectionOp::TensorAdd
            | MirCollectionOp::TensorSub
            | MirCollectionOp::TensorMul
            | MirCollectionOp::TensorDiv
            | MirCollectionOp::TensorNeg
            | MirCollectionOp::TensorMath(_)
            | MirCollectionOp::TensorMath2(_)
            | MirCollectionOp::TensorRelu
            | MirCollectionOp::TensorGelu
            | MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorLayerNorm
            | MirCollectionOp::TensorCruxEntropia
            | MirCollectionOp::TensorNorm
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorIndexedGather
            | MirCollectionOp::TensorIndexedScatter
            | MirCollectionOp::TensorSumAxis
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
            | MirCollectionOp::SparseGet
            | MirCollectionOp::SparseDensify
            | MirCollectionOp::SparseNonzeroCount
    )
}

impl FnLowerer<'_> {
    pub(crate) fn lower_tensor_or_refuse(
        &mut self,
        destination: &Option<MirPlace>,
        call: &MirRuntimeCall,
        other: &MirIntrinsic,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if self.try_lower_tensor_intrinsic(destination, call, cursor, completed)? {
            Ok(())
        } else {
            Err(refuse(crate::emit::intrinsic_family(other), &self.name))
        }
    }

    /// Unified single entry point from `emit.rs` for all tensor-family `MirIntrinsic`s.
    pub(crate) fn try_lower_tensor_intrinsic(
        &mut self,
        destination: &Option<MirPlace>,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if !matches!(
            call.intrinsic,
            MirIntrinsic::TensorShapeCheck(_)
                | MirIntrinsic::TensorShapeSize(_)
                | MirIntrinsic::TensorEdgePolicy(_)
                | MirIntrinsic::TensorLift(_)
                | MirIntrinsic::TensorPermute(_)
                | MirIntrinsic::ScaledContraction(_)
                | MirIntrinsic::RoutedContraction(_)
        ) {
            return Ok(false);
        }
        self.lower_tensor_intrinsic(destination, call, cursor, completed)?;
        Ok(true)
    }

    /// Unified handler for tensor-family `MirIntrinsic`s.
    pub(crate) fn lower_tensor_intrinsic(
        &mut self,
        destination: &Option<MirPlace>,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match &call.intrinsic {
            MirIntrinsic::TensorShapeCheck(check) => {
                self.lower_tensor_shape_check(check, &call.args, cursor, completed)
            }
            MirIntrinsic::TensorShapeSize(expr) => self.lower_tensor_shape_size(
                destination,
                expr,
                &call.args,
                call.return_ty,
                cursor,
                completed,
            ),
            MirIntrinsic::TensorEdgePolicy(policy) => {
                self.lower_tensor_edge_policy(destination, policy, &call.args, cursor, completed)
            }
            MirIntrinsic::TensorPermute(axes) => self.lower_tensor_permute(
                destination,
                axes.as_slice(),
                &call.args,
                cursor,
                completed,
            ),
            MirIntrinsic::TensorLift(op) => {
                self.lower_tensor_lift(destination, *op, call, cursor, completed)
            }
            MirIntrinsic::ScaledContraction(contract) => {
                self.lower_scaled_contraction(destination, contract, call, cursor, completed)
            }
            MirIntrinsic::RoutedContraction(contract) => {
                self.lower_routed_contraction(destination, contract, call, cursor, completed)
            }
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    /// Intercept tensor/sparse `MirCollectionOp` calls before `lower_collection_op` evaluates
    /// `args[0]` (which may be a type/metatype operand on `TensorCreate` / `TensorFromFlat`).
    pub(crate) fn try_lower_tensor_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let recv_is_tensor = args.first().is_some_and(|r| {
            matches!(
                self.peek_operand_repr(r, &cursor.block_vals),
                Some(ValueRepr::Handle(HandleKind::Tensor))
            )
        });
        let ret_is_tensor = matches!(
            resolve_type(self.types, return_ty.semantic_id()),
            Type::Tensor(..)
        );
        if !is_tensor_collection_op(*op)
            && !((matches!(op, MirCollectionOp::Length | MirCollectionOp::Sum) && recv_is_tensor)
                || (matches!(op, MirCollectionOp::Maximum | MirCollectionOp::Minimum)
                    && ret_is_tensor))
        {
            return Ok(false);
        }
        match *op {
            MirCollectionOp::Length => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.tensor_length();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, crate::collections::i64_info()),
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorRank => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.tensor_rank();
                let rank = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(rank, crate::collections::i64_info()),
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorShape => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.tensor_shape();
                let list = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle: list,
                        info: crate::layout::RuntimeArrayInfo::from_elem(ValueRepr::Scalar(
                            crate::collections::i64_info(),
                        )),
                    },
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorCreate => {
                self.lower_tensor_create(destination, return_ty, args, cursor, completed)?;
            }
            MirCollectionOp::TensorFromFlat => {
                self.lower_tensor_from_flat(destination, return_ty, args, cursor, completed)?;
            }
            MirCollectionOp::TensorFlatten => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let Type::Array(elem_ty) = *resolve_type(self.types, return_ty.semantic_id())
                else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let tag = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(tensor_elem_tag(self.types, elem_ty)),
                );
                let imp = self.imports.tensor_flatten();
                let raw_list = self.call_rt_import_val(&mut cursor.insts, imp, &[h, tag], Ty::Ptr);
                let list = if self.is_f32_elem_type(elem_ty) {
                    self.emit_tensor_flat_to_f32_rt_array(raw_list, cursor, completed)
                } else {
                    raw_list
                };
                let info = self.runtime_array_info_for_ty(return_ty)?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: list, info },
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorGet | MirCollectionOp::SparseGet => {
                self.lower_tensor_get(destination, return_ty, args, cursor, completed)?;
            }
            MirCollectionOp::TensorSet => {
                self.lower_tensor_set(args, cursor, completed)?;
            }
            MirCollectionOp::TensorFill => {
                self.lower_tensor_fill(destination, args, cursor, completed)?;
            }
            MirCollectionOp::TensorCopyInto => {
                let [dst_op, src_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let d = self.lower_tensor_handle_i64(dst_op, cursor, completed)?;
                let s = self.lower_tensor_handle_i64(src_op, cursor, completed)?;
                let imp = self.imports.tensor_copy_into();
                self.call_rt_import_void(&mut cursor.insts, imp, &[d, s]);
            }
            MirCollectionOp::TensorSliceView => {
                let [base_op, idx_op, ext_op, src_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let base = self.lower_tensor_handle_i64(base_op, cursor, completed)?;
                let (idx, _) = self.lower_scalar_operand(idx_op, cursor, completed, None)?;
                let (ext, _) = self.lower_scalar_operand(ext_op, cursor, completed, None)?;
                let src = self.lower_tensor_handle_i64(src_op, cursor, completed)?;
                let imp = self.imports.tensor_slice_view_copy_into();
                self.call_rt_import_void(&mut cursor.insts, imp, &[base, idx, ext, src]);
            }
            MirCollectionOp::TensorReshape | MirCollectionOp::TensorExpand => {
                let [recv, shape_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let LoweredValue::RuntimeArray { handle: shape, .. } =
                    self.lower_typed_operand(shape_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let imp = if *op == MirCollectionOp::TensorExpand {
                    self.imports.tensor_expand()
                } else {
                    self.imports.tensor_reshape()
                };
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[h, shape], Ty::I64);
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorTranspose => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.tensor_transpose();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::I64);
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorMaterialize | MirCollectionOp::SparseDensify => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let out = if *op == MirCollectionOp::TensorMaterialize {
                    let imp = self.imports.tensor_materialize();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::I64)
                } else {
                    h
                };
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::SparseNonzeroCount => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.sparse_nonzero_count();
                let cnt = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(cnt, crate::collections::i64_info()),
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorSlice => {
                if !matches!(args.len(), 3 | 4) {
                    return Err(refuse("runtime-call-tensor", &self.name));
                }
                let h = self.lower_tensor_handle_i64(&args[0], cursor, completed)?;
                let (s, si) = self.lower_scalar_operand(&args[1], cursor, completed, None)?;
                let (e, ei) = self.lower_scalar_operand(&args[2], cursor, completed, None)?;
                let start = self.widen_scalar(&mut cursor.insts, s, si, Ty::I64);
                let end = self.widen_scalar(&mut cursor.insts, e, ei, Ty::I64);
                let step = if let Some(step_op) = args.get(3) {
                    let (st, sti) = self.lower_scalar_operand(step_op, cursor, completed, None)?;
                    self.widen_scalar(&mut cursor.insts, st, sti, Ty::I64)
                } else {
                    self.emit_const(&mut cursor.insts, Constant::I64(1))
                };
                let imp = self.imports.tensor_slice();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[h, start, end, step],
                    Ty::I64,
                );
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorSliceNd => {
                let [recv, starts, ends, steps, keeps, incls] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let mut ptrs = Vec::with_capacity(5);
                for op in [starts, ends, steps, keeps, incls] {
                    let LoweredValue::RuntimeArray { handle, .. } =
                        self.lower_typed_operand(op, cursor, completed, None)?
                    else {
                        return Err(refuse("runtime-call-tensor", &self.name));
                    };
                    ptrs.push(handle);
                }
                let imp = self.imports.tensor_slice_nd();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[h, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4]],
                    Ty::I64,
                );
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorShift => {
                let [recv, shift_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let LoweredValue::RuntimeArray { handle: shift, .. } =
                    self.lower_typed_operand(shift_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let imp = self.imports.tensor_shift();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[h, shift], Ty::I64);
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::Sum => {
                self.lower_tensor_sum(destination, args, cursor, completed)?;
            }
            MirCollectionOp::TensorMean => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let imp = self.imports.tensor_mean();
                let mean = self.call_rt_import_val(&mut cursor.insts, imp, &[h], Ty::F64);
                let dst_info = super::classify_type(self.types, return_ty, &self.name)?
                    .ok_or_else(|| refuse("runtime-call-tensor", &self.name))?;
                let out = if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, mean, Ty::F32)
                } else {
                    mean
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorMax | MirCollectionOp::TensorMin => {
                self.lower_tensor_extremum(destination, *op, args, return_ty, cursor, completed)?;
            }
            MirCollectionOp::TensorMatMul => {
                self.lower_tensor_matmul(destination, return_ty, args, cursor, completed)?;
            }
            MirCollectionOp::TensorTopk => {
                self.lower_tensor_topk(destination, args, cursor, completed)?;
            }
            MirCollectionOp::TensorFma => {
                let [a_op, b_op, c_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let a = self.lower_tensor_handle_i64(a_op, cursor, completed)?;
                let b = self.lower_tensor_handle_i64(b_op, cursor, completed)?;
                let c = self.lower_tensor_handle_i64(c_op, cursor, completed)?;
                let kind = self.tensor_result_kind(return_ty)?;
                let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
                let imp = self.imports.tensor_fma();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[a, b, c, kind_v], Ty::I64);
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorLdexp => {
                self.lower_tensor_ldexp(destination, return_ty, args, cursor, completed)?;
            }
            MirCollectionOp::TensorMath(MirMathFunction::Sqrt | MirMathFunction::Cbrt) => {
                let [operand] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let MirCollectionOp::TensorMath(func) = *op else {
                    unreachable!();
                };
                let op_code = if func == MirMathFunction::Sqrt { 9 } else { 10 };
                let kind = self.tensor_result_kind(return_ty)?;
                if matches!(kind, TENSOR_KIND_CF32 | TENSOR_KIND_CF64) {
                    return Err(refuse("runtime-call-tensor", &self.name));
                }
                let lv = self.lower_typed_operand(operand, cursor, completed, None)?;
                let (lt, lb) = self.encode_tensor_cell_value(&mut cursor.insts, lv, None)?;
                let zt = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let zb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let opc = self.emit_const(&mut cursor.insts, Constant::I64(op_code));
                let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
                let imp = self.imports.tensor_arithmetic();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[opc, lt, lb, zt, zb, kind_v],
                    Ty::I64,
                );
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorMath(_)
            | MirCollectionOp::TensorRelu
            | MirCollectionOp::TensorGelu => {
                let [recv] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let Some(op_code) = tensor_unary_op_code(*op) else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
                let kind = self.tensor_result_kind(return_ty)?;
                let opc = self.emit_const(&mut cursor.insts, Constant::I64(op_code));
                let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
                let imp = self.imports.tensor_map();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[h, opc, kind_v], Ty::I64);
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorMath2(func) => {
                let [l_op, r_op] = args else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let lh = self.lower_tensor_handle_i64(l_op, cursor, completed)?;
                let rh = self.lower_tensor_handle_i64(r_op, cursor, completed)?;
                let kind = self.tensor_result_kind(return_ty)?;
                let opc = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(tensor_binary_op_code(func)),
                );
                let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
                let imp = self.imports.tensor_map2();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[lh, rh, opc, kind_v],
                    Ty::I64,
                );
                let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
                self.write_opt_dest(destination, val, cursor, completed)?;
            }
            MirCollectionOp::TensorAdd
            | MirCollectionOp::TensorSub
            | MirCollectionOp::TensorMul
            | MirCollectionOp::TensorDiv
            | MirCollectionOp::TensorNeg => {
                let lift = match *op {
                    MirCollectionOp::TensorAdd => MirLiftOp::Add,
                    MirCollectionOp::TensorSub => MirLiftOp::Sub,
                    MirCollectionOp::TensorMul => MirLiftOp::Mul,
                    MirCollectionOp::TensorDiv => MirLiftOp::Div,
                    _ => MirLiftOp::Neg,
                };
                self.lower_tensor_lift_with_mode(
                    destination,
                    lift,
                    return_ty,
                    args,
                    true,
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::Maximum | MirCollectionOp::Minimum => {
                let lift = if *op == MirCollectionOp::Maximum {
                    MirLiftOp::Max
                } else {
                    MirLiftOp::Min
                };
                self.lower_tensor_lift_with_mode(
                    destination,
                    lift,
                    return_ty,
                    args,
                    false,
                    cursor,
                    completed,
                )?;
            }
            MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorLayerNorm
            | MirCollectionOp::TensorCruxEntropia
            | MirCollectionOp::TensorNorm
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorIndexedGather
            | MirCollectionOp::TensorIndexedScatter
            | MirCollectionOp::TensorSumAxis
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf => {
                self.lower_tensor_rows(destination, *op, return_ty, args, cursor, completed)?;
            }
            _ => return Err(refuse("runtime-call-tensor", &self.name)),
        }
        Ok(true)
    }

    fn tensor_result_kind(&self, return_ty: MirType) -> Result<i64, LowerError> {
        let Some(elem) = tensor_element_type(self.types, return_ty.semantic_id()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        if is_wide_tensor_element(self.types, elem) {
            return Ok(TENSOR_KIND_WIDE_I128);
        }
        tensor_kind_code(self.types, elem)
            .or_else(|| packed_tensor_kind_code(self.types, elem))
            .ok_or_else(|| refuse("runtime-call-tensor", &self.name))
    }

    fn lower_tensor_create(
        &mut self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [_, fill_op, shape_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(elem) = tensor_element_type(self.types, return_ty.semantic_id()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(kind) = tensor_kind_code(self.types, elem)
            .or_else(|| packed_tensor_kind_code(self.types, elem))
        else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let shape = self.emit_tensor_extents(return_ty, Some(shape_op), cursor, completed)?;
        let fill = self.lower_typed_operand(fill_op, cursor, completed, None)?;
        let (tag, bits) = self.encode_tensor_cell_value(&mut cursor.insts, fill, Some(elem))?;
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = self.imports.tensor_create();
        let h =
            self.call_rt_import_val(&mut cursor.insts, imp, &[tag, bits, shape, kind_v], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_from_flat(
        &mut self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (flat_op, shape_op, fill_op) = match args {
            [_, flat, shape] => (flat, shape, None),
            [_, flat, shape, fill] => (flat, shape, Some(fill)),
            _ => return Err(refuse("runtime-call-tensor", &self.name)),
        };
        let Some(elem) = tensor_element_type(self.types, return_ty.semantic_id()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        if element_is_decimal(self.types, elem)
            || optional_tensor_kind_code(self.types, elem).is_some()
        {
            return Err(refuse("runtime-call-tensor", &self.name));
        }
        let Some(kind) = tensor_kind_code(self.types, elem)
            .or_else(|| packed_tensor_kind_code(self.types, elem))
        else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let LoweredValue::RuntimeArray {
            handle: raw_list, ..
        } = self.lower_typed_operand(flat_op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let list_is_f32 = matches!(
            self.operand_type_id(flat_op).map(|t| resolve_type(self.types, t)),
            Some(Type::Array(src_elem)) if self.is_f32_elem_type(*src_elem)
        );
        let list = if list_is_f32 {
            self.emit_f32_rt_array_to_tensor_flat(raw_list, cursor, completed)
        } else {
            raw_list
        };
        let shape = self.emit_tensor_extents(return_ty, Some(shape_op), cursor, completed)?;
        let (fill_tag, fill_bits, flags) = if let Some(fop) = fill_op {
            let fv = self.lower_typed_operand(fop, cursor, completed, None)?;
            let (t, b) = self.encode_tensor_cell_value(&mut cursor.insts, fv, Some(elem))?;
            (t, b, 1i32)
        } else {
            (
                self.emit_const(&mut cursor.insts, Constant::I32(0)),
                self.emit_const(&mut cursor.insts, Constant::I64(0)),
                0i32,
            )
        };
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let flags_v = self.emit_const(&mut cursor.insts, Constant::I32(flags));
        let imp = self.imports.tensor_from_flat_cells();
        let h = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[list, shape, kind_v, fill_tag, fill_bits, flags_v],
            Ty::I64,
        );
        if flags == 0 {
            self.route_tensor_zero_handle(
                cursor,
                completed,
                h,
                TensorZeroHandleFailure::FlatList,
                true,
            )?;
        }
        let val = self.emit_tensor_handle_value(&mut cursor.insts, h);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_index_list(
        &mut self,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<radix_lir::ValId, LowerError> {
        match self.lower_typed_operand(idx_op, cursor, completed, None)? {
            LoweredValue::RuntimeArray { handle, .. } => Ok(handle),
            LoweredValue::Physical { addr, layout, .. } => {
                let crate::layout::AggregateLayoutKind::BoundedArray {
                    elem,
                    elem_stride,
                    data_offset,
                    ..
                } = layout.kind
                else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let ValueRepr::Scalar(info) = *elem else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                let is_int = matches!(
                    info.policy,
                    crate::ScalarPolicy::TrappingSigned
                        | crate::ScalarPolicy::TrappingUnsigned
                        | crate::ScalarPolicy::WrappingSigned
                        | crate::ScalarPolicy::WrappingUnsigned
                        | crate::ScalarPolicy::SaturatingSigned
                        | crate::ScalarPolicy::SaturatingUnsigned
                );
                if !is_int || info.ty.int_bits().is_none() || info.ty == Ty::I128 {
                    return Err(refuse("runtime-call-tensor", &self.name));
                }
                let len = self.load_i64(&mut cursor.insts, addr);
                let arr_slot = self.slot_addr(&mut cursor.insts, 8, 8);
                let arr0 = self.emit_array_new(&mut cursor.insts, radix_abi::VALUE_KIND_I64);
                self.st_ptr(&mut cursor.insts, arr_slot, arr0);
                let base = self.emit_ptr_offset(&mut cursor.insts, addr, data_offset);
                let idx_slot = self.i64_slot(&mut cursor.insts, 0);
                let stride =
                    self.emit_const(&mut cursor.insts, Constant::I64(i64::from(elem_stride)));
                let elem_repr = ValueRepr::Scalar(info);
                self.emit_spread_loop(cursor, completed, idx_slot, len, |this, i, bc, _| {
                    let off = this.i64_bin(&mut bc.insts, radix_lir::IntBinOp::Mul, i, stride);
                    let elem_ptr = this.ptr_add(&mut bc.insts, base, off);
                    let LoweredValue::Scalar(raw, raw_info) =
                        this.load_from_addr(&mut bc.insts, elem_ptr, &elem_repr)
                    else {
                        return Err(refuse("runtime-call-tensor", &this.name));
                    };
                    let coord = this.widen_scalar(&mut bc.insts, raw, raw_info, Ty::I64);
                    let cur_arr = this.emit_load_ptr(&mut bc.insts, arr_slot, 0);
                    let next_arr = this.emit_array_push(&mut bc.insts, cur_arr, coord);
                    this.st_ptr(&mut bc.insts, arr_slot, next_arr);
                    Ok(())
                })?;
                Ok(self.emit_load_ptr(&mut cursor.insts, arr_slot, 0))
            }
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    fn lower_tensor_get(
        &mut self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv, idx_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let index = self.lower_tensor_index_list(idx_op, cursor, completed)?;
        let Some(recv_ty) = self.operand_type_id(recv) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(elem_ty) = tensor_element_type(self.types, recv_ty) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let is_opt = matches!(
            resolve_type(self.types, return_ty.semantic_id()),
            Type::Option(_)
        );
        if is_opt {
            // `tensor_get_opt` returns a raw `*const Present` (`0` = none) bitcast as `i64`.
            let imp = self.imports.tensor_get_opt();
            let raw_opt = self.call_rt_import_val(&mut cursor.insts, imp, &[h, index], Ty::I64);
            let dst_repr = crate::layout::classify_repr_with_channels(
                self.mir_ctx,
                return_ty,
                &self.name,
                self.channel_handles,
            )?;
            let ValueRepr::Physical(opt_layout) = dst_repr else {
                return Err(refuse("runtime-call-tensor", &self.name));
            };
            let crate::layout::AggregateLayoutKind::Option {
                payload,
                payload_offset,
                ..
            } = &opt_layout.kind
            else {
                return Err(refuse("runtime-call-tensor", &self.name));
            };
            let slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
            let out_addr = self.emit_stack_addr(&mut cursor.insts, slot);
            let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let is_none = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, raw_opt, zero);
            let none_bb = self.alloc_block();
            let some_bb = self.alloc_block();
            let join_bb = self.alloc_block();
            let prev_id = cursor.cur_bb_id;
            let prev_params = std::mem::take(&mut cursor.cur_bb_params);
            let prev_insts = std::mem::take(&mut cursor.insts);
            completed.push(Block {
                id: prev_id,
                params: prev_params,
                hint: BlockHint::Normal,
                insts: prev_insts,
                term: Term::Branch {
                    cond: is_none,
                    then_bb: none_bb,
                    then_args: vec![],
                    else_bb: some_bb,
                    else_args: vec![],
                },
            });
            let mut n_insts = vec![];
            let z8 = self.emit_const(&mut n_insts, Constant::I8(0));
            n_insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: out_addr,
                    offset: 0,
                    val: z8,
                    flags: MemFlags::natural(),
                },
            });
            completed.push(Block {
                id: none_bb,
                params: vec![],
                hint: BlockHint::Normal,
                insts: n_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });
            let mut s_insts = vec![];
            let one8 = self.emit_const(&mut s_insts, Constant::I8(1));
            s_insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: out_addr,
                    offset: 0,
                    val: one8,
                    flags: MemFlags::natural(),
                },
            });
            let p_ptr = self.emit_convert(&mut s_insts, ConvertOp::Bitcast, raw_opt, Ty::Ptr);
            let bits = self.alloc_val();
            s_insts.push(Inst {
                results: vec![(bits, Ty::I64)],
                op: Op::Load {
                    addr: p_ptr,
                    offset: 8,
                    ty: Ty::I64,
                    flags: MemFlags::natural(),
                },
            });
            let val = self.decode_tensor_cell_value(&mut s_insts, bits, payload)?;
            let p_addr = self.emit_ptr_offset(&mut s_insts, out_addr, *payload_offset);
            let raw_val = match val {
                LoweredValue::Scalar(v, _) => v,
                LoweredValue::Handle { ptr, .. } => ptr,
                LoweredValue::RuntimeArray { handle, .. } => handle,
                _ => return Err(refuse("runtime-call-tensor", &self.name)),
            };
            s_insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: p_addr,
                    offset: 0,
                    val: raw_val,
                    flags: MemFlags::natural(),
                },
            });
            completed.push(Block {
                id: some_bb,
                params: vec![],
                hint: BlockHint::Normal,
                insts: s_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });
            cursor.cur_bb_id = join_bb;
            return self.write_opt_dest(
                destination,
                LoweredValue::Physical {
                    addr: out_addr,
                    layout: opt_layout,
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                },
                cursor,
                completed,
            );
        }
        let elem_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(elem_ty),
            &self.name,
            self.channel_handles,
        )?;
        let imp = self.imports.tensor_get();
        let bits = self.call_rt_import_val(&mut cursor.insts, imp, &[h, index], Ty::I64);
        let val = self.decode_tensor_cell_value(&mut cursor.insts, bits, &elem_repr)?;
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_set(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv, idx_op, val_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let index = self.lower_tensor_index_list(idx_op, cursor, completed)?;
        let elem_ty = self
            .operand_type_id(recv)
            .and_then(|t| tensor_element_type(self.types, t));
        let val = self.lower_typed_operand(val_op, cursor, completed, None)?;
        let (tag, bits) = self.encode_tensor_cell_value(&mut cursor.insts, val, elem_ty)?;
        let imp = self.imports.tensor_set();
        self.call_rt_import_void(&mut cursor.insts, imp, &[h, index, tag, bits]);
        Ok(())
    }

    fn lower_tensor_fill(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv, fill_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let copy = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::from(destination.is_some())),
        );
        let fill_is_tensor = matches!(
            self.peek_operand_repr(fill_op, &cursor.block_vals),
            Some(ValueRepr::Handle(HandleKind::Tensor))
        );
        let out = if fill_is_tensor {
            let fh = self.lower_tensor_handle_i64(fill_op, cursor, completed)?;
            let imp = self.imports.tensor_fill_row();
            self.call_rt_import_val(&mut cursor.insts, imp, &[h, fh, copy], Ty::I64)
        } else {
            let elem_ty = self
                .operand_type_id(recv)
                .and_then(|t| tensor_element_type(self.types, t));
            let fv = self.lower_typed_operand(fill_op, cursor, completed, None)?;
            let (tag, bits) = self.encode_tensor_cell_value(&mut cursor.insts, fv, elem_ty)?;
            let imp = self.imports.tensor_fill();
            self.call_rt_import_val(&mut cursor.insts, imp, &[h, tag, bits, copy], Ty::I64)
        };
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_sum(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(recv_ty) = self.operand_type_id(recv) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(elem) = tensor_element_type(self.types, recv_ty) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        if element_is_decimal(self.types, elem) {
            return Err(refuse("runtime-call-tensor", &self.name));
        }
        let kind = if let Some(fmt) = self.types.complex_float_format(elem) {
            complex_sum_kind_code(fmt)
        } else {
            tensor_kind_code(self.types, elem)
                .ok_or_else(|| refuse("runtime-call-tensor", &self.name))?
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = self.imports.tensor_sum();
        let bits = self.call_rt_import_val(&mut cursor.insts, imp, &[h, kind_v], Ty::I64);
        let elem_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(elem),
            &self.name,
            self.channel_handles,
        )?;
        let val = self.decode_tensor_cell_value(&mut cursor.insts, bits, &elem_repr)?;
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_extremum(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !(1..=2).contains(&args.len()) {
            return Err(refuse("runtime-call-tensor", &self.name));
        }
        let h = self.lower_tensor_handle_i64(&args[0], cursor, completed)?;
        let identity = if let Some(id_op) = args.get(1) {
            let (v, info) = self.lower_scalar_operand(id_op, cursor, completed, None)?;
            let f = if info.ty == Ty::F64 {
                v
            } else if info.ty == Ty::F32 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, v, Ty::F64)
            } else {
                let op = if info.is_signed_int() {
                    ConvertOp::SIntToFloat
                } else {
                    ConvertOp::UIntToFloat
                };
                self.emit_convert(&mut cursor.insts, op, v, Ty::F64)
            };
            let t = self.emit_const(&mut cursor.insts, Constant::I32(1));
            let b = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, f, Ty::I64);
            self.emit_present_box(&mut cursor.insts, t, b)
        } else {
            self.emit_const(&mut cursor.insts, Constant::NullPtr)
        };
        let maximum = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::from(op == MirCollectionOp::TensorMax)),
        );
        let imp = self.imports.tensor_extremum();
        let pres =
            self.call_rt_import_val(&mut cursor.insts, imp, &[h, maximum, identity], Ty::Ptr);
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            return_ty,
            &self.name,
            self.channel_handles,
        )?;
        match dst_repr {
            ValueRepr::Scalar(info) if info.ty.is_float() => {
                let bits = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(bits, Ty::I64)],
                    op: Op::Load {
                        addr: pres,
                        offset: 8,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                });
                let f64_v = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, bits, Ty::F64);
                let out = if info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, f64_v, Ty::F32)
                } else {
                    f64_v
                };
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(dst, LoweredValue::Scalar(out, info), cursor, completed)
            }
            ValueRepr::Physical(opt_layout)
                if matches!(
                    opt_layout.kind,
                    crate::layout::AggregateLayoutKind::Option { .. }
                ) =>
            {
                let crate::layout::AggregateLayoutKind::Option {
                    payload,
                    payload_offset,
                    ..
                } = &opt_layout.kind
                else {
                    unreachable!();
                };
                let ValueRepr::Scalar(info) = **payload else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                if !info.ty.is_float() {
                    return Err(refuse("runtime-call-tensor", &self.name));
                }
                let slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
                let out_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                let null_p = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let is_none = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, pres, null_p);
                let none_bb = self.alloc_block();
                let some_bb = self.alloc_block();
                let join_bb = self.alloc_block();
                let prev_id = cursor.cur_bb_id;
                let prev_params = std::mem::take(&mut cursor.cur_bb_params);
                let prev_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: prev_id,
                    params: prev_params,
                    hint: BlockHint::Normal,
                    insts: prev_insts,
                    term: Term::Branch {
                        cond: is_none,
                        then_bb: none_bb,
                        then_args: vec![],
                        else_bb: some_bb,
                        else_args: vec![],
                    },
                });
                let mut n_insts = vec![];
                let z8 = self.emit_const(&mut n_insts, Constant::I8(0));
                n_insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: out_addr,
                        offset: 0,
                        val: z8,
                        flags: MemFlags::natural(),
                    },
                });
                completed.push(Block {
                    id: none_bb,
                    params: vec![],
                    hint: BlockHint::Normal,
                    insts: n_insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                });
                let mut s_insts = vec![];
                let one8 = self.emit_const(&mut s_insts, Constant::I8(1));
                s_insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: out_addr,
                        offset: 0,
                        val: one8,
                        flags: MemFlags::natural(),
                    },
                });
                let bits = self.alloc_val();
                s_insts.push(Inst {
                    results: vec![(bits, Ty::I64)],
                    op: Op::Load {
                        addr: pres,
                        offset: 8,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                });
                let f64_v = self.emit_convert(&mut s_insts, ConvertOp::Bitcast, bits, Ty::F64);
                let out = if info.ty == Ty::F32 {
                    self.emit_convert(&mut s_insts, ConvertOp::FloatDemote, f64_v, Ty::F32)
                } else {
                    f64_v
                };
                s_insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: out_addr,
                        offset: i32::try_from(*payload_offset).unwrap_or(0),
                        val: out,
                        flags: MemFlags::natural(),
                    },
                });
                completed.push(Block {
                    id: some_bb,
                    params: vec![],
                    hint: BlockHint::Normal,
                    insts: s_insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                });
                cursor.cur_bb_id = join_bb;
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(
                    dst,
                    LoweredValue::Physical {
                        addr: out_addr,
                        layout: opt_layout,
                        base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    },
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    fn lower_tensor_matmul(
        &mut self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [left_op, right_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(elem) = tensor_element_type(self.types, return_ty.semantic_id()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let kind = if matches!(resolve_type(self.types, elem), Type::Complex(_)) {
            tensor_kind_code(self.types, elem)
        } else {
            tensor_store_kind_code(self.types, elem)
        }
        .ok_or_else(|| refuse("runtime-call-tensor", &self.name))?;
        let l = self.lower_tensor_handle_i64(left_op, cursor, completed)?;
        let r = self.lower_tensor_handle_i64(right_op, cursor, completed)?;
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = self.imports.tensor_matmul();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[l, r, kind_v], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_topk(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv, k_op, axis_op, desc_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let (k, ki) = self.lower_scalar_operand(k_op, cursor, completed, None)?;
        let (ax, ai) = self.lower_scalar_operand(axis_op, cursor, completed, None)?;
        let (desc, _) = self.lower_scalar_operand(desc_op, cursor, completed, None)?;
        let k64 = self.widen_scalar(&mut cursor.insts, k, ki, Ty::I64);
        let ax64 = self.widen_scalar(&mut cursor.insts, ax, ai, Ty::I64);
        let imp = self.imports.tensor_topk();
        let arr = self.call_rt_import_val(&mut cursor.insts, imp, &[h, k64, ax64, desc], Ty::Ptr);
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        let i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let i1 = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let h0 = self.emit_array_get(&mut cursor.insts, arr, i0);
        let h1 = self.emit_array_get(&mut cursor.insts, arr, i1);
        let p0 = self.i64_to_tensor_ptr(&mut cursor.insts, h0);
        let p1 = self.i64_to_tensor_ptr(&mut cursor.insts, h1);
        match dst {
            crate::aggregate::ResolvedPlace::Physical { addr, layout, base }
                if matches!(
                    layout.kind,
                    crate::layout::AggregateLayoutKind::Tuple(ref m) if m.len() == 2
                ) =>
            {
                let crate::layout::AggregateLayoutKind::Tuple(ref members) = layout.kind else {
                    unreachable!();
                };
                for (offset, ptr) in [(members[0].offset, p0), (members[1].offset, p1)] {
                    cursor.insts.push(Inst {
                        results: vec![],
                        op: Op::Store {
                            addr,
                            offset: i32::try_from(offset).unwrap_or(0),
                            val: ptr,
                            flags: MemFlags::natural(),
                        },
                    });
                }
                let _ = base;
                Ok(())
            }
            _ => Err(refuse("runtime-call-tensor", &self.name)),
        }
    }

    fn lower_tensor_ldexp(
        &mut self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [recv, exp_op] = args else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let kind = self.tensor_result_kind(return_ty)?;
        let kind_v = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let exp_is_tensor = matches!(
            self.peek_operand_repr(exp_op, &cursor.block_vals),
            Some(ValueRepr::Handle(HandleKind::Tensor))
        );
        let out = if exp_is_tensor {
            let eh = self.lower_tensor_handle_i64(exp_op, cursor, completed)?;
            let unsigned = self
                .operand_type_id(exp_op)
                .and_then(|t| tensor_element_type(self.types, t))
                .is_some_and(|e| is_unsigned_int_type(self.types, e));
            let u_flag = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(unsigned)));
            let imp = self.imports.tensor_ldexp_tensor();
            self.call_rt_import_val(&mut cursor.insts, imp, &[h, eh, u_flag, kind_v], Ty::I64)
        } else {
            let (ev, ei) = self.lower_scalar_operand(exp_op, cursor, completed, None)?;
            let e64 = self.widen_scalar(&mut cursor.insts, ev, ei, Ty::I64);
            let unsigned = self
                .operand_type_id(exp_op)
                .is_some_and(|t| is_unsigned_int_type(self.types, t));
            let u_flag = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(unsigned)));
            let imp = self.imports.tensor_ldexp_scalar();
            self.call_rt_import_val(&mut cursor.insts, imp, &[h, e64, u_flag, kind_v], Ty::I64)
        };
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_rows(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirCollectionOp,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(recv) = args.first() else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(code) = tensor_row_op_code(op, args.len()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let h = self.lower_tensor_handle_i64(recv, cursor, completed)?;
        let mut axis = self.emit_const(&mut cursor.insts, Constant::I64(-1));
        let mut eps = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
        let mut gamma = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let mut beta = self.emit_const(&mut cursor.insts, Constant::I64(0));
        match code {
            9 => {
                let (ax, ai) = self.lower_scalar_operand(&args[1], cursor, completed, None)?;
                axis = self.widen_scalar(&mut cursor.insts, ax, ai, Ty::I64);
                let kind = self.tensor_result_kind(return_ty)?;
                beta = self.emit_const(&mut cursor.insts, Constant::I64(kind));
            }
            2 | 3 => {
                let (ax, ai) = self.lower_scalar_operand(&args[1], cursor, completed, None)?;
                axis = self.widen_scalar(&mut cursor.insts, ax, ai, Ty::I64);
                let (ev, ei) = self.lower_scalar_operand(&args[2], cursor, completed, None)?;
                eps = if ei.ty == Ty::F64 {
                    ev
                } else if ei.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, ev, Ty::F64)
                } else {
                    let op = if ei.is_signed_int() {
                        ConvertOp::SIntToFloat
                    } else {
                        ConvertOp::UIntToFloat
                    };
                    self.emit_convert(&mut cursor.insts, op, ev, Ty::F64)
                };
                if let Some(g_op) = args.get(3) {
                    gamma = self.lower_tensor_handle_i64(g_op, cursor, completed)?;
                }
                if let Some(b_op) = args.get(4) {
                    beta = self.lower_tensor_handle_i64(b_op, cursor, completed)?;
                }
            }
            4 | 6 => {
                gamma = self.lower_tensor_handle_i64(&args[1], cursor, completed)?;
            }
            7 | 8 => {
                let (w, wi) = self.lower_scalar_operand(&args[2], cursor, completed, None)?;
                axis = self.widen_scalar(&mut cursor.insts, w, wi, Ty::I64);
                gamma = self.lower_tensor_handle_i64(&args[3], cursor, completed)?;
            }
            10 | 11 => {
                let MirOperand::Constant(MirConstant::Int(ax_c)) =
                    args[if code == 10 { 2 } else { 3 }]
                else {
                    return Err(refuse("runtime-call-tensor", &self.name));
                };
                axis = self.emit_const(&mut cursor.insts, Constant::I64(ax_c));
                gamma = self.lower_tensor_handle_i64(&args[1], cursor, completed)?;
                if code == 11 {
                    let MirOperand::Constant(MirConstant::Int(pol_c)) = args[4] else {
                        return Err(refuse("runtime-call-tensor", &self.name));
                    };
                    beta = self.lower_tensor_handle_i64(&args[2], cursor, completed)?;
                    #[allow(clippy::cast_precision_loss)]
                    {
                        eps = self.emit_const(&mut cursor.insts, Constant::F64(pol_c as f64));
                    }
                }
            }
            _ => {}
        }
        let op_v = self.emit_const(&mut cursor.insts, Constant::I64(code));
        let imp = self.imports.tensor_rows();
        let res = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[h, op_v, axis, eps, gamma, beta],
            Ty::I64,
        );
        let val = match code {
            4 | 5 => {
                let f = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, res, Ty::F64);
                let dst_info = super::classify_type(self.types, return_ty, &self.name)?
                    .ok_or_else(|| refuse("runtime-call-tensor", &self.name))?;
                let out = if dst_info.ty == Ty::F64 {
                    f
                } else if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, f, Ty::F32)
                } else {
                    let op = if dst_info.is_signed_int() {
                        ConvertOp::FloatToSInt(radix_lir::RoundingMode::Trunc)
                    } else {
                        ConvertOp::FloatToUInt(radix_lir::RoundingMode::Trunc)
                    };
                    let carrier = if dst_info.ty.int_bits().unwrap_or(64) < 32 {
                        Ty::I32
                    } else {
                        dst_info.ty
                    };
                    let wide = self.emit_convert(&mut cursor.insts, op, f, carrier);
                    if carrier == dst_info.ty {
                        wide
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, wide, dst_info.ty)
                    }
                };
                LoweredValue::Scalar(out, dst_info)
            }
            _ => self.emit_tensor_handle_value(&mut cursor.insts, res),
        };
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_tensor_lift(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirLiftOp,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if matches!(op, MirLiftOp::WholeEq | MirLiftOp::WholeNotEq) {
            let [l_op, r_op] = call.args.as_slice() else {
                return Err(refuse("runtime-call-tensor", &self.name));
            };
            let lh = self.lower_tensor_handle_i64(l_op, cursor, completed)?;
            let rh = self.lower_tensor_handle_i64(r_op, cursor, completed)?;
            let imp = self.imports.tensor_whole_eq();
            let eq = self.call_rt_import_val(&mut cursor.insts, imp, &[lh, rh], Ty::I8);
            let res = if op == MirLiftOp::WholeNotEq {
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, eq, one)
            } else {
                eq
            };
            return self.write_opt_dest(
                destination,
                LoweredValue::Scalar(res, crate::collections::bool_info()),
                cursor,
                completed,
            );
        }
        if op == MirLiftOp::Select {
            let [m_op, t_op, e_op] = call.args.as_slice() else {
                return Err(refuse("runtime-call-tensor", &self.name));
            };
            let kind = self.tensor_result_kind(call.return_ty)?;
            let mv = self.lower_typed_operand(m_op, cursor, completed, None)?;
            let tv = self.lower_typed_operand(t_op, cursor, completed, None)?;
            let ev = self.lower_typed_operand(e_op, cursor, completed, None)?;
            let (mt, mb) = self.encode_tensor_cell_value(&mut cursor.insts, mv, None)?;
            let (tt, tb) = self.encode_tensor_cell_value(&mut cursor.insts, tv, None)?;
            let (et, eb) = self.encode_tensor_cell_value(&mut cursor.insts, ev, None)?;
            let kv = self.emit_const(&mut cursor.insts, Constant::I64(kind));
            let imp = self.imports.tensor_select();
            let out = self.call_rt_import_val(
                &mut cursor.insts,
                imp,
                &[mt, mb, tt, tb, et, eb, kv],
                Ty::I64,
            );
            let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
            return self.write_opt_dest(destination, val, cursor, completed);
        }
        self.lower_tensor_lift_with_mode(
            destination,
            op,
            call.return_ty,
            &call.args,
            false,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_tensor_lift_with_mode(
        &mut self,
        destination: &Option<MirPlace>,
        op: MirLiftOp,
        return_ty: MirType,
        args: &[MirOperand],
        use_method: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let (l_op, r_op) = match args {
            [l, r] => (l, r),
            [only] if matches!(op, MirLiftOp::Neg | MirLiftOp::Not) => (only, only),
            _ => return Err(refuse("runtime-call-tensor", &self.name)),
        };
        let Some(op_code) = tensor_lift_op_code(op) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let kind = self.tensor_result_kind(return_ty)?;
        let lv = self.lower_typed_operand(l_op, cursor, completed, None)?;
        let rv = self.lower_typed_operand(r_op, cursor, completed, None)?;
        let l_ty = self.operand_type_id(l_op);
        let r_ty = self.operand_type_id(r_op);
        let (lt, lb) = self.encode_tensor_cell_value(&mut cursor.insts, lv, l_ty)?;
        let (rt, rb) = self.encode_tensor_cell_value(&mut cursor.insts, rv, r_ty)?;
        let opc = self.emit_const(&mut cursor.insts, Constant::I64(op_code));
        let kv = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = if use_method {
            self.imports.tensor_method()
        } else if op_code <= 2 {
            self.imports.tensor_lift()
        } else {
            self.imports.tensor_arithmetic()
        };
        let out =
            self.call_rt_import_val(&mut cursor.insts, imp, &[opc, lt, lb, rt, rb, kv], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    pub(crate) fn lower_tensor_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let op_code = match op {
            MirUnOp::Neg => 5,
            MirUnOp::Not => 17,
            _ => return Err(refuse("non-scalar-value-op", &self.name)),
        };
        let kind = self.tensor_result_kind(return_ty)?;
        let lv = self.lower_typed_operand(operand, cursor, completed, None)?;
        let l_ty = self.operand_type_id(operand);
        let (lt, lb) = self.encode_tensor_cell_value(&mut cursor.insts, lv, l_ty)?;
        let opc = self.emit_const(&mut cursor.insts, Constant::I64(op_code));
        let kv = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = self.imports.tensor_arithmetic();
        let out =
            self.call_rt_import_val(&mut cursor.insts, imp, &[opc, lt, lb, lt, lb, kv], Ty::I64);
        Ok(self.emit_tensor_handle_value(&mut cursor.insts, out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_tensor_binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let Some(lift) = binop_to_lift(op) else {
            return Err(refuse("non-scalar-value-op", &self.name));
        };
        let Some(op_code) = tensor_lift_op_code(lift) else {
            return Err(refuse("non-scalar-value-op", &self.name));
        };
        let kind = self.tensor_result_kind(return_ty)?;
        let lv = self.lower_typed_operand(lhs, cursor, completed, None)?;
        let rv = self.lower_typed_operand(rhs, cursor, completed, None)?;
        let l_ty = self.operand_type_id(lhs);
        let r_ty = self.operand_type_id(rhs);
        let (lt, lb) = self.encode_tensor_cell_value(&mut cursor.insts, lv, l_ty)?;
        let (rt, rb) = self.encode_tensor_cell_value(&mut cursor.insts, rv, r_ty)?;
        let opc = self.emit_const(&mut cursor.insts, Constant::I64(op_code));
        let kv = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = if op_code <= 2 {
            self.imports.tensor_lift()
        } else {
            self.imports.tensor_arithmetic()
        };
        let out =
            self.call_rt_import_val(&mut cursor.insts, imp, &[opc, lt, lb, rt, rb, kv], Ty::I64);
        Ok(self.emit_tensor_handle_value(&mut cursor.insts, out))
    }

    pub(crate) fn lower_tensor_shaped_compare(
        &mut self,
        destination: &Option<MirPlace>,
        cmp: &MirShapedCompare,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [l_op, r_op] = args else {
            return Err(refuse("runtime-call-shaped", &self.name));
        };
        let unsigned = is_unsigned_int_type(self.types, cmp.element.semantic_id());
        let lv = self.lower_typed_operand(l_op, cursor, completed, None)?;
        let rv = self.lower_typed_operand(r_op, cursor, completed, None)?;
        let (lt, lb) = self.encode_tensor_cell_value(
            &mut cursor.insts,
            lv,
            unsigned.then_some(cmp.element.semantic_id()),
        )?;
        let (rt, rb) = self.encode_tensor_cell_value(
            &mut cursor.insts,
            rv,
            unsigned.then_some(cmp.element.semantic_id()),
        )?;
        let opc = self.emit_const(&mut cursor.insts, Constant::I64(cmp.op.code()));
        let imp = self.imports.tensor_shaped_compare();
        let res = self.call_rt_import_val(&mut cursor.insts, imp, &[opc, lt, lb, rt, rb], Ty::I8);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(res, crate::collections::bool_info()),
            cursor,
            completed,
        )
    }

    fn lower_scaled_contraction(
        &mut self,
        destination: &Option<MirPlace>,
        contract: &ScaledContraction,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(elem) = tensor_element_type(self.types, call.return_ty.semantic_id()) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(result_kind) = scaled_float_kind_code(self.types, elem) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let (peer_op, weights_op, scales_op, biases_op) =
            match (call.args.as_slice(), contract.operand.biases) {
                ([p, w, s], None) => (p, w, s, None),
                ([p, w, s, b], Some(_)) => (p, w, s, Some(b)),
                _ => return Err(refuse("runtime-call-tensor", &self.name)),
            };
        let peer = self.lower_tensor_handle_i64(peer_op, cursor, completed)?;
        let weights = self.lower_tensor_handle_i64(weights_op, cursor, completed)?;
        let scales = self.lower_tensor_handle_i64(scales_op, cursor, completed)?;
        let biases = match biases_op {
            Some(b) => self.lower_tensor_handle_i64(b, cursor, completed)?,
            None => self.emit_const(&mut cursor.insts, Constant::I64(0)),
        };
        let orient = match contract.orientation {
            ScaledOrientation::Left => ScaledOrientationCode::Left,
            ScaledOrientation::TransposedLeft => ScaledOrientationCode::TransposedLeft,
            ScaledOrientation::TransposedRight => ScaledOrientationCode::TransposedRight,
            ScaledOrientation::UntransposedRight => ScaledOrientationCode::UntransposedRight,
        };
        let groups = i64::try_from(contract.evidence.groups)
            .map_err(|_| refuse("runtime-call-tensor", &self.name))?;
        let gw = match &contract.evidence.group_width {
            GroupWidth::Literal(w) => {
                i64::try_from(*w).map_err(|_| refuse("runtime-call-tensor", &self.name))?
            }
            GroupWidth::Quotient(_) => QUOTIENT_GROUP_WIDTH,
        };
        let ov = self.emit_const(&mut cursor.insts, Constant::I64(orient.as_i64()));
        let gv = self.emit_const(&mut cursor.insts, Constant::I64(groups));
        let gwv = self.emit_const(&mut cursor.insts, Constant::I64(gw));
        let kv = self.emit_const(&mut cursor.insts, Constant::I64(result_kind));
        let imp = self.imports.tensor_scaled_contraction();
        let out = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[peer, weights, scales, biases, ov, gv, gwv, kv],
            Ty::I64,
        );
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    fn lower_routed_contraction(
        &mut self,
        destination: &Option<MirPlace>,
        contract: &RoutedContraction,
        call: &MirRuntimeCall,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(elem) = tensor_element_type(self.types, contract.result) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let Some(kind) = scaled_float_kind_code(self.types, elem) else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let [bank, ids, gates, x] = call.args.as_slice() else {
            return Err(refuse("runtime-call-tensor", &self.name));
        };
        let b_h = self.lower_tensor_handle_i64(bank, cursor, completed)?;
        let i_h = self.lower_tensor_handle_i64(ids, cursor, completed)?;
        let g_h = self.lower_tensor_handle_i64(gates, cursor, completed)?;
        let x_h = self.lower_tensor_handle_i64(x, cursor, completed)?;
        let kv = self.emit_const(&mut cursor.insts, Constant::I64(kind));
        let imp = self.imports.tensor_routed_contraction();
        let out =
            self.call_rt_import_val(&mut cursor.insts, imp, &[b_h, i_h, g_h, x_h, kv], Ty::I64);
        let val = self.emit_tensor_handle_value(&mut cursor.insts, out);
        self.write_opt_dest(destination, val, cursor, completed)
    }

    pub(crate) fn try_lower_tensor_handle_value(
        &mut self,
        value: &radix_mir_core::MirValue,
        repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        if !matches!(repr, ValueRepr::Handle(HandleKind::Tensor))
            || matches!(
                value.kind,
                radix_mir_core::MirValueKind::Operand(_) | radix_mir_core::MirValueKind::Closure(_)
            )
        {
            return Ok(None);
        }
        self.lower_tensor_handle_value(value, cursor, completed)
            .map(Some)
    }

    pub(crate) fn lower_tensor_handle_value(
        &mut self,
        value: &radix_mir_core::MirValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match &value.kind {
            radix_mir_core::MirValueKind::Unary { op, operand } => {
                self.lower_tensor_unary(*op, operand, value.ty, cursor, completed)
            }
            radix_mir_core::MirValueKind::Binary { op, lhs, rhs } => {
                self.lower_tensor_binary(*op, lhs, rhs, value.ty, cursor, completed)
            }
            radix_mir_core::MirValueKind::TensorExtent { tensor, axis } => {
                self.lower_tensor_extent(tensor, *axis, cursor, completed)
            }
            _ => Err(refuse("non-scalar-value-op", &self.name)),
        }
    }

    pub(crate) fn lower_shaped_compare(
        &mut self,
        destination: &Option<MirPlace>,
        cmp: &MirShapedCompare,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if matches!(
            cmp.family,
            radix_types::shaped_compare::ShapedFamily::Tensor
        ) {
            return self.lower_tensor_shaped_compare(destination, cmp, args, cursor, completed);
        }
        let [lhs_op, rhs_op] = args else {
            return Err(refuse("runtime-call-shaped", &self.name));
        };
        if let Some(ValueRepr::RuntimeArray(info)) =
            self.peek_operand_repr(lhs_op, &cursor.block_vals)
            && Self::is_opaque_ptr_elem(&info.elem)
        {
            return Err(refuse("runtime-call-shaped", &self.name));
        }
        if let Some(ValueRepr::RuntimeArray(info)) =
            self.peek_operand_repr(rhs_op, &cursor.block_vals)
            && Self::is_opaque_ptr_elem(&info.elem)
        {
            return Err(refuse("runtime-call-shaped", &self.name));
        }
        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, None)?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, None)?;
        let (
            LoweredValue::RuntimeArray { handle: lh, .. },
            LoweredValue::RuntimeArray { handle: rh, .. },
        ) = (lhs, rhs)
        else {
            return Err(refuse("runtime-call-shaped", &self.name));
        };
        let imp = self.imports.array_compare();
        let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lh, rh], Ty::I64);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let pred = match cmp.op {
            radix_types::shaped_compare::ShapedCompareOp::Below => CmpOp::SLt,
            radix_types::shaped_compare::ShapedCompareOp::BelowEq => CmpOp::SLe,
            radix_types::shaped_compare::ShapedCompareOp::Above => CmpOp::SGt,
            radix_types::shaped_compare::ShapedCompareOp::AboveEq => CmpOp::SGe,
        };
        let res = self.emit_cmp(&mut cursor.insts, pred, ord, zero);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(res, crate::collections::bool_info()),
            cursor,
            completed,
        )
    }
}
