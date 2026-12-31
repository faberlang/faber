//! Kernel run-time calls: the guarded bridge from a native lane body to a
//! runtime callee. Every call keeps the host route's checked-site discipline —
//! the callee's status lands in the fault-record slot the checked site owns,
//! and a failing call leaves through the recoverable exit instead of
//! interpreting inside the chunk.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{InstBuilder, Value};
use radix_mir_core::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirRuntimeCall};
use radix_types::MirMathFunction;

use super::{
    Carrier, KernelLowerer, MirPlace, intrinsic_variant_name, native_fma_carrier, rounds_f32,
};

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_runtime_call(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Result<(), String> {
        match &call.intrinsic {
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)) => {
                let [operand] = call.args.as_slice() else {
                    return Err("kernel scalar math arity".to_owned());
                };
                let (value, carrier) = self.eval_operand(operand)?;
                if !carrier.is_float() {
                    return Err("kernel scalar math carrier".to_owned());
                }
                let destination = destination.ok_or("kernel scalar math without destination")?;
                // `abs` is exact in either width; `sqrt` of a binary32 value into
                // a binary32 destination is the hardware f32 square root (the
                // interpreter's f64 root rounded back is identical). Everything
                // else computes in f64 and rounds to the destination.
                let narrow = carrier == Carrier::F32
                    && rounds_f32(self.types, self.place_type(destination)?);
                let (computed, computed_carrier) = match function {
                    MirMathFunction::Abs if carrier == Carrier::F32 => {
                        (self.builder.ins().fabs(value), Carrier::F32)
                    }
                    MirMathFunction::Sqrt if narrow => {
                        (self.builder.ins().sqrt(value), Carrier::F32)
                    }
                    _ => {
                        let wide = self.widen_to_f64(value, carrier)?;
                        let computed = match function {
                            MirMathFunction::Abs => self.builder.ins().fabs(wide),
                            MirMathFunction::Sqrt => self.builder.ins().sqrt(wide),
                            MirMathFunction::Rsqrt => {
                                let root = self.builder.ins().sqrt(wide);
                                let one = self.builder.ins().f64const(1.0);
                                self.builder.ins().fdiv(one, root)
                            }
                            MirMathFunction::Sign => {
                                let one = self.builder.ins().f64const(1.0);
                                let signed = self.builder.ins().fcopysign(one, wide);
                                let nan = self.builder.ins().fcmp(FloatCC::Unordered, wide, wide);
                                self.builder.ins().select(nan, wide, signed)
                            }
                            MirMathFunction::Floor => self.builder.ins().floor(wide),
                            MirMathFunction::Ceiling => self.builder.ins().ceil(wide),
                            MirMathFunction::Round => self.builder.ins().nearest(wide),
                            MirMathFunction::Truncate => self.builder.ins().trunc(wide),
                            MirMathFunction::Cbrt => self.libm_unary(self.libm.cbrt, wide),
                            MirMathFunction::Exp => self.libm_unary(self.libm.exp, wide),
                            MirMathFunction::Ln => self.libm_unary(self.libm.ln, wide),
                            MirMathFunction::Log10 => self.libm_unary(self.libm.log10, wide),
                            MirMathFunction::Sin => self.libm_unary(self.libm.sin, wide),
                            MirMathFunction::Cos => self.libm_unary(self.libm.cos, wide),
                            MirMathFunction::Tan => self.libm_unary(self.libm.tan, wide),
                            MirMathFunction::Asin => self.libm_unary(self.libm.asin, wide),
                            MirMathFunction::Acos => self.libm_unary(self.libm.acos, wide),
                            MirMathFunction::Atan => self.libm_unary(self.libm.atan, wide),
                            MirMathFunction::Sinh => self.libm_unary(self.libm.sinh, wide),
                            MirMathFunction::Cosh => self.libm_unary(self.libm.cosh, wide),
                            MirMathFunction::Tanh => self.libm_unary(self.libm.tanh, wide),
                            MirMathFunction::Asinh => self.libm_unary(self.libm.asinh, wide),
                            MirMathFunction::Acosh => self.libm_unary(self.libm.acosh, wide),
                            MirMathFunction::Atanh => self.libm_unary(self.libm.atanh, wide),
                            MirMathFunction::Exp2 => self.libm_unary(self.libm.exp2, wide),
                            MirMathFunction::Log2 => self.libm_unary(self.libm.log2, wide),
                            MirMathFunction::Expm1 => self.libm_unary(self.libm.expm1, wide),
                            MirMathFunction::Log1p => self.libm_unary(self.libm.log1p, wide),
                        };
                        self.round_to_place(computed, destination)?
                    }
                };
                self.store_slot(destination, computed, computed_carrier)
            }
            MirIntrinsic::WordBit(op) => {
                use radix_types::WordBitOp;
                let destination = destination.ok_or("kernel word bit op without destination")?;
                let (recv_op, rot_op) = match (*op, call.args.as_slice()) {
                    (WordBitOp::Rotl | WordBitOp::Rotr, [recv, rot]) => (recv, Some(rot)),
                    (
                        WordBitOp::Clz
                        | WordBitOp::Ctz
                        | WordBitOp::Ones
                        | WordBitOp::Bswap
                        | WordBitOp::Reverse,
                        [recv],
                    ) => (recv, None),
                    _ => return Err("kernel word bit op arity".to_owned()),
                };
                let recv_ty = self.operand_type(recv_op).unwrap_or(call.return_ty);
                let shape = radix_mir_clif_abi::word_bit::word_bit_receiver_shape(
                    self.types,
                    recv_ty.semantic_id(),
                )
                .or_else(|| {
                    radix_mir_clif_abi::word_bit::word_bit_receiver_shape(
                        self.types,
                        call.return_ty.semantic_id(),
                    )
                })
                .ok_or("kernel word bit receiver shape")?;

                let (raw_val, recv_carrier) = self.eval_operand(recv_op)?;
                if recv_carrier != Carrier::Int {
                    return Err("kernel word bit receiver carrier".to_owned());
                }
                let rot_val = if let Some(rot_op) = rot_op {
                    let (k_val, k_carrier) = self.eval_operand(rot_op)?;
                    if k_carrier != Carrier::Int {
                        return Err("kernel word bit rotate count carrier".to_owned());
                    }
                    if !self.operand_is_unsigned(rot_op) {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, k_val, zero);
                        self.branch_if(negative, self.fatal_arithmetic);
                    }
                    Some(k_val)
                } else {
                    None
                };

                let result = radix_mir_clif_abi::word_bit::emit_word_bit_ir(
                    &mut self.builder,
                    *op,
                    shape,
                    raw_val,
                    rot_val,
                );
                self.store_slot(destination, result, Carrier::Int)
            }
            MirIntrinsic::Collection(MirCollectionOp::Atan2) => {
                let [y, x] = call.args.as_slice() else {
                    return Err("kernel atan2 arity".to_owned());
                };
                let (y, y_carrier) = self.eval_operand(y)?;
                let (x, x_carrier) = self.eval_operand(x)?;
                if !y_carrier.is_float() || !x_carrier.is_float() {
                    return Err("kernel atan2 carrier".to_owned());
                }
                let destination = destination.ok_or("kernel atan2 without destination")?;
                // Computed in f64 and rounded to the destination, like scalar math.
                let y = self.widen_to_f64(y, y_carrier)?;
                let x = self.widen_to_f64(x, x_carrier)?;
                let call = self.builder.ins().call(self.libm.atan2, &[y, x]);
                let computed = self.builder.inst_results(call)[0];
                let (computed, carrier) = self.round_to_place(computed, destination)?;
                self.store_slot(destination, computed, carrier)
            }
            MirIntrinsic::Collection(MirCollectionOp::Hypot) => {
                let [y, x] = call.args.as_slice() else {
                    return Err("kernel hypot arity".to_owned());
                };
                let (y, y_carrier) = self.eval_operand(y)?;
                let (x, x_carrier) = self.eval_operand(x)?;
                if !y_carrier.is_float() || !x_carrier.is_float() {
                    return Err("kernel hypot carrier".to_owned());
                }
                let destination = destination.ok_or("kernel hypot without destination")?;
                // Computed in f64 and rounded to the destination, like scalar math.
                let y = self.widen_to_f64(y, y_carrier)?;
                let x = self.widen_to_f64(x, x_carrier)?;
                let call = self.builder.ins().call(self.libm.hypot, &[y, x]);
                let computed = self.builder.inst_results(call)[0];
                let (computed, carrier) = self.round_to_place(computed, destination)?;
                self.store_slot(destination, computed, carrier)
            }
            MirIntrinsic::Collection(MirCollectionOp::Fma) => {
                let [a_op, b_op, c_op] = call.args.as_slice() else {
                    return Err("kernel fma arity".to_owned());
                };
                let destination = destination.ok_or("kernel fma without destination")?;
                let dest_ty = self.place_type(destination)?;
                match native_fma_carrier(self.types, dest_ty) {
                    Some(Carrier::F32) => {
                        let mut f32_arg = |op: &MirOperand| -> Result<Value, String> {
                            if let MirOperand::Constant(MirConstant::Float(value)) = op {
                                return Ok(self.builder.ins().f32const(*value as f32));
                            }
                            let (value, carrier) = self.eval_operand(op)?;
                            if !carrier.is_float() {
                                return Err("kernel fma carrier".to_owned());
                            }
                            if carrier == Carrier::F32 {
                                Ok(value)
                            } else {
                                Err("kernel fma mixed float width".to_owned())
                            }
                        };
                        let a = f32_arg(a_op)?;
                        let b = f32_arg(b_op)?;
                        let c = f32_arg(c_op)?;
                        let computed = self.builder.ins().fma(a, b, c);
                        self.store_slot(destination, computed, Carrier::F32)
                    }
                    Some(Carrier::Float) => {
                        let (a, a_carrier) = self.eval_operand(a_op)?;
                        let (b, b_carrier) = self.eval_operand(b_op)?;
                        let (c, c_carrier) = self.eval_operand(c_op)?;
                        if !a_carrier.is_float() || !b_carrier.is_float() || !c_carrier.is_float() {
                            return Err("kernel fma carrier".to_owned());
                        }
                        let a = self.widen_to_f64(a, a_carrier)?;
                        let b = self.widen_to_f64(b, b_carrier)?;
                        let c = self.widen_to_f64(c, c_carrier)?;
                        let computed = self.builder.ins().fma(a, b, c);
                        self.store_slot(destination, computed, Carrier::Float)
                    }
                    _ => Err("kernel fma narrow float format".to_owned()),
                }
            }
            MirIntrinsic::Collection(MirCollectionOp::Absolute) => {
                let [operand] = call.args.as_slice() else {
                    return Err("kernel absolute arity".to_owned());
                };
                let (value, carrier) = self.eval_operand(operand)?;
                let destination = destination.ok_or("kernel absolute without destination")?;
                match carrier {
                    Carrier::Float | Carrier::F32 => {
                        // Exact in either width; the store widens or keeps it.
                        let computed = self.builder.ins().fabs(value);
                        self.store_slot(destination, computed, carrier)
                    }
                    Carrier::Int => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
                        let negated = self.builder.ins().ineg(value);
                        let computed = self.builder.ins().select(negative, negated, value);
                        self.store_slot(destination, computed, Carrier::Int)
                    }
                    Carrier::Bool => Err("kernel absolute boolean".to_owned()),
                    Carrier::Wide(_) => Err("kernel absolute d64 intermediate".to_owned()),
                }
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::Maximum | MirCollectionOp::Minimum),
            ) => {
                let take_greater = *op == MirCollectionOp::Maximum;
                let [lhs, rhs] = call.args.as_slice() else {
                    return Err("kernel extremum arity".to_owned());
                };
                let (a, a_carrier) = self.eval_operand(lhs)?;
                let (b, b_carrier) = self.eval_operand(rhs)?;
                let destination = destination.ok_or("kernel extremum without destination")?;
                if a_carrier.is_float() && b_carrier.is_float() {
                    // Both operands move to the destination's width first:
                    // rounding is monotone, so the larger of the rounded pair
                    // is the rounded larger, and ties keep the same value.
                    let want = if rounds_f32(self.types, self.place_type(destination)?) {
                        Carrier::F32
                    } else {
                        Carrier::Float
                    };
                    let a = self.eval_operand_as(lhs, want)?;
                    let b = self.eval_operand_as(rhs, want)?;
                    // The scalar method is the IEEE-754 minimum/maximum: a NaN
                    // operand gives NaN and `-0.0` orders below `0.0`. (The
                    // fold below keeps the reductions' number-beats-NaN law.)
                    let computed = if take_greater {
                        self.builder.ins().fmax(a, b)
                    } else {
                        self.builder.ins().fmin(a, b)
                    };
                    return self.store_slot(destination, computed, want);
                }
                if a_carrier != b_carrier {
                    return Err("kernel extremum carrier mismatch".to_owned());
                }
                match a_carrier {
                    Carrier::Int => {
                        let computed = self.extremum_int(a, b, take_greater);
                        self.store_slot(destination, computed, Carrier::Int)
                    }
                    _ => Err("kernel extremum boolean".to_owned()),
                }
            }
            MirIntrinsic::TensorLift(_)
            | MirIntrinsic::Collection(
                MirCollectionOp::TensorAdd
                | MirCollectionOp::TensorSub
                | MirCollectionOp::TensorMul
                | MirCollectionOp::TensorDiv
                | MirCollectionOp::TensorNeg
                | MirCollectionOp::TensorMath(_)
                | MirCollectionOp::TensorFma
                | MirCollectionOp::TensorTranspose
                | MirCollectionOp::TensorGather
                | MirCollectionOp::TensorFill,
            ) => self.lower_tensor_expression(destination, call),
            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul) => {
                self.lower_matmul(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorGet) => {
                self.lower_present_tensor_get(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Sum) => {
                self.lower_tensor_sum(destination, &call.args)
            }
            MirIntrinsic::Convert(conversion) => {
                self.lower_convert(destination, conversion, &call.args)
            }
            MirIntrinsic::ThreadReduce(op) => self.lower_thread_reduce(destination, op, &call.args),
            MirIntrinsic::Scan(op) => self.lower_sum_scan(destination, op, &call.args),
            MirIntrinsic::ShapedCompare(compare) => {
                self.lower_shaped_compare(destination, *compare, &call.args)
            }
            MirIntrinsic::Panic | MirIntrinsic::Abort if destination.is_none() => {
                // The panic ends the lane through its site; the rest of the
                // MIR block (its `Unreachable`) lowers into a dead block.
                let exit = self.checked_exit("kernel panic without a fault site")?;
                self.builder.ins().jump(exit, &[]);
                let dead = self.builder.create_block();
                self.builder.switch_to_block(dead);
                self.builder.seal_block(dead);
                Ok(())
            }
            // The binary tensor lifts have no kernel lane form: refuse by
            // function name (`tensor hypot`), like the printer refusal.
            MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
                Err(format!("tensor {}", function.name()))
            }
            // Name the intrinsic: the CPU device refuses the kernel with this text (`ENGINE002`),
            // so the decline must say which call has no native lane form.
            other => Err(format!(
                "kernel body runtime call {}",
                intrinsic_variant_name(other)
            )),
        }
    }
}
