//! Tensor matmul, row reductions, unary/binary maps, lifts, edge policies, and selection.

use crate::abi::{self, RuntimeSymbol};
use crate::lower::{
    BlockArg, Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData,
    MirBinaryMathFunction, MirBuiltinEdgePolicy, MirCollectionOp, MirFunctionId, MirLiftOp,
    MirMathFunction, MirOperand, MirPlace, MirRuntimeCall, NumericWidth, Primitive, Rep, Type,
    Value, packed_tensor_kind_code, rep_of, resolve, tensor_kind_code, tensor_store_kind_code,
    types,
};
use radix_mir_core::{MirConstant, MirShapedCompare};
use radix_runtime_contract::scaled_contraction::{QUOTIENT_GROUP_WIDTH, ScaledOrientationCode};
use radix_types::routed_contraction::RoutedContraction;
use radix_types::scaled_contraction::{GroupWidth, ScaledContraction, ScaledOrientation};
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{TypeId, TypeTable};

use super::scalar::is_unsigned_int_type;

/// Operands packed into the `TENSOR_ROWS` bridge signature.
struct TensorRowArgs {
    axis: Value,
    epsilon: Value,
    gamma: Value,
    beta: Value,
}

fn scaled_float_kind_code(types: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve(types, element) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
            Some(abi::device::DENSE_KIND_F32)
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::Primitive(Primitive::Float) => Some(abi::device::DENSE_KIND_F64),
        _ => None,
    }
}

fn scaled_weight_element_supported(types: &TypeTable, element: TypeId) -> bool {
    match resolve(types, element) {
        Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64,
        )
        | Type::SizedNumeric(
            Primitive::Float,
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64,
        ) => true,
        Type::SizedNumeric(Primitive::Int, width) => radix_mir_core::non_native_int_width(*width)
            .and_then(|(bits, signed)| abi::device::packed_kind_code(bits, signed))
            .is_some(),
        _ => false,
    }
}

fn scaled_contraction_result_kind(
    types: &TypeTable,
    contract: &ScaledContraction,
    call: &MirRuntimeCall,
) -> Option<i64> {
    let expected_arity = if contract.operand.biases.is_some() {
        4
    } else {
        3
    };
    if call.args.len() != expected_arity {
        return None;
    }
    let Type::Tensor(result_elem, _) = resolve(types, call.return_ty.semantic_id()) else {
        return None;
    };
    let result_kind = scaled_float_kind_code(types, *result_elem)?;
    let scale_kind = scaled_float_kind_code(types, contract.element)?;
    if scale_kind != result_kind {
        return None;
    }
    let Type::Tensor(peer_elem, _) = resolve(types, contract.peer) else {
        return None;
    };
    scaled_float_kind_code(types, *peer_elem)?;
    let Type::Tensor(weight_elem, _) = resolve(types, contract.operand.weights) else {
        return None;
    };
    if !scaled_weight_element_supported(types, *weight_elem) {
        return None;
    }
    let Type::Tensor(scales_elem, _) = resolve(types, contract.operand.scales) else {
        return None;
    };
    if scaled_float_kind_code(types, *scales_elem) != Some(scale_kind) {
        return None;
    }
    if let Some(bias_ty) = contract.operand.biases {
        let Type::Tensor(bias_elem, _) = resolve(types, bias_ty) else {
            return None;
        };
        if scaled_float_kind_code(types, *bias_elem) != Some(scale_kind) {
            return None;
        }
    }
    if contract.evidence.groups == 0 || i64::try_from(contract.evidence.groups).is_err() {
        return None;
    }
    if let GroupWidth::Literal(width) = &contract.evidence.group_width
        && i64::try_from(*width).is_err()
    {
        return None;
    }
    Some(result_kind)
}

/// Shared admission predicate so `capability.rs` and `tensor_ops.rs` accept the
/// exact same set of host block-scaled contractions.
pub(crate) fn scaled_contraction_supported(
    types: &TypeTable,
    contract: &ScaledContraction,
    call: &MirRuntimeCall,
) -> bool {
    scaled_contraction_result_kind(types, contract, call).is_some()
}

impl FunctionLower<'_, '_> {
    /// Multiply a rank-two tensor by a rank-two tensor or a vector through the
    /// tensor ABI, with the result element kind from the call's result type.
    pub(in crate::lower) fn tensor_matmul(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [left, right] = args else {
            return Err(Decline::new("tensor matmul arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor matmul without destination"));
        };
        // TARGET: a dense finished dot product is stored under the declared element
        // width, not the collapsed cell carrier (see `tensor_store_kind_code`), so
        // the small widths cross under their own checked bridge codes and the host
        // matmul range-checks each completed cell, as the interpreter's per-element
        // store does. A complex result has no dense backing at all: it crosses under
        // its boxed CF kind so the host keeps every cell as the runner's complex value.
        let result_element = match self.state.input.types.get(call.return_ty.semantic_id()) {
            Type::Tensor(element, _) => resolve(self.state.input.types, *element),
            _ => return Err(Decline::new("tensor result type")),
        };
        let kind = if matches!(result_element, Type::Complex(_)) {
            self.tensor_result_kind(call)?
        } else {
            self.tensor_result_store_kind(call)?
        };
        let (left, left_rep) = self.scalar(left)?;
        if left_rep != Rep::Tensor {
            return Err(Decline::new("tensor matmul left operand"));
        }
        let (right, right_rep) = self.scalar(right)?;
        if right_rep != Rep::Tensor {
            return Err(Decline::new("tensor matmul right operand"));
        }
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(&abi::device::TENSOR_MATMUL, &[left, right, kind])?
            .ok_or_else(|| Decline::new("tensor matmul result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Lower a validated fused block-scaled contraction directly to the dedicated
    /// `TENSOR_SCALED_CONTRACTION` runtime ABI without emitting any dequantization
    /// or separate matmul sequence.
    pub(in crate::lower) fn tensor_scaled_contraction(
        &mut self,
        destination: Option<&MirPlace>,
        contract: &ScaledContraction,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("scaled contraction without destination"));
        };
        let Some(result_kind) =
            scaled_contraction_result_kind(self.state.input.types, contract, call)
        else {
            return Err(Decline::new(
                "unsupported block-scaled contraction storage representation",
            ));
        };
        let (peer_op, weights_op, scales_op, biases_op) = match (args, contract.operand.biases) {
            ([peer, weights, scales], None) => (peer, weights, scales, None),
            ([peer, weights, scales, biases], Some(_)) => (peer, weights, scales, Some(biases)),
            _ => return Err(Decline::new("scaled contraction arity")),
        };
        let (peer, peer_rep) = self.scalar(peer_op)?;
        if peer_rep != Rep::Tensor {
            return Err(Decline::new("scaled contraction peer operand"));
        }
        let (weights, weights_rep) = self.scalar(weights_op)?;
        if weights_rep != Rep::Tensor {
            return Err(Decline::new("scaled contraction weights operand"));
        }
        let (scales, scales_rep) = self.scalar(scales_op)?;
        if scales_rep != Rep::Tensor {
            return Err(Decline::new("scaled contraction scales operand"));
        }
        let biases = match biases_op {
            Some(bias_op) => {
                let (handle, bias_rep) = self.scalar(bias_op)?;
                if bias_rep != Rep::Tensor {
                    return Err(Decline::new("scaled contraction biases operand"));
                }
                handle
            }
            None => self.builder.ins().iconst(types::I64, 0),
        };
        let orientation_code = match contract.orientation {
            ScaledOrientation::Left => ScaledOrientationCode::Left,
            ScaledOrientation::TransposedLeft => ScaledOrientationCode::TransposedLeft,
            ScaledOrientation::TransposedRight => ScaledOrientationCode::TransposedRight,
            ScaledOrientation::UntransposedRight => ScaledOrientationCode::UntransposedRight,
        };
        let groups = i64::try_from(contract.evidence.groups)
            .map_err(|_| Decline::new("scaled contraction group count overflow"))?;
        let expected_group_width = match &contract.evidence.group_width {
            GroupWidth::Literal(width) => i64::try_from(*width)
                .map_err(|_| Decline::new("scaled contraction group width overflow"))?,
            GroupWidth::Quotient(_) => QUOTIENT_GROUP_WIDTH,
        };
        let orientation_val = self
            .builder
            .ins()
            .iconst(types::I64, orientation_code.as_i64());
        let groups_val = self.builder.ins().iconst(types::I64, groups);
        let group_width_val = self.builder.ins().iconst(types::I64, expected_group_width);
        let result_kind_val = self.builder.ins().iconst(types::I64, result_kind);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_SCALED_CONTRACTION,
                &[
                    peer,
                    weights,
                    scales,
                    biases,
                    orientation_val,
                    groups_val,
                    group_width_val,
                    result_kind_val,
                ],
            )?
            .ok_or_else(|| Decline::new("scaled contraction result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    pub(in crate::lower) fn tensor_routed_contraction(
        &mut self,
        destination: Option<&MirPlace>,
        contract: &RoutedContraction,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("routed contraction without destination"));
        };
        let Type::Tensor(element, _) = resolve(self.state.input.types, contract.result) else {
            return Err(Decline::new("routed contraction result type"));
        };
        let kind = scaled_float_kind_code(self.state.input.types, *element)
            .ok_or_else(|| Decline::new("routed contraction result element"))?;
        if call.args.len() != 4 {
            return Err(Decline::new("routed contraction arity"));
        }
        let mut args = Vec::with_capacity(5);
        for operand in &call.args {
            let (value, rep) = self.scalar(operand)?;
            if rep != Rep::Tensor {
                return Err(Decline::new("routed contraction operand"));
            }
            args.push(value);
        }
        args.push(self.builder.ins().iconst(types::I64, kind));
        let result = self
            .call_runtime(&abi::device::TENSOR_ROUTED_CONTRACTION, &args)?
            .ok_or_else(|| Decline::new("routed contraction result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Carry row operations to the tensor bridge without splitting or interpreting a kernel.
    pub(in crate::lower) fn tensor_rows(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("tensor row receiver"));
        };
        let receiver_ty = self.operand_type(receiver)?;
        // Gather and overwrite scatter copy cells without interpreting them; arithmetic
        // scatter policies and the other row operations still require numeric support.
        let copies_cells = matches!(
            op,
            MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
        ) || (op == MirCollectionOp::TensorIndexedScatter
            && matches!(args.get(4), Some(MirOperand::Constant(MirConstant::Int(0)))));
        if !copies_cells
            && matches!(
                resolve(self.state.input.types, receiver_ty.semantic_id()),
                Type::Tensor(element, _)
                    if matches!(resolve(self.state.input.types, *element), Type::Complex(_))
            )
        {
            return Err(crate::lower::decline_not_yet!(
                "complex_tensor_row_operation",
                "complex tensor row operation"
            ));
        }
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor row receiver"));
        }
        let code = tensor_row_op_code(op, args.len())
            .ok_or_else(|| Decline::new("tensor row operation arity"))?;
        let packed = self.pack_tensor_row_args(code, receiver, call, args)?;
        let operation = self.builder.ins().iconst(types::I64, code);
        let result = self
            .call_runtime(
                &abi::device::TENSOR_ROWS,
                &[
                    handle,
                    operation,
                    packed.axis,
                    packed.epsilon,
                    packed.gamma,
                    packed.beta,
                ],
            )?
            .ok_or_else(|| Decline::new("tensor row result"))?;
        self.finish_tensor_row_result(destination, code, call, result)
    }

    fn pack_tensor_row_args(
        &mut self,
        code: i64,
        receiver: &MirOperand,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<TensorRowArgs> {
        let mut packed = TensorRowArgs {
            axis: self.builder.ins().iconst(types::I64, -1),
            epsilon: self.builder.ins().f64const(0.0),
            gamma: self.builder.ins().iconst(types::I64, 0),
            beta: self.builder.ins().iconst(types::I64, 0),
        };
        match code {
            9 => self.pack_tensor_sum_axis_args(receiver, call, args, &mut packed)?,
            2 | 3 => self.pack_tensor_norm_args(args, &mut packed)?,
            4 | 6 => self.pack_tensor_peer_args(args, &mut packed)?,
            7 | 8 => self.pack_tensor_rope_args(args, &mut packed)?,
            10 | 11 => self.pack_tensor_indexed_args(code, args, &mut packed)?,
            _ => {}
        }
        Ok(packed)
    }

    // The indexed opcodes pack axis and policy constants plus the id and update handles; the
    // host bridge implements the row semantics for both.
    fn pack_tensor_indexed_args(
        &mut self,
        code: i64,
        args: &[MirOperand],
        packed: &mut TensorRowArgs,
    ) -> Lowered<()> {
        let (axis, policy) = indexed_row_constants(code, args)
            .ok_or_else(|| Decline::new("tensor indexed axis or policy"))?;
        let (ids, ids_rep) = self.scalar(&args[1])?;
        if ids_rep != Rep::Tensor {
            return Err(Decline::new("tensor indexed ids"));
        }
        packed.axis = self.builder.ins().iconst(types::I64, axis);
        packed.gamma = ids;
        if code == 11 {
            let (updates, updates_rep) = self.scalar(&args[2])?;
            if updates_rep != Rep::Tensor {
                return Err(Decline::new("tensor indexed updates"));
            }
            packed.beta = updates;
            // The otherwise-unused floating slot carries the small policy code exactly.
            packed.epsilon = self.builder.ins().f64const(policy as f64);
        }
        Ok(())
    }

    fn pack_tensor_sum_axis_args(
        &mut self,
        receiver: &MirOperand,
        call: &MirRuntimeCall,
        args: &[MirOperand],
        packed: &mut TensorRowArgs,
    ) -> Lowered<()> {
        let (value, axis_rep) = self.scalar(&args[1])?;
        if axis_rep != Rep::Int {
            return Err(Decline::new("tensor sum axis representation"));
        }
        packed.axis = value;
        let receiver_ty = self.operand_type(receiver)?;
        let Type::Tensor(source_element, source_shape) =
            resolve(self.state.input.types, receiver_ty.semantic_id())
        else {
            return Err(Decline::new("tensor sum axis receiver type"));
        };
        if !matches!(
            self.state.input.types.get_index(*source_shape),
            radix_types::IndexExpr::Tuple(axes) if axes.len() == 2
        ) {
            return Err(Decline::new("tensor sum axis requires rank two"));
        }
        if !matches!(
            resolve(self.state.input.types, *source_element),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        ) {
            return Err(Decline::new("tensor sum axis source element"));
        }
        let result_kind = self.tensor_result_kind(call)?;
        if !matches!(
            result_kind,
            abi::device::DENSE_KIND_F32 | abi::device::DENSE_KIND_F64
        ) {
            return Err(Decline::new("tensor sum axis result element"));
        }
        packed.beta = self.builder.ins().iconst(types::I64, result_kind);
        Ok(())
    }

    fn pack_tensor_norm_args(
        &mut self,
        args: &[MirOperand],
        packed: &mut TensorRowArgs,
    ) -> Lowered<()> {
        (packed.axis, _) = self.scalar(&args[1])?;
        (packed.epsilon, _) = self.scalar(&args[2])?;
        if let Some(argument) = args.get(3) {
            (packed.gamma, _) = self.scalar(argument)?;
        }
        if let Some(argument) = args.get(4) {
            (packed.beta, _) = self.scalar(argument)?;
        }
        Ok(())
    }

    fn pack_tensor_peer_args(
        &mut self,
        args: &[MirOperand],
        packed: &mut TensorRowArgs,
    ) -> Lowered<()> {
        let (peer, peer_rep) = self.scalar(&args[1])?;
        if peer_rep != Rep::Tensor {
            return Err(crate::lower::decline_not_yet!(
                "tensor_row_peer",
                "tensor row peer"
            ));
        }
        packed.gamma = peer;
        Ok(())
    }

    fn pack_tensor_rope_args(
        &mut self,
        args: &[MirOperand],
        packed: &mut TensorRowArgs,
    ) -> Lowered<()> {
        // The rotated width rides `axis`; the position operand is not read by the host.
        let (width, width_rep) = self.scalar(&args[2])?;
        let (table, table_rep) = self.scalar(&args[3])?;
        if width_rep != Rep::Int || table_rep != Rep::Tensor {
            return Err(Decline::new("tensor rope operands"));
        }
        packed.axis = width;
        packed.gamma = table;
        Ok(())
    }

    fn finish_tensor_row_result(
        &mut self,
        destination: Option<&MirPlace>,
        code: i64,
        call: &MirRuntimeCall,
        result: Value,
    ) -> Lowered<()> {
        match code {
            5 => {
                // The norm crosses as binary64 bits; an integer tensor's norm truncates to its
                // integer result, as the runner's does.
                let norm = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlagsData::new(), result);
                match rep_of(self.state.input.types, call.return_ty)? {
                    Rep::Float => self.finish_collection(destination, (Some(norm), Rep::Float)),
                    Rep::Int => {
                        let whole = self.builder.ins().fcvt_to_sint_sat(types::I64, norm);
                        self.finish_collection(destination, (Some(whole), Rep::Int))
                    }
                    _ => Err(Decline::new("tensor norm result representation")),
                }
            }
            4 => {
                let result = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlagsData::new(), result);
                self.finish_collection(destination, (Some(result), Rep::Float))
            }
            _ => self.finish_collection(destination, (Some(result), Rep::Tensor)),
        }
    }

    /// Lower unary tensor math/activation calls through the host tensor bridge.
    pub(in crate::lower) fn tensor_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor unary operation shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor unary receiver"));
        }
        let operation = tensor_unary_op_code(op).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_unary_operator", "tensor unary operator")
        })?;
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor unary result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!(
                "tensor_unary_result_element",
                "tensor unary result element"
            )
        })?;
        let operation = self.builder.ins().iconst(types::I64, operation);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?
            .ok_or_else(|| Decline::new("tensor unary result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower binary tensor math over two equal-shape tensors through the host
    /// tensor bridge: op 0 is atan2 (`y` is the receiver, `x` the argument),
    /// op 1 is hypot. The bridge computes each element pair in f64 and a f32
    /// result element narrows per element.
    pub(in crate::lower) fn tensor_map2(
        &mut self,
        destination: Option<&MirPlace>,
        function: MirBinaryMathFunction,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver, argument], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor binary operation shape"));
        };
        let (left, left_rep) = self.scalar(receiver)?;
        let (right, right_rep) = self.scalar(argument)?;
        if left_rep != Rep::Tensor || right_rep != Rep::Tensor {
            return Err(Decline::new("tensor binary receiver"));
        }
        let operation = tensor_binary_op_code(function);
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor binary result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!(
                "tensor_binary_result_element",
                "tensor binary result element"
            )
        })?;
        let operation = self.builder.ins().iconst(types::I64, operation);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP2, &[left, right, operation, kind])?
            .ok_or_else(|| Decline::new("tensor binary result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower `tensor.ldexp(k)` with either a scalar integer exponent or an equal-shape integer
    /// tensor of exponents through the host tensor bridge.
    pub(in crate::lower) fn tensor_ldexp(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver, exponent], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor ldexp operation shape"));
        };
        let (left, left_rep) = self.scalar(receiver)?;
        let (right, right_rep) = self.scalar(exponent)?;
        if left_rep != Rep::Tensor {
            return Err(Decline::new("tensor ldexp receiver"));
        }
        let Type::Tensor(element, _) =
            resolve(self.state.input.types, call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor ldexp result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element)
            .or_else(|| packed_tensor_kind_code(self.state.input.types, *element))
            .ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "tensor_ldexp_result_element",
                    "tensor ldexp result element"
                )
            })?;
        let kind_val = self.builder.ins().iconst(types::I64, kind);
        let result = match right_rep {
            Rep::Int => {
                let unsigned_exp = self
                    .operand_type(exponent)
                    .is_ok_and(|ty| is_unsigned_int_type(self.state.input.types, ty.semantic_id()));
                let unsigned_flag = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(unsigned_exp));
                self.call_runtime(
                    &abi::device::TENSOR_LDEXP_SCALAR,
                    &[left, right, unsigned_flag, kind_val],
                )?
                .ok_or_else(|| Decline::new("tensor ldexp scalar result"))?
            }
            Rep::Tensor => {
                let unsigned_exp = self.operand_type(exponent).is_ok_and(|ty| {
                    matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Tensor(exp_elem, _)
                            if is_unsigned_int_type(self.state.input.types, *exp_elem)
                    )
                });
                let unsigned_flag = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(unsigned_exp));
                self.call_runtime(
                    &abi::device::TENSOR_LDEXP_TENSOR,
                    &[left, right, unsigned_flag, kind_val],
                )?
                .ok_or_else(|| Decline::new("tensor ldexp tensor result"))?
            }
            _ => return Err(Decline::new("tensor ldexp exponent representation")),
        };
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower elementwise fused multiply-add `a.fma(b, c)` over three equal-shape float tensors
    /// through the host tensor bridge.
    pub(in crate::lower) fn tensor_fma(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([a_op, b_op, c_op], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor fma operation shape"));
        };
        let (a, a_rep) = self.scalar(a_op)?;
        let (b, b_rep) = self.scalar(b_op)?;
        let (c, c_rep) = self.scalar(c_op)?;
        if a_rep != Rep::Tensor || b_rep != Rep::Tensor || c_rep != Rep::Tensor {
            return Err(Decline::new("tensor fma operands"));
        }
        let Type::Tensor(element, _) =
            resolve(self.state.input.types, call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor fma result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element)
            .or_else(|| packed_tensor_kind_code(self.state.input.types, *element))
            .ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "tensor_fma_result_element",
                    "tensor fma result element"
                )
            })?;
        let kind_val = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_FMA, &[a, b, c, kind_val])?
            .ok_or_else(|| Decline::new("tensor fma result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower whole-tensor equality, whose result is one scalar boolean.
    pub(in crate::lower) fn tensor_whole_eq(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirLiftOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [left, right] = args else {
            return Err(Decline::new("whole tensor equality arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("whole tensor equality without destination"));
        };
        let (left, left_rep) = self.scalar(left)?;
        let (right, right_rep) = self.scalar(right)?;
        if left_rep != Rep::Tensor || right_rep != Rep::Tensor {
            return Err(Decline::new("whole tensor equality operands"));
        }
        let equal = self
            .call_runtime(&abi::device::TENSOR_WHOLE_EQ, &[left, right])?
            .ok_or_else(|| Decline::new("whole tensor equality result"))?;
        let result = if op == MirLiftOp::WholeNotEq {
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder.ins().icmp(IntCC::Equal, equal, zero)
        } else {
            equal
        };
        self.define_result(destination, Some(result), Rep::Bool)
    }

    /// Lower a fused whole-shape comparison reduction (`MirIntrinsic::ShapedCompare`)
    /// directly to scalar `bool` without allocating a boolean mask buffer.
    ///
    /// Operands are evaluated strictly once in source order (`left`, then `right`).
    /// Tensors dispatch to `TENSOR_SHAPED_COMPARE` (zero-allocation short-circuiting slice
    /// reduction); register vectors and matrices emit an inline short-circuiting Cranelift
    /// loop over their flat row-major cell list with broadcast scalars held in SSA registers.
    pub(in crate::lower) fn shaped_compare(
        &mut self,
        destination: Option<&MirPlace>,
        compare: MirShapedCompare,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [left_arg, right_arg] = args else {
            return Err(Decline::new("shaped compare arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("shaped compare without destination"));
        };
        match compare.family {
            ShapedFamily::Tensor => {
                let unsigned =
                    is_unsigned_int_type(self.state.input.types, compare.element.semantic_id());
                let (left_tag, left_bits) = self.shaped_compare_tensor_cell(left_arg, unsigned)?;
                let (right_tag, right_bits) =
                    self.shaped_compare_tensor_cell(right_arg, unsigned)?;
                let op_code = self.builder.ins().iconst(types::I64, compare.op.code());
                let result = self
                    .call_runtime(
                        &abi::device::TENSOR_SHAPED_COMPARE,
                        &[op_code, left_tag, left_bits, right_tag, right_bits],
                    )?
                    .ok_or_else(|| Decline::new("shaped compare result"))?;
                self.define_result(destination, Some(result), Rep::Bool)
            }
            ShapedFamily::Vector | ShapedFamily::Matrix => {
                self.shaped_compare_list(destination, compare, left_arg, right_arg)
            }
        }
    }

    fn shaped_compare_tensor_cell(
        &mut self,
        operand: &MirOperand,
        unsigned: bool,
    ) -> Lowered<(Value, Value)> {
        let (value, rep) = self.scalar(operand)?;
        let tag_code = match rep {
            Rep::Tensor => abi::TAG_TENSOR,
            Rep::Float => abi::TAG_FLOAT,
            Rep::Int if unsigned => abi::TAG_U64,
            Rep::Int => abi::TAG_INT,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "shaped_compare_operand",
                    "shaped compare operand"
                ));
            }
        };
        let tag = self.builder.ins().iconst(types::I32, tag_code);
        let bits = self.element_bits_unpinned(value, rep)?;
        Ok((tag, bits))
    }

    /// Inline short-circuiting Cranelift loop for `vector` and `matrix` shaped comparisons.
    ///
    /// Broadcast scalars stay in Cranelift SSA registers; zero mask buffers are allocated.
    fn shaped_compare_list(
        &mut self,
        destination: &MirPlace,
        compare: MirShapedCompare,
        left_arg: &MirOperand,
        right_arg: &MirOperand,
    ) -> Lowered<()> {
        let (left_val, left_rep) = self.scalar(left_arg)?;
        let (right_val, right_rep) = self.scalar(right_arg)?;
        let elem_rep = rep_of(self.state.input.types, compare.element)?;
        if !matches!(elem_rep, Rep::Int | Rep::Float) {
            return Err(crate::lower::decline_not_yet!(
                "shaped_compare_element",
                "shaped compare element type"
            ));
        }
        let unsigned = is_unsigned_int_type(self.state.input.types, compare.element.semantic_id());
        let (left_shaped, right_shaped) = match compare.broadcast {
            ShapedCompareBroadcast::Shapes => (true, true),
            ShapedCompareBroadcast::ShapeScalar => (true, false),
            ShapedCompareBroadcast::ScalarShape => (false, true),
        };
        let matrix = compare.family == ShapedFamily::Matrix;
        let expected_rep = if matrix { Rep::Matrix } else { Rep::List };
        if (left_shaped && left_rep != expected_rep) || (!left_shaped && left_rep != elem_rep) {
            return Err(Decline::new("shaped compare left operand representation"));
        }
        if (right_shaped && right_rep != expected_rep) || (!right_shaped && right_rep != elem_rep) {
            return Err(Decline::new("shaped compare right operand representation"));
        }
        let length = match (left_shaped, right_shaped) {
            (true, true) => {
                let left_len = if matrix {
                    self.matrix_length(self.operand_type(left_arg)?)?
                } else {
                    self.call_runtime(&abi::LIST_LEN, &[left_val])?
                        .ok_or_else(|| Decline::new("list length result"))?
                };
                let right_len = if matrix {
                    self.matrix_length(self.operand_type(right_arg)?)?
                } else {
                    self.call_runtime(&abi::LIST_LEN, &[right_val])?
                        .ok_or_else(|| Decline::new("list length result"))?
                };
                let differ = self
                    .builder
                    .ins()
                    .icmp(IntCC::NotEqual, left_len, right_len);
                self.trap_if(differ, "shaped compare operand shapes differ")?;
                left_len
            }
            (true, false) if matrix => self.matrix_length(self.operand_type(left_arg)?)?,
            (false, true) if matrix => self.matrix_length(self.operand_type(right_arg)?)?,
            (true, false) => self
                .call_runtime(&abi::LIST_LEN, &[left_val])?
                .ok_or_else(|| Decline::new("list length result"))?,
            (false, true) => self
                .call_runtime(&abi::LIST_LEN, &[right_val])?
                .ok_or_else(|| Decline::new("list length result"))?,
            (false, false) => return Err(Decline::new("shaped compare without shaped operand")),
        };

        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let step = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.append_block_param(head, types::I64);
        self.builder.append_block_param(exit, types::I8);
        let start = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(head, &[BlockArg::Value(start)]);

        self.builder.switch_to_block(head);
        let index = self.builder.block_params(head)[0];
        let more = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThan, index, length);
        let true_val = self.builder.ins().iconst(types::I8, 1);
        self.builder
            .ins()
            .brif(more, body, &[], exit, &[BlockArg::Value(true_val)]);

        self.builder.switch_to_block(body);
        let lhs = if left_shaped {
            if matrix {
                self.matrix_load_cell(left_val, index, elem_rep)
            } else {
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[left_val, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                self.element_value(bits, elem_rep)
            }
        } else {
            left_val
        };
        let rhs = if right_shaped {
            if matrix {
                self.matrix_load_cell(right_val, index, elem_rep)
            } else {
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[right_val, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                self.element_value(bits, elem_rep)
            }
        } else {
            right_val
        };
        let passed = match elem_rep {
            Rep::Float => {
                let cc = match compare.op {
                    ShapedCompareOp::Below => FloatCC::LessThan,
                    ShapedCompareOp::BelowEq => FloatCC::LessThanOrEqual,
                    ShapedCompareOp::Above => FloatCC::GreaterThan,
                    ShapedCompareOp::AboveEq => FloatCC::GreaterThanOrEqual,
                };
                self.builder.ins().fcmp(cc, lhs, rhs)
            }
            Rep::Int => {
                let cc = match (compare.op, unsigned) {
                    (ShapedCompareOp::Below, false) => IntCC::SignedLessThan,
                    (ShapedCompareOp::BelowEq, false) => IntCC::SignedLessThanOrEqual,
                    (ShapedCompareOp::Above, false) => IntCC::SignedGreaterThan,
                    (ShapedCompareOp::AboveEq, false) => IntCC::SignedGreaterThanOrEqual,
                    (ShapedCompareOp::Below, true) => IntCC::UnsignedLessThan,
                    (ShapedCompareOp::BelowEq, true) => IntCC::UnsignedLessThanOrEqual,
                    (ShapedCompareOp::Above, true) => IntCC::UnsignedGreaterThan,
                    (ShapedCompareOp::AboveEq, true) => IntCC::UnsignedGreaterThanOrEqual,
                };
                self.builder.ins().icmp(cc, lhs, rhs)
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "shaped_compare_element",
                    "shaped compare element type"
                ));
            }
        };
        let false_val = self.builder.ins().iconst(types::I8, 0);
        self.builder
            .ins()
            .brif(passed, step, &[], exit, &[BlockArg::Value(false_val)]);

        self.builder.switch_to_block(step);
        let next = self.builder.ins().iadd_imm_s(index, 1);
        self.builder.ins().jump(head, &[BlockArg::Value(next)]);

        self.builder.switch_to_block(exit);
        let verdict = self.builder.block_params(exit)[0];
        self.define_result(destination, Some(verdict), Rep::Bool)
    }

    /// Resolve a pending shifted view under one built-in edge policy.
    ///
    /// The resolved view stays lazy: the bridge records the policy on the receiver's edge history,
    /// so reads map coordinates through the same descriptor helpers the runner uses. A custom
    /// policy is refused at capability time because it needs compiler-visible callbacks.
    pub(in crate::lower) fn tensor_limes_builtin(
        &mut self,
        destination: Option<&MirPlace>,
        policy: MirBuiltinEdgePolicy,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor edge resolution shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor edge resolution receiver"));
        }
        let code = self
            .builder
            .ins()
            .iconst(types::I64, tensor_edge_policy_code(policy));
        let resolved = self
            .call_runtime(&abi::device::TENSOR_LIMES_BUILTIN, &[handle, code])?
            .ok_or_else(|| Decline::new("tensor edge resolution result"))?;
        self.define_result(destination, Some(resolved), Rep::Tensor)
    }

    /// Reject callback signatures that cannot be invoked using the edge bridge convention.
    fn check_edge_callback(&self, id: MirFunctionId, transform: bool) -> Lowered<()> {
        let function = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown tensor edge callback"))?;
        if function.is_async
            || function.is_generator
            || function.error_ty.is_some()
            || self.state.closure_environment(id).is_some()
        {
            return Err(Decline::new("tensor edge callback signature"));
        }
        let signature = self.state.signature_for(function)?;
        let params = &signature.params;
        let returns = &signature.returns;
        let arity = if transform { 4 } else { 3 };
        if params.len() != arity
            || returns.len() != 1
            || params[0].value_type != self.state.pointer
            || params[1].value_type != types::I64
            || params[2].value_type != types::I64
            || if transform {
                !matches!(params[3].value_type, types::I64 | types::I8 | types::F64)
                    || returns[0].value_type != params[3].value_type
            } else {
                returns[0].value_type != types::I64
            }
        {
            return Err(Decline::new("tensor edge callback signature"));
        }
        Ok(())
    }

    /// Resolve a pending shifted view under one user edge policy.
    ///
    /// The policy class has no instance fields, so its receiver is an empty record materialized
    /// here and passed to both callbacks as their first argument. Each callback travels as the
    /// address of its function-value shim, which takes the run arena, one unused environment word,
    /// the policy receiver and the callback arguments. The bridge keeps both addresses with the
    /// resolved view; a policy without a value transform passes a zero code pointer instead of a
    /// second shim.
    ///
    /// # Errors
    ///
    /// Unknown callback IDs, non-tensor receivers and runtime import failures decline.
    pub(in crate::lower) fn tensor_limes_custom(
        &mut self,
        destination: Option<&MirPlace>,
        policy_def: radix_hir::DefId,
        remap: MirFunctionId,
        transform: Option<MirFunctionId>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor edge custom resolution shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor edge custom resolution receiver"));
        }
        self.check_edge_callback(remap, false)?;
        if let Some(transform) = transform {
            self.check_edge_callback(transform, true)?;
        }
        let meta = self.state.input.structs;
        let name = meta
            .names
            .get(&policy_def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", policy_def.0));
        let name = self.text_literal(name.as_bytes())?;
        let variant = self.builder.ins().iconst(types::I32, 0);
        let receiver = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant])?
            .ok_or_else(|| Decline::new("tensor edge policy receiver"))?;
        let pointer = self.state.pointer;
        let remap = self.state.value_shim(remap)?;
        let remap = self
            .state
            .module
            .declare_func_in_func(remap, self.builder.func);
        let remap = self.builder.ins().func_addr(pointer, remap);
        let transform = match transform {
            Some(function) => {
                let shim = self.state.value_shim(function)?;
                let reference = self
                    .state
                    .module
                    .declare_func_in_func(shim, self.builder.func);
                self.builder.ins().func_addr(pointer, reference)
            }
            None => self.builder.ins().iconst(pointer, 0),
        };
        let resolved = self
            .call_runtime(
                &abi::device::TENSOR_LIMES_CUSTOM,
                &[handle, receiver, remap, transform],
            )?
            .ok_or_else(|| Decline::new("tensor edge custom resolution result"))?;
        self.define_result(destination, Some(resolved), Rep::Tensor)
    }

    /// Lower unary floating tensor square/cube root through the arithmetic bridge.
    pub(in crate::lower) fn tensor_math(
        &mut self,
        destination: Option<&MirPlace>,
        function: MirMathFunction,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let op = match function {
            MirMathFunction::Sqrt => 9,
            MirMathFunction::Cbrt => 10,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_math_function",
                    "tensor math function"
                ));
            }
        };
        let [operand] = args else {
            return Err(Decline::new("tensor math arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor math without destination"));
        };
        let kind = self.tensor_result_kind(call)?;
        if matches!(
            kind,
            abi::device::TENSOR_KIND_CF32 | abi::device::TENSOR_KIND_CF64
        ) {
            return Err(crate::lower::decline_not_yet!(
                "complex_tensor_math",
                "complex tensor math"
            ));
        }
        let (tag, bits) = self.tensor_lift_cell(operand, false)?;
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        let op = self.builder.ins().iconst(types::I64, op);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_ARITHMETIC,
                &[op, tag, bits, zero_tag, zero_bits, kind],
            )?
            .ok_or_else(|| Decline::new("tensor math result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Lower elementwise tensor absolute value through `TENSOR_MAP`.
    pub(in crate::lower) fn tensor_absolute(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([operand], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor absolute arity"));
        };
        let (handle, rep) = self.scalar(operand)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor absolute receiver"));
        }
        let kind = self.tensor_result_kind(call)?;
        let operation = self.builder.ins().iconst(types::I64, 0);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?
            .ok_or_else(|| Decline::new("tensor absolute result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Apply one elementwise lift operator over a tensor and a tensor or
    /// broadcast scalar through the tensor ABI. Operands cross as tagged
    /// cells: a tensor carries its handle, a scalar its numeric carrier.
    pub(in crate::lower) fn tensor_lift(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirLiftOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (left, right) = match args {
            [left, right] => (left, right),
            [operand] if matches!(op, MirLiftOp::Neg | MirLiftOp::Not) => (operand, operand),
            _ => return Err(Decline::new("tensor lift arity")),
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor lift without destination"));
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        let kind = if super::super::is_wide_tensor_element(self.state.input.types, *element) {
            abi::device::TENSOR_KIND_WIDE_I128
        } else {
            self.tensor_result_kind(call)?
        };
        // WHY: mask logic is the one lift family whose scalar peers are boolean, so
        // its cells admit the boolean carrier beside the numeric ones.
        let logic = matches!(op, MirLiftOp::Not | MirLiftOp::And | MirLiftOp::Or);
        let op_code = tensor_lift_op_code(op).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_lift_operator", "tensor lift operator")
        })?;
        let symbol = tensor_lift_symbol(&call.intrinsic, op_code);
        let complex_operand = args.iter().try_fold(false, |found, operand| {
            // A bare literal has no static type of its own; it is never a complex tensor.
            if matches!(operand, MirOperand::Constant(_)) {
                return Ok::<_, Decline>(found);
            }
            let ty = self.operand_type(operand)?.semantic_id();
            let types = self.state.input.types;
            let element = match resolve(types, ty) {
                Type::Tensor(element, _) => *element,
                _ => ty,
            };
            Ok::<_, Decline>(found || matches!(resolve(types, element), Type::Complex(_)))
        })?;
        // Equality returns a boolean tensor: the generic comparison bridge reads boxed
        // complex cells directly and compares both components without numeric coercion.
        let complex_comparison =
            complex_operand && matches!(op_code, 11 | 12) && kind == abi::device::DENSE_KIND_BOOL;
        if complex_operand
            && !complex_comparison
            && (!matches!(
                kind,
                abi::device::TENSOR_KIND_CF32 | abi::device::TENSOR_KIND_CF64
            ) || !matches!(op_code, 0..=3 | 5))
        {
            return Err(crate::lower::decline_not_yet!(
                "complex_tensor_lift_operator",
                "complex tensor lift operator"
            ));
        }
        let op = self.builder.ins().iconst(types::I64, op_code);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let (left_tag, left_bits) = self.tensor_lift_cell(left, logic)?;
        let (right_tag, right_bits) = self.tensor_lift_cell(right, logic)?;
        let handle = self
            .call_runtime(
                symbol,
                &[op, left_tag, left_bits, right_tag, right_bits, kind],
            )?
            .ok_or_else(|| Decline::new("tensor lift result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Select tensor lanes by a boolean mask through the tensor ABI: the mask is a
    /// tensor handle, each branch a tensor of the mask's shape or a broadcast scalar
    /// cell, and both branches cross before the runtime reads every lane, so neither
    /// side is skipped. The result keeps the mask's shape under the call's element kind.
    pub(in crate::lower) fn tensor_select(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [mask, then_value, else_value] = args else {
            return Err(Decline::new("tensor select arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor select without destination"));
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        let kind = if let Some(format) = self.state.input.types.complex_float_format(*element) {
            abi::device::complex_sum_kind_code(format)
        } else {
            self.tensor_result_kind(call)?
        };
        let (mask_value, mask_rep) = self.scalar(mask)?;
        if mask_rep != Rep::Tensor {
            return Err(Decline::new("tensor select mask"));
        }
        let mask_tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(mask_rep)?);
        let mask_bits = self.element_bits_unpinned(mask_value, mask_rep)?;
        let (then_tag, then_bits) = self.tensor_lift_cell(then_value, true)?;
        let (else_tag, else_bits) = self.tensor_lift_cell(else_value, true)?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_SELECT,
                &[
                    mask_tag, mask_bits, then_tag, then_bits, else_tag, else_bits, kind,
                ],
            )?
            .ok_or_else(|| Decline::new("tensor select result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// One lift operand's tagged cell: a tensor carries its handle, a numeric
    /// scalar its carrier; anything else declines by name. Mask logic also
    /// admits the boolean scalar carrier, its only non-numeric peer.
    fn tensor_lift_cell(&mut self, operand: &MirOperand, logic: bool) -> Lowered<(Value, Value)> {
        let (value, rep) = self.scalar(operand)?;
        match rep {
            Rep::Tensor | Rep::Int | Rep::Float | Rep::Complex => {}
            Rep::Bool if logic => {}
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_lift_operand",
                    "tensor lift operand"
                ));
            }
        }
        let tag_code = if rep == Rep::Int && self.is_u64_index_operand(operand) {
            abi::TAG_U64
        } else {
            Self::element_tag(rep)?
        };
        let tag = self.builder.ins().iconst(types::I32, tag_code);
        let bits = self.element_bits_unpinned(value, rep)?;
        Ok((tag, bits))
    }

    /// The dense element kind code of a tensor call's result type, or a named
    /// decline for a non-tensor result or a non-dense element.
    fn tensor_result_kind(&self, call: &MirRuntimeCall) -> Lowered<i64> {
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_result_element", "tensor result element")
        })
    }

    /// The checked store kind code of a tensor call's result element: the declared
    /// width each finished cell is stored under, not the collapsed cell carrier.
    fn tensor_result_store_kind(&self, call: &MirRuntimeCall) -> Lowered<i64> {
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        tensor_store_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_result_element", "tensor result element")
        })
    }
}

/// Extract the compile-time axis and policy before packing indexed bridge operands.
fn indexed_row_constants(code: i64, args: &[MirOperand]) -> Option<(i64, i64)> {
    use radix_mir_core::MirConstant;
    let (axis, policy) = match (code, args) {
        (10, [_, _, MirOperand::Constant(MirConstant::Int(axis))]) => (*axis, 0),
        (
            11,
            [
                _,
                _,
                _,
                MirOperand::Constant(MirConstant::Int(axis)),
                MirOperand::Constant(MirConstant::Int(policy)),
            ],
        ) => (*axis, *policy),
        _ => return None,
    };
    (axis >= 0 && (0..=4).contains(&policy)).then_some((axis, policy))
}

/// Bridge operation code for a row-level tensor operation and its argument count.
pub(super) fn tensor_row_op_code(op: MirCollectionOp, arg_count: usize) -> Option<i64> {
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
        // The indexed bridge: gather takes (receiver, ids, axis); scatter adds updates and
        // a trailing policy constant (0 overwrite, 1 sum, 2 product, 3 max, 4 min).
        MirCollectionOp::TensorIndexedGather if arg_count == 3 => Some(10),
        MirCollectionOp::TensorIndexedScatter if arg_count == 5 => Some(11),
        _ => None,
    }
}

/// Bridge operation code for unary tensor math and activation calls.
pub(super) fn tensor_unary_op_code(op: MirCollectionOp) -> Option<i64> {
    match op {
        MirCollectionOp::TensorMath(function) => Some(match function {
            MirMathFunction::Abs => 0,
            MirMathFunction::Sqrt => 1,
            // The device bridge has no reciprocal-square-root opcode; the call
            // falls through to the unbridged elementwise path instead.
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

/// Bridge operation code for binary tensor math (`atan2` / `hypot`).
pub(super) fn tensor_binary_op_code(function: MirBinaryMathFunction) -> i64 {
    match function {
        MirBinaryMathFunction::Atan2 => 0,
        MirBinaryMathFunction::Hypot => 1,
    }
}

/// Bridge policy code for built-in shifted-view edge resolution.
pub(super) fn tensor_edge_policy_code(policy: MirBuiltinEdgePolicy) -> i64 {
    match policy {
        MirBuiltinEdgePolicy::Clamp => 0,
        MirBuiltinEdgePolicy::Reflect => 1,
        MirBuiltinEdgePolicy::Wrap => 2,
    }
}

/// Bridge operation code for elementwise tensor lift operators.
pub(super) fn tensor_lift_op_code(op: MirLiftOp) -> Option<i64> {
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

/// Select the tensor lift runtime symbol. Only legacy arithmetic methods preserve
/// unrounded intermediates; other collection operations retain the lifted width policy.
pub(super) fn tensor_lift_symbol(
    intrinsic: &radix_mir_core::MirIntrinsic,
    op_code: i64,
) -> &'static RuntimeSymbol {
    if matches!(
        intrinsic,
        radix_mir_core::MirIntrinsic::Collection(
            MirCollectionOp::TensorAdd
                | MirCollectionOp::TensorSub
                | MirCollectionOp::TensorMul
                | MirCollectionOp::TensorDiv
                | MirCollectionOp::TensorNeg
        )
    ) {
        &abi::device::TENSOR_METHOD
    } else if op_code <= 2 {
        &abi::device::TENSOR_LIFT
    } else {
        &abi::device::TENSOR_ARITHMETIC
    }
}

#[cfg(test)]
#[path = "tensor_ops_test.rs"]
mod tensor_ops_test;
