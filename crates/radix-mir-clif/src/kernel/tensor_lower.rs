//! Fused straight-line dense F32 tensor expressions. No temporary tensors or
//! interpreter calls: each output cell walks the source expression once.
//! Collection tensor arithmetic retains the reference's f64 intermediates;
//! binary32 rounding happens when the result reaches the device output buffer.
use super::*;
use handroll::FxHashSet;

impl KernelLowerer<'_, '_> {
    /// Recognize the complete body before emitting anything. Partial recognition
    /// must not discard effects or read a previous scratch write as a snapshot.
    pub(super) fn emit_tensor_expression(&mut self) -> Result<bool, String> {
        if self.entry_kind != EntryKind::Chunk || self.function.blocks.len() != 1 {
            return Ok(false);
        }
        let block = &self.function.blocks[0];
        let (target, result) = match &block.terminator.kind {
            MirTerminatorKind::Return(Some(operand))
                if matches!(
                    self.types.get(self.function.return_ty.semantic_id()),
                    SemanticType::Tensor(..)
                ) =>
            {
                let Some(output) = self.output.as_ref() else {
                    return Ok(false);
                };
                (owned_binding(output), operand.clone())
            }
            MirTerminatorKind::Return(None) => {
                let Some(MirStatementKind::Assign {
                    place,
                    value:
                        MirValue {
                            kind: MirValueKind::Operand(operand),
                            ..
                        },
                }) = block.statements.last().map(|s| &s.kind)
                else {
                    return Ok(false);
                };
                let Some(binding) = self.tensor_binding_of(place) else {
                    return Ok(false);
                };
                if !place.projections.is_empty() {
                    return Ok(false);
                }
                (owned_binding(binding), operand.clone())
            }
            _ => return Ok(false),
        };
        if target.codec != CellCodec::F32 {
            return Ok(false);
        }
        if !block.statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if tensor_op(&call.intrinsic))) {
            return Ok(false);
        }
        let mut defined = FxHashSet::default();
        let mut transpose = None;
        let mut shape = None;
        for (i, statement) in block.statements.iter().enumerate() {
            let destination = match &statement.kind {
                MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } if tensor_op(&call.intrinsic) => {
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)
                    {
                        if i != 0 {
                            return Ok(false);
                        }
                        let [MirOperand::Place(input)] = call.args.as_slice() else {
                            return Ok(false);
                        };
                        let Some(binding) = self.tensor_binding_of(input) else {
                            return Ok(false);
                        };
                        if !input.projections.is_empty() || binding.extent_args.len() != 2 {
                            return Ok(false);
                        }
                        transpose = Some((Self::slot_key(place), owned_binding(binding)));
                    }
                    place
                }
                MirStatementKind::Assign { place, value }
                    if matches!(
                        value.kind,
                        MirValueKind::Operand(_)
                            | MirValueKind::Unary {
                                op: MirUnOp::Exp | MirUnOp::Neg,
                                ..
                            }
                    ) =>
                {
                    place
                }
                _ => return Ok(false),
            };
            if !destination.projections.is_empty() || !defined.insert(Self::slot_key(destination)) {
                return Ok(false);
            }
            if self.tensor_binding_of(destination).is_some() && i + 1 != block.statements.len() {
                return Ok(false);
            }
            let ty = self.place_type(destination)?;
            let Some(dims) = radix_mir::list_tensor_conversion::literal_tensor_dims(
                ty.semantic_id(),
                self.types,
            ) else {
                return Ok(false);
            };
            if let Some(previous) = &shape {
                if *previous != dims {
                    return Ok(false);
                }
            } else {
                shape = Some(dims);
            }
        }
        let Some(shape) = shape else {
            return Ok(false);
        };
        // Every external tensor is a same-shaped dense snapshot, except the
        // sole transpose input, whose two axes are reversed.
        for param in &self.function.params {
            if let Some(binding) = self.tensors.get(&param.local) {
                if binding.codec != CellCodec::F32 {
                    return Ok(false);
                }
                let Some(mut dims) = radix_mir::list_tensor_conversion::literal_tensor_dims(
                    param.ty.semantic_id(),
                    self.types,
                ) else {
                    return Ok(false);
                };
                if transpose
                    .as_ref()
                    .is_some_and(|(_, input)| input.binding == binding.binding)
                {
                    dims.reverse();
                }
                if dims != shape {
                    return Ok(false);
                }
            }
        }
        if transpose.is_some() && block.statements.len() > 2 {
            return Ok(false);
        }
        let count = shape
            .iter()
            .try_fold(1i64, |n, d| n.checked_mul(*d))
            .ok_or("kernel tensor expression size")?;
        self.create_body_blocks();
        self.emit_loop_head();
        self.builder.switch_to_block(self.blocks[&block.id]);
        let count = self.builder.ins().iconst(types::I64, count);
        let bytes = self.builder.ins().imul_imm_s(count, 4);
        for binding in self
            .tensors
            .values()
            .map(owned_binding)
            .chain(std::iter::once(owned_binding(&target)))
            .collect::<Vec<_>>()
        {
            let len = self.binding_len(binding.binding);
            let bad = self.builder.ins().icmp(IntCC::NotEqual, len, bytes);
            self.branch_if(bad, self.fatal_bounds);
        }
        let scratch = self.binding_scratch_ptr(target.binding);
        let null = self.builder.ins().icmp_imm_u(IntCC::Equal, scratch, 0);
        self.branch_if(null, self.fatal_bounds);
        for param in &self.function.params {
            if let Some(binding) = self.tensors.get(&param.local).map(owned_binding) {
                let dims = radix_mir::list_tensor_conversion::literal_tensor_dims(
                    param.ty.semantic_id(),
                    self.types,
                )
                .ok_or("kernel tensor input shape")?;
                for (axis, expected) in dims.into_iter().enumerate() {
                    let actual = self.load_u32_binding(binding.extent_args[axis]);
                    let bad = self
                        .builder
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, actual, expected);
                    self.branch_if(bad, self.fatal_bounds);
                }
            }
        }
        let index = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index, zero);
        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(head);
        let cell = self.builder.use_var(index);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, cell, count);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let mut values = FxHashMap::default();
        for statement in &block.statements {
            let (place, value) = match &statement.kind {
                MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } => {
                    let value = match call.intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorTranspose) => {
                            let (_, input) = transpose.as_ref().ok_or("kernel transpose input")?;
                            let rows = self.load_u32_binding(input.extent_args[0]);
                            let rows = self.builder.ins().uextend(types::I64, rows);
                            let cols = self.load_u32_binding(input.extent_args[1]);
                            let cols = self.builder.ins().uextend(types::I64, cols);
                            // This path is unreachable for an empty shape.
                            let row = self.builder.ins().urem(cell, rows);
                            let col = self.builder.ins().udiv(cell, rows);
                            let offset = self.builder.ins().imul(row, cols);
                            let offset = self.builder.ins().iadd(offset, col);
                            let value = self.load_tensor_cell(input, offset).0;
                            self.builder.ins().fpromote(types::F64, value)
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorNeg) => {
                            let a = self.tensor_expr_operand(&call.args[0], cell, &values)?;
                            self.builder.ins().fneg(a)
                        }
                        MirIntrinsic::Collection(op) => {
                            let a = self.tensor_expr_operand(&call.args[0], cell, &values)?;
                            let b = self.tensor_expr_operand(&call.args[1], cell, &values)?;
                            match op {
                                MirCollectionOp::TensorAdd => self.builder.ins().fadd(a, b),
                                MirCollectionOp::TensorSub => self.builder.ins().fsub(a, b),
                                MirCollectionOp::TensorMul => self.builder.ins().fmul(a, b),
                                MirCollectionOp::TensorDiv => self.builder.ins().fdiv(a, b),
                                _ => return Err("kernel tensor expression operator".to_owned()),
                            }
                        }
                        _ => return Err("kernel tensor expression intrinsic".to_owned()),
                    };
                    (place, value)
                }
                MirStatementKind::Assign { place, value } => {
                    let value = match &value.kind {
                        MirValueKind::Operand(operand) => {
                            self.tensor_expr_operand(operand, cell, &values)?
                        }
                        MirValueKind::Unary { op, operand } => {
                            let a = self.tensor_expr_operand(operand, cell, &values)?;
                            if *op == MirUnOp::Exp {
                                // Tensor unary exp retains binary64 until a later
                                // typed tensor operation stores it on the reference.
                                let exp = self.libm_unary(self.libm.exp, a);
                                let magnitude = self.builder.ins().fabs(exp);
                                let infinity = self.builder.ins().f64const(f64::INFINITY);
                                let invalid = self.builder.ins().fcmp(
                                    FloatCC::UnorderedOrGreaterThanOrEqual,
                                    magnitude,
                                    infinity,
                                );
                                self.branch_if(invalid, self.fatal_arithmetic);
                                exp
                            } else {
                                self.builder.ins().fneg(a)
                            }
                        }
                        _ => return Err("kernel tensor expression value".to_owned()),
                    };
                    (place, value)
                }
                _ => return Err("kernel tensor expression statement".to_owned()),
            };
            values.insert(Self::slot_key(place), value);
        }
        let value = self.tensor_expr_operand(&result, cell, &values)?;
        let value = self.builder.ins().fdemote(types::F32, value);
        self.store_tensor_cell(&target, cell, value);
        let next = self.builder.ins().iadd_imm_s(cell, 1);
        self.builder.def_var(index, next);
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(done);
        self.builder.ins().jump(self.lane_next, &[]);
        Ok(true)
    }

    pub(super) fn lower_tensor_sum(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), String> {
        let [MirOperand::Place(input)] = args else {
            return Err("kernel tensor sum operand".to_owned());
        };
        if !input.projections.is_empty() {
            return Err("kernel tensor sum projection".to_owned());
        }
        let input = self
            .tensor_binding_of(input)
            .map(owned_binding)
            .ok_or("kernel tensor sum binding")?;
        if input.codec != CellCodec::F32 {
            return Err("kernel tensor sum requires f32 storage".to_owned());
        }
        let destination = destination.ok_or("kernel tensor sum destination")?;
        let input_ty = self.place_type(match &args[0] {
            MirOperand::Place(place) => place,
            _ => return Err("kernel tensor sum place".to_owned()),
        })?;
        let dims = radix_mir::list_tensor_conversion::literal_tensor_dims(
            input_ty.semantic_id(),
            self.types,
        )
        .ok_or("kernel tensor sum static shape")?;
        let cells = dims
            .iter()
            .try_fold(1i64, |count, extent| count.checked_mul(*extent))
            .ok_or("kernel tensor sum size")?;
        let expected_bytes = cells.checked_mul(4).ok_or("kernel tensor sum byte size")?;
        for (axis, expected) in dims.into_iter().enumerate() {
            let actual = self.load_u32_binding(input.extent_args[axis]);
            let bad = self
                .builder
                .ins()
                .icmp_imm_u(IntCC::NotEqual, actual, expected);
            self.branch_if(bad, self.fatal_bounds);
        }
        let ptr = self.binding_read_ptr(input.binding);
        let bytes = self.binding_len(input.binding);
        let bad = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::NotEqual, bytes, expected_bytes);
        self.branch_if(bad, self.fatal_bounds);
        let remainder = self.builder.ins().band_imm_u(bytes, 3);
        let bad = self.builder.ins().icmp_imm_u(IntCC::NotEqual, remainder, 0);
        self.branch_if(bad, self.fatal_bounds);
        let count = self.builder.ins().ushr_imm_u(bytes, 2);
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let out = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let mut signature =
            cranelift_codegen::ir::Signature::new(self.builder.func.signature.call_conv);
        for ty in [self.pointer, types::I64, self.pointer] {
            signature.params.push(AbiParam::new(ty));
        }
        signature.returns.push(AbiParam::new(types::I32));
        let signature = self.builder.import_signature(signature);
        let address = dense_f32_sum as *const () as usize;
        let address = i64::from_ne_bytes(address.to_ne_bytes());
        let callee = self.builder.ins().iconst(self.pointer, address);
        let call = self
            .builder
            .ins()
            .call_indirect(signature, callee, &[ptr, count, out]);
        let status = self.builder.inst_results(call)[0];
        let bad = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(bad, self.fatal_arithmetic);
        let value = self
            .builder
            .ins()
            .load(types::F64, MemFlagsData::new(), out, 0);
        let (value, carrier) = self.round_to_place(value, destination)?;
        self.store_slot(destination, value, carrier)
    }

    fn tensor_expr_operand(
        &mut self,
        operand: &MirOperand,
        cell: Value,
        values: &FxHashMap<SlotKey, Value>,
    ) -> Result<Value, String> {
        let place = match operand {
            MirOperand::Temp(temp) => Some(MirPlace {
                base: MirPlaceBase::Temp(*temp),
                projections: vec![],
            }),
            MirOperand::Place(place) if place.projections.is_empty() => Some(place.clone()),
            _ => None,
        };
        if let Some(place) = place {
            if let Some(value) = values.get(&Self::slot_key(&place)) {
                return Ok(*value);
            }
            if let Some(binding) = self.tensor_binding_of(&place).map(owned_binding) {
                let value = self.load_tensor_cell(&binding, cell).0;
                return Ok(self.builder.ins().fpromote(types::F64, value));
            }
        }
        self.eval_operand_as(operand, Carrier::Float)
    }
}

fn tensor_op(intrinsic: &MirIntrinsic) -> bool {
    matches!(
        intrinsic,
        MirIntrinsic::Collection(
            MirCollectionOp::TensorAdd
                | MirCollectionOp::TensorSub
                | MirCollectionOp::TensorMul
                | MirCollectionOp::TensorDiv
                | MirCollectionOp::TensorNeg
                | MirCollectionOp::TensorTranspose
        )
    )
}

/// Exact summation is a native bulk bridge, sharing the reference's dyadic
/// accumulator, not a per-element interpreter callback.
///
/// # Safety
/// `input` exposes `count` aligned f32 cells (or count is zero); `output`
/// exposes one writable f64, disjoint from the input.
unsafe extern "C" fn dense_f32_sum(input: *const f32, count: usize, output: *mut f64) -> i32 {
    let cells = if count == 0 {
        &[]
    } else {
        // SAFETY: the caller validated the binding byte span.
        unsafe { std::slice::from_raw_parts(input, count) }
    };
    let mut sum = radix_mir::ExactF64Sum::default();
    for cell in cells {
        if sum.add(f64::from(*cell)).is_none() {
            return 1;
        }
    }
    let Some(total) = sum.total() else {
        return 1;
    };
    // SAFETY: the generated caller supplies its own aligned stack slot.
    unsafe { output.write(total) };
    0
}
