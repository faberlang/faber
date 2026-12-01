//! Declared distributed sums carry their term inline, not as a grid helper.
//! Replay that term in a native flat walk and use the shared exact accumulator;
//! no interpreter frame, tensor allocation, or per-element host dispatch is involved.

use super::{
    AbiParam, Carrier, CellCodec, InstBuilder, IntCC, KernelLowerer, MemFlagsData, MirOperand,
    MirPlace, TensorBinding, carrier_of, cell_carrier, owned_binding, types,
};

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_declared_sum(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        if op.op != radix_mir::MirReduceOp::Sum || op.group.is_some() || op.term_captures.is_some()
        {
            return Err("kernel declared reduction requires an inline sum".to_owned());
        }
        let destination = destination.ok_or("kernel declared sum without destination")?;
        let [MirOperand::Place(source)] = args else {
            return Err("kernel declared sum source".to_owned());
        };
        let binding = self
            .tensor_binding_of(source)
            .map(owned_binding)
            .ok_or("kernel declared sum source binding")?;
        if op.coordinates.len() != binding.extent_args.len() {
            return Err("kernel declared sum rank".to_owned());
        }
        self.require_unchanged_snapshot(&binding)?;
        let float = carrier_of(self.types, op.term_ty)?.is_float();
        let grouped = self.grouped.ok_or("kernel declared sum outside a chunk")?;
        let sum = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(super::super::grouped::OP_SUM));
        let floating = self.builder.ins().iconst(types::I32, i64::from(float));
        let one = self.builder.ins().iconst(types::I64, 1);
        let call = self.builder.ins().call(grouped.new, &[sum, floating, one]);
        let state = self.builder.inst_results(call)[0];
        self.builder.def_var(self.grouped_state, state);
        let failed = self.builder.ins().icmp_imm_u(IntCC::Equal, state, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let total = self.total_elements(&binding);
        let index = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index, zero);
        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(head);
        let i = self.builder.use_var(index);
        let more = self.builder.ins().icmp(IntCC::UnsignedLessThan, i, total);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let (value, carrier) = self.load_tensor_cell(&binding, i);
        self.store_slot(&MirPlace::local(op.term_binder), value, carrier)?;
        let mut rest = i;
        for (coordinate, extent) in op.coordinates.iter().zip(&binding.extent_args).rev() {
            let extent = self.load_u32_binding(*extent);
            let extent = self.builder.ins().uextend(types::I64, extent);
            let value = self.builder.ins().urem(rest, extent);
            self.store_slot(&MirPlace::local(coordinate.local), value, Carrier::Int)?;
            rest = self.builder.ins().udiv(rest, extent);
        }
        for statement in &op.term_body {
            self.lower_statement(&statement.kind)?;
        }
        let (value, carrier) =
            self.eval_operand(&MirOperand::Place(MirPlace::local(op.term_result)))?;
        let value = if float {
            self.widen_to_f64(value, carrier)?
        } else {
            value
        };
        let state = self.builder.use_var(self.grouped_state);
        let bucket = self.builder.ins().iconst(types::I64, 0);
        let add = if float {
            grouped.add_f64.ok_or("kernel declared float sum helper")?
        } else {
            grouped.add_i64.ok_or("kernel declared int sum helper")?
        };
        let call = self.builder.ins().call(add, &[state, bucket, value]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let next = self.builder.ins().iadd_imm_u(i, 1);
        self.builder.def_var(index, next);
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(done);
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let state = self.builder.use_var(self.grouped_state);
        let bucket = self.builder.ins().iconst(types::I64, 0);
        let read = if float {
            grouped.result_f64
        } else {
            grouped.result_i64
        };
        let call = self.builder.ins().call(read, &[state, bucket, address]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let carrier = if float { Carrier::Float } else { Carrier::Int };
        let result = self
            .builder
            .ins()
            .load(carrier.clif_type(), MemFlagsData::new(), address, 0);
        self.store_slot(destination, result, carrier)?;
        self.release_grouped_state();
        Ok(())
    }
}

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_tensor_sum(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), String> {
        let destination = destination.ok_or("kernel tensor sum destination")?;
        let [MirOperand::Place(source)] = args else {
            return Err("kernel tensor sum source".to_owned());
        };
        let binding = self
            .tensor_binding_of(source)
            .map(owned_binding)
            .ok_or("kernel tensor sum binding")?;
        self.require_unchanged_snapshot(&binding)?;
        if !cell_carrier(binding.codec).is_float() {
            return Err("kernel tensor sum requires float elements".to_owned());
        }
        // Dense collection sums need no bucket dispatch per element. Keep the exact
        // accumulator and one native bulk call used by the original f32 executor.
        if binding.codec == CellCodec::F32 {
            return self.lower_dense_f32_sum(destination, &binding);
        }
        let grouped = self.grouped.ok_or("kernel tensor sum outside chunk")?;
        let sum = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(super::super::grouped::OP_SUM));
        let float = self.builder.ins().iconst(types::I32, 1);
        let one = self.builder.ins().iconst(types::I64, 1);
        let call = self.builder.ins().call(grouped.new, &[sum, float, one]);
        let state = self.builder.inst_results(call)[0];
        self.builder.def_var(self.grouped_state, state);
        let failed = self.builder.ins().icmp_imm_u(IntCC::Equal, state, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let total = self.total_elements(&binding);
        let index = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index, zero);
        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(head);
        let i = self.builder.use_var(index);
        let more = self.builder.ins().icmp(IntCC::UnsignedLessThan, i, total);
        self.builder.ins().brif(more, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let (value, carrier) = self.load_tensor_cell(&binding, i);
        let value = self.widen_to_f64(value, carrier)?;
        let bucket = self.builder.ins().iconst(types::I64, 0);
        let state = self.builder.use_var(self.grouped_state);
        let add_f64 = grouped.add_f64.ok_or("kernel tensor sum helper")?;
        let call = self.builder.ins().call(add_f64, &[state, bucket, value]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let next = self.builder.ins().iadd_imm_u(i, 1);
        self.builder.def_var(index, next);
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(done);
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let bucket = self.builder.ins().iconst(types::I64, 0);
        let state = self.builder.use_var(self.grouped_state);
        let call = self
            .builder
            .ins()
            .call(grouped.result_f64, &[state, bucket, address]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let result = self
            .builder
            .ins()
            .load(types::F64, MemFlagsData::new(), address, 0);
        self.store_slot(destination, result, Carrier::Float)?;
        self.release_grouped_state();
        Ok(())
    }

    fn lower_dense_f32_sum(
        &mut self,
        destination: &MirPlace,
        binding: &TensorBinding,
    ) -> Result<(), String> {
        let ptr = self.binding_read_ptr(binding.binding);
        let bytes = self.binding_len(binding.binding);
        let remainder = self.builder.ins().band_imm_u(bytes, 3);
        let invalid = self.builder.ins().icmp_imm_u(IntCC::NotEqual, remainder, 0);
        self.branch_if(invalid, self.fatal_bounds);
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
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let result = self
            .builder
            .ins()
            .load(types::F64, MemFlagsData::new(), out, 0);
        self.store_slot(destination, result, Carrier::Float)
    }
}

/// Exact dense summation with no per-cell ABI or grouped-bucket overhead.
///
/// # Safety
/// `input` exposes `count` native-endian f32 cells (or count is zero), and `output`
/// exposes one writable f64 disjoint from that input.
#[allow(clippy::cast_ptr_alignment)] // The caller's snapshot may be unaligned; checked before the cast below.
unsafe extern "C" fn dense_f32_sum(input: *const u8, count: usize, output: *mut f64) -> i32 {
    let mut sum = radix_mir::ExactF64Sum::default();
    if count != 0 {
        if input.cast::<f32>().is_aligned() {
            // SAFETY: alignment is checked and the caller validated the byte span.
            let cells = unsafe { std::slice::from_raw_parts(input.cast::<f32>(), count) };
            for cell in cells {
                if sum.add(f64::from(*cell)).is_none() {
                    return 1;
                }
            }
        } else {
            // Byte descriptors need not be aligned. Keep the ordinary typed-slice
            // walk for aligned snapshots, without a per-cell alignment branch.
            // SAFETY: [u8; 4] has alignment one and the span covers count cells.
            let cells = unsafe { std::slice::from_raw_parts(input.cast::<[u8; 4]>(), count) };
            for cell in cells {
                if sum.add(f64::from(f32::from_ne_bytes(*cell))).is_none() {
                    return 1;
                }
            }
        }
    }
    let Some(total) = sum.total() else {
        return 1;
    };
    // SAFETY: the generated caller supplies an aligned, disjoint stack slot.
    unsafe { output.write(total) };
    0
}
