//! Declared distributed sums carry their term inline, not as a grid helper.
//! Replay that term in a native flat walk and use the shared exact accumulator;
//! no interpreter frame, tensor allocation, or per-element host dispatch is involved.

use super::{
    AbiParam, Carrier, CellCodec, FloatCC, InstBuilder, IntCC, KernelLowerer, MemFlagsData,
    MirOperand, MirPlace, TensorBinding, carrier_of, cell_carrier, owned_binding, type_is_unsigned,
    types,
};
use cranelift_codegen::ir::BlockArg;
use radix_mir_core::MirShapedCompare;
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp};

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_declared_sum(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir_core::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        if op.op != radix_mir_core::MirReduceOp::Sum
            || op.group.is_some()
            || op.term_captures.is_some()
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
        self.grouped_scope = self.grouped_scope.enter()?;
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
            grouped.add_i64.ok_or("kernel declared signed sum helper")?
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

    /// Lower a fused whole-shape comparison reduction directly to a short-circuiting
    /// CPU Cranelift loop over dense tensor bindings with broadcast scalars held in
    /// SSA registers and zero boolean mask allocation.
    pub(super) fn lower_shaped_compare(
        &mut self,
        destination: Option<&MirPlace>,
        compare: MirShapedCompare,
        args: &[MirOperand],
    ) -> Result<(), String> {
        let destination = destination.ok_or("kernel shaped compare without destination")?;
        let [left_arg, right_arg] = args else {
            return Err("kernel shaped compare arity".to_owned());
        };
        enum OperandSource {
            Binding(TensorBinding),
            Scalar((cranelift_codegen::ir::Value, Carrier)),
        }
        let load_binding =
            |this: &Self, arg: &MirOperand, side: &str| -> Result<TensorBinding, String> {
                let MirOperand::Place(place) = arg else {
                    return Err(format!(
                        "kernel shaped compare {side} operand is not a place"
                    ));
                };
                let binding = this
                    .tensor_binding_of(place)
                    .map(owned_binding)
                    .ok_or_else(|| {
                        format!("kernel shaped compare {side} operand is not a dense tensor")
                    })?;
                this.require_unchanged_snapshot(&binding)?;
                Ok(binding)
            };
        let (left_src, right_src) = match compare.broadcast {
            ShapedCompareBroadcast::Shapes => (
                OperandSource::Binding(load_binding(self, left_arg, "left")?),
                OperandSource::Binding(load_binding(self, right_arg, "right")?),
            ),
            ShapedCompareBroadcast::ShapeScalar => (
                OperandSource::Binding(load_binding(self, left_arg, "left")?),
                OperandSource::Scalar(self.eval_operand(right_arg)?),
            ),
            ShapedCompareBroadcast::ScalarShape => (
                OperandSource::Scalar(self.eval_operand(left_arg)?),
                OperandSource::Binding(load_binding(self, right_arg, "right")?),
            ),
        };

        let total = match (&left_src, &right_src) {
            (OperandSource::Binding(left), OperandSource::Binding(right)) => {
                let left_total = self.total_elements(left);
                let right_total = self.total_elements(right);
                let differ = self
                    .builder
                    .ins()
                    .icmp(IntCC::NotEqual, left_total, right_total);
                self.branch_if(differ, self.fatal_arithmetic);
                left_total
            }
            (OperandSource::Binding(binding), OperandSource::Scalar(_))
            | (OperandSource::Scalar(_), OperandSource::Binding(binding)) => {
                self.total_elements(binding)
            }
            (OperandSource::Scalar(_), OperandSource::Scalar(_)) => {
                return Err("kernel shaped compare has no tensor operand".to_owned());
            }
        };

        let unsigned_int = type_is_unsigned(self.types, compare.element);

        let head = self.builder.create_block();
        let body = self.builder.create_block();
        let step = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.append_block_param(head, types::I64);
        self.builder.append_block_param(exit, types::I8);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().jump(head, &[BlockArg::Value(zero)]);

        self.builder.switch_to_block(head);
        let index = self.builder.block_params(head)[0];
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, total);
        let true_val = self.builder.ins().iconst(types::I8, 1);
        self.builder
            .ins()
            .brif(more, body, &[], exit, &[BlockArg::Value(true_val)]);

        self.builder.switch_to_block(body);
        let (lhs_val, lhs_carrier) = match &left_src {
            OperandSource::Binding(binding) => self.load_tensor_cell(binding, index),
            OperandSource::Scalar(scalar) => *scalar,
        };
        let (rhs_val, rhs_carrier) = match &right_src {
            OperandSource::Binding(binding) => self.load_tensor_cell(binding, index),
            OperandSource::Scalar(scalar) => *scalar,
        };
        let passed = if lhs_carrier.is_float() || rhs_carrier.is_float() {
            let (lhs, rhs) = if lhs_carrier == Carrier::F32 && rhs_carrier == Carrier::F32 {
                (lhs_val, rhs_val)
            } else {
                (
                    self.widen_to_f64(lhs_val, lhs_carrier)?,
                    self.widen_to_f64(rhs_val, rhs_carrier)?,
                )
            };
            let cc = match compare.op {
                ShapedCompareOp::Below => FloatCC::LessThan,
                ShapedCompareOp::BelowEq => FloatCC::LessThanOrEqual,
                ShapedCompareOp::Above => FloatCC::GreaterThan,
                ShapedCompareOp::AboveEq => FloatCC::GreaterThanOrEqual,
            };
            self.builder.ins().fcmp(cc, lhs, rhs)
        } else if lhs_carrier == Carrier::Int && rhs_carrier == Carrier::Int {
            let cc = match (compare.op, unsigned_int) {
                (ShapedCompareOp::Below, false) => IntCC::SignedLessThan,
                (ShapedCompareOp::BelowEq, false) => IntCC::SignedLessThanOrEqual,
                (ShapedCompareOp::Above, false) => IntCC::SignedGreaterThan,
                (ShapedCompareOp::AboveEq, false) => IntCC::SignedGreaterThanOrEqual,
                (ShapedCompareOp::Below, true) => IntCC::UnsignedLessThan,
                (ShapedCompareOp::BelowEq, true) => IntCC::UnsignedLessThanOrEqual,
                (ShapedCompareOp::Above, true) => IntCC::UnsignedGreaterThan,
                (ShapedCompareOp::AboveEq, true) => IntCC::UnsignedGreaterThanOrEqual,
            };
            self.builder.ins().icmp(cc, lhs_val, rhs_val)
        } else {
            return Err("kernel shaped compare requires numeric element carriers".to_owned());
        };
        let false_val = self.builder.ins().iconst(types::I8, 0);
        self.builder
            .ins()
            .brif(passed, step, &[], exit, &[BlockArg::Value(false_val)]);

        self.builder.switch_to_block(step);
        let next = self.builder.ins().iadd_imm_u(index, 1);
        self.builder.ins().jump(head, &[BlockArg::Value(next)]);

        self.builder.switch_to_block(exit);
        let verdict = self.builder.block_params(exit)[0];
        self.store_slot(destination, verdict, Carrier::Bool)
    }
}

/// Exact dense summation with no per-cell ABI or grouped-bucket overhead.
///
/// # Safety
/// `input` exposes `count` native-endian f32 cells (or count is zero), and `output`
/// exposes one writable f64 disjoint from that input.
#[allow(clippy::cast_ptr_alignment)] // The caller's snapshot may be unaligned; checked before the cast below.
unsafe extern "C" fn dense_f32_sum(input: *const u8, count: usize, output: *mut f64) -> i32 {
    let mut sum = radix_mir_core::ExactF64Sum::default();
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
