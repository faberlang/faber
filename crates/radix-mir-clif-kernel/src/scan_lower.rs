//! Native exact floating-point sum scans. The compiled walk evaluates terms and grouping
//! helpers once in traversal order; a prefix is rounded only when it is stored. Other scan
//! operators retain their named decline until their canonical blocked order is implemented.

use super::{
    Carrier, GroupedRefs, GroupedScope, InstBuilder, IntCC, KernelLowerer, MemFlagsData,
    MirConstant, MirOperand, MirPlace, MirPlaceBase, TensorBinding, TermCall, Value, carrier_of,
    cell_carrier, owned_binding, types, usize_from_u32_saturating,
};

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_sum_scan(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir_core::MirScanOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        if op.ordered {
            return Err(
                "ordered thread scan is not supported by the native CPU kernel route".to_owned(),
            );
        }
        if op.op != radix_mir_core::MirReduceOp::Sum {
            return Err("kernel native scan requires a sum".to_owned());
        }
        let float_sum = carrier_of(self.types, op.result_element_ty)?.is_float();
        let target = destination
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                MirPlaceBase::Temp(temp) => {
                    self.tensor_bindings.bulk_target(temp).map(owned_binding)
                }
                MirPlaceBase::Local(_) => None,
            })
            .ok_or("kernel scan result must be returned or copied into a binding")?;
        if !float_sum
            && !matches!(
                target.codec,
                super::CellCodec::I8
                    | super::CellCodec::U8
                    | super::CellCodec::I32
                    | super::CellCodec::U32
                    | super::CellCodec::I64
                    | super::CellCodec::U64
            )
        {
            return Err("kernel native integer scan requires an integer cell".to_owned());
        }
        let Some(MirOperand::Place(source)) = args.first() else {
            return Err("kernel scan source".to_owned());
        };
        let source = self
            .tensor_binding_of(source)
            .map(owned_binding)
            .ok_or("kernel scan source binding")?;
        if source.extent_args.len() != usize::from(op.rank) {
            return Err("kernel scan source rank".to_owned());
        }
        self.require_unchanged_snapshot(&source)?;
        let mut position = 1;
        let term = self.scan_helper(args, &mut position, op.term_captures)?;
        if !float_sum && (op.term_captures != 0 || !term.callee.identity) {
            return Err("kernel native integer scan requires an identity term".to_owned());
        }
        let mut keys = Vec::new();
        let mut bucket_count = 1_i64;
        if let Some(group) = &op.group {
            for axis in &group.axes {
                let min =
                    i64::try_from(axis.min).map_err(|_| "kernel scan key minimum beyond i64")?;
                let extent =
                    i64::try_from(axis.extent).map_err(|_| "kernel scan key extent beyond i64")?;
                bucket_count = bucket_count
                    .checked_mul(extent)
                    .ok_or("kernel scan bucket count overflow")?;
                keys.push((
                    self.scan_helper(args, &mut position, axis.captures)?,
                    min,
                    extent,
                ));
            }
        }
        if position != args.len() {
            return Err("kernel scan helper operands".to_owned());
        }
        let grouped = self.grouped.ok_or("kernel scan outside a chunk")?;
        let sum = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(super::super::grouped::OP_SCAN_SUM));
        let kind = if float_sum {
            1
        } else if matches!(target.codec, super::CellCodec::U64) {
            2
        } else {
            0
        };
        let float = self.builder.ins().iconst(types::I32, kind);
        let buckets = self.builder.ins().iconst(types::I64, bucket_count);
        let call = self.builder.ins().call(grouped.new, &[sum, float, buckets]);
        let state = self.builder.inst_results(call)[0];
        self.grouped_scope = self.grouped_scope.enter()?;
        self.builder.def_var(self.grouped_state, state);
        let failed = self.builder.ins().icmp_imm_u(IntCC::Equal, state, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let total = self.total_elements(&source);
        let output_count = self.total_elements(&target);
        let mismatch = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, total, output_count);
        self.branch_if(mismatch, self.fatal_bounds);
        let mut extents = Vec::new();
        for binding in &source.extent_args {
            let extent = self.load_u32_binding(*binding);
            extents.push(self.builder.ins().uextend(types::I64, extent));
        }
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
        let linear = if op.reverse {
            let last = self.builder.ins().iadd_imm_s(total, -1);
            self.builder.ins().isub(last, i)
        } else {
            i
        };
        let mut coordinates = Vec::with_capacity(extents.len());
        let mut rest = linear;
        for extent in extents.iter().rev() {
            coordinates.push(self.builder.ins().urem(rest, *extent));
            rest = self.builder.ins().udiv(rest, *extent);
        }
        coordinates.reverse();
        let mut term_args = self.capture_args(&term.captures, &term.callee.params)?;
        term_args.extend(coordinates.iter().copied());
        let (value, carrier) = self.load_tensor_cell(&source, linear);
        let want = term
            .callee
            .params
            .last()
            .copied()
            .flatten()
            .ok_or("kernel scan term element")?;
        term_args.push(self.coerce(value, carrier, want)?);
        let value = self.call_helper(&term.callee, term_args)?;
        if self.grouped_scope != GroupedScope::Live {
            return Err("kernel scan lost its grouped state on the continuing path".to_owned());
        }
        let mut bucket = self.builder.ins().iconst(types::I64, 0);
        for (key, min, extent) in &keys {
            let mut key_args = self.capture_args(&key.captures, &key.callee.params)?;
            key_args.extend(coordinates.iter().copied());
            let key = self.call_helper(&key.callee, key_args)?;
            if self.grouped_scope != GroupedScope::Live {
                return Err("kernel scan lost its grouped state on the continuing path".to_owned());
            }
            let min = self.builder.ins().iconst(types::I64, *min);
            let key = self.builder.ins().isub(key, min);
            let extent = self.builder.ins().iconst(types::I64, *extent);
            let outside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, key, extent);
            self.branch_if(outside, self.fatal_bounds);
            let scaled = self.builder.ins().imul(bucket, extent);
            bucket = self.builder.ins().iadd(scaled, key);
        }
        let state = self.builder.use_var(self.grouped_state);
        if op.total == radix_mir_core::MirScanTotal::Exclusive {
            self.store_scan_prefix(grouped, state, bucket, &target, linear, float_sum)?;
        }
        let add = if float_sum {
            grouped.add_f64
        } else {
            grouped.add_i64
        }
        .ok_or("kernel scan sum helper")?;
        let call = self.builder.ins().call(add, &[state, bucket, value]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        if op.total == radix_mir_core::MirScanTotal::Inclusive {
            self.store_scan_prefix(grouped, state, bucket, &target, linear, float_sum)?;
        } else if !float_sum {
            self.check_scan_prefix(grouped, state, bucket, &target)?;
        }
        let next = self.builder.ins().iadd_imm_u(i, 1);
        self.builder.def_var(index, next);
        self.builder.ins().jump(head, &[]);
        self.builder.switch_to_block(done);
        self.release_grouped_state();
        Ok(())
    }

    fn check_scan_prefix(
        &mut self,
        grouped: GroupedRefs,
        state: Value,
        bucket: Value,
        target: &TensorBinding,
    ) -> Result<(), String> {
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let call = self
            .builder
            .ins()
            .call(grouped.result_i64, &[state, bucket, address]);
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let value = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), address, 0);
        self.checked_int_store(target.codec, value, address);
        Ok(())
    }

    fn scan_helper(
        &self,
        args: &[MirOperand],
        position: &mut usize,
        captures: u32,
    ) -> Result<TermCall, String> {
        let end = position
            .checked_add(usize_from_u32_saturating(captures))
            .ok_or("kernel scan captures")?;
        let captures = args
            .get(*position..end)
            .ok_or("kernel scan captures")?
            .to_vec();
        let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(end) else {
            return Err("kernel scan helper function".to_owned());
        };
        let callee = self
            .term_refs
            .get(id)
            .cloned()
            .ok_or("kernel scan helper is not compiled")?;
        *position = end + 1;
        Ok(TermCall {
            callee,
            captures,
            carrier: Carrier::Float,
        })
    }

    fn store_scan_prefix(
        &mut self,
        grouped: GroupedRefs,
        state: Value,
        bucket: Value,
        target: &TensorBinding,
        index: Value,
        float_sum: bool,
    ) -> Result<(), String> {
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let call = self.builder.ins().call(
            if float_sum {
                grouped.result_f64
            } else {
                grouped.result_i64
            },
            &[state, bucket, address],
        );
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm_u(IntCC::NotEqual, status, 0);
        self.branch_if(failed, self.fatal_arithmetic);
        let value = self.builder.ins().load(
            if float_sum { types::F64 } else { types::I64 },
            MemFlagsData::new(),
            address,
            0,
        );
        let value = self.coerce(
            value,
            if float_sum {
                Carrier::Float
            } else {
                Carrier::Int
            },
            cell_carrier(target.codec),
        )?;
        self.store_tensor_cell(target, index, value);
        Ok(())
    }
}
