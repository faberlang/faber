//! Small runtime intrinsics: assert, duplicate, cede, abort, and result definition.

use super::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirPlace,
    MirRuntimeCall, Rep, TrapCode, Type, Value, abi, resolve, trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Preserve the original fatal behavior when a shape check is not the precondition of a
    /// failable call. `0` means valid; a nonzero pointer is the bridge-created error text.
    pub(super) fn trap_pending_shape_error(&mut self) -> Lowered<()> {
        if let Some(error) = self.device.shape_error.take_for_trap() {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, error, zero);
            let failing = self.builder.create_block();
            self.builder.set_cold_block(failing);
            let next = self.builder.create_block();
            self.builder.ins().brif(failed, failing, &[], next, &[]);
            self.builder.switch_to_block(failing);
            self.trap_with_text(error)?;
            self.builder.switch_to_block(next);
        }
        Ok(())
    }

    /// End the program with `error`, a bridge-created text handle, as the trap message. The
    /// current block is terminated.
    pub(super) fn trap_with_text(&mut self, error: Value) -> Lowered<()> {
        let length = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), error, 0);
        let bytes = self.builder.ins().iadd_imm_s(
            error,
            i64::try_from(abi::TEXT_HEADER).expect("text header fits an immediate"),
        );
        self.call_runtime(&abi::TRAP, &[bytes, length])?;
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }

    /// End the program with a record value as the trap message. A registered fault variant
    /// keeps its stable code so the shared trap line exits with that fault's class. The current
    /// block is terminated.
    pub(super) fn trap_with_record(&mut self, record: Value) -> Lowered<()> {
        self.call_runtime(&abi::TRAP_RECORD, &[record])?;
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }
}

impl FunctionLower<'_, '_> {
    /// Render messages only on failure; absence selects default text.
    pub(super) fn runtime_assert(&mut self, call: &MirRuntimeCall) -> Lowered<()> {
        let Some(condition) = call.args.first() else {
            return Err(Decline::new("assert arity"));
        };
        let (flag, rep) = self.scalar(condition)?;
        if rep != Rep::Bool {
            return Err(Decline::new("assert on a non-boolean"));
        }
        let failing = self.builder.create_block();
        self.builder.set_cold_block(failing);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, next, &[], failing, &[]);
        self.builder.switch_to_block(failing);
        let message = match call.args.get(1) {
            Some(argument) => {
                let (value, rep) = self.scalar_wide(argument)?;
                self.render_text_operand(value, rep, argument, 0, false)?
            }
            None => self.text_literal(trap_text::ASSERTION_FAILED.as_bytes())?,
        };
        self.abort_with(message)?;
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Duplicate container handles; scalar carriers pass through.
    pub(super) fn runtime_duplicate(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let ([argument], Some(destination)) = (call.args.as_slice(), destination) else {
            return Err(Decline::new("duplicate shape"));
        };
        let (value, rep) = self.scalar(argument)?;
        let optional_tensor = if rep == Rep::Opt {
            let ty = self.operand_type(argument)?;
            let table = self.state.input.types;
            table
                .nullable_inner(ty.semantic_id())
                .is_some_and(|inner| matches!(resolve(table, inner), Type::Tensor(..)))
        } else {
            false
        };
        let copied = if optional_tensor {
            // The generic optional duplicator cannot copy device handles. Duplicate only a
            // present payload through the bridge, then box and pin it for the arena lifetime.
            let done = self.builder.create_block();
            self.builder.append_block_param(done, types::I64);
            let present = self.builder.create_block();
            let zero = self.builder.ins().iconst(types::I64, 0);
            let is_none = self.builder.ins().icmp(IntCC::Equal, value, zero);
            self.builder
                .ins()
                .brif(is_none, done, &[BlockArg::Value(zero)], present, &[]);
            self.builder.switch_to_block(present);
            let payload = self
                .call_runtime(&abi::OPT_BITS, &[value])?
                .ok_or_else(|| Decline::new("optional tensor payload"))?;
            let copy = self
                .call_runtime(&abi::device::TENSOR_DUPLICATE, &[payload])?
                .ok_or_else(|| Decline::new("optional tensor duplicate"))?;
            let wrapped = self.wrap_some(copy, Rep::Tensor)?;
            self.builder.ins().jump(done, &[BlockArg::Value(wrapped)]);
            self.builder.switch_to_block(done);
            Some(self.builder.block_params(done)[0])
        } else if rep == Rep::Tensor {
            // A copied tensor is independent storage: a plain handle copy would
            // alias every element write through the other name.
            self.call_runtime(&abi::device::TENSOR_DUPLICATE, &[value])?
        } else if matches!(
            rep,
            Rep::List | Rep::Record | Rep::Map | Rep::Set | Rep::Opt
        ) {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            self.call_runtime(&abi::DUPLICATE, &[tag, value])?
        } else {
            Some(value)
        };
        let (_, destination_rep) = self.place_slot(destination)?;
        if destination_rep == Rep::Opt && !matches!(rep, Rep::Opt | Rep::Unit) {
            // Copy the payload before boxing it into the contextual optional result.
            let copied = copied
                .map(|value| {
                    self.wrap_some_operand(argument, value, rep, None, Some(call.return_ty))
                })
                .transpose()?;
            self.define_result(destination, copied, Rep::Opt)
        } else {
            self.define_result(destination, copied, rep)
        }
    }

    /// Hand non-unit yields to the generator's sink (collector list or producer yield), then copy
    /// to destination.
    pub(super) fn runtime_cede(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let ([argument], Some(destination)) = (call.args.as_slice(), destination) else {
            return Err(Decline::new("cede shape"));
        };
        let (value, rep) = self.operand_narrow(argument)?;
        if let (Some(sink), Some(item)) = (self.abi.collector(), value) {
            let ret_rep = self.abi.ret_rep();
            let (yield_item, yield_rep) = if ret_rep == Rep::Opt && rep != Rep::Opt {
                let boxed = self.wrap_some_operand(argument, item, rep, None, None)?;
                (boxed, Rep::Opt)
            } else {
                (item, rep)
            };
            self.cede_to_sink(sink, yield_rep, yield_item)?;
        }
        self.define_result(destination, value, rep)
    }

    /// Emit text abort followed by a terminal trap if the runtime unexpectedly returns.
    pub(super) fn abort_with(&mut self, message: Value) -> Lowered<()> {
        self.call_runtime(&abi::ABORT_TEXT, &[message])?;
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }

    /// Emit a record abort followed by a terminal trap if the runtime unexpectedly returns.
    pub(super) fn abort_with_record(&mut self, record: Value) -> Lowered<()> {
        self.call_runtime(&abi::ABORT_RECORD, &[record])?;
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }

    /// Whole matching-carrier destination required; `None` leaves storage unchanged.
    pub(super) fn define_result(
        &mut self,
        destination: &MirPlace,
        value: Option<Value>,
        rep: Rep,
    ) -> Lowered<()> {
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != rep {
            return Err(Decline::new("result representation mismatch"));
        }
        if let Some(value) = value {
            // Integer runtime ABIs return I64 unless they explicitly supply both halves.
            // Collection sums can retain an exact I128 destination; adapt the carrier at
            // that boundary without changing the reduction or narrowing a wide result.
            let value = if rep == Rep::Int
                && self.int_carriers.is_wide_slot(Self::base_slot(destination))
            {
                self.widen(value)
            } else {
                value
            };
            self.define_slot(variable, value);
        }
        Ok(())
    }
}
