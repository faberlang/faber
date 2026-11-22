//! Small runtime intrinsics: assert, duplicate, cede, abort, and result definition.

use super::{
    Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirPlace, MirRuntimeCall,
    Rep, TrapCode, Value, abi, trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Preserve the original fatal behavior when a shape check is not the precondition of a
    /// failable call. `0` means valid; a nonzero pointer is the bridge-created error text.
    pub(super) fn trap_pending_shape_error(&mut self) -> Lowered<()> {
        if let Some(error) = self.pending_shape_error.take() {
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
        let copied = if rep == Rep::Tensor {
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
        self.define_result(destination, copied, rep)
    }

    /// Append non-unit yields to a collector if present, then copy to destination.
    pub(super) fn runtime_cede(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let ([argument], Some(destination)) = (call.args.as_slice(), destination) else {
            return Err(Decline::new("cede shape"));
        };
        let (value, rep) = self.operand_narrow(argument)?;
        if let (Some(collector), Some(item)) = (self.collector, value) {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits(item, rep);
            self.call_runtime(&abi::LIST_PUSH, &[collector, tag, bits])?;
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
            let value =
                if rep == Rep::Int && self.wide_slots.contains(&Self::base_slot(destination)) {
                    self.widen(value)
                } else {
                    value
                };
            self.define_slot(variable, value);
        }
        Ok(())
    }
}
