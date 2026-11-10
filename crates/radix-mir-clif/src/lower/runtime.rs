//! Small runtime intrinsics: assert, duplicate, cede, abort, and result definition.

use super::{
    Decline, FunctionLower, InstBuilder, Lowered, MirPlace, MirRuntimeCall, Rep, TrapCode, Value,
    abi, types,
};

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
            None => self.text_literal(b"assertion failed")?,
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
        let copied = if matches!(rep, Rep::List | Rep::Record | Rep::Map | Rep::Set) {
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
            self.builder.def_var(variable, value);
        }
        Ok(())
    }
}
