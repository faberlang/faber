//! The runner's `panic` intrinsic: render the message and abort the program.
//!
//! A registered enum fault is prefixed with its stable code (`runtime.rs::fault_code_for_display_name`)
//! without rewriting the variant's display. The abort goes through the host; nothing returns.

use super::{Runner, RunnerError, Span, Value, fault_code_for_display_name};
use radix_mir::MirOperand;

impl<H: crate::Host + ?Sized> Runner<'_, H> {
    /// Render and abort, prefixing registered enum faults with their stable code.
    pub(super) fn eval_panic(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [arg] = args else {
            return Err(RunnerError::internal(span, "panic runtime arity"));
        };
        let message = self.eval_operand(arg, span)?;
        // Prefix registered faults with their stable code without rewriting the variant display.
        let fault_code = match &message {
            Value::EnumVariant(def, _) => self
                .context
                .display_names
                .get(def)
                .and_then(|name| fault_code_for_display_name(name)),
            _ => None,
        };
        let message = self.prepare_tensor_escape(message, span)?;
        let message = message.display(self.interner, self.field_order(), span)?;
        let message = match fault_code {
            Some(code) => format!("{code} {message}"),
            None => message,
        };
        self.host.abort(&message);
    }
}
