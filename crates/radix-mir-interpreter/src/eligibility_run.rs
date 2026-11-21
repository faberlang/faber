//! Interpreter execution methods over the `eligibility` carriers (see `radix_mir_values::eligibility`).

use crate::{Host, Runner, RunnerError, StatementOutcome};
use radix_lexer::Span;
use radix_mir::MirEligibilityScopeOp;

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Read only the active frame's effective permission; `false` when the stack is empty.
    /// Caller frames influence this only through the inherited bit captured at frame creation.
    pub(crate) fn eligibility_active(&self) -> bool {
        self.frames
            .last()
            .is_some_and(|frame| frame.eligibility.active())
    }

    /// Apply one MIR scope marker without changing the active block or dispatching work.
    ///
    /// An exit consumes only a local entry, even if inherited permission remains active. Success
    /// returns `Continue`; the interpreter remains responsible for subsequent statements.
    ///
    /// # Errors
    ///
    /// Returns an internal error at `span` for no active frame or an exit at local depth zero.
    /// A rejected exit leaves the depth unchanged.
    ///
    /// # Panics
    ///
    /// Entering at `usize::MAX` depth panics when overflow checks are enabled; entry depth is not
    /// checked here. Producers must keep nesting representable.
    pub(crate) fn execute_eligibility_scope(
        &mut self,
        op: MirEligibilityScopeOp,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        let permission = &mut self.current_frame_mut(span)?.eligibility;
        match op {
            MirEligibilityScopeOp::Enter => permission.depth += 1,
            MirEligibilityScopeOp::Exit => {
                permission.depth = permission.depth.checked_sub(1).ok_or_else(|| {
                    RunnerError::internal(span, "eligibility scope exit without entry")
                })?;
            }
        }
        Ok(StatementOutcome::Continue)
    }
}
