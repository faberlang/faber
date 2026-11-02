//! Permission follows active frames, never closure values or process state.

use crate::{Host, Runner, RunnerError, StatementOutcome};
use radix_lexer::Span;
use radix_mir::MirEligibilityScopeOp;

#[derive(Default)]
pub(crate) struct EligibilityPermission {
    inherited: bool,
    depth: usize,
}

impl EligibilityPermission {
    pub(crate) fn new(inherited: bool) -> Self {
        Self {
            inherited,
            depth: 0,
        }
    }

    pub(crate) fn active(&self) -> bool {
        self.inherited || self.depth > 0
    }

    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    pub(crate) fn restore(&mut self, depth: usize) {
        self.depth = depth;
    }
}

impl<H: Host + ?Sized> Runner<'_, H> {
    pub(crate) fn eligibility_active(&self) -> bool {
        self.frames
            .last()
            .is_some_and(|frame| frame.eligibility.active())
    }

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
