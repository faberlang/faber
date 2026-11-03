//! Frame-local permission to consider ordinary calls for device dispatch.
//!
//! MIR eligibility-scope markers update a nesting count on the active frame. `lib.rs` snapshots
//! the caller's effective permission when constructing a synchronous callee; async and generator
//! frames start without inheritance. Closures carry no permission: invocation uses the active
//! caller. A parked generator retains its own scopes, not those of whoever resumes it.
//!
//! Permission is the inherited bit OR a nonzero local depth, not proof of device lowerability or
//! a request to launch work. `Runner::dispatches_kernel` separately checks dispatch policy and the
//! dispatcher's guarded claim over evaluated arguments. Explicit compute-stage calls use their
//! own route. This module does not inspect types, call the dispatcher, or perform host I/O.
//!
//! Markers must balance within a frame, except when frame teardown or handled-fault routing skips
//! exits. `device_block.rs` saves and restores the local depth for that routing. An unmatched exit
//! or missing active frame returns `RunnerError`; restoration trusts a saved depth without checking
//! it. Errors are returned to the interpreter, not rendered here.

use crate::{Host, Runner, RunnerError, StatementOutcome};
use radix_lexer::Span;
use radix_mir::MirEligibilityScopeOp;

/// Effective permission inherited at frame creation plus scopes entered by this frame.
///
/// `Default` denies permission with no open scopes. Returning or dropping the frame discards its
/// state; changing a callee's local depth never changes its caller's permission.
#[derive(Default)]
pub(crate) struct EligibilityPermission {
    /// Snapshot of the synchronous caller's permission; local exits cannot revoke this bit.
    inherited: bool,
    /// Unclosed local entries, excluding any scopes represented by `inherited`.
    depth: usize,
}

impl EligibilityPermission {
    /// Start with the caller-selected inherited bit and no local entries.
    ///
    /// Frame construction, not this constructor, decides whether inheritance is permitted.
    pub(crate) fn new(inherited: bool) -> Self {
        Self {
            inherited,
            depth: 0,
        }
    }

    /// Whether either inheritance or an open local scope permits a dispatch claim probe.
    /// This does not establish that any particular call can run on a device.
    pub(crate) fn active(&self) -> bool {
        self.inherited || self.depth > 0
    }

    /// Local scope depth to save at handled-block entry; zero does not imply inactive permission.
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    /// Restore a depth saved from this frame before control skips nested scope exits.
    ///
    /// Leaves inheritance unchanged. The caller must supply the appropriate snapshot: arbitrary
    /// depths are accepted without checking nesting or whether they exceed the current depth.
    pub(crate) fn restore(&mut self, depth: usize) {
        self.depth = depth;
    }
}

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
