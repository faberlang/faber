//! Route recoverable kernel faults to the handled block that owned the launch.
//!
//! MIR lowering supplies [`MirDeviceBlockOp`] markers, a handler block ID, and an error place in
//! the current function. The runner maintains a per-frame stack of `OpenBlock` entries and assigns
//! monotonically increasing launch-owner IDs across frames. These IDs are runtime tags, not MIR
//! block IDs; a delivered fault's owner selects the stack entry whose handler receives its text.
//!
//! Dispatch and queue completion live in `kernel_dispatch.rs` and the runner's call path in
//! `lib.rs`. This module flushes at synchronous delivery points, prefers an older carried fault,
//! and redirects the active MIR block without executing the handler itself. `FrameReturned` here
//! means control was redirected, not that a frame was popped. A caller-frame owner is retained as
//! `carried_fault` until routing reaches it; a closed owner is ignored.
//!
//! A fault without an owner tag becomes `RunnerError` with issue `E_DEVICE_KERNEL_FAULT`; an owner
//! tag no longer present on the stack is instead ignored. Fatal dispatcher failures and invalid
//! frame/marker state also stop execution. Routing restores the owner's saved eligibility depth,
//! because jumping to its handler bypasses ordinary scope-exit markers. This code mutates frame
//! stacks, error bindings, and the active block, and may complete device work through the
//! dispatcher. Queue ordering and dropping later faults belong to the dispatcher, not to this
//! routing layer.
//! Diagnostics are returned rather than rendered here; host effects already performed are retained.

use crate::Runner;
use crate::kernel_dispatch::DeviceFault;
use crate::{Host, OpenBlock, RunnerError, StatementOutcome, Value};
use radix_lexer::Span;
use radix_mir::{MirDeviceBlockOp, MirOperand, MirRuntimeCall};

/// Distinguish an unhandled recoverable kernel fault from ordinary interpreter invariant failures.
const ISSUE_DEVICE_KERNEL_FAULT: &str = "E_DEVICE_KERNEL_FAULT";

/// Build the run-ending diagnostic for a recoverable fault without a live handler.
/// The supplied delivery span locates the error; this does not print or consume the fault.
pub(crate) fn unhandled_fault_error(fault: &DeviceFault, span: Span) -> RunnerError {
    RunnerError::internal_with_issue(
        span,
        format!("kernel error with no handler: {}", fault.text),
        ISSUE_DEVICE_KERNEL_FAULT,
    )
}

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Apply a handled-block marker to the active frame and return its control-flow outcome.
    ///
    /// `Enter` requires the first argument to be the error destination place; handler IDs and
    /// place types must come from validated MIR for this frame. Empty-stack exits and deliveries
    /// are no-ops. A synchronous delivery flushes only when there is an open block. Entry records
    /// the local eligibility depth as well as the handler; it does not change permission itself.
    /// The `omnia` bit requests completion and fault delivery at a normal block exit.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` for a missing frame/error place, dispatcher failure, unhandled fault,
    /// or failed handler-binding store. State changes already made are not rolled back.
    ///
    /// # Panics
    ///
    /// Launch-owner allocation panics on `u64` overflow when overflow checks are enabled. The
    /// runner assumes its monotonically increasing owner counter never exhausts during a run.
    pub(crate) fn execute_device_block(
        &mut self,
        op: MirDeviceBlockOp,
        call: &MirRuntimeCall,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        match op {
            MirDeviceBlockOp::Enter { omnia, handler } => {
                let Some(MirOperand::Place(error_place)) = call.args.first() else {
                    return Err(RunnerError::internal(
                        span,
                        "device block enter without an error place",
                    ));
                };
                // Owner tags must not be reused when a block closes: queued launches can outlive
                // it, and delivery must not mistake their faults for a later block's faults.
                let id = self.next_block_id;
                self.next_block_id += 1;
                let block = OpenBlock {
                    id,
                    omnia,
                    handler,
                    error_place: error_place.clone(),
                    eligibility_depth: self.current_frame_mut(span)?.eligibility.depth(),
                };
                self.current_frame_mut(span)?.blocks.push(block);
                Ok(StatementOutcome::Continue)
            }
            MirDeviceBlockOp::Exit { error_edge } => self.exit_device_block(error_edge, span),
            MirDeviceBlockOp::Deliver { sync } => {
                if self.current_frame_mut(span)?.blocks.is_empty() {
                    return Ok(StatementOutcome::Continue);
                }
                if sync {
                    self.flush_dispatcher()?;
                }
                self.deliver_and_route(None, span)
            }
        }
    }

    /// Close the innermost block, preserving it during normal omnia delivery so it can catch its
    /// own fault. An error-edge exit closes first and discards faults from that block or newer IDs.
    /// A plain exit routes only a carried fault and does not complete queued device work.
    fn exit_device_block(
        &mut self,
        error_edge: bool,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        let Some(top) = self.current_frame_mut(span)?.blocks.last() else {
            return Ok(StatementOutcome::Continue);
        };
        let (id, omnia) = (top.id, top.omnia);
        if error_edge {
            // The handler is running: the block is closed. Complete its
            // launches and discard what they report; an error owned by an
            // outer block still unwinds to that block.
            self.current_frame_mut(span)?.blocks.pop();
            if omnia {
                self.flush_dispatcher()?;
                return self.deliver_and_route(Some(id), span);
            }
            return self.route_carried(Some(id), span);
        }
        if omnia {
            // Block end, `rumpe`, `perge` or `redde`: deliver while the block
            // is still open so its own error reaches its own handler.
            self.flush_dispatcher()?;
            let outcome = self.deliver_and_route(None, span)?;
            if matches!(outcome, StatementOutcome::Continue) {
                self.current_frame_mut(span)?.blocks.pop();
            }
            return Ok(outcome);
        }
        self.current_frame_mut(span)?.blocks.pop();
        self.route_carried(None, span)
    }

    /// Take only the previously carried fault; do not poll or flush the dispatcher.
    /// `discard_from` has the same closed-owner cutoff as `route_fault`.
    fn route_carried(
        &mut self,
        discard_from: Option<u64>,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        match self.carried_fault.take() {
            Some(fault) => self.route_fault(fault, discard_from, span),
            None => Ok(StatementOutcome::Continue),
        }
    }

    /// Prefer a carried fault over polling a newly delivered one, preserving delivery order.
    /// Polling does not itself flush; the caller chooses whether device completion is required.
    fn deliver_and_route(
        &mut self,
        discard_from: Option<u64>,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        let fault = match self.carried_fault.take() {
            Some(fault) => Some(fault),
            None => self.take_dispatcher_fault(span)?,
        };
        match fault {
            Some(fault) => self.route_fault(fault, discard_from, span),
            None => Ok(StatementOutcome::Continue),
        }
    }

    /// Hand a delivered error to its owner block's handler.
    ///
    /// `discard_from`: an error whose owner id is at least this one belongs to
    /// a block that just closed through its error edge, and is dropped. `None` disables that cutoff.
    /// A current-frame owner truncates inner blocks, stores the fault text, and redirects to its
    /// handler. A caller-frame owner is carried; an owner absent from every frame is ignored.
    /// An absent owner tag is an unhandled error even when a discard cutoff was supplied.
    fn route_fault(
        &mut self,
        fault: DeviceFault,
        discard_from: Option<u64>,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        let Some(owner) = fault.owner else {
            return Err(unhandled_fault_error(&fault, span));
        };
        if discard_from.is_some_and(|from| owner >= from) {
            return Ok(StatementOutcome::Continue);
        }
        let frame = self.current_frame_mut(span)?;
        if let Some(index) = frame.blocks.iter().position(|block| block.id == owner) {
            frame.blocks.truncate(index + 1);
            // The handler edge skips nested lexical exits. Restore only local eligibility;
            // inherited permission still belongs to this frame's synchronous call context.
            frame
                .eligibility
                .restore(frame.blocks[index].eligibility_depth);
            let (handler, error_place) = {
                let block = &frame.blocks[index];
                (block.handler, block.error_place.clone())
            };
            self.write_place(&error_place, Value::Str(fault.text.into()), span)?;
            self.set_active_block(handler, span);
            return Ok(StatementOutcome::FrameReturned);
        }
        let in_caller = self
            .frames
            .iter()
            .any(|frame| frame.blocks.iter().any(|block| block.id == owner));
        if in_caller {
            // Do not use a caller's block-local handler ID in the current function. Retain the
            // owner tag until a delivery point can find that caller's frame at the top.
            self.carried_fault = Some(fault);
        }
        // Otherwise the owner already closed: its launches were discarded.
        Ok(StatementOutcome::Continue)
    }

    /// Poll faults surfaced by a host read before the caller commits the statement's result.
    ///
    /// `make_host_current` may have queued a recoverable fault while evaluating an operand. This
    /// polls only the dispatcher, not `carried_fault`, and does no device work itself. Returns
    /// `FrameReturned` when a current-frame handler takes over; `Continue` includes no fault,
    /// a closed owner, or a caller-frame owner retained for later delivery. Without a dispatcher
    /// this is a no-op. Assignment/runtime-call execution in `lib.rs` checks this outcome before
    /// storing the read result.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` for an ownerless fault, dispatcher borrow/poll failure, or failed
    /// handler-binding store. Fatal read failures already propagate from operand evaluation.
    #[inline]
    pub(crate) fn deliver_at_host_read(
        &mut self,
        span: Span,
    ) -> Result<StatementOutcome, RunnerError> {
        if self.kernel_dispatcher.is_none() {
            return Ok(StatementOutcome::Continue);
        }
        match self.take_dispatcher_fault(span)? {
            Some(fault) => self.route_fault(fault, None, span),
            None => Ok(StatementOutcome::Continue),
        }
    }

    /// Tag a launch with the current frame's innermost handled block.
    /// `None` means no frame or no open block; caller-frame blocks are not searched.
    pub(crate) fn launch_owner(&self) -> Option<u64> {
        self.frames.last()?.blocks.last().map(|block| block.id)
    }

    /// Whether the current frame's innermost block queues errors instead of waiting at the call.
    /// Returns `false` when there is no frame or no open block.
    pub(crate) fn top_block_is_omnia(&self) -> bool {
        self.frames
            .last()
            .and_then(|frame| frame.blocks.last())
            .is_some_and(|block| block.omnia)
    }

    /// Poll the first already-surfaced recoverable fault without flushing or inspecting frames.
    /// `Ok(None)` means no dispatcher or no pending fault, not that all launches completed.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` if the dispatcher is already borrowed or its polling operation fails.
    pub(crate) fn take_dispatcher_fault(
        &mut self,
        span: Span,
    ) -> Result<Option<DeviceFault>, RunnerError> {
        let Some(dispatcher) = self.kernel_dispatcher.as_ref() else {
            return Ok(None);
        };
        dispatcher
            .try_borrow_mut()
            .map_err(|_| {
                RunnerError::internal(span, "kernel dispatcher is busy during a fault delivery")
            })?
            .deliver_faults()
    }

    /// Borrow the active frame for a marker or fault transition without creating a frame.
    ///
    /// # Errors
    ///
    /// Returns an internal error at `span` when execution has no active frame.
    pub(super) fn current_frame_mut(
        &mut self,
        span: Span,
    ) -> Result<&mut crate::Frame, RunnerError> {
        self.frames
            .last_mut()
            .ok_or_else(|| RunnerError::internal(span, "no active frame"))
    }
}
