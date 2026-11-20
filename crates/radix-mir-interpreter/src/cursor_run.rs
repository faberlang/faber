//! Interpreter execution methods over the `cursor` carriers (see `radix_mir_values::cursor`).

use super::{Frame, Host, Runner, RunnerError, Value};
use crate::cursor::{GeneratorCursor, GeneratorStep};
use radix_lexer::Span;
use std::rc::Rc;

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Probe a stepped walk, pulling only if its previous item has been read.
    ///
    /// Returns the cumulative successful stepped-pull count, including an unread cached item.
    /// Exhaustion or an alternate exit leaves the count unchanged, so a sequential loop's next
    /// `index < length` check fails. An alternate-exit payload remains for `take_raised`.
    ///
    /// # Errors
    /// Propagates interpreter or conversation errors from the pull. Resumption can execute host
    /// effects; repeated probes of an unread item perform no further source work.
    ///
    /// # Panics
    ///
    /// The successful-pull counter is not checked for overflow; walks must have representable
    /// stepped lengths. Conflicting cursor borrows panic as described on `GeneratorCursor`.
    pub(crate) fn cursor_step_length(
        &mut self,
        cursor: &GeneratorCursor,
        span: Span,
    ) -> Result<usize, RunnerError> {
        let pending = {
            let state = cursor.0.borrow();
            state.pulled > state.read
        };
        if !pending && let Some(item) = self.cursor_pull(cursor, span)? {
            let mut state = cursor.0.borrow_mut();
            state.current = Some(item);
            state.pulled += 1;
        }
        Ok(cursor.0.borrow().pulled)
    }

    /// Collect subsequent source items until exhaustion or an alternate exit.
    ///
    /// Returns an empty vector for an exhausted source. A previously stepped item is not replayed,
    /// even when unread, and collection does not update the stepped counters. A generator's
    /// alternate-exit value is saved on the cursor, not returned as `Err` or appended as an item.
    ///
    /// # Errors
    /// Propagates runtime or conversation failures and discards the partial vector. Pulling may
    /// execute arbitrary program effects and is not bounded by a collection-specific item limit.
    pub(crate) fn cursor_collect(
        &mut self,
        cursor: &GeneratorCursor,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let mut items = Vec::new();
        while let Some(item) = self.cursor_pull(cursor, span)? {
            items.push(item);
        }
        Ok(items)
    }

    /// Pull directly from the source, bypassing the stepped cache and its counters.
    ///
    /// `Some` contains one yield or wrapped conversation content frame. `None` means a generator
    /// returned/raised or a conversation ended. A generator raise is saved for one-shot settlement;
    /// runtime failures retire the generator and propagate through `Err`. Conversation terminals
    /// are interpreted by `sermo_frame_next`, not copied into the cursor's `raised` slot.
    fn cursor_pull(
        &mut self,
        cursor: &GeneratorCursor,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        // Release the cursor borrow before driving a conversation, whose producer can re-enter
        // the runner. Only the shared conversation handle and frame schema cross that call.
        let source = cursor
            .0
            .borrow()
            .sermo
            .as_ref()
            .map(|source| (Rc::clone(&source.sermo), source.frame));
        if let Some((sermo, frame)) = source {
            return self.sermo_frame_next(frame, &sermo, span);
        }
        match self.generator_resume(cursor, span)? {
            GeneratorStep::Yield(item) => Ok(Some(item)),
            GeneratorStep::Return => Ok(None),
            GeneratorStep::Raise(error) => {
                cursor.0.borrow_mut().raised = Some(error);
                Ok(None)
            }
        }
    }

    /// Resume a parked generator until its next yield, return, or alternate exit.
    ///
    /// The caller must have no pending runtime error, alternate-exit payload, or yielded item in
    /// the runner's channels; this operation does not save and restore those channels. Only the
    /// generator's frame may remain above the saved runner depth at suspension; nested calls must
    /// finish before yielding. A yielded frame is parked with its slots intact. Normal
    /// returns discard the function's return value; alternate exits return `GeneratorStep::Raise`
    /// directly rather than saving `raised` (that is `cursor_pull`'s responsibility).
    /// A cursor without a parked generator, including a conversation cursor, returns `Return`.
    ///
    /// # Errors
    /// On interpreter failure, unwinds frames above the saved depth and leaves no resumable frame.
    /// Missing frame/yield state at suspension is an internal error. Uses the runner's existing
    /// execution limits, host, statistics, and return/yield channels.
    pub(crate) fn generator_resume(
        &mut self,
        cursor: &GeneratorCursor,
        span: Span,
    ) -> Result<GeneratorStep, RunnerError> {
        // Do not keep a RefCell borrow across interpreter execution or leave the running frame
        // available for another pull through a cloned cursor handle.
        let Some(frame) = cursor.0.borrow_mut().frame.take() else {
            return Ok(GeneratorStep::Return);
        };
        let depth = self.frames.len();
        let frame = *frame
            .downcast::<Frame>()
            .map_err(|_| RunnerError::internal(span, "generator cursor holds a foreign frame"))?;
        self.resume_frame(frame);
        self.run_until_depth(depth);
        if let Some(error) = self.errors.pop() {
            while self.frames.len() > depth {
                self.pop_frame();
            }
            return Err(error);
        }
        if self.frames.len() > depth {
            // The run loop already advanced the instruction position past the yield. Parking
            // must preserve the slots and scope state, unlike normal frame teardown.
            let frame = self
                .park_frame()
                .ok_or_else(|| RunnerError::internal(span, "suspended generator frame missing"))?;
            let item = self
                .yielded
                .take()
                .ok_or_else(|| RunnerError::internal(span, "suspended generator has no yield"))?;
            cursor.0.borrow_mut().frame = Some(Box::new(frame));
            return Ok(GeneratorStep::Yield(item));
        }
        // The generator's own return value is not an item.
        self.return_value = None;
        Ok(match self.return_error.take() {
            Some(error) => GeneratorStep::Raise(error),
            None => GeneratorStep::Return,
        })
    }
}

#[cfg(test)]
#[path = "cursor_test.rs"]
mod tests;
