//! Lazy generator resumption and conversation-backed cursors for MIR execution.
//!
//! `runtime.rs` constructs a cursor from a generator frame or a conversation. A generator frame
//! stays outside the runner stack between pulls: resumption runs nested calls to completion and
//! parks the generator just after its next yield. Its slots and instruction position are its
//! suspended state. Dropping the last cursor handle abandons that state without running it again.
//! Conversation cursors delegate inbound content and terminal handling to `sermo.rs` instead.
//!
//! A stepped walk probes length to pull at most one unread item, then indexes that current item;
//! it is not random access. Eager collection pulls the remaining source without replaying the
//! stepped cache. Language-level alternate exits are saved for the consumer's one-shot settlement
//! in `Runner::invoke_call`; runtime errors retire a generator and propagate as `RunnerError`.
//! Resumption executes MIR against this runner's program, validation context, limits, and host,
//! so it can perform any effects of that program. This module does not itself open files or
//! launch processes. Runtime failures are returned to the interpreter, not rendered here.
//! Frame-stack execution and parking live in `lib.rs`; in particular, parking preserves the
//! generator's eligibility scopes rather than inheriting permission from a later resumer.

use super::{Frame, Host, Runner, RunnerError, Value};
use crate::sermo::SermoValue;
use radix_hir::DefId;
use radix_lexer::Span;
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

/// Shared, single-threaded handle to a lazy generator or conversation content source.
///
/// Cloning shares consumption state rather than creating another traversal. Equality tests that
/// shared identity, not yielded values. A generator's parked frame must be resumed only in a
/// runner with the same program, type table, and validation metadata; the handle does not carry
/// those tables. Dropping the last handle releases the frame and its slots without further pulls.
/// All mutation is internal through `RefCell`; this is not a thread-transfer handle.
///
/// # Panics
///
/// Internal state borrows panic on conflicting re-entry. Pulling normally releases the borrow
/// before execution, so a recursive pull sees no parked generator rather than borrowing its frame
/// twice. A conversation's own borrow and terminal rules are owned by `sermo.rs`.
#[derive(Clone)]
pub struct GeneratorCursor(Rc<RefCell<CursorState>>);

/// Source state plus the one-item cache used only by stepped length/index access.
///
/// Constructors select either `frame` or `sermo`. Exhaustion clears a generator frame, while a
/// conversation retains its handle and relies on the conversation terminal state for exhaustion.
/// `read <= pulled`; probing length does not advance while `pulled > read`.
struct CursorState {
    /// Parked generator frame; temporarily `None` while running, permanently `None` after a
    /// return, alternate exit, or runtime failure. Also `None` for conversation cursors.
    frame: Option<Frame>,
    /// Conversation this cursor reads content frames from instead of a
    /// generator (`tuus.cursor()`), with the `scrinium` shape to wrap them in.
    sermo: Option<SermoSource>,
    /// Most recent stepped item, cloned by index reads; `None` before any successful step.
    /// Direct pulls and eager collection do not update or clear this cache.
    current: Option<Value>,
    /// Successful stepped pulls so far (the walk's reported length), not all source pulls.
    pulled: usize,
    /// Stepped count acknowledged by an index read; equal to `pulled` once the cache is read.
    read: usize,
    /// Alternate-exit payload saved by `cursor_pull`; `None` before a raise or after settlement.
    raised: Option<Value>,
}

/// Conversation input and the schema used to wrap each content item as a frame value.
struct SermoSource {
    /// Shared inbound queue and producer state, consumed through `sermo_frame_next`.
    sermo: Rc<RefCell<SermoValue>>,
    /// Frame struct definition in the consuming runner's validation context.
    frame: DefId,
}

/// Outcome of running a generator to its next suspension or terminal exit.
///
/// Runtime interpreter failures use `Result::Err`, not `Raise`; the latter is a program value.
pub(crate) enum GeneratorStep {
    /// The generator parked at a `cede` with this item.
    Yield(Value),
    /// The generator returned; its own return value is not an item.
    Return,
    /// The generator raised through its `⇥` channel with this error value.
    Raise(Value),
}

impl GeneratorCursor {
    /// Park an unstarted generator frame with an empty stepped cache and no terminal error.
    ///
    /// The caller must mark the frame as a generator and initialize its parameters before passing
    /// ownership here. Construction does not execute the frame or reset its eligibility state;
    /// `runtime.rs` and `sermo.rs` clear inherited permission when creating generator frames.
    pub(crate) fn new(frame: Frame) -> Self {
        Self(Rc::new(RefCell::new(CursorState {
            frame: Some(frame),
            sermo: None,
            current: None,
            pulled: 0,
            read: 0,
            raised: None,
        })))
    }

    /// Create a lazy view over the conversation's inbound content frames.
    ///
    /// `frame` names the wrapping struct schema in the runner's context. Clones of this cursor
    /// and other views over `sermo` consume the same inbound stream; construction pulls nothing.
    pub(crate) fn sermo(sermo: Rc<RefCell<SermoValue>>, frame: DefId) -> Self {
        Self(Rc::new(RefCell::new(CursorState {
            frame: None,
            sermo: Some(SermoSource { sermo, frame }),
            current: None,
            pulled: 0,
            read: 0,
            raised: None,
        })))
    }

    /// Whether a generator frame is currently parked and can be resumed.
    ///
    /// Conversation cursors return `false` even while their inbound stream remains live. A frame
    /// temporarily removed for execution is also not reported as live.
    pub(crate) fn is_live(&self) -> bool {
        self.0.borrow().frame.is_some()
    }

    /// Take the alternate-exit payload saved when a pull ended the generator with `Raise`.
    ///
    /// Returns `None` before any raise and after the first take. Stepped-walk settlement calls
    /// this through `Runner::invoke_call`; interpreter errors use the ordinary error result.
    #[allow(dead_code)]
    pub(crate) fn take_raised(&self) -> Option<Value> {
        self.0.borrow_mut().raised.take()
    }

    /// Clone the current stepped item and acknowledge it as read.
    ///
    /// `index` is zero-based and must be exactly one less than the successful stepped-pull count.
    /// Repeated reads of that same item are allowed; reads never resume the source. Cloning a
    /// cached container can share its interior, so this is not a deep snapshot of the item.
    ///
    /// # Errors
    /// Returns an internal error for any index other than the most recent step, or for a missing
    /// cache. The acknowledgement is updated before checking whether the cache is populated.
    ///
    /// # Panics
    /// With overflow checks enabled, `usize::MAX` overflows the `index + 1` check. Callers must
    /// provide a representable stepped index, not an arbitrary sentinel.
    pub(crate) fn index(&self, index: usize, span: Span) -> Result<Value, RunnerError> {
        let mut state = self.0.borrow_mut();
        if index + 1 != state.pulled {
            return Err(RunnerError::internal(
                span,
                "stepped cursor index is not the current item",
            ));
        }
        state.read = state.pulled;
        state
            .current
            .clone()
            .ok_or_else(|| RunnerError::internal(span, "stepped cursor has no current item"))
    }
}

impl fmt::Debug for GeneratorCursor {
    /// Inspect parked-frame presence and stepped progress without resuming either source.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.0.borrow();
        formatter
            .debug_struct("GeneratorCursor")
            .field("suspended", &state.frame.is_some())
            .field("pulled", &state.pulled)
            .finish()
    }
}

impl PartialEq for GeneratorCursor {
    /// Identity: two handles are equal only when they share one cursor state, for either source.
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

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
            cursor.0.borrow_mut().frame = Some(frame);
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
