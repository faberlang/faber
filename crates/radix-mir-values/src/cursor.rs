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

use crate::sermo::SermoValue;
use crate::{RunnerError, Value};
use radix_hir::DefId;
use radix_lexer::Span;
use std::any::Any;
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
pub struct GeneratorCursor(pub Rc<RefCell<CursorState>>);

/// Source state plus the one-item cache used only by stepped length/index access.
///
/// Constructors select either `frame` or `sermo`. Exhaustion clears a generator frame, while a
/// conversation retains its handle and relies on the conversation terminal state for exhaustion.
/// `read <= pulled`; probing length does not advance while `pulled > read`.
pub struct CursorState {
    /// Parked generator frame; temporarily `None` while running, permanently `None` after a
    /// return, alternate exit, or runtime failure. Also `None` for conversation cursors.
    pub frame: Option<Box<dyn Any>>,
    /// Conversation this cursor reads content frames from instead of a
    /// generator (`tuus.cursor()`), with the `scrinium` shape to wrap them in.
    pub sermo: Option<SermoSource>,
    /// Most recent stepped item, cloned by index reads; `None` before any successful step.
    /// Direct pulls and eager collection do not update or clear this cache.
    pub current: Option<Value>,
    /// Successful stepped pulls so far (the walk's reported length), not all source pulls.
    pub pulled: usize,
    /// Stepped count acknowledged by an index read; equal to `pulled` once the cache is read.
    pub read: usize,
    /// Alternate-exit payload saved by `cursor_pull`; `None` before a raise or after settlement.
    pub raised: Option<Value>,
}

/// Conversation input and the schema used to wrap each content item as a frame value.
pub struct SermoSource {
    /// Shared inbound queue and producer state, consumed through `sermo_frame_next`.
    pub sermo: Rc<RefCell<SermoValue>>,
    /// Frame struct definition in the consuming runner's validation context.
    pub frame: DefId,
}

/// Outcome of running a generator to its next suspension or terminal exit.
///
/// Runtime interpreter failures use `Result::Err`, not `Raise`; the latter is a program value.
pub enum GeneratorStep {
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
    pub fn new(frame: Box<dyn Any>) -> Self {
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
    pub fn sermo(sermo: Rc<RefCell<SermoValue>>, frame: DefId) -> Self {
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
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.0.borrow().frame.is_some()
    }

    /// Take the alternate-exit payload saved when a pull ended the generator with `Raise`.
    ///
    /// Returns `None` before any raise and after the first take. Stepped-walk settlement calls
    /// this through `Runner::invoke_call`; interpreter errors use the ordinary error result.
    #[allow(dead_code)]
    pub fn take_raised(&self) -> Option<Value> {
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
    pub fn index(&self, index: usize, span: Span) -> Result<Value, RunnerError> {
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
