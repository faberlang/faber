//! Conversation routing, inbound delivery and shared-handle lifetime for the MIR interpreter.
//!
//! `runtime.rs` decodes conversation intrinsics and calls these operations; `cursor.rs` adapts
//! inbound delivery to generator cursors. Route definitions, handler IDs, frame-field metadata and
//! types come from the runner's validated program/context and matching interner. This module owns
//! the shared conversation state, not route-specific host implementations or general generator
//! scheduling.
//!
//! Answering order is fixed: a static `ad_routes` handler, built-in `runtime:echo`, then
//! `Host::sermo_route`. An unanswered route becomes an error terminal, not a successful empty
//! stream. Zero-parameter static handlers start at open; opener-taking static handlers start at
//! opener setup; other routes start when consumption or inbound finish requests an answer. Plain
//! handlers run to completion and queue at most one non-unit reply. Cursor handlers park a frame
//! and resume on demand. Opener dispatch and static replies/yields use deep copies; host-returned
//! values are queued as given.
//!
//! One router slot is held from open until producer completion without a live task, inbound
//! terminal observation, explicit close or last-reference drop. Release is idempotent and drops the
//! task/opener but can leave queued replies readable. Inbound finish/close discard unread frames
//! and cancel live cursor handlers; views share all state, so closing one closes the conversation
//! for every alias.
//!
//! Opener extraction failures and handler alternate exits become error terminals. Whole-stream
//! materialization turns error/cancel into conversion failures, except unrouted errors become
//! unsupported-operation failures. Other internal execution errors propagate as `RunnerError`
//! without being hidden in a terminal. Starting a route flushes deferred device work and may
//! execute arbitrary handler/host effects. Database resource replies can retain one-shot cleanup,
//! invoked through `faber_leaf::db` rather than `Host` on close or final drop; drop discards errors
//! returned by cleanup. This module constructs diagnostics but does not render them.

use super::{MapKey, Value};
use crate::cursor::GeneratorCursor;
use radix_mir_core::MirFunctionId;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

/// Builtin route answered in-process (tier 2).
pub const ECHO_ROUTE: &str = "runtime:echo";

/// Single-threaded router-slot accounting shared by one runner and its retained conversations.
///
/// A conversation takes a slot at open and releases it exactly once. These counters measure active
/// routing ownership, not allocated handles: a completed conversation can retain readable replies
/// after its slot has been returned. Default starts all counts at zero.
#[derive(Debug, Default, PartialEq)]
pub struct ConversationSlots {
    /// Total opens, independent of subsequent release or handle cloning.
    pub opened: Cell<u64>,
    /// Outstanding slots, decremented only by the idempotent conversation release path.
    pub live: Cell<usize>,
    /// High-water mark of outstanding slots over this counter set's lifetime.
    pub peak: Cell<usize>,
}

impl ConversationSlots {
    /// Account for a new conversation, updating the high-water mark after incrementing live count.
    /// Counts use ordinary addition, not saturation; overflow panics when checks are enabled.
    pub fn take(&self) {
        self.opened.set(self.opened.get() + 1);
        self.live.set(self.live.get() + 1);
        self.peak.set(self.peak.get().max(self.live.get()));
    }

    /// Return one slot, saturating defensively; the caller must still enforce one release per open.
    pub fn give_back(&self) {
        self.live.set(self.live.get().saturating_sub(1));
    }

    /// Copy the current counts without resetting them or inspecting conversation handles. This is a
    /// snapshot of shared accounting; later releases do not update the returned value.
    #[must_use]
    pub fn ledger(&self) -> ConversationLedger {
        ConversationLedger {
            opened: self.opened.get(),
            live_peak: self.peak.get(),
            live: self.live.get(),
        }
    }
}

/// Conversation counts at one snapshot of a runner's shared accounting. Counts are cumulative
/// across that counter set's lifetime, not across the process. Copying a ledger does not keep a
/// conversation or router slot alive. The default ledger contains three zero counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConversationLedger {
    /// Number of conversations opened, not the number of view handles created.
    pub opened: u64,
    /// Largest number of simultaneously outstanding router slots.
    pub live_peak: usize,
    /// Slots still outstanding at snapshot time; zero need not mean all handles were dropped.
    pub live: usize,
}

/// Direction selected by a handle onto shared conversation state. Selecting a view does not create
/// a separate queue or extend routing ownership with another slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SermoView {
    /// The `sermo` itself: whole-stream materialization, with finish using the inbound path.
    Whole,
    /// `s.meus<T>()`: the outbound direction.
    Outbound,
    /// `s.tuus<T>()`: the inbound direction.
    Inbound,
}

/// Answering tier selected once when routing starts; static handlers shadow built-ins and hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SermoTier {
    /// A handler resolved from the validated context's static route table.
    Static,
    /// An in-process runner route, currently `runtime:echo`.
    Builtin,
    /// A host that returned either content or an error rather than declining the route.
    Host,
    /// No tier answered; the conversation carries a fail-closed terminal.
    Unrouted,
}

/// End of inbound production or explicit direction completion. A terminal carries no content item;
/// error data is interpreted on materialization or close.
#[derive(Debug, Clone, PartialEq)]
pub enum SermoTerminal {
    /// Normal completion, including a handler returning unit without content.
    Done,
    /// Handler/host failure payload; may be text, a structured fault map or another runner value.
    Error(Value),
    /// Consumer cancellation of a live or not-yet-started conversation, not successful exhaustion.
    Cancel,
}

/// One view handle onto a shared conversation (`Value::Conversation`). Cloning or `with_view` retains the
/// same state rather than duplicating replies or resource cleanup. A view does not enforce access
/// permissions: receive and close operate on shared state regardless of the selected direction.
/// Treat public lifecycle state as observational, not editable.
///
/// # Panics
///
/// Runner operations borrow the handle and conversation through `RefCell`; callers must not retain
/// conflicting borrows across those operations. Derived equality compares conversation state, not
/// just handle identity, and can also encounter conflicting borrows.
#[derive(Debug, Clone, PartialEq)]
pub struct SermoValue {
    /// Selected direction; inbound/outbound finish uses it to choose the direction to complete.
    pub view: SermoView,
    /// Shared queue, terminal and lifetime record; the last strong reference runs drop cleanup.
    pub conversation: Rc<RefCell<Conversation>>,
}

/// Resource identity retained separately from router-slot lifetime, with one-shot close/drop work.
/// A completed producer may release its router slot while this lease remains attached.
pub struct ResourceLease {
    /// Expected typed resource family, matched exactly during identifier recovery.
    pub kind: &'static str,
    /// Integer from the first reply item, interpreted as a database resource handle.
    pub id: i64,
    /// Optional one-shot callback; `None` means there is no live cleanup authority. Explicit close
    /// reports its error, while final drop ignores it.
    pub cleanup: Option<Box<dyn FnOnce() -> Result<(), String> + 'static>>,
}

impl std::fmt::Debug for ResourceLease {
    /// Show resource identity without attempting to print the opaque one-shot callback.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResourceLease")
            .field("kind", &self.kind)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl PartialEq for ResourceLease {
    /// Compare identity and callback presence, never the identity or behavior of callback code.
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.id == other.id
            && self.cleanup.is_some() == other.cleanup.is_some()
    }
}

impl SermoValue {
    /// Create a handle with `view`, retaining the same conversation and all its lifecycle state. No
    /// queue is copied, no handler starts, and no new router slot is taken. Closing or consuming
    /// through either handle remains visible through the other; this can also view a closed record.
    #[must_use]
    pub fn with_view(&self, view: SermoView) -> Self {
        Self {
            view,
            conversation: Rc::clone(&self.conversation),
        }
    }
}

/// Shared routing and lifecycle record, created by the runner rather than by callers.
///
/// Producer completion and consumer terminal observation are separate: a released record can still
/// have unread queued items and no observed inbound terminal. `released` does not mean `closed`.
/// Public fields expose state for inspection; mutating them can violate slot/terminal invariants. A
/// database lease can outlive routing release and is cleaned by explicit close or final drop.
///
/// The normal lifecycle keeps these distinctions:
///
/// - Before routing, `tier` is `None` and the opener is retained with one outstanding slot.
/// - Plain/built-in/host completion can release the slot while replies and a terminal await reads.
/// - A cursor producer keeps its slot while its task is parked between pulls.
/// - Observing a terminal or finishing inbound records `incoming_terminal` and discards the queue.
/// - Explicit close additionally sets `closed` and detaches resource cleanup; release alone does
///   neither. `tier`, not `closed` or `released`, is the startup latch used by `sermo_start`.
///
/// Final drop can call database cleanup synchronously. Errors returned by cleanup are discarded;
/// panics are not caught. Equality and debug formatting inspect state, not lifecycle transitions.
#[derive(Debug, PartialEq)]
pub struct Conversation {
    /// Runner-local sequential identifier assigned at open; not a persistent or global frame ID.
    pub id: u64,
    /// Exact routing string used for static, built-in and host dispatch.
    pub route: String,
    /// Pending opener; initially nil and replaced with nil when routing ownership is released.
    pub opener: Value,
    /// Static handler resolved at open; `None` means built-in/host routing is still possible.
    pub handler: Option<MirFunctionId>,
    /// Answering tier; `None` until the conversation starts.
    pub tier: Option<SermoTier>,
    /// Content items produced and not yet received.
    pub queue: VecDeque<Value>,
    /// Known producer terminal pending delivery after the queue drains; `None` can mean not yet
    /// produced or already transferred into `incoming_terminal`.
    pub producer_terminal: Option<SermoTerminal>,
    /// Parked cursor-handler task, dropped at release; `None` also covers noncursor/completed
    /// routes.
    pub task: Option<GeneratorCursor>,
    /// Observed inbound terminal; `None` until delivery, finish or close records one. Once present,
    /// normal inbound reads return no more content.
    pub incoming_terminal: Option<SermoTerminal>,
    /// Whether the outbound direction was closed with `meus.fini()`.
    pub meus_closed: bool,
    /// Outbound content items queued via `meus.sink(...)` / `out ⇇ ...`.
    /// Builtin `runtime:echo` drains these in FIFO order after the opener item.
    pub outgoing: VecDeque<Value>,
    /// Router slots of the owning runner; this conversation holds one until it is released.
    pub slots: Rc<ConversationSlots>,
    /// Whether routing ownership was returned; may be true while queued items remain readable.
    pub released: bool,
    /// Whether explicit close ran on this shared conversation, regardless of which view invoked it.
    /// This flag is not checked by lazy route startup; it is distinct from the selected `tier`.
    pub closed: bool,
    /// Shared close/resource-error mailbox; `None` means no unconsumed error message. Taking either
    /// error clears it, and every close call clears the previous message first.
    pub close_error: Option<String>,
    /// Retained database cleanup authority; `None` for other routes or after explicit close takes
    /// it.
    pub resource_lease: Option<ResourceLease>,
}

impl Conversation {
    /// Record inbound completion, discard unread items and release routing ownership. Producer
    /// completion alone uses `release_if_complete` so queued replies can remain readable.
    pub fn finish_inbound(&mut self, terminal: SermoTerminal) {
        self.incoming_terminal = Some(terminal);
        self.queue.clear();
        self.release();
    }

    /// Return the router slot once, dropping the task and opener but retaining replies and lease.
    /// All completion paths converge here so aliases and final drop cannot double-return a slot.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.task = None;
        self.opener = Value::Nil;
        self.slots.give_back();
    }

    /// Release once the producer is finished: its terminal is known and no live task remains to
    /// produce more.
    pub fn release_if_complete(&mut self) {
        if self.producer_terminal.is_some() && self.task.is_none() {
            self.release();
        }
    }

    /// Detach cleanup authority exactly once; later close/drop paths cannot rerun its callback.
    pub fn take_resource_lease(&mut self) -> Option<ResourceLease> {
        self.resource_lease.take()
    }
}

impl Drop for Conversation {
    /// Last-reference safety net: release an abandoned conversation and invoke retained database
    /// cleanup once. Returned cleanup errors and any unobserved terminal error are lost. This can
    /// run host-side resource work even after the owning runner has finished.
    fn drop(&mut self) {
        self.release();
        if let Some(ResourceLease {
            cleanup: Some(cleanup),
            ..
        }) = self.take_resource_lease()
        {
            drop(cleanup());
        }
    }
}

/// Build cleanup authority for recognized database creation routes and an integer first reply.
/// Returns `None` for unsupported routes, missing identity or malformed opener arguments.
/// Positional opener fields mirror the database route contract; connection identity is retained for
/// cancellation if cleanup itself fails. Recognition uses the route/opener/reply shape, not the
/// answering tier, so static handlers shadowing these routes can also install a lease. This does
/// not call the database until the returned callback runs.
pub fn db_resource_cleanup(
    route: &str,
    opener: &Value,
    identity: Option<i64>,
) -> Option<ResourceLease> {
    let identity = identity?;
    let normalized = faber_leaf::normalize_route(route);
    let route = normalized.as_ref();
    if route == "db:open" {
        return Some(ResourceLease {
            kind: "Connection",
            id: identity,
            cleanup: Some(Box::new(move || {
                run_db_cleanup("db:close", &[faber_leaf::Arg::Int(identity)], identity)
            })),
        });
    }
    let Value::Array(arguments) = opener else {
        return None;
    };
    let arguments = arguments.borrow();
    let int_at = |index: usize| match arguments.get(index) {
        Some(Value::Int(value)) => Some(*value),
        _ => None,
    };
    let (kind, cleanup_route, cleanup_args, connection) = match route {
        "db:begin" => (
            "Transaction",
            "db:tx_cleanup",
            vec![
                faber_leaf::Arg::Int(int_at(0)?),
                faber_leaf::Arg::Int(identity),
            ],
            int_at(0)?,
        ),
        "db:prepare" => (
            "PreparedWrite",
            "db:prepared_close",
            vec![
                faber_leaf::Arg::Int(int_at(0)?),
                faber_leaf::Arg::Int(int_at(1)?),
                faber_leaf::Arg::Int(identity),
            ],
            int_at(0)?,
        ),
        _ => return None,
    };
    Some(ResourceLease {
        kind,
        id: identity,
        cleanup: Some(Box::new(move || {
            run_db_cleanup(cleanup_route, &cleanup_args, connection)
        })),
    })
}

/// Invoke database cleanup directly, treating an already-closed resource as successfully cleaned.
/// Other failures attempt connection cancellation and return the original error text; a missing
/// cleanup route also cancels and returns an error. Cancellation failures are discarded.
///
/// # Errors
///
/// Returns the original cleanup failure text, or a message naming an unsupported route.
pub fn run_db_cleanup(
    route: &str,
    args: &[faber_leaf::Arg],
    connection: i64,
) -> Result<(), String> {
    match faber_leaf::db::serve(route, args) {
        Some(Ok(_)) => Ok(()),
        Some(Err(error))
            if error
                .database_fault()
                .is_some_and(|fault| fault.kind == "Closed") =>
        {
            Ok(())
        }
        Some(Err(error)) => {
            drop(faber_leaf::db::cancel(connection));
            Err(error.to_string())
        }
        None => {
            drop(faber_leaf::db::cancel(connection));
            Err(format!("unsupported database cleanup route {route}"))
        }
    }
}

/// Text of an `error` terminal's data, as `close()` reports it (`⇥ textus`).
///
/// Database records use kind/operation/message, other leaf records use kind/path. Scalars use their
/// display spelling and remaining shapes use debug formatting; no error is returned.
pub fn error_text(data: &Value) -> String {
    if let Some(facts) = database_error_facts(data) {
        return database_fault_message(&facts);
    }
    if let Some((kind, path)) = leaf_error_facts(data) {
        return fault_message(&kind, &path);
    }
    match data {
        Value::Str(text) => text.to_string(),
        Value::Int(value) => value.to_string(),
        Value::Float(value) => value.to_string(),
        Value::Bool(value) => value.to_string(),
        other => format!("{other:?}"),
    }
}

/// The `<kind> <path>` message of a leaf-failure record; the path is omitted when empty. It uses
/// only supplied facts, with no separate platform-error lookup.
pub fn fault_message(kind: &str, path: &str) -> String {
    if path.is_empty() {
        kind.to_owned()
    } else {
        format!("{kind} {path}")
    }
}

/// The `kind` / `path` facts of a leaf-failure terminal, when the terminal is the map
/// `routes::leaf_error_value` builds.
pub fn leaf_error_facts(data: &Value) -> Option<(String, String)> {
    let Value::Map(entries) = data else {
        return None;
    };
    let entries = entries.borrow();
    let kind = match entries.get(&MapKey::Str("kind".to_owned())) {
        Some(Value::Str(kind)) => kind.to_string(),
        _ => return None,
    };
    let path = match entries.get(&MapKey::Str("path".to_owned())) {
        Some(Value::Str(path)) => path.to_string(),
        _ => return None,
    };
    Some((kind, path))
}

/// Extract recognized scalar facts from a database-shaped fault map.
///
/// Requires a string `operation` and presence of `primary_code`, not every recognized field.
/// Missing or nil values are omitted, empty strings are preserved, and extra keys are ignored.
/// `None` means the shape is not recognized or a recognized non-nil field has an unsupported
/// carrier. Accepted strings/integers become strings for `RunnerError::args`; downstream
/// alternate-exit construction reparses known numeric keys.
pub fn database_error_facts(data: &Value) -> Option<Vec<(String, String)>> {
    const KEYS: &[&str] = &[
        "kind",
        "operation",
        "source",
        "row",
        "column",
        "expected",
        "observed",
        "primary_code",
        "extended_code",
        "message",
    ];
    let Value::Map(entries) = data else {
        return None;
    };
    let entries = entries.borrow();
    if !matches!(
        entries.get(&MapKey::Str("operation".to_owned())),
        Some(Value::Str(_))
    ) || !entries.contains_key(&MapKey::Str("primary_code".to_owned()))
    {
        return None;
    }
    let mut facts = Vec::with_capacity(KEYS.len());
    for key in KEYS {
        let Some(value) = entries.get(&MapKey::Str((*key).to_owned())) else {
            continue;
        };
        let value = match value {
            Value::Nil => continue,
            Value::Str(value) => value.to_string(),
            Value::Int(value) => value.to_string(),
            Value::UInt(value) => value.to_string(),
            _ => return None,
        };
        facts.push(((*key).to_owned(), value));
    }
    Some(facts)
}

/// Render database kind and operation with defaults, appending only a nonempty message fact.
pub fn database_fault_message(facts: &[(String, String)]) -> String {
    let kind = facts
        .iter()
        .find(|(key, _)| key == "kind")
        .map_or("database", |(_, value)| value.as_str());
    let operation = facts
        .iter()
        .find(|(key, _)| key == "operation")
        .map_or("operation", |(_, value)| value.as_str());
    let message = facts
        .iter()
        .find(|(key, _)| key == "message")
        .map(|(_, value)| value.as_str())
        .filter(|value| !value.is_empty());
    match message {
        Some(message) => format!("{kind} during {operation}: {message}"),
        None => format!("{kind} during {operation}"),
    }
}
