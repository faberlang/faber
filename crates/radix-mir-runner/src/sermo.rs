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

use super::{
    CallOutcome, Host, MapKey, MirBlockId, MirFunctionId, Runner, RunnerError, Value, write_slot,
};
use crate::conversio::MissingFieldPolicy;
use crate::cursor::{GeneratorCursor, GeneratorStep};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::Type;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

/// Builtin route answered in-process (tier 2).
const ECHO_ROUTE: &str = "runtime:echo";

/// Single-threaded router-slot accounting shared by one runner and its retained conversations.
///
/// A conversation takes a slot at open and releases it exactly once. These counters measure active
/// routing ownership, not allocated handles: a completed conversation can retain readable replies
/// after its slot has been returned. Default starts all counts at zero.
#[derive(Debug, Default, PartialEq)]
pub struct ConversationSlots {
    /// Total opens, independent of subsequent release or handle cloning.
    opened: Cell<u64>,
    /// Outstanding slots, decremented only by the idempotent conversation release path.
    live: Cell<usize>,
    /// High-water mark of outstanding slots over this counter set's lifetime.
    peak: Cell<usize>,
}

impl ConversationSlots {
    /// Account for a new conversation, updating the high-water mark after incrementing live count.
    /// Counts use ordinary addition, not saturation; overflow panics when checks are enabled.
    fn take(&self) {
        self.opened.set(self.opened.get() + 1);
        self.live.set(self.live.get() + 1);
        self.peak.set(self.peak.get().max(self.live.get()));
    }

    /// Return one slot, saturating defensively; the caller must still enforce one release per open.
    fn give_back(&self) {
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
    Meus,
    /// `s.tuus<T>()`: the inbound direction.
    Tuus,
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

/// One view handle onto a shared conversation (`Value::Sermo`). Cloning or `with_view` retains the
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
struct ResourceLease {
    /// Expected typed resource family, matched exactly during identifier recovery.
    kind: &'static str,
    /// Integer from the first reply item, interpreted as a database resource handle.
    id: i64,
    /// Optional one-shot callback; `None` means there is no live cleanup authority. Explicit close
    /// reports its error, while final drop ignores it.
    cleanup: Option<Box<dyn FnOnce() -> Result<(), String> + 'static>>,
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
    handler: Option<MirFunctionId>,
    /// Answering tier; `None` until the conversation starts.
    pub tier: Option<SermoTier>,
    /// Content items produced and not yet received.
    queue: VecDeque<Value>,
    /// Known producer terminal pending delivery after the queue drains; `None` can mean not yet
    /// produced or already transferred into `incoming_terminal`.
    producer_terminal: Option<SermoTerminal>,
    /// Parked cursor-handler task, dropped at release; `None` also covers noncursor/completed
    /// routes.
    task: Option<GeneratorCursor>,
    /// Observed inbound terminal; `None` until delivery, finish or close records one. Once present,
    /// normal inbound reads return no more content.
    pub incoming_terminal: Option<SermoTerminal>,
    /// Whether the outbound direction was closed with `meus.fini()`.
    pub meus_closed: bool,
    /// Router slots of the owning runner; this conversation holds one until it is released.
    slots: Rc<ConversationSlots>,
    /// Whether routing ownership was returned; may be true while queued items remain readable.
    pub released: bool,
    /// Whether explicit close ran on this shared conversation, regardless of which view invoked it.
    /// This flag is not checked by lazy route startup; it is distinct from the selected `tier`.
    pub closed: bool,
    /// Shared close/resource-error mailbox; `None` means no unconsumed error message. Taking either
    /// error clears it, and every close call clears the previous message first.
    close_error: Option<String>,
    /// Retained database cleanup authority; `None` for other routes or after explicit close takes
    /// it.
    resource_lease: Option<ResourceLease>,
}

impl Conversation {
    /// Record inbound completion, discard unread items and release routing ownership. Producer
    /// completion alone uses `release_if_complete` so queued replies can remain readable.
    fn finish_inbound(&mut self, terminal: SermoTerminal) {
        self.incoming_terminal = Some(terminal);
        self.queue.clear();
        self.release();
    }

    /// Return the router slot once, dropping the task and opener but retaining replies and lease.
    /// All completion paths converge here so aliases and final drop cannot double-return a slot.
    fn release(&mut self) {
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
    fn release_if_complete(&mut self) {
        if self.producer_terminal.is_some() && self.task.is_none() {
            self.release();
        }
    }

    /// Detach cleanup authority exactly once; later close/drop paths cannot rerun its callback.
    fn take_resource_lease(&mut self) -> Option<ResourceLease> {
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
fn db_resource_cleanup(
    route: &str,
    opener: &Value,
    identity: Option<i64>,
) -> Option<ResourceLease> {
    let identity = identity?;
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
fn run_db_cleanup(route: &str, args: &[faber_leaf::Arg], connection: i64) -> Result<(), String> {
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
fn error_text(data: &Value) -> String {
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
fn fault_message(kind: &str, path: &str) -> String {
    if path.is_empty() {
        kind.to_owned()
    } else {
        format!("{kind} {path}")
    }
}

/// The `kind` / `path` facts of a leaf-failure terminal, when the terminal is the map
/// `routes::leaf_error_value` builds.
fn leaf_error_facts(data: &Value) -> Option<(String, String)> {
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
pub(crate) fn database_error_facts(data: &Value) -> Option<Vec<(String, String)>> {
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
fn database_fault_message(facts: &[(String, String)]) -> String {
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

impl<H: Host + ?Sized> Runner<'_, H> {
    /// `tuus.accipe()`: the next inbound content frame, or `none` at the terminal, including
    /// error/cancel terminals. Those terminals remain in the conversation; this receive API does
    /// not itself turn them into conversion failures. Frame metadata and underlying
    /// routing/generator failures propagate as runner errors.
    pub(crate) fn sermo_receive(
        &mut self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        Ok(self
            .sermo_frame_next(frame, sermo, span)?
            .unwrap_or(Value::Nil))
    }

    /// Receive one content item wrapped using the context's `frame` struct metadata. `None` means
    /// inbound terminal, not a nil payload. The item is consumed before wrapping, so malformed
    /// frame metadata can return an error after advancing the stream.
    pub(crate) fn sermo_frame_next(
        &mut self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let Some(data) = self.sermo_next(sermo, span)? else {
            return Ok(None);
        };
        self.sermo_frame(frame, sermo, data, span).map(Some)
    }

    /// A received content frame: every declared `scrinium` field is present.
    ///
    /// WHY: the runner models a conversation's id and route and nothing per frame. `call` is the
    /// route, `parent_id` the conversation id, `status` is `item`. The runner has no frame id,
    /// clock, source label or trace, so `id`, `created_ms`, `from` and `trace` are `none` (their
    /// `sponte` absence), not invented values. `frame` must identify the declared frame struct in
    /// the same context; the status enum must have its item variant at position one. Missing
    /// struct/status metadata, a nonenum status or unknown field names return an internal error
    /// rather than constructing placeholder fields. Only fields in the supplied schema are built;
    /// omitted standard fields are not detected here.
    pub(crate) fn sermo_frame(
        &self,
        frame: DefId,
        sermo: &Rc<RefCell<SermoValue>>,
        data: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        const STATUS_ITEM: usize = 1;
        let declared = self
            .context
            .struct_fields
            .get(&frame)
            .ok_or_else(|| RunnerError::internal(span, "scrinium fields missing"))?;
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let conversation = conversation.borrow();
        let mut data = Some(data);
        let mut fields = FxHashMap::default();
        for (&symbol, ty) in declared {
            let value = match self.interner.resolve(symbol) {
                "id" | "created_ms" | "from" | "trace" => Value::Nil,
                "parent_id" => Value::Str(conversation.id.to_string().into()),
                "call" => Value::Str(conversation.route.clone().into()),
                "data" => data.take().unwrap_or(Value::Nil),
                "status" => {
                    let Type::Enum(status) = self.types.get(ty.semantic_id()) else {
                        return Err(RunnerError::internal(
                            span,
                            "scrinium status is not an enum",
                        ));
                    };
                    let variant = self.status_variant_at(*status, STATUS_ITEM, span)?;
                    Value::EnumVariant(variant, Rc::new(RefCell::new(FxHashMap::default())))
                }
                _ => return Err(RunnerError::internal(span, "unknown scrinium field")),
            };
            fields.insert(symbol, value);
        }
        Ok(Value::Struct(frame, Rc::new(RefCell::new(fields))))
    }

    /// Allocate a whole-view conversation and resolve its static handler, if any. Starts only a
    /// zero-parameter static handler immediately; other routing is deferred. IDs are runner-local
    /// and opening takes one router slot. Resolution/startup errors propagate; dropping a partially
    /// opened record returns its slot through the normal final-reference path.
    pub(crate) fn sermo_open(&mut self, route: String, span: Span) -> Result<Value, RunnerError> {
        let handler = match self.context.ad_routes.get(&route) {
            Some(def) => Some(self.resolve_definition(*def, span)?),
            None => None,
        };
        self.next_conversation_id += 1;
        self.conversation_slots.take();
        let sermo = Rc::new(RefCell::new(SermoValue {
            view: SermoView::Whole,
            conversation: Rc::new(RefCell::new(Conversation {
                id: self.next_conversation_id,
                route,
                opener: Value::Nil,
                handler,
                tier: None,
                queue: VecDeque::new(),
                producer_terminal: None,
                task: None,
                incoming_terminal: None,
                meus_closed: false,
                slots: Rc::clone(&self.conversation_slots),
                released: false,
                closed: false,
                close_error: None,
                resource_lease: None,
            })),
        }));
        // A zero-parameter static handler has all its inputs at open. Opener-taking handlers must
        // wait for setup; other routes remain deferred until consumption requests an answer.
        if let Some(handler) = handler
            && self.function_by_id(handler, span)?.params.is_empty()
        {
            self.sermo_start(&sermo, span)?;
        }
        Ok(Value::Sermo(sermo))
    }

    /// Retain the opener and start a static handler if this route has one. Other tiers remain lazy.
    /// Callers must set the opener before consuming and must not use this as a restart API: an
    /// already selected tier is not executed again. Startup errors propagate.
    pub(crate) fn sermo_set_opener(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        opener: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let handler = {
            let mut conversation = conversation.borrow_mut();
            conversation.opener = opener;
            conversation.handler
        };
        if handler.is_some() {
            self.sermo_start(sermo, span)?;
        }
        Ok(())
    }

    /// Select and start the answering tier once: static table, built-ins, host, then error
    /// terminal. A selected tier is a no-op on later calls. `tier` is the sole startup guard:
    /// releasing or closing an unstarted conversation does not select a tier. Flushes deferred
    /// device work before crossing the effect boundary, deep-copies the opener and records
    /// terminal/task/lease state together. Runner failures propagate; handler alternate exits and
    /// host error replies are terminal data. Deep copy follows `Value::deep_copy`: supported
    /// containers are copied, but opaque handles retain identity.
    fn sermo_start(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<(), RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let (route, opener, handler) = {
            let conversation = conversation.borrow();
            if conversation.tier.is_some() {
                return Ok(());
            }
            (
                conversation.route.clone(),
                conversation.opener.deep_copy(),
                conversation.handler,
            )
        };
        let cleanup_opener = opener.clone();
        // The `ad` effect boundary is a delivery point for deferred device work.
        self.flush_dispatcher()?;
        let (tier, items, terminal, task) = if let Some(handler) = handler {
            let (items, terminal, task) = self.start_static_handler(handler, opener, span)?;
            (SermoTier::Static, items, terminal, task)
        } else if route == ECHO_ROUTE {
            (
                SermoTier::Builtin,
                vec![opener],
                Some(SermoTerminal::Done),
                None,
            )
        } else if let Some(reply) = self.host.sermo_route(&route, &opener, span) {
            match reply {
                Ok(items) => {
                    let cleanup = db_resource_cleanup(
                        &route,
                        &cleanup_opener,
                        items.first().and_then(|value| match value {
                            Value::Int(identity) => Some(*identity),
                            _ => None,
                        }),
                    );
                    let mut conversation = conversation.borrow_mut();
                    conversation.tier = Some(SermoTier::Host);
                    conversation.queue.extend(items);
                    conversation.producer_terminal = Some(SermoTerminal::Done);
                    conversation.resource_lease = cleanup;
                    conversation.release_if_complete();
                    return Ok(());
                }
                Err(data) => (
                    SermoTier::Host,
                    Vec::new(),
                    Some(SermoTerminal::Error(data)),
                    None,
                ),
            }
        } else {
            (
                SermoTier::Unrouted,
                Vec::new(),
                Some(SermoTerminal::Error(Value::Str(
                    format!("unsupported ad route {route}").into(),
                ))),
                None,
            )
        };
        let mut conversation = conversation.borrow_mut();
        conversation.tier = Some(tier);
        conversation.queue.extend(items);
        conversation.producer_terminal = terminal;
        conversation.task = task;
        conversation.resource_lease = db_resource_cleanup(
            &route,
            &cleanup_opener,
            conversation.queue.front().and_then(|value| match value {
                Value::Int(identity) => Some(*identity),
                _ => None,
            }),
        );
        conversation.release_if_complete();
        Ok(())
    }

    /// Run a tier-1 handler: a plain handler to completion, a cursor handler as a suspended
    /// generator. Returns queued items, the producer terminal (when already known) and the live
    /// task (`None` for a completed handler). Accepts zero or one opener parameter, dynamically
    /// extracting the latter with the `Valor` missing-field policy. Extraction failures become text
    /// error terminals; too many parameters, kernel refusal/dispatch failures and execution faults
    /// return `RunnerError`. A normal unit result queues no content, and other results/alternate
    /// exits cross as deep copies.
    #[allow(clippy::type_complexity)]
    fn start_static_handler(
        &mut self,
        handler: MirFunctionId,
        opener: Value,
        span: Span,
    ) -> Result<(Vec<Value>, Option<SermoTerminal>, Option<GeneratorCursor>), RunnerError> {
        self.refuse_kernel_execution(handler, span)?;
        let function = self.function_by_id(handler, span)?;
        let is_generator = function.is_generator;
        let params = function
            .params
            .iter()
            .map(|param| (param.local, param.ty.semantic_id()))
            .collect::<Vec<_>>();
        let mut locals = Vec::with_capacity(params.len());
        if let [(local, ty)] = params.as_slice() {
            match self.extract_dynamic_value_for_type(
                opener,
                *ty,
                &[],
                span,
                MissingFieldPolicy::Valor,
            ) {
                Ok(argument) => locals.push((*local, argument)),
                Err(error) => {
                    return Ok((
                        Vec::new(),
                        Some(SermoTerminal::Error(Value::Str(error.message.into()))),
                        None,
                    ));
                }
            }
        } else if !params.is_empty() {
            return Err(RunnerError::internal(
                span,
                "ad handler takes at most one opener",
            ));
        }

        let evaluated = locals
            .iter()
            .map(|(_, value)| value.clone())
            .collect::<Vec<_>>();
        let dispatched = self.dispatches_kernel(handler, &evaluated, span)?;
        if dispatched {
            let mut args = locals
                .into_iter()
                .map(|(_, value)| value)
                .collect::<Vec<_>>();
            return match self.dispatch_kernel_call(handler, &mut args, span)? {
                Value::Unit => Ok((Vec::new(), Some(SermoTerminal::Done), None)),
                reply => Ok((vec![reply.deep_copy()], Some(SermoTerminal::Done), None)),
            };
        }
        if is_generator {
            let mut frame = self.new_frame(handler, MirBlockId(0));
            frame.is_generator = true;
            frame.eligibility = crate::eligibility::EligibilityPermission::default();
            for (local, value) in locals {
                write_slot(&mut frame.locals, local.0 as usize, value, span, "local")?;
            }
            return Ok((Vec::new(), None, Some(GeneratorCursor::new(frame))));
        }
        match self.call_with_locals(handler, locals)? {
            CallOutcome::Ok(Value::Unit) => Ok((Vec::new(), Some(SermoTerminal::Done), None)),
            CallOutcome::Ok(reply) => {
                Ok((vec![reply.deep_copy()], Some(SermoTerminal::Done), None))
            }
            CallOutcome::Err(error) => Ok((
                Vec::new(),
                Some(SermoTerminal::Error(error.deep_copy())),
                None,
            )),
        }
    }

    /// Run a noncursor handler synchronously with its parameter locals already bound. Entry is
    /// block zero; supplied local IDs must belong to that function. Stops at the saved caller depth
    /// and removes remaining callee frames after a failure. Internal execution errors return `Err`;
    /// a handler alternate exit remains `CallOutcome::Err`, distinct from that channel. A missing
    /// normal return payload becomes unit.
    fn call_with_locals(
        &mut self,
        function: MirFunctionId,
        locals: Vec<(radix_mir::MirLocalId, Value)>,
    ) -> Result<CallOutcome, RunnerError> {
        let depth = self.frames.len();
        self.return_value = None;
        self.return_error = None;
        let mut frame = self.new_frame(function, MirBlockId(0));
        for (local, value) in locals {
            write_slot(
                &mut frame.locals,
                local.0 as usize,
                value,
                Span::default(),
                "local",
            )?;
        }
        self.resume_frame(frame);
        self.run_until_depth(depth);
        let error = self.errors.pop();
        while self.frames.len() > depth {
            self.pop_frame();
        }
        if let Some(error) = error {
            return Err(error);
        }
        if let Some(error) = self.return_error.take() {
            return Ok(CallOutcome::Err(error));
        }
        Ok(CallOutcome::Ok(
            self.return_value.take().unwrap_or(Value::Unit),
        ))
    }

    /// Next inbound content item, or `None` once the inbound terminal is reached. Resumes a live
    /// cursor handler only when the queue is empty. Error/cancel terminals are recorded in
    /// `incoming_terminal` and return `None` rather than a conversion error; actual
    /// routing/execution faults propagate. No mutable conversation borrow is held while running a
    /// generator, because resumed MIR may itself manipulate conversation state.
    pub(crate) fn sermo_next(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        self.sermo_start(sermo, span)?;
        let conversation = Rc::clone(&sermo.borrow().conversation);
        loop {
            let task = {
                let mut state = conversation.borrow_mut();
                if state.incoming_terminal.is_some() {
                    return Ok(None);
                }
                if let Some(item) = state.queue.pop_front() {
                    return Ok(Some(item));
                }
                if let Some(terminal) = state.producer_terminal.take() {
                    state.finish_inbound(terminal);
                    return Ok(None);
                }
                state.task.clone()
            };
            let Some(task) = task else {
                conversation
                    .borrow_mut()
                    .finish_inbound(SermoTerminal::Done);
                return Ok(None);
            };
            // Resume outside the state borrow: handler execution can re-enter the interpreter. Copy
            // yielded payloads before crossing to the consumer; opaque handles retain their
            // identity.
            let terminal = match self.generator_resume(&task, span)? {
                GeneratorStep::Yield(item) => return Ok(Some(item.deep_copy())),
                GeneratorStep::Return => SermoTerminal::Done,
                GeneratorStep::Raise(error) => SermoTerminal::Error(error.deep_copy()),
            };
            let mut state = conversation.borrow_mut();
            state.task = None;
            state.producer_terminal = Some(terminal);
            state.release_if_complete();
        }
    }

    /// Materialize the whole inbound stream (`↦ T`): every content item until the terminal. Normal
    /// completion can return an empty vector. An `error` or `cancel` terminal fails conversion and
    /// discards the locally collected items; an unrouted error is unsupported. Leaf faults retain
    /// kind/path facts, and recognized database facts gain `db_` argument prefixes.
    /// Routing/generator faults propagate directly rather than being recast as conversion errors.
    pub(crate) fn sermo_items(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let mut items = Vec::new();
        while let Some(item) = self.sermo_next(sermo, span)? {
            items.push(item);
        }
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let conversation = conversation.borrow();
        match (&conversation.incoming_terminal, conversation.tier) {
            (Some(SermoTerminal::Done) | None, _) => Ok(items),
            (Some(SermoTerminal::Error(_)), Some(SermoTier::Unrouted)) => {
                Err(RunnerError::unsupported(
                    span,
                    &format!(
                        "sermo route {} before runner provider runtime",
                        conversation.route
                    ),
                ))
            }
            // WHY: a leaf failure crosses as its kind and path facts, never as platform text; the
            // message is those two facts joined. The issue identity stays the stable conversion
            // issue: it must not vary with the kind or the path.
            (Some(SermoTerminal::Error(data)), _) => {
                let mut error = RunnerError::conversion(span, "sermo reply conversion failed");
                match leaf_error_facts(data) {
                    Some((kind, path)) => {
                        error.message = fault_message(&kind, &path);
                        error.args.push(("fault_kind".to_owned(), kind));
                        error.args.push(("fault_path".to_owned(), path));
                    }
                    None => error.message = error_text(data),
                }
                if let Some(facts) = database_error_facts(data) {
                    for (key, value) in facts {
                        error.args.push((format!("db_{key}"), value));
                    }
                }
                Err(error)
            }
            (Some(SermoTerminal::Cancel), _) => Err(RunnerError::conversion(
                span,
                "sermo reply conversion failed",
            )),
        }
    }

    /// Single-value materialization (`↦ valor` and scalars): the first content item, or `nihil`
    /// when the stream carried none. This drains the entire stream before choosing the first item,
    /// so later effects and terminal errors are still observed; it is not a one-item receive or
    /// early-cancellation operation.
    pub(crate) fn sermo_first_item(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        Ok(self
            .sermo_items(sermo, span)?
            .into_iter()
            .next()
            .unwrap_or(Value::Nil))
    }

    /// Return unit for flush while outbound direction is open; error after outbound finish. There
    /// is no outbound buffer to deliver here. `runtime.rs` currently treats `Send` as a
    /// unit-returning no-op, so this check does not establish that any frame was transmitted. Flush
    /// neither starts routing nor changes the view/terminal state.
    pub(crate) fn sermo_flush(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if sermo.borrow().conversation.borrow().meus_closed {
            return Err(RunnerError::internal(
                span,
                "sermo flush after closed send half",
            ));
        }
        Ok(Value::Unit)
    }

    /// `fini` on a view. Outbound: close the direction. Inbound: a live cursor handler is
    /// cancelled; otherwise use the pending producer terminal (defaulting to done). Inbound/whole
    /// finish starts lazy routing, discards all unread items and releases the slot; it does not
    /// deliver those items to a consumer. Repeated inbound finish returns the recorded terminal.
    /// Outbound finish does not start/release routing. Startup errors propagate.
    pub(crate) fn sermo_finish(
        &mut self,
        sermo: &Rc<RefCell<SermoValue>>,
        span: Span,
    ) -> Result<SermoTerminal, RunnerError> {
        let (view, conversation) = {
            let handle = sermo.borrow();
            (handle.view, Rc::clone(&handle.conversation))
        };
        if view == SermoView::Meus {
            conversation.borrow_mut().meus_closed = true;
            return Ok(SermoTerminal::Done);
        }
        self.sermo_start(sermo, span)?;
        let mut state = conversation.borrow_mut();
        if let Some(terminal) = &state.incoming_terminal {
            return Ok(terminal.clone());
        }
        let terminal = if state.task.as_ref().is_some_and(GeneratorCursor::is_live) {
            SermoTerminal::Cancel
        } else {
            state
                .producer_terminal
                .take()
                .unwrap_or(SermoTerminal::Done)
        };
        state.finish_inbound(terminal.clone());
        Ok(terminal)
    }

    /// Explicitly close the shared conversation without starting an unstarted route. Unstarted/live
    /// handlers are cancelled, unread frames are dropped and routing is released. Returns `true`
    /// only for the first close, regardless of which view invokes it. A repeated close returns
    /// `false` but still clears the previous error mailbox.
    ///
    /// Error-terminal text is retained for `sermo_take_close_error`. Resource cleanup runs once
    /// outside the conversation borrow; a cleanup failure overwrites terminal error text in the
    /// same mailbox. The lease is removed, so resource-ID recovery subsequently fails.
    #[allow(clippy::unused_self)] // a Runner method like its sermo_* siblings
    pub(crate) fn sermo_close(&mut self, sermo: &Rc<RefCell<SermoValue>>) -> bool {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let mut state = conversation.borrow_mut();
        state.close_error = None;
        if state.closed {
            return false;
        }
        state.closed = true;
        if state.incoming_terminal.is_none() {
            let producer_live = state.task.as_ref().is_some_and(GeneratorCursor::is_live);
            let terminal = if state.tier.is_none() || producer_live {
                SermoTerminal::Cancel
            } else {
                state
                    .producer_terminal
                    .take()
                    .unwrap_or(SermoTerminal::Done)
            };
            state.finish_inbound(terminal);
        }
        if let Some(SermoTerminal::Error(data)) = &state.incoming_terminal {
            state.close_error = Some(error_text(data));
        }
        state.release();
        // Cleanup can call into the database runtime; do not retain a mutable conversation borrow
        // across that effect. Taking the lease first prevents aliases from running it twice.
        let cleanup = state.take_resource_lease();
        drop(state);
        let cleanup_error =
            cleanup.and_then(|lease| lease.cleanup.and_then(|cleanup| cleanup().err()));
        if let Some(error) = cleanup_error {
            conversation.borrow_mut().close_error = Some(error);
        }
        true
    }

    /// Whether the shared close/resource mailbox has an unconsumed message. A resource-ID failure
    /// also sets this mailbox; taking either error clears the result.
    pub(crate) fn sermo_close_failed(sermo: &Rc<RefCell<SermoValue>>) -> bool {
        sermo.borrow().conversation.borrow().close_error.is_some()
    }

    /// Consume the shared close/resource error text, returning an empty string when absent. Absence
    /// and a present empty message are indistinguishable after taking; inspect the failed flag
    /// first when that distinction matters.
    pub(crate) fn sermo_take_close_error(sermo: &Rc<RefCell<SermoValue>>) -> String {
        sermo
            .borrow()
            .conversation
            .borrow_mut()
            .close_error
            .take()
            .unwrap_or_default()
    }

    /// Replace the shared close/resource error mailbox after resource-ID extraction fails.
    pub(crate) fn sermo_set_resource_error(sermo: &Rc<RefCell<SermoValue>>, message: String) {
        sermo.borrow().conversation.borrow_mut().close_error = Some(message);
    }

    /// Test the same unconsumed error mailbox used by close, without clearing it.
    pub(crate) fn sermo_resource_failed(sermo: &Rc<RefCell<SermoValue>>) -> bool {
        sermo.borrow().conversation.borrow().close_error.is_some()
    }

    /// Consume the shared resource/close error text; an absent message returns an empty string.
    pub(crate) fn sermo_take_resource_error(sermo: &Rc<RefCell<SermoValue>>) -> String {
        sermo
            .borrow()
            .conversation
            .borrow_mut()
            .close_error
            .take()
            .unwrap_or_default()
    }

    /// Recover a typed resource identifier from a retained database channel. Does not start
    /// routing: a successful resource reply must already have installed a lease. `expected_kind`
    /// must exactly match its retained resource family. Returns an internal error for a missing
    /// lease, kind mismatch or absent cleanup authority. Explicit close removes the lease entirely,
    /// even if cleanup fails; a router-slot release alone leaves it usable.
    pub(crate) fn sermo_resource_id(
        &self,
        sermo: &Rc<RefCell<SermoValue>>,
        expected_kind: &str,
        span: Span,
    ) -> Result<i64, RunnerError> {
        let conversation = Rc::clone(&sermo.borrow().conversation);
        let state = conversation.borrow();
        let Some(lease) = state.resource_lease.as_ref() else {
            return Err(RunnerError::internal(
                span,
                "conversation has no resource lease",
            ));
        };
        if lease.kind != expected_kind {
            return Err(RunnerError::internal(
                span,
                "conversation resource kind mismatch",
            ));
        }
        if lease.cleanup.is_none() {
            return Err(RunnerError::internal(
                span,
                "Closed: conversation resource lease is already closed",
            ));
        }
        Ok(lease.id)
    }
}
