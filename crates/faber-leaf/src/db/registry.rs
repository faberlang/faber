//! Process-wide connection identity, worker transport, and cancellation state.
//!
//! Configured SQLite connections arrive from the facade and move into one persistent session
//! owner. The registry stores senders, interruption handles, owner identity, and join handles;
//! statements and rows stay in `session`. Positive connection IDs increase without reuse or reset.
//! Failed worker creation can consume an ID; the absent-handle test checks the allocated range,
//! not a separate history of successfully published connections.
//!
//! Registry locks protect lookup/insertion/removal: no callback, blocking send, or join runs under
//! that lock. Shared cancellation interrupts current SQLite work and makes subsequent dequeue
//! checks refuse work. Cancel detaches immediately; reset detaches the table, then sends shutdowns
//! and joins. Sender clones can outlive removal: neither detachment nor the final queue drain is
//! an admission barrier. Hosts must quiesce requests when they require complete reset/teardown.
//! Poisoned mutexes are recovered, worker panics on join are ignored, and callback panics are not
//! isolated. A separate bounded, persistent responder delivers facade refusals off the caller.

use super::ReplyCallback;
use rusqlite::{Connection, InterruptHandle};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle, ThreadId};

/// Maximum queued requests per owner and queued completions in the shared deferred responder.
pub(crate) const COMMAND_CAPACITY: usize = 16;

/// Owned messages crossing into a connection owner; FIFO within the channel's accepted order.
pub(crate) enum SessionCommand {
    /// Execute one route and transfer responsibility for answering its callback to the owner.
    Request {
        /// Route spelling already recognized by the facade.
        route: String,
        /// Full positional opener, including the connection handle at index zero.
        args: Vec<crate::value::Arg>,
        /// Completion sink invoked outside the registry lock.
        reply: ReplyCallback,
    },
    /// End the receive loop; teardown answers requests already left in the queue.
    Shutdown,
}

/// Cancellation and ownership state shared between the registry entry and
/// the session owner thread.
pub(crate) struct SessionState {
    /// Sticky refusal flag checked before dispatch; not atomic with a request starting in SQLite.
    cancelled: AtomicBool,
    /// `None` until the worker enters `run_session`; then its thread identity for reentry checks.
    owner: Mutex<Option<ThreadId>>,
}

impl SessionState {
    /// Create an uncancelled session whose worker has not yet announced its identity.
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            owner: Mutex::new(None),
        }
    }

    /// Mark the session cancelled for subsequent request-dispatch checks.
    ///
    /// `sqlite3_interrupt` does not stop statements that start later, so the sticky flag must
    /// also refuse queued commits. A request already past its flag check can race cancellation.
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Read the sticky flag used before every received request.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Publish the worker identity before it processes requests or invokes callbacks.
    /// Queue admission can already occur while the thread is starting.
    pub(crate) fn set_owner(&self, owner: ThreadId) {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(owner);
    }

    /// Compare a caller identity with the published worker; false before publication.
    fn is_owner(&self, owner: ThreadId) -> bool {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            == Some(owner)
    }
}

/// Registry-side controls for one connection; SQLite values themselves belong to the worker.
pub(crate) struct SessionEntry {
    /// Cloneable bounded transport; a clone can outlive this registry entry.
    pub(crate) sender: SyncSender<SessionCommand>,
    /// Cross-thread interrupt for work already running in SQLite.
    pub(crate) interrupt: InterruptHandle,
    /// Owned worker join right; `None` after a teardown path takes it.
    pub(crate) join: Option<JoinHandle<()>>,
    /// Sticky cancellation and published worker identity, shared with the owner.
    pub(crate) state: Arc<SessionState>,
}

// Allocate before spawn, never recycle: stale IDs must not name a later connection.
static NEXT_HANDLE: AtomicI64 = AtomicI64::new(1);
static HANDLES: OnceLock<Mutex<BTreeMap<i64, SessionEntry>>> = OnceLock::new();

/// Move a configured connection into a new owner and publish its positive handle.
///
/// Returns a `Transport` fault on identity exhaustion or thread-creation failure. The connection
/// is consumed even on failure; successful creation inserts the controls before returning the ID.
pub(crate) fn insert_session(
    path: String,
    connection: Connection,
) -> Result<i64, super::LeafError> {
    let handle = NEXT_HANDLE
        .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            current.checked_add(1)
        })
        .map_err(|_| {
            super::fault::fault_error(super::DbFault::transport(
                super::ROUTE_OPEN,
                "database handle space exhausted",
            ))
        })?;
    let interrupt = connection.get_interrupt_handle();
    let state = Arc::new(SessionState::new());
    let (sender, receiver) = sync_channel(COMMAND_CAPACITY);
    let owner_state = Arc::clone(&state);
    let join = thread::Builder::new()
        .name(format!("faber-db-session-{handle}"))
        .spawn(move || {
            super::session::run_session(handle, &owner_state, connection, &path, &receiver);
        })
        .map_err(|error| {
            super::fault::fault_error(super::DbFault::transport(
                super::ROUTE_OPEN,
                error.to_string(),
            ))
        })?;
    let mut handles = lock_handles();
    handles.insert(
        handle,
        SessionEntry {
            sender,
            interrupt,
            join: Some(join),
            state,
        },
    );
    Ok(handle)
}

/// Clone a live session's sender under the registry lock.
///
/// Returns a `Closed` database fault if absent. Success is only a lookup snapshot: the owner can
/// stop or be cancelled before the cloned sender is used.
pub(crate) fn session_sender(
    handle: i64,
    route: &str,
) -> Result<SyncSender<SessionCommand>, super::LeafError> {
    let handles = lock_handles();
    handles
        .get(&handle)
        .map(|entry| entry.sender.clone())
        .ok_or_else(|| {
            super::fault::fault_error(super::DbFault::closed(route, "unknown database handle"))
        })
}

/// Remove a synchronous-close entry and join it outside the lock, if it still exists.
///
/// The caller must not be this session's worker. Missing entries and worker panics are ignored.
pub(crate) fn join_removed_session(handle: i64) {
    let mut entry = {
        let mut handles = lock_handles();
        handles.remove(&handle)
    };
    if let Some(entry) = entry.as_mut()
        && let Some(join) = entry.join.take()
        && join.join().is_err()
    {
        // A worker panic cannot be propagated after the close reply.
    }
}

/// Remove registry controls without joining, allowing teardown from the owner callback itself.
///
/// Dropping the join handle detaches the worker's remaining epilogue. Normal close/cancellation
/// paths arrange SQLite cleanup in `session`; this removal alone neither closes nor interrupts
/// SQLite. Missing entries are harmless, including entries already removed by cancel/reset.
pub(crate) fn detach_session(handle: i64) {
    {
        let mut handles = lock_handles();
        handles.remove(&handle);
    }
}

/// Whether the calling thread owns `handle`'s session. A synchronous
/// request from the owner itself can never be answered; the caller must
/// refuse it instead of deadlocking on its own reply.
pub(crate) fn session_owned_by_current_thread(handle: i64) -> bool {
    let current = thread::current().id();
    let handles = lock_handles();
    handles
        .get(&handle)
        .is_some_and(|entry| entry.state.is_owner(current))
}

/// Nonblocking invalidation for a bridge that can no longer deliver its frame response.
///
/// Remove the entry, set the sticky flag, interrupt running SQL, and attempt a shutdown marker.
/// Dequeued work can race cancellation; queued work is refused when next checked. Detaching the
/// join handle permits calls from a session callback. Success acknowledges invalidation, not
/// rollback completion or callback delivery. An absent, allocated-range handle is idempotent;
/// other absent handles return a `Closed` database fault under `db:cancel`.
pub(crate) fn cancel(handle: i64) -> Result<(), super::LeafError> {
    let Some(entry) = ({
        let mut handles = lock_handles();
        handles.remove(&handle)
    }) else {
        return if is_closed_handle(handle) {
            Ok(())
        } else {
            Err(super::fault::fault_error(super::DbFault::closed(
                "db:cancel",
                "unknown database handle",
            )))
        };
    };
    // Cancellation must remain sticky after the interrupt: SQLite's interrupt handle does not
    // refuse statements that start later, especially queued commits on a still-live owner.
    entry.state.cancel();
    entry.interrupt.interrupt();
    if entry.sender.try_send(SessionCommand::Shutdown).is_err() {
        // The owner observes sender closure after any queued command; dropping
        // this registry entry is the cancellation acknowledgement.
    }
    drop(entry.join);
    Ok(())
}

/// Answer every request still queued when the owner exits. Dropping the
/// receiver would drop their reply callbacks with it; each queued request
/// is answered with a generic cancellation when the session was cancelled and a
/// generic closure error otherwise. Stops as soon as the queue is observed empty;
/// cloned senders are not synchronized with this final drain. Callbacks must not panic.
pub(crate) fn drain_unanswered(commands: &Receiver<SessionCommand>, state: &SessionState) {
    while let Ok(command) = commands.try_recv() {
        if let SessionCommand::Request { reply, .. } = command {
            let error = if state.is_cancelled() {
                super::LeafError::cancelled("db")
            } else {
                super::LeafError::closed("db", "database session is closed")
            };
            reply(Err(error));
        }
    }
}

/// Detach the table, then cancel/interrupt owners and send shutdown before joining.
///
/// Call at a quiescent execution boundary from an external coordinator. Sends may block when
/// queues are full, even for the calling owner's entry; only the later self-join is skipped.
/// Callbacks may reenter the now-empty registry because its lock is not held while waiting.
/// Panicking workers are ignored, and IDs and the deferred responder are not reset.
pub(crate) fn reset_handles() {
    let entries = {
        let mut handles = lock_handles();
        std::mem::take(&mut *handles)
    };
    for entry in entries.values() {
        entry.state.cancel();
        entry.interrupt.interrupt();
        if entry.sender.send(SessionCommand::Shutdown).is_err() {
            // The owner already exited; joining below still reclaims it.
        }
    }
    let current = thread::current().id();
    for (_, mut entry) in entries {
        let Some(join) = entry.join.take() else {
            continue;
        };
        if entry.state.is_owner(current) {
            // Joining the calling thread's own session would wait forever.
            continue;
        }
        if join.join().is_err() {
            // A poisoned/native worker cannot be recovered; reset remains
            // best-effort and does not panic through the process.
        }
    }
}

/// Lock the lazily initialized registry, recovering poison; do not call user code with it held.
pub(crate) fn lock_handles() -> MutexGuard<'static, BTreeMap<i64, SessionEntry>> {
    HANDLES
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Test for a positive, already-allocated handle absent from the current registry.
///
/// This enables idempotent close/cancel without retaining tombstones. Gaps consumed by failed
/// worker creation also satisfy this test; zero, negatives, and future IDs do not.
pub(crate) fn is_closed_handle(handle: i64) -> bool {
    handle > 0
        && handle < NEXT_HANDLE.load(Ordering::Acquire)
        && !lock_handles().contains_key(&handle)
}

/// One owned completion waiting on the deferred responder rather than a SQLite owner.
struct DeferredResult {
    /// Callback transferred from facade admission; never invoked by the enqueueing thread.
    reply: ReplyCallback,
    /// Already-decided result; the responder does not consult SQLite or retry the request.
    result: Result<crate::value::Reply, crate::error::LeafError>,
}

static DEFERRED: OnceLock<SyncSender<DeferredResult>> = OnceLock::new();

/// Queue a completion on the single process-wide responder without invoking it inline.
///
/// Lazily spawns the responder on first use. A full queue, failed spawn, or stopped responder
/// returns `Transport` and drops the callback. A callback panic terminates this responder; the
/// cached sender is not replaced on later calls.
pub(crate) fn defer(
    reply: ReplyCallback,
    result: Result<crate::value::Reply, crate::error::LeafError>,
) -> Result<(), crate::error::LeafError> {
    let sender = DEFERRED.get_or_init(|| {
        let (sender, receiver) = sync_channel::<DeferredResult>(COMMAND_CAPACITY);
        if thread::Builder::new()
            .name("faber-db-deferred".to_owned())
            .spawn(move || deferred_loop(&receiver))
            .is_err()
        {
            // A subsequent try_send reports the deferred responder failure.
        }
        sender
    });
    sender
        .try_send(DeferredResult { reply, result })
        .map_err(|error| {
            let kind = match error {
                std::sync::mpsc::TrySendError::Full(_) => "deferred responder queue is full",
                std::sync::mpsc::TrySendError::Disconnected(_) => "deferred responder is closed",
            };
            crate::db::fault::fault_error(crate::db::DbFault::transport("db:defer", kind))
        })
}

/// Serialize deferred callbacks; a blocking or panicking callback affects every deferred result.
fn deferred_loop(receiver: &Receiver<DeferredResult>) {
    while let Ok(item) = receiver.recv() {
        (item.reply)(item.result);
    }
}
