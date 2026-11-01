//! Connection-handle registry and persistent owner lifecycle.

use super::ReplyCallback;
use rusqlite::{Connection, InterruptHandle};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle, ThreadId};

pub(crate) const COMMAND_CAPACITY: usize = 16;

pub(crate) enum SessionCommand {
    Request {
        route: String,
        args: Vec<crate::value::Arg>,
        reply: ReplyCallback,
    },
    Shutdown,
}

/// Cancellation and ownership state shared between the registry entry and
/// the session owner thread.
pub(crate) struct SessionState {
    cancelled: AtomicBool,
    owner: Mutex<Option<ThreadId>>,
}

impl SessionState {
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            owner: Mutex::new(None),
        }
    }

    /// Mark the session cancelled. The owner observes this before running
    /// any further request: `sqlite3_interrupt` does not stop statements
    /// that start later, so a queued commit must be refused by the flag.
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub(crate) fn set_owner(&self, owner: ThreadId) {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(owner);
    }

    fn is_owner(&self, owner: ThreadId) -> bool {
        *self
            .owner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            == Some(owner)
    }
}

pub(crate) struct SessionEntry {
    pub(crate) sender: SyncSender<SessionCommand>,
    pub(crate) interrupt: InterruptHandle,
    pub(crate) join: Option<JoinHandle<()>>,
    pub(crate) state: Arc<SessionState>,
}

static NEXT_HANDLE: AtomicI64 = AtomicI64::new(1);
static HANDLES: OnceLock<Mutex<BTreeMap<i64, SessionEntry>>> = OnceLock::new();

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

/// Remove an asynchronously closed session without joining from its own
/// owner thread. The owner has already dropped its SQLite values before it
/// invokes the close callback; dropping the join handle detaches the final
/// thread epilogue without retaining a stale registry entry. An owner that
/// ends without a close reply removes its own entry the same way, so no
/// registry entry outlives its worker.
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

/// Nonblocking cancellation primitive for a bridge that has already lost its
/// frame response. The entry is removed before interruption and the shared
/// cancellation flag is set, so the owner refuses to run anything still
/// queued; the join handle is detached, so this function is safe when called
/// from a session callback.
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
/// is answered exactly once, with a cancellation when the session was
/// cancelled and a closure error otherwise.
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

/// Close and join every session. The registry is detached before any send or
/// join, so callbacks cannot re-enter it while reset is waiting.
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

pub(crate) fn lock_handles() -> MutexGuard<'static, BTreeMap<i64, SessionEntry>> {
    HANDLES
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn is_closed_handle(handle: i64) -> bool {
    handle > 0
        && handle < NEXT_HANDLE.load(Ordering::Acquire)
        && !lock_handles().contains_key(&handle)
}

struct DeferredResult {
    reply: ReplyCallback,
    result: Result<crate::value::Reply, crate::error::LeafError>,
}

static DEFERRED: OnceLock<SyncSender<DeferredResult>> = OnceLock::new();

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

fn deferred_loop(receiver: &Receiver<DeferredResult>) {
    while let Ok(item) = receiver.recv() {
        (item.reply)(item.result);
    }
}
