//! SQLite route facade shared by native runtime bridges.
//!
//! `Arg` vectors enter through blocking `serve` or asynchronous `start`; successful replies use
//! the shared scalar/map/list wire, and provider failures retain a structured `DbFault` inside
//! `LeafError`. Typed application-schema admission belongs above this untyped route boundary.
//! `fault` owns failure encoding, `registry` owns process-wide handles and command channels, and
//! `session` owns lexical SQLite connection/statement/row lifetimes on one worker per connection.
//!
//! Open accepts exactly one nonempty path, opens or creates the database, configures its pragmas,
//! and publishes a positive process-local handle. Other routes require that handle first; the
//! facade checks arity and delegates mode/token checks to the owner. Opening can touch database,
//! journal, and shared-memory files. No compiler representation or semantic side table is needed.
//!
//! Existing-session commands are serialized through bounded queues. User SQL is checked for extra
//! statements and cannot control transactions/savepoints through the owner authorizer; `db:begin`
//! and completion routes own those boundaries. Query metadata is untyped and ordered; the session
//! checks column-label stability and UTF-8, not an application's declared schema. Synchronous
//! callers wait; asynchronous callers receive provider errors through callbacks, including
//! admission refusals deferred to a control worker. Transport failure may prevent delivery.
//! Cancellation removes the handle and interrupts SQLite without joining; reset is blocking,
//! best-effort teardown.

#[cfg(test)]
#[path = "db_test.rs"]
mod tests;

#[cfg(test)]
#[path = "db2_test.rs"]
mod db2_tests;

mod fault;
mod registry;
/// Owner-thread SQLite lifetimes and incremental query decoding, separate from facade admission.
pub(crate) mod session;

pub use faber_leaf_core::{Arg, LeafError, LeafErrorKind, Reply, error, test_support, value};
use fault::{fault_error, sqlite_fault};
use registry::{
    SessionCommand, cancel as cancel_session, defer as defer_reply, detach_session, insert_session,
    is_closed_handle, join_removed_session, reset_handles as reset_registry,
    session_owned_by_current_thread, session_sender,
};
use rusqlite::Connection;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Duration;

/// Structured database failure record; construction and wire encoding are owned by `fault`.
pub use fault::DbFault;

/// Open one path and return a positive connection handle.
pub(crate) const ROUTE_OPEN: &str = "db:open";
/// Execute SQL with positional parameters and return a `rows_changed` map.
pub(crate) const ROUTE_EXECUTE: &str = "db:execute";
/// Start a readonly query and return ordered column metadata.
pub(crate) const ROUTE_QUERY: &str = "db:query";
/// Advance the active query and return a `done`/`row` map.
pub(crate) const ROUTE_NEXT: &str = "db:next";
/// Close a connection; already-allocated absent handles are accepted as closed.
pub(crate) const ROUTE_CLOSE: &str = "db:close";
/// Begin an owned Deferred or Immediate transaction and return its token.
pub(crate) const ROUTE_BEGIN: &str = "db:begin";
/// Prepare writable SQL for owner zero (connection) or the active transaction token.
pub(crate) const ROUTE_PREPARE: &str = "db:prepare";
/// Execute a retained statement using connection, owner, statement, and parameter list.
pub(crate) const ROUTE_PREPARED_EXECUTE: &str = "db:prepared_execute";
/// Execute a transaction-owned INSERT returning zero or one integer value.
pub(crate) const ROUTE_PREPARED_RETURNING_ID: &str = "db:prepared_returning_id";
/// Release a retained statement using its connection, owner, and statement tokens.
pub(crate) const ROUTE_PREPARED_CLOSE: &str = "db:prepared_close";
/// Commit the active transaction identified by the second argument.
pub(crate) const ROUTE_COMMIT: &str = "db:commit";
/// Roll back an active transaction, accepting absent tokens when the owner is idle.
pub(crate) const ROUTE_ROLLBACK: &str = "db:rollback";
/// Cleanup route with the same owner behavior as rollback.
pub(crate) const ROUTE_TX_CLEANUP: &str = "db:tx_cleanup";
// Bound SQLite lock contention separately from command-queue backpressure.
const BUSY_TIMEOUT: Duration = Duration::from_millis(250);
// SQLite interprets a negative cache size as a KiB budget, rather than a page count.
const CACHE_SIZE_KIB: i64 = -8_192;

/// Owned completion sink for one asynchronous request, accepting either a reply or a leaf error.
///
/// Runs on a session owner, opener, or deferred-control worker, never inline in `start`/`defer`.
/// It can run before the initiating call returns. It must return promptly and must not panic:
/// callbacks run without panic isolation and can otherwise block or terminate their worker.
/// `serve` refuses synchronous reentry into the same session to avoid waiting on its own callback.
/// Asynchronous `start` reentry can still enqueue work, but the callback must not wait for that
/// work: the owner cannot dequeue another request until the current callback returns.
pub type ReplyCallback = Box<dyn FnOnce(Result<Reply, LeafError>) + Send + 'static>;

/// Deliver a rejected asynchronous database request through the persistent
/// bounded control responder. It never invokes the callback inline.
///
/// # Errors
///
/// Returns a transport fault if the persistent responder cannot spawn, has stopped, or its bounded
/// queue is full. In those cases the callback is dropped without invocation. A failed responder
/// is not restarted. Callbacks share one process-wide responder and must not block or panic.
pub fn defer(reply: ReplyCallback, result: Result<Reply, LeafError>) -> Result<(), LeafError> {
    defer_reply(reply, result)
}

/// Exact route names accepted by this facade, in registration order.
///
/// Inclusion means wire dispatch is available, not that the current session mode permits the
/// operation. Schema/type admission is a runtime-bridge responsibility above this list.
pub const ROUTES: &[&str] = &[
    ROUTE_OPEN,
    ROUTE_EXECUTE,
    ROUTE_QUERY,
    ROUTE_NEXT,
    ROUTE_CLOSE,
    ROUTE_BEGIN,
    ROUTE_PREPARE,
    ROUTE_PREPARED_EXECUTE,
    ROUTE_PREPARED_RETURNING_ID,
    ROUTE_PREPARED_CLOSE,
    ROUTE_COMMIT,
    ROUTE_ROLLBACK,
    ROUTE_TX_CLEANUP,
];

/// Test an exact route name without opening files, looking up handles, or starting workers.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch a database request synchronously, returning `None` only for an unknown route name.
///
/// Open runs on the calling thread; existing-session work executes on its persistent owner while
/// the caller waits for queue space and the reply. `args` are cloned for that transfer. A close
/// of a positive, previously allocated handle absent from the registry returns unit again.
/// Callbacks from other requests can delay this call; there is no reply timeout.
///
/// # Wire arguments and replies
///
/// Open takes one path and returns an integer handle. Every other route starts with that handle.
/// Execute/query then take SQL and a parameter list; execute returns a `rows_changed` map, while
/// query returns a `columns` list of maps with `name` and zero-based `ordinal`. Next takes only the
/// handle and returns `done`/`row`: rows are ordered lists of `kind`/`value` cell maps, and EOF is
/// `done = true` with a nil row. Close takes only the handle and returns unit.
///
/// Begin takes a mode string (`Deferred`/`deferred` or `Immediate`/`immediate`) and returns a
/// transaction token. Prepare takes owner and SQL and returns a statement token; owner zero means
/// the connection, otherwise the active transaction token is required. Prepared execute and
/// returning-ID take owner, statement token, and parameter list. They return `rows_changed`, with
/// `returned_id` additionally present on returning-ID (nil for no row). Prepared close takes owner
/// and statement token; commit/rollback/transaction cleanup take a transaction token. These close
/// and completion routes return unit. Tokens are process-local and are not interchangeable with
/// connection handles even if their integer values happen to coincide.
///
/// # Errors
///
/// The inner result retains `DbFault` for invalid shape (`Bind`), absent handles (`Closed`),
/// forbidden owner-thread reentry or mode conflicts (`Busy`), provider errors, or a worker that
/// stops before replying (`Transport`). Queue-drain cancellation/closure can be generic leaf
/// errors instead of database faults. A recognized route always returns `Some`, even on failure.
/// Provider effects already performed are not generally undone on error; owned transactions
/// provide the explicit rollback boundary. Worker panics are not resumed on the waiting caller.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if !is_route(route) {
        return None;
    }
    let result = if route == ROUTE_OPEN {
        open(args)
    } else {
        let handle = match handle_argument(route, args) {
            Ok(handle) => handle,
            Err(error) => return Some(Err(error)),
        };
        if session_owned_by_current_thread(handle) {
            // A synchronous request from the session's own owner thread can
            // never be answered: the owner is executing this caller. Refuse
            // instead of deadlocking on a reply the caller must deliver.
            return Some(Err(fault_error(DbFault::busy(
                route,
                "a session owner cannot serve its own request synchronously",
            ))));
        }
        let result = if route == ROUTE_CLOSE && is_closed_handle(handle) {
            Ok(Reply::Unit)
        } else {
            request_sync(handle, route, args.to_vec())
        };
        if route == ROUTE_CLOSE && !is_closed_handle(handle) {
            join_removed_session(handle);
        }
        result
    };
    Some(result)
}

/// Admit a database request without waiting for a session's queue to become writable.
///
/// Open spawns a short-lived opener; accepted existing-session requests run on their owner.
/// Unsupported routes, malformed arguments, absent handles, and full/disconnected session queues
/// are normally answered by the deferred worker. Thus `Ok(())` means delivery was arranged, not
/// that SQL succeeded. Successful close replies detach the registry entry before the callback but
/// are not a worker join or universal resource-destruction barrier: transaction-mode close can
/// reply before the connection is dropped. A rejected close leaves the live entry intact.
///
/// # Errors
///
/// Returns a `Transport` database fault if the opener cannot spawn or the deferred responder
/// cannot accept a result. On this immediate error the callback is dropped without invocation.
/// Later provider/admission failures are delivered to `reply`; worker or callback panics are
/// not caught. Concurrent teardown is also not synchronized with sender clones already acquired
/// by admission, so a request arriving after the final queue drain can lose its callback.
pub fn start(route: &str, args: Vec<Arg>, reply: ReplyCallback) -> Result<(), LeafError> {
    if !is_route(route) {
        return defer_reply(
            reply,
            Err(fault_error(DbFault::bind(
                route,
                "unsupported database route",
            ))),
        );
    }
    if route == ROUTE_OPEN {
        let builder = thread::Builder::new().name("faber-db-open".to_owned());
        return builder
            .spawn(move || reply(open(&args)))
            .map(|_| ())
            .map_err(|error| fault_error(DbFault::transport(ROUTE_OPEN, error.to_string())));
    }
    let handle = match handle_argument(route, &args) {
        Ok(handle) => handle,
        Err(error) => return defer_reply(reply, Err(error)),
    };
    if route == ROUTE_CLOSE && is_closed_handle(handle) {
        return defer_reply(reply, Ok(Reply::Unit));
    }
    let sender = match session_sender(handle, route) {
        Ok(sender) => sender,
        Err(error) => return defer_reply(reply, Err(error)),
    };
    let reply = if route == ROUTE_CLOSE {
        Box::new(move |result: Result<Reply, LeafError>| {
            // Only an accepted close detaches the registry entry: a rejected
            // close (a full command queue, for example) leaves the session
            // usable instead of stranding a live owner without its handle.
            if result.is_ok() {
                detach_session(handle);
            }
            reply(result);
        }) as ReplyCallback
    } else {
        reply
    };
    let command = SessionCommand::Request {
        route: route.to_owned(),
        args,
        reply,
    };
    match sender.try_send(command) {
        Ok(()) => Ok(()),
        Err(std::sync::mpsc::TrySendError::Full(command)) => match command {
            SessionCommand::Request { reply, .. } => defer_reply(
                reply,
                Err(fault_error(DbFault::busy(
                    route,
                    "database session command queue is full",
                ))),
            ),
            SessionCommand::Shutdown => Ok(()),
        },
        Err(std::sync::mpsc::TrySendError::Disconnected(command)) => match command {
            SessionCommand::Request { reply, .. } => defer_reply(
                reply,
                Err(fault_error(DbFault::closed(
                    route,
                    "database session is closed",
                ))),
            ),
            SessionCommand::Shutdown => Ok(()),
        },
    }
}

/// Detach all currently registered sessions, cancel/interrupt them, and wait for their owners.
///
/// Intended for a quiescent execution boundary: concurrent opens are not excluded. Blocking sends
/// and joins run outside the registry lock so callbacks may look up handles. The calling owner's
/// join is skipped, worker panics are ignored, and handle numbering is not reset. Call from an
/// external coordinator rather than a session callback: shutdown sends may wait for queue space.
pub fn reset_handles() {
    reset_registry();
}

/// Remove and cancel a session without waiting for its owner or any callback.
///
/// Sets the shared cancellation flag and interrupts current SQLite work; queued requests are
/// refused at subsequent dequeue checks. Cancellation is not atomic with starting an already
/// dequeued request. Detaching the join permits calls from a callback.
/// Repeating cancellation on a positive, previously allocated absent handle succeeds. This
/// acknowledges invalidation, not completed rollback, resource destruction, or callback delivery.
///
/// # Errors
///
/// Returns a `Closed` database fault if the handle is outside the registry's allocated range.
pub fn cancel(handle: i64) -> Result<(), LeafError> {
    cancel_session(handle)
}

/// Open/configure exactly one nonempty path before publishing its connection to a worker.
fn open(args: &[Arg]) -> Result<Reply, LeafError> {
    let path = match args {
        [Arg::Str(path)] if !path.is_empty() => path.clone(),
        [Arg::Str(_)] => return Err(fault_error(DbFault::bind(ROUTE_OPEN, "path is empty"))),
        _ => {
            return Err(fault_error(DbFault::bind(
                ROUTE_OPEN,
                "expected one path string",
            )));
        }
    };
    let connection = Connection::open(&path)
        .map_err(|error| fault_error(sqlite_fault(ROUTE_OPEN, Some(path.clone()), &error)))?;
    configure_connection(&connection, ROUTE_OPEN, Some(path.clone()))?;
    let handle = insert_session(path, connection)?;
    Ok(Reply::Int(handle))
}

/// Request a 250 ms busy timeout, WAL, NORMAL synchronization, and an 8 MiB page cache.
fn configure_connection(
    connection: &Connection,
    operation: &str,
    source: Option<String>,
) -> Result<(), LeafError> {
    // These are provider requests, not a verification of the effective journal mode: SQLite
    // can select a different mode for special databases such as `:memory:`.
    connection
        .busy_timeout(BUSY_TIMEOUT)
        .map_err(|error| fault_error(sqlite_fault(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "journal_mode", "WAL")
        .map_err(|error| fault_error(sqlite_fault(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "synchronous", "NORMAL")
        .map_err(|error| fault_error(sqlite_fault(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "cache_size", CACHE_SIZE_KIB)
        .map_err(|error| fault_error(sqlite_fault(operation, source, &error)))
}

/// Transfer work through the bounded owner channel and wait for one callback result.
fn request_sync(handle: i64, route: &str, args: Vec<Arg>) -> Result<Reply, LeafError> {
    let (sender, receiver) = sync_channel(1);
    let callback: ReplyCallback = Box::new(move |result| {
        if sender.send(result).is_err() {
            // The synchronous caller disappeared; the owner still drops its
            // SQLite resources when the command scope ends.
        }
    });
    let entry = session_sender(handle, route)?;
    entry
        .send(SessionCommand::Request {
            route: route.to_owned(),
            args,
            reply: callback,
        })
        .map_err(|_| fault_error(DbFault::closed(route, "database session is closed")))?;
    receiver.recv().map_err(|_| {
        fault_error(DbFault::transport(
            route,
            "database owner stopped before replying",
        ))
    })?
}

/// Check route-specific arity and a positive connection handle, not registry membership.
pub(crate) fn handle_argument(route: &str, args: &[Arg]) -> Result<i64, LeafError> {
    let expected = match route {
        ROUTE_EXECUTE | ROUTE_QUERY | ROUTE_PREPARE | ROUTE_PREPARED_CLOSE => 3,
        ROUTE_PREPARED_EXECUTE | ROUTE_PREPARED_RETURNING_ID => 4,
        ROUTE_BEGIN | ROUTE_COMMIT | ROUTE_ROLLBACK | ROUTE_TX_CLEANUP => 2,
        _ => 1,
    };
    if args.len() != expected {
        return Err(fault_error(DbFault::bind(
            route,
            "wrong database route argument count",
        )));
    }
    match args.first() {
        Some(Arg::Int(handle)) if *handle > 0 => Ok(*handle),
        Some(Arg::Int(_)) => Err(fault_error(DbFault::bind(route, "handle must be positive"))),
        _ => Err(fault_error(DbFault::bind(
            route,
            "first argument must be a handle",
        ))),
    }
}
