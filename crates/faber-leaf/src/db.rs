//! Persistent SQLite resource owner shared by language runtimes.
//!
//! The leaf is split into three seams: [`fault`] owns the structured provider
//! wire, [`registry`] owns handles and session threads, and [`session`] owns
//! lexical `Connection`/`Statement`/`Rows` execution. This file is the route
//! facade shared by the runner and generated Rust.

#[cfg(test)]
#[path = "db_test.rs"]
mod tests;

#[cfg(test)]
#[path = "db2_test.rs"]
mod db2_tests;

mod fault;
mod registry;
pub(crate) mod session;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use fault::fault_error;
use registry::{
    SessionCommand, cancel as cancel_session, defer as defer_reply, detach_session, insert_session,
    is_closed_handle, join_removed_session, reset_handles as reset_registry,
    session_owned_by_current_thread, session_sender,
};
use rusqlite::Connection;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Duration;

pub use fault::DbFault;

pub(crate) const ROUTE_OPEN: &str = "db:open";
pub(crate) const ROUTE_EXECUTE: &str = "db:execute";
pub(crate) const ROUTE_QUERY: &str = "db:query";
pub(crate) const ROUTE_NEXT: &str = "db:next";
pub(crate) const ROUTE_CLOSE: &str = "db:close";
pub(crate) const ROUTE_BEGIN: &str = "db:begin";
pub(crate) const ROUTE_PREPARE: &str = "db:prepare";
pub(crate) const ROUTE_PREPARED_EXECUTE: &str = "db:prepared_execute";
pub(crate) const ROUTE_PREPARED_RETURNING_ID: &str = "db:prepared_returning_id";
pub(crate) const ROUTE_PREPARED_CLOSE: &str = "db:prepared_close";
pub(crate) const ROUTE_COMMIT: &str = "db:commit";
pub(crate) const ROUTE_ROLLBACK: &str = "db:rollback";
pub(crate) const ROUTE_TX_CLEANUP: &str = "db:tx_cleanup";
const BUSY_TIMEOUT: Duration = Duration::from_millis(250);
const CACHE_SIZE_KIB: i64 = -8_192;

/// A callback receives one asynchronous operation result. Session owners
/// invoke callbacks from their worker; `start` never invokes one inline.
pub type ReplyCallback = Box<dyn FnOnce(Result<Reply, LeafError>) + Send + 'static>;

/// Deliver a rejected asynchronous database request through the persistent
/// bounded control responder. It never invokes the callback inline.
///
/// # Errors
///
/// Returns a transport fault only when the persistent responder has stopped or
/// its bounded queue is full. In those cases the callback cannot be delivered.
pub fn defer(reply: ReplyCallback, result: Result<Reply, LeafError>) -> Result<(), LeafError> {
    defer_reply(reply, result)
}

/// Route names owned by this leaf. Typed schema admission belongs above this wire.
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

/// Whether `route` belongs to the database leaf.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Synchronous route entry used by the runner. Session work still executes on
/// the persistent owner; this function only waits for its response.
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

/// Start a route asynchronously. `db:open` uses one short-lived opener thread;
/// operations on an existing connection use its persistent session owner.
///
/// # Errors
///
/// Returns a structured database fault when the route, handle, or bounded
/// session queue cannot accept the request. A successful call invokes `reply`
/// asynchronously, including provider failures.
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

/// Close and join every session. The registry is detached before any send or
/// join, so callbacks cannot re-enter it while reset is waiting.
pub fn reset_handles() {
    reset_registry();
}

/// Cancel a database session without waiting for its owner or any callback.
/// This is an internal bridge primitive; public transaction ownership remains
/// a later DB2 surface.
/// # Errors
///
/// Returns Closed when the handle was never issued by this process.
pub fn cancel(handle: i64) -> Result<(), LeafError> {
    cancel_session(handle)
}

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
        .map_err(|error| fault_error(DbFault::sqlite(ROUTE_OPEN, Some(path.clone()), &error)))?;
    configure_connection(&connection, ROUTE_OPEN, Some(path.clone()))?;
    let handle = insert_session(path, connection)?;
    Ok(Reply::Int(handle))
}

fn configure_connection(
    connection: &Connection,
    operation: &str,
    source: Option<String>,
) -> Result<(), LeafError> {
    connection
        .busy_timeout(BUSY_TIMEOUT)
        .map_err(|error| fault_error(DbFault::sqlite(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "journal_mode", "WAL")
        .map_err(|error| fault_error(DbFault::sqlite(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "synchronous", "NORMAL")
        .map_err(|error| fault_error(DbFault::sqlite(operation, source.clone(), &error)))?;
    connection
        .pragma_update(None, "cache_size", CACHE_SIZE_KIB)
        .map_err(|error| fault_error(DbFault::sqlite(operation, source, &error)))
}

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
