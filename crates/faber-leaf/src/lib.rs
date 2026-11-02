//! Native effect implementations shared by the MIR interpreter and generated Rust runtime.
//!
//! This crate accepts route strings and positional [`Arg`] values, and returns owned [`Reply`]
//! values or structured [`LeafError`] failures. No HIR/MIR nodes, arenas, or analysis tables cross
//! this boundary. The interpreter adapter in `radix-mir-runner/src/routes.rs` and the generated
//! runtime adapter in `runtime/rust/src/leaf.rs` own conversion to runtime values, scheduling,
//! cancellation policy, and conversation-frame delivery; the leaf modules own host resources.
//!
//! This file owns the common dispatch registry and execution-boundary reset. Each registry entry
//! pairs a pure membership test with a dispatcher; the leaf must keep both in agreement. Dispatch
//! uses exact names, returns the first recognized result, and leaves unknown routes as `None` for
//! the host to reject. Argument validation and resource-kind checks belong to the selected leaf.
//!
//! Serving a route can touch real files, console streams, processes, clocks, entropy, databases,
//! and networks. Calls are synchronous here, though individual leaves can use workers internally.
//! Errors are data, not compiler diagnostics; there is no sandbox or general rollback. Stateful
//! leaves use process-global storage, so hosts must quiesce work before [`reset_execution_state`]
//! and must not treat separate executions as isolated merely because they have separate callers.

mod error;
mod sha256;
mod value;

/// Wall/process clocks and blocking sleep for `tempus:*`; civil datetime logic lives in Norma.
pub mod clock;
/// SQLite sessions, prepared statements, transactions, and structured database faults for `db:*`.
pub mod db;
/// Seedable random draws and OS-backed bytes/UUIDs for `aleator:*`.
pub mod entropy;
/// Filesystem and lexical path operations for `solum:*`, without persistent open-file handles.
pub mod fs;
/// HTTP/1.1 client/server resources for `http:*` and the Rust-only binary download API.
pub mod http;
/// Host machine snapshots for `machina:*`, with deadline-bounded sampling and cached results.
pub mod machine;
/// Child processes, environment reads, working directory, and program argv for `processus:*`.
/// Process exit belongs to the host adapter rather than this module's route dispatcher.
pub mod process;
/// Console byte/text I/O and terminal/EOF probes for `consolum:*`, not the `print` statement.
pub mod stdio;
/// Blocking TCP/TLS listeners and streams for `caelum:*`.
pub mod tcp;
/// WebSocket connection/framing routes, including upgrades of accepted HTTP request streams.
pub mod websocket;

/// Error identities and structured failure records, defined in the internal `error` module.
/// `FsError` and `FsErrorKind` are compatibility aliases for the shared leaf error types.
pub use error::{FsError, FsErrorKind, LeafError, LeafErrorKind};
/// Owned positional input and result carriers, defined in the internal `value` module.
/// Runtime adapters translate these carriers; the crate does not borrow their runtime containers.
pub use value::{Arg, Reply};

/// Name test a leaf exposes; a pure lookup that runs no effect.
type LeafIsRoute = fn(&str) -> bool;

/// Synchronous dispatcher: None declines ownership; Some includes either success or failure.
/// A recognized failure must not be mistaken for a reason to try a different provider.
type LeafServe = fn(&str, &[Arg]) -> Option<Result<Reply, LeafError>>;

/// Common dispatch order. Each pair must agree on exact route ownership; the two entry points
/// traverse different members of the pair, so registration alone cannot enforce that agreement.
/// First-match semantics make overlapping route names order-sensitive.
const LEAVES: &[(LeafIsRoute, LeafServe)] = &[
    (db::is_route, db::serve),
    (fs::is_route, fs::serve),
    (stdio::is_route, stdio::serve),
    (process::is_route, process::serve),
    (clock::is_route, clock::serve),
    (entropy::is_route, entropy::serve),
    (tcp::is_route, tcp::serve),
    (http::is_route, http::serve),
    (machine::is_route, machine::serve),
    (websocket::is_route, websocket::serve),
];

/// Test whether a registered leaf claims this exact route name, without executing its effects.
///
/// This does not validate an opener, confirm that a handle is live, or prove that the host permits
/// the operation. Unknown names return `false`; recognizing a prefix alone is insufficient.
#[must_use]
pub fn is_route(route: &str) -> bool {
    LEAVES.iter().any(|(is_route, _)| is_route(route))
}

/// Dispatch a positional opener to the first leaf that recognizes `route`.
///
/// `args` must already be converted to [`Arg`] values with the chosen route's positional shape.
/// Unknown routes return `None`; `Some(Ok(reply))` transfers an owned [`Reply`] to the caller.
/// Empty replies/lists retain their leaf-defined meaning; the host decides how to deliver frames.
/// Membership is not checked separately, so each leaf must decline unknown routes without effects.
/// Recognized routes can block and mutate real host resources; this call adds no sandbox,
/// cancellation, thread spawning, retry, or reset around the leaf operation.
///
/// # Errors
///
/// `Some(Err(error))` propagates the first recognized leaf's [`LeafError`] unchanged, including
/// malformed arguments, closed resources, unavailable capabilities, and host I/O/provider faults.
/// The host owns rendering or error-terminal delivery. Failure does not roll back prior effects
/// and does not cause dispatch to continue to another leaf. Leaf panics are not caught here.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    LEAVES.iter().find_map(|(_, serve)| serve(route, args))
}

#[cfg(test)]
#[path = "go_registry_test.rs"]
mod go_registry_test;

#[cfg(test)]
mod test_support;

/// Serializes tests that mutate shared process-global leaf state.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Reset the listed stateful leaves between executions after all active work is quiescent.
///
/// Clear deterministic entropy, installed argv for the calling thread and process, registered
/// TCP/HTTP/WebSocket resources, the previous machine sample, and database sessions. Database
/// reset closes and joins its session owners, so this call can wait. Other threads' thread-local
/// argv, clock origin, child-process registry, working directory, environment, and completed
/// filesystem/network effects are not reset. This is resource cleanup, not a host-state rollback
/// or a general cancellation mechanism.
///
/// Resets run in the order below rather than as one atomic operation. In-flight calls and sampling
/// workers are not stopped here and can publish state after a reset; serialize execution-boundary
/// cleanup with all users of these process-global leaves. No failures are returned.
pub fn reset_execution_state() {
    entropy::reset_seed();
    process::reset_argv();
    tcp::reset_handles();
    http::reset_handles();
    machine::reset_previous();
    websocket::reset_handles();
    db::reset_handles();
}
