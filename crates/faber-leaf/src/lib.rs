//! Native effect implementations shared by the runner value model, the CLIF runtime, and
//! generated Rust runtimes.
//!
//! This crate accepts route strings and positional [`Arg`] values, and returns owned [`Reply`]
//! values or structured [`LeafError`] failures. No HIR/MIR nodes, arenas, or analysis tables cross
//! this boundary. The runner-value adapter in `radix-mir-values/src/routes.rs`, the generated Rust
//! adapter in the Rust emitter plugin's runtime, and the native conversation adapter in
//! `runtime/clif/src/sermo.rs` own conversion to runtime values and conversation-frame delivery.
//! Scheduling and cancellation policy belong to those hosts; the leaf modules own host resources.
//! This is an execution boundary, not a compiler analysis or code-generation phase.
//!
//! This file owns the common dispatch registry and execution-boundary reset. Each registry entry
//! pairs a pure membership test with a dispatcher; the leaf must keep both in agreement. Dispatch
//! uses exact names, returns the first recognized result, and leaves unknown routes as `None` for
//! the host to reject. Argument validation and resource-kind checks belong to the selected leaf.
//! Integer resource ids are leaf-local references, not ownership tokens: copying or dropping an
//! [`Arg`] or [`Reply`] neither duplicates nor closes the referenced resource.
//!
//! Serving a route can touch real files, console streams, processes, clocks, entropy, databases,
//! and networks. Calls are synchronous here, though individual leaves can use workers internally.
//! Errors are data, not compiler diagnostics; there is no sandbox or general rollback. Stateful
//! leaves use process-global storage, so hosts must quiesce work before [`reset_execution_state`]
//! and must not treat separate executions as isolated merely because they have separate callers.

mod error;
mod sha256;
mod tls_roots;
mod value;

/// Non-blocking cross-process Unix-domain multiplexed channels for `channel:*`.
pub mod channel;
/// Wall/process clocks and blocking sleep for `tempus:*`; civil datetime logic lives in Norma.
pub mod clock;
/// SQLite sessions, prepared statements, transactions, and structured database faults for `db:*`.
pub mod db;
/// Seedable random draws and OS-backed bytes/UUIDs for `aleator:*`.
pub mod entropy;
/// Filesystem and lexical path operations for `solum:*`, including owned file readers.
pub mod fs;
mod fs_lock;
/// HTTP/1.1 client/server resources for `http:*` and the Rust-only binary download API.
pub mod http;
/// Host snapshots for `machina:specimen`: cached replay or wait-bounded macOS collection.
pub mod machine;
/// Host-installed device capability provider and neutral carrier.
pub mod machine_capability;
/// Autonomous OSPF-lite Link-State + zero-copy multi-hop routing mesh for `mesh:*`.
pub mod mesh;
/// Child processes, environment reads, working directory, and program argv for `processus:*`.
/// Process exit belongs to the host adapter rather than this module's route dispatcher.
pub mod process;
/// Non-blocking `kqueue`/`epoll` supervised child-process pool backing `faber:process/pool_*`.
pub(crate) mod process_pool;
/// Console byte/text I/O, terminal size/raw/key controls, and terminal/EOF probes for
/// `consolum:*`, not the `print` statement.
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
    (channel::is_route, channel::serve),
    (mesh::is_route, mesh::serve),
];

/// Map a canonical `faber:<family>/<op>` built-in leaf route onto its internal leaf spelling,
/// leaving legacy `<prefix>:<op>` and unrecognized routes unchanged.
#[must_use]
pub fn normalize_route(route: &str) -> std::borrow::Cow<'_, str> {
    let Some(rest) = route.strip_prefix("faber:") else {
        return std::borrow::Cow::Borrowed(route);
    };
    let Some((family, op)) = rest.split_once('/') else {
        return std::borrow::Cow::Borrowed(route);
    };
    if op.is_empty() {
        return std::borrow::Cow::Borrowed(route);
    }
    if family == "fs" {
        return std::borrow::Cow::Borrowed(fs::legacy_route_for_op(op).unwrap_or(route));
    }
    if family == "machine" {
        return std::borrow::Cow::Borrowed(machine::legacy_route_for_op(op).unwrap_or(route));
    }
    let legacy_prefix = match family {
        "lock" => "seratura:",
        "package_fs" => "package_fs:",
        "console" | "stdio" => "consolum:",
        "process" => "processus:",
        "clock" => "tempus:",
        "entropy" => "aleator:",
        "tcp" => "caelum:",
        "http" => "http:",
        "websocket" => "websocket:",
        "db" => "db:",
        "channel" => "channel:",
        "mesh" => "mesh:",
        _ => return std::borrow::Cow::Borrowed(route),
    };
    std::borrow::Cow::Owned(format!("{legacy_prefix}{op}"))
}

/// Test whether a registered leaf claims this exact route name, without executing its effects.
///
/// Accepts both canonical `faber:<family>/<op>` built-in routes and legacy `<prefix>:<op>`
/// spellings. This does not validate an opener, confirm that a handle is live, or prove that the
/// host permits the operation. Unknown names return `false`; recognizing a prefix alone is
/// insufficient. Registration is independent of platform support: for example, machine collection
/// is claimed even on hosts where executing it returns an unavailable-capability error.
#[must_use]
pub fn is_route(route: &str) -> bool {
    let normalized = normalize_route(route);
    LEAVES.iter().any(|(is_route, _)| is_route(&normalized))
}

/// Dispatch a positional opener to the first leaf that recognizes `route`.
///
/// `args` must already be converted to [`Arg`] values with the chosen route's positional shape.
/// Unknown routes return `None`; `Some(Ok(reply))` transfers an owned [`Reply`] to the caller.
/// `Reply::Unit` means success without a content item, whereas `Reply::Nil` is explicit null data.
/// Other empty replies/lists retain their leaf-defined meaning; the host owns frame delivery.
/// Membership is not checked separately, so each leaf must decline unknown routes without effects.
/// Recognized routes can block and mutate real host resources; this call adds no sandbox,
/// cancellation, thread spawning, retry, or reset around the leaf operation.
///
/// # Errors
///
/// `Some(Err(error))` propagates the first recognized leaf's [`LeafError`] unchanged, including
/// malformed arguments, closed resources, unavailable capabilities, and host I/O/provider faults.
/// The host owns rendering or error-terminal delivery. Failure does not roll back prior effects
/// and does not cause dispatch to continue to another leaf.
///
/// # Panics
///
/// Leaf panics propagate unchanged; dispatch does not catch unwinding or turn allocation and
/// thread-creation failures into [`LeafError`]. Consult the selected module's `serve` contract
/// for route-specific panic conditions.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let normalized = normalize_route(route);
    LEAVES
        .iter()
        .find_map(|(_, serve)| serve(&normalized, args))
}

/// Whether an unmatched scoped route (`@owner/pkg:...`) currently has an active external
/// transport fallback (either a registered `faber:channel` default peer or an active
/// `faber:mesh` fallback node).
#[must_use]
pub fn has_external_fallback(route: &str) -> bool {
    route.starts_with('@') && (channel::has_default_peer() || mesh::has_fallback_node())
}

/// Forward an unmatched scoped route (`@owner/pkg:...`) over an active external transport
/// fallback, returning `None` when no fallback transport is registered.
///
/// Precedence: an explicit `faber:channel` default peer is checked first; when none is
/// registered, the active `faber:mesh` node (explicitly pinned via `mesh:set_default_node`,
/// or the sole running mesh node) forwards the call synchronously across the mesh.
pub fn serve_external_fallback(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if !route.starts_with('@') {
        return None;
    }
    channel::call_default_peer(route, args).or_else(|| mesh::call_external_route(route, args))
}

#[cfg(test)]
mod test_support;

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;

/// Serializes tests that mutate shared process-global leaf state.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Reset the listed stateful leaves between executions after all active work is quiescent.
///
/// Clear deterministic entropy, installed argv for the calling thread and process, registered
/// file readers, TCP/HTTP/WebSocket resources, the previous machine sample, and database sessions. Database
/// reset closes and joins its session owners, so this call can wait. Other threads' thread-local
/// argv, clock origin, child-process registry, working directory, environment, and completed
/// filesystem/network effects are not reset. This is resource cleanup, not a host-state rollback
/// or a general cancellation mechanism.
///
/// Resets run in the order below rather than as one atomic operation. In-flight network calls and
/// sampling workers are not stopped here and can publish state after a reset; serialize cleanup
/// with all users of these process-global leaves. Database teardown can wait for queue space and
/// session owners, so invoke this from an external coordinator, not a database callback. No
/// failures are returned; teardown does not restart the leaves' resource-id counters.
pub fn reset_execution_state() {
    entropy::reset_seed();
    process::reset_argv();
    process::reset_script_path();
    process_pool::reset_pool();
    tcp::reset_handles();
    fs_lock::reset();
    fs::reset_readers();
    http::reset_handles();
    machine::reset_previous();
    machine_capability::reset();
    websocket::reset_handles();
    channel::reset_handles();
    mesh::reset_handles();
    db::reset_handles();
}
