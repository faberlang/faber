//! Autonomous OSPF-lite Link-State + zero-copy multi-hop routing mesh (`faber:mesh/*`).
//!
//! Each node binds one Unix domain socket, TCP socket, TLS 1.3 / mTLS listener,
//! or RFC 6455 WebSocket (`ws://` / `wss://`) listener speaking
//! `Hello { kind: "mesh", node_id }` peer links, propagates Link-State
//! Advertisements (`Lsa`) with compact Database Description (`Dbd`) link-up sync,
//! computes loop-free shortest paths with zero-alloc reusable BFS buffers, and
//! zero-copy splices transit multi-hop RPCs and bidirectional streams without
//! decoding payload bytes or waking the host thread.

#[cfg(unix)]
mod cmds;
#[cfg(unix)]
mod dispatch;
#[cfg(unix)]
mod io;
#[cfg(unix)]
mod node;
#[cfg(unix)]
mod router;
#[cfg(unix)]
mod splice;
#[cfg(unix)]
pub mod ssh;
#[cfg(unix)]
mod stream;
#[cfg(unix)]
mod types;
#[cfg(unix)]
mod wire;

#[doc(hidden)]
pub mod names;

#[cfg(test)]
#[path = "mesh_dynamic_routes_test.rs"]
mod dynamic_routes_tests;
#[cfg(test)]
#[path = "mesh_edge_test.rs"]
mod edge_tests;
#[cfg(test)]
#[path = "mesh_endpoint_test.rs"]
mod endpoint_tests;
#[cfg(test)]
#[path = "mesh_fallback_test.rs"]
mod fallback_tests;
#[cfg(test)]
#[path = "mesh_healing_test.rs"]
mod healing_tests;
#[cfg(test)]
#[path = "mesh_readiness_test.rs"]
mod readiness_tests;
#[cfg(test)]
#[path = "mesh_ready_queue_test.rs"]
mod ready_queue_tests;
#[cfg(test)]
#[path = "mesh_stream_test.rs"]
mod stream_tests;
#[cfg(test)]
#[path = "mesh_test.rs"]
mod tests;
#[cfg(test)]
#[path = "mesh_transport_test.rs"]
mod transport_tests;
#[cfg(all(test, unix))]
#[path = "mesh_worker_terminal_test.rs"]
mod worker_terminal_tests;

#[cfg(unix)]
pub use types::{MeshReadinessFilter, MeshWait};

/// Predicate selecting which queued Mesh node events satisfy a readiness subscription.
#[cfg(not(unix))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshReadinessFilter {
    /// Ready when at least one server-side event (`request`, `inbound_send`,
    /// `inbound_done`, `inbound_cancel`, or `shutdown`) is queued.
    ServerOnly,
    /// Ready when any queued node event (server-side or client-side) is available.
    General,
}

#[cfg(not(unix))]
#[derive(Clone)]
pub struct MeshWait;

use crate::error::LeafError;
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};

/// Bind a cloneable wait attachment to a live Mesh node and readiness filter.
#[cfg(unix)]
pub fn bind_wait(handle_id: i64, filter: MeshReadinessFilter) -> Result<MeshWait, LeafError> {
    dispatch::bind_wait(handle_id, filter)
}

/// Non-Unix stub for attaching to a Mesh node.
#[cfg(not(unix))]
pub fn bind_wait(_handle_id: i64, _filter: MeshReadinessFilter) -> Result<MeshWait, LeafError> {
    Err(LeafError::unavailable(
        "mesh:next_events",
        "mesh transport requires Unix",
    ))
}

#[cfg(not(unix))]
impl MeshWait {
    pub fn drain(&self, _max_events: usize) -> Result<Vec<Reply>, LeafError> {
        Err(LeafError::unavailable(
            "mesh:next_events",
            "mesh transport requires Unix",
        ))
    }
    pub fn subscribe(&self, _mode: SubscriptionMode, _target: WakeTarget) -> RegisterStatus {
        RegisterStatus::Closed
    }
    pub fn rearm(&self, _lease: SubscriptionLease) -> RearmStatus {
        RearmStatus::Rejected
    }
    pub fn cancel(&self, _lease: SubscriptionLease) -> bool {
        false
    }
}

/// Route names owned by the mesh routing leaf under `mesh:*`.
pub(crate) const ROUTES: &[&str] = &[
    "mesh:start_node",
    "mesh:stop_node",
    "mesh:addr",
    "mesh:set_default_node",
    "mesh:add_link",
    "mesh:add_link_ssh",
    "mesh:accept_link_ssh",
    "mesh:drop_link",
    "mesh:set_endpoints",
    "mesh:endpoints",
    "mesh:configure_names",
    "mesh:set_names",
    "mesh:clear_names",
    "mesh:resolve_name",
    "mesh:add_route",
    "mesh:remove_route",
    "mesh:call_async",
    "mesh:call_named",
    "mesh:cancel_call",
    "mesh:open",
    "mesh:open_named",
    "mesh:send",
    "mesh:finish_send",
    "mesh:close",
    "mesh:reply",
    "mesh:reply_error",
    "mesh:push_item",
    "mesh:finish",
    "mesh:next_events",
    "mesh:routes",
    "mesh:stats",
];

/// Look up the static route name owned by the mesh routing leaf.
#[doc(hidden)]
pub fn static_route(route: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|&candidate| candidate == route)
}

/// Whether `route` belongs to the mesh routing leaf.
#[must_use]
pub fn is_route(route: &str) -> bool {
    static_route(route).is_some()
}

/// Dispatch a `mesh:*` route.
#[cfg(unix)]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    dispatch::serve(route, args)
}

/// Non-Unix stub rejecting `mesh:*` routes with `Unavailable`.
#[cfg(not(unix))]
pub fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let static_route = static_route(route)?;
    Some(Err(LeafError::unavailable(
        static_route,
        "mesh transport requires Unix",
    )))
}

/// Whether an active local mesh node is registered to forward unmatched scoped `@owner/pkg:*` routes.
#[cfg(unix)]
#[must_use]
#[doc(hidden)]
pub fn has_fallback_node() -> bool {
    dispatch::has_fallback_node()
}

/// Non-Unix fallback stub.
#[cfg(not(unix))]
#[must_use]
#[doc(hidden)]
pub fn has_fallback_node() -> bool {
    false
}

/// Forward an unmatched scoped `@owner/pkg:*` route synchronously through the active mesh node.
#[cfg(unix)]
#[doc(hidden)]
pub fn call_external_route(target_route: &str, opener: &[Arg]) -> Option<Result<Reply, LeafError>> {
    dispatch::call_external_route(target_route, opener)
}

/// Non-Unix fallback stub.
#[cfg(not(unix))]
#[doc(hidden)]
pub fn call_external_route(
    _target_route: &str,
    _opener: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    None
}

/// Register a filtered readiness subscription on the event queue of Mesh node `node_id`.
///
/// Readiness checks never consume events or grant stream credit (`WindowUpdate`).
/// Notifications are delivered strictly after releasing the node event-queue lock.
#[cfg(unix)]
#[must_use]
pub fn subscribe_readiness(
    node_id: i64,
    filter: MeshReadinessFilter,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    dispatch::subscribe_readiness(node_id, filter, mode, target)
}

/// Non-Unix stub returning [`RegisterStatus::Closed`].
#[cfg(not(unix))]
#[must_use]
pub fn subscribe_readiness(
    _node_id: i64,
    _filter: MeshReadinessFilter,
    _mode: SubscriptionMode,
    _target: WakeTarget,
) -> RegisterStatus {
    RegisterStatus::Closed
}

/// Re-arm a persistent Mesh readiness subscription when no matching events are queued.
///
/// Returns [`RearmStatus::Ready`] without re-arming if matching events remain queued so callers
/// drain again without losing a wakeup.
#[cfg(unix)]
#[must_use]
pub fn rearm_readiness(
    node_id: i64,
    lease: SubscriptionLease,
    filter: MeshReadinessFilter,
) -> RearmStatus {
    dispatch::rearm_readiness(node_id, lease, filter)
}

/// Non-Unix stub returning [`RearmStatus::Rejected`].
#[cfg(not(unix))]
#[must_use]
pub fn rearm_readiness(
    _node_id: i64,
    _lease: SubscriptionLease,
    _filter: MeshReadinessFilter,
) -> RearmStatus {
    RearmStatus::Rejected
}

/// Cancel a Mesh readiness subscription on node `node_id`.
///
/// Returns `false` if `node_id` is unknown or `lease` is stale or already cancelled.
#[cfg(unix)]
#[must_use]
pub fn cancel_readiness(node_id: i64, lease: SubscriptionLease) -> bool {
    dispatch::cancel_readiness(node_id, lease)
}

/// Non-Unix stub returning `false`.
#[cfg(not(unix))]
#[must_use]
pub fn cancel_readiness(_node_id: i64, _lease: SubscriptionLease) -> bool {
    false
}

/// Stop all active local mesh nodes between execution runs.
#[cfg(unix)]
pub fn reset_handles() {
    dispatch::stop_all_nodes();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
