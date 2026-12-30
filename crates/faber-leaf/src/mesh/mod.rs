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
mod stream;
#[cfg(unix)]
mod types;
#[cfg(unix)]
mod wire;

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

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// Route names owned by the mesh routing leaf under `mesh:*`.
pub(crate) const ROUTES: &[&str] = &[
    "mesh:start_node",
    "mesh:stop_node",
    "mesh:addr",
    "mesh:set_default_node",
    "mesh:add_link",
    "mesh:drop_link",
    "mesh:set_endpoints",
    "mesh:endpoints",
    "mesh:add_route",
    "mesh:remove_route",
    "mesh:call_async",
    "mesh:cancel_call",
    "mesh:open",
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
pub(crate) fn static_route(route: &str) -> Option<&'static str> {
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
pub(crate) fn has_fallback_node() -> bool {
    dispatch::has_fallback_node()
}

/// Non-Unix fallback stub.
#[cfg(not(unix))]
#[must_use]
pub(crate) fn has_fallback_node() -> bool {
    false
}

/// Forward an unmatched scoped `@owner/pkg:*` route synchronously through the active mesh node.
#[cfg(unix)]
pub(crate) fn call_external_route(
    target_route: &str,
    opener: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    dispatch::call_external_route(target_route, opener)
}

/// Non-Unix fallback stub.
#[cfg(not(unix))]
pub(crate) fn call_external_route(
    _target_route: &str,
    _opener: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    None
}

/// Stop all active local mesh nodes between execution runs.
#[cfg(unix)]
pub fn reset_handles() {
    dispatch::stop_all_nodes();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
