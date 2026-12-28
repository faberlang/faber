//! Autonomous OSPF-lite Link-State + zero-copy multi-hop routing mesh (`faber:mesh/*`).
//!
//! Each node binds one Unix domain socket multiplexing peer links (`Hello { kind: "mesh" }`)
//! and admin control (`Hello { kind: "admin" }`), propagates Link-State Advertisements
//! (`Lsa`) with compact Database Description (`Dbd`) link-up sync, computes loop-free
//! shortest paths with zero-alloc reusable BFS buffers, and zero-copy splices transit
//! multi-hop conversations without decoding payload bytes or waking the host thread.

#[cfg(unix)]
mod admin;
#[cfg(unix)]
mod admin_ops;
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
#[path = "mesh_fallback_test.rs"]
mod fallback_tests;
#[cfg(test)]
#[path = "mesh_healing_test.rs"]
mod healing_tests;
#[cfg(test)]
#[path = "mesh_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// Route names owned by the mesh routing leaf under `mesh:*`.
pub(crate) const ROUTES: &[&str] = &[
    "mesh:start_node",
    "mesh:stop_node",
    "mesh:set_default_node",
    "mesh:add_link",
    "mesh:drop_link",
    "mesh:add_route",
    "mesh:remove_route",
    "mesh:call_async",
    "mesh:reply",
    "mesh:reply_error",
    "mesh:next_events",
    "mesh:routes",
    "mesh:stats",
    "mesh:admin_connect",
    "mesh:admin_disconnect",
    "mesh:admin_call",
    "mesh:admin_call_many",
];

/// Whether `route` belongs to the mesh routing leaf.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch a `mesh:*` route.
#[cfg(unix)]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    dispatch::serve(route, args)
}

/// Non-Unix stub rejecting `mesh:*` routes with `Unavailable`.
#[cfg(not(unix))]
pub fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if is_route(route) {
        Some(Err(LeafError::unavailable(
            route,
            "mesh UDS transport requires Unix",
        )))
    } else {
        None
    }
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

/// Stop all active local mesh nodes and disconnect admin clients between execution runs.
#[cfg(unix)]
pub fn reset_handles() {
    dispatch::stop_all_nodes();
    admin::reset_admin_handles();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
