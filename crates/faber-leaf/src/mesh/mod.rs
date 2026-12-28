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
#[path = "mesh_edge_test.rs"]
mod edge_tests;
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
    "mesh:add_link",
    "mesh:drop_link",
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

/// Stop all active local mesh nodes and disconnect admin clients between execution runs.
#[cfg(unix)]
pub fn reset_handles() {
    dispatch::stop_all_nodes();
    admin::reset_admin_handles();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
