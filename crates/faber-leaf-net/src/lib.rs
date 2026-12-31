//! Network, TLS, HTTP/1.1, WebSocket, multiplexed Unix-domain channel, and OSPF-lite mesh
//! native effect leaves shared by `faber-leaf` and CLI/package HTTP transports without pulling
//! in SQLite.

mod tls_roots;

/// Non-blocking cross-process Unix-domain multiplexed channels for `channel:*`.
pub mod channel;
/// HTTP/1.1 client/server resources for `http:*` and the Rust-only binary download API.
pub mod http;
/// Non-blocking HTTP/1.1 codec, WebSocket framer, slab/timer, and Unix socket/TLS primitives.
#[doc(hidden)]
pub mod http_reactor;
/// Autonomous OSPF-lite Link-State + zero-copy multi-hop routing mesh for `mesh:*`.
pub mod mesh;
/// Blocking TCP/TLS listeners and streams for `caelum:*`.
pub mod tcp;
/// WebSocket connection/framing routes, including upgrades of accepted HTTP request streams.
pub mod websocket;

pub use faber_channel_wire;
pub use faber_leaf_core::{
    Arg, FsError, FsErrorKind, LeafError, LeafErrorKind, Reply, TEST_LOCK, deadline_heap, entropy,
    error, reactor_wake, readiness, ready_queue, sha256, test_support, value,
};

#[cfg(test)]
pub(crate) fn normalize_route(route: &str) -> std::borrow::Cow<'_, str> {
    faber_leaf_routes::normalize_route(route)
}

#[cfg(test)]
pub(crate) fn is_route(route: &str) -> bool {
    let normalized = normalize_route(route);
    tcp::is_route(&normalized)
        || http::is_route(&normalized)
        || websocket::is_route(&normalized)
        || channel::is_route(&normalized)
        || mesh::is_route(&normalized)
}

#[cfg(test)]
pub(crate) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let normalized = normalize_route(route);
    let r = normalized.as_ref();
    tcp::serve(r, args)
        .or_else(|| http::serve(r, args))
        .or_else(|| websocket::serve(r, args))
        .or_else(|| channel::serve(r, args))
        .or_else(|| mesh::serve(r, args))
}

#[cfg(test)]
pub(crate) fn has_external_fallback(route: &str) -> bool {
    route.starts_with('@') && (channel::has_default_peer() || mesh::has_fallback_node())
}

#[cfg(test)]
pub(crate) fn serve_external_fallback(
    route: &str,
    args: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    if !route.starts_with('@') {
        return None;
    }
    channel::call_default_peer(route, args).or_else(|| mesh::call_external_route(route, args))
}

#[cfg(test)]
pub(crate) fn reset_execution_state() {
    tcp::reset_handles();
    http::reset_handles();
    websocket::reset_handles();
    channel::reset_handles();
    mesh::reset_handles();
}
