//! Non-blocking HTTP/1.1 codec, RFC 6455 WebSocket framer, generational slab,
//! deadline timer heap, shrink-on-drain byte queue, cross-Unix socket/TLS
//! primitives, and the sharded HTTP/1.1, SSE, and WebSocket server reactor.

// Client reactor primitives land ahead of the client event-loop integration.

#[cfg(all(test, unix))]
#[path = "chaos_test.rs"]
mod chaos_tests;
mod client_args;
mod client_dns;
mod client_engine;
mod client_fsm;
mod client_io;
mod client_pool;
mod client_proto;
pub(crate) mod client_routes;
mod client_state;
mod client_types;
mod client_ws;
pub(crate) mod parser;
#[cfg(all(test, unix))]
#[path = "readiness_test.rs"]
mod readiness_tests;
pub(crate) mod server_engine;
pub(crate) mod server_engine_dispatch;
pub(crate) mod server_events;
pub(crate) mod server_routes;
pub(crate) mod server_shard;
pub(crate) mod server_shard_cmd;
pub(crate) mod server_shard_decode;
pub(crate) mod server_shard_io;
pub(crate) mod server_shard_ws;
#[cfg(test)]
#[path = "server_test.rs"]
mod server_tests;
pub(crate) mod server_transport;
pub(crate) mod server_types;
pub(crate) mod slab;
pub(crate) mod sys;
pub(crate) mod ws_codec;

#[cfg(unix)]
pub(crate) fn duration_to_wait_ms_ceil(dur: std::time::Duration) -> u64 {
    if dur.is_zero() {
        return 0;
    }
    let whole_ms = dur.as_secs().saturating_mul(1_000);
    let subsec_ms = u64::from(dur.subsec_nanos()).div_ceil(1_000_000);
    whole_ms.saturating_add(subsec_ms)
}

#[cfg(unix)]
pub(crate) fn deadline_wait_ms(deadline: std::time::Instant, now: std::time::Instant) -> u64 {
    duration_to_wait_ms_ceil(deadline.saturating_duration_since(now))
}

#[cfg(unix)]
pub(crate) use server_engine::{
    cancel_listener_readiness, rearm_listener_readiness, reset_server_handles, server_port,
    server_stop, subscribe_listener_readiness,
};
#[cfg(unix)]
pub(crate) use server_engine_dispatch::take_server_upgrade;
#[cfg(not(unix))]
pub(crate) fn subscribe_listener_readiness(
    _id: i64,
    _mode: crate::readiness::SubscriptionMode,
    _target: crate::readiness::WakeTarget,
) -> crate::readiness::RegisterStatus {
    crate::readiness::RegisterStatus::Closed
}
#[cfg(not(unix))]
pub(crate) fn rearm_listener_readiness(
    _id: i64,
    _lease: crate::readiness::SubscriptionLease,
) -> crate::readiness::RearmStatus {
    crate::readiness::RearmStatus::Closed
}
#[cfg(not(unix))]
pub(crate) fn cancel_listener_readiness(
    _id: i64,
    _lease: crate::readiness::SubscriptionLease,
) -> bool {
    false
}
#[cfg(not(unix))]
pub(crate) fn reset_server_handles() {}
#[cfg(not(unix))]
pub(crate) fn server_port(_id: i64) -> Option<u16> {
    None
}
#[cfg(not(unix))]
pub(crate) fn server_stop(_id: i64) -> bool {
    false
}
#[cfg(not(unix))]
pub(crate) fn take_server_upgrade(
    _request_id: &str,
) -> Option<Result<(crate::http::IoStream, Vec<(String, String)>), crate::error::LeafError>> {
    None
}
