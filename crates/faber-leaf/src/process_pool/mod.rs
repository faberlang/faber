//! Non-blocking supervised child-process pool exposed through `faber:process/pool_*`.
//!
//! Spawns one lazily initialized background `kqueue`/`epoll` reactor thread
//! ([`engine`]) on Unix hosts and returns `LeafErrorKind::Unavailable` on
//! non-Unix hosts. Calling [`reset_pool`] tears down any live children and
//! clears queued events between test/execution boundaries.

#[cfg(unix)]
mod engine;

#[cfg(test)]
#[path = "process_pool_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};

/// Route suffixes owned by the process pool under the `processus:` namespace.
pub(crate) const ROUTES: &[&str] = &[
    "processus:pool_spawn",
    "processus:pool_list",
    "processus:pool_replay",
    "processus:pool_send",
    "processus:pool_eof",
    "processus:pool_signal",
    "processus:pool_cancel",
    "processus:pool_ack",
    "processus:pool_next_events",
    "processus:pool_shutdown",
];

#[cfg(unix)]
mod unix_client;

/// Look up the static route name owned by the process pool leaf.
pub(crate) fn static_route(route: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|&candidate| candidate == route)
}

/// Dispatch a `processus:pool_*` route.
#[cfg(unix)]
pub(crate) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    unix_client::serve(route, args)
}

/// Non-Unix stub rejecting `processus:pool_*` with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let static_route = static_route(route)?;
    Some(Err(LeafError::unavailable(
        static_route,
        "non-blocking process pool requires Unix",
    )))
}

/// Reset process-pool state between test or execution runs.
#[cfg(unix)]
pub(crate) fn reset_pool() {
    unix_client::reset_pool();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub(crate) fn reset_pool() {}

/// Subscribe to supervised process pool event-queue readiness.
#[cfg(unix)]
pub(crate) fn subscribe_readiness(
    mode: SubscriptionMode,
    target: WakeTarget,
) -> Result<RegisterStatus, LeafError> {
    unix_client::subscribe_readiness(mode, target)
}

/// Non-Unix stub rejecting pool readiness subscriptions with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn subscribe_readiness(
    _mode: SubscriptionMode,
    _target: WakeTarget,
) -> Result<RegisterStatus, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

/// Re-arm a persistent supervised process pool readiness subscription.
#[cfg(unix)]
pub(crate) fn rearm_readiness(lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
    unix_client::rearm_readiness(lease)
}

/// Non-Unix stub rejecting pool readiness re-arm with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn rearm_readiness(_lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

/// Cancel a live supervised process pool readiness subscription.
#[cfg(unix)]
pub(crate) fn cancel_readiness(lease: SubscriptionLease) -> Result<bool, LeafError> {
    unix_client::cancel_readiness(lease)
}

/// Non-Unix stub rejecting pool readiness cancellation with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn cancel_readiness(_lease: SubscriptionLease) -> Result<bool, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

#[cfg(all(test, unix))]
pub(super) fn readiness_stats() -> Option<crate::readiness::HubStats> {
    unix_client::readiness_stats()
}

#[cfg(unix)]
pub use unix_client::PoolWait;

#[cfg(unix)]
pub(crate) fn bind_pool_wait() -> Result<PoolWait, LeafError> {
    unix_client::bind_pool_wait()
}

/// A process pool wait attachment on unsupported platforms.
#[cfg(not(unix))]
#[derive(Clone)]
pub struct PoolWait;

#[cfg(not(unix))]
impl PoolWait {
    /// Drain events from the attachment.
    pub fn drain(&self, _max_events: usize) -> Result<Vec<Reply>, LeafError> {
        Err(LeafError::unavailable(
            "processus:pool_next_events",
            "non-blocking process pool requires Unix",
        ))
    }
    /// Subscribe to readiness.
    pub fn subscribe(&self, _mode: SubscriptionMode, _target: WakeTarget) -> RegisterStatus {
        RegisterStatus::Closed
    }
    /// Rearm a subscription.
    pub fn rearm(&self, _lease: SubscriptionLease) -> RearmStatus {
        RearmStatus::Closed
    }
    /// Cancel a subscription.
    pub fn cancel(&self, _lease: SubscriptionLease) -> bool {
        false
    }
}

#[cfg(not(unix))]
pub(crate) fn bind_pool_wait() -> Result<PoolWait, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}
