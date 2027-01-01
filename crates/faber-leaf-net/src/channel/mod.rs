//! Non-blocking Unix-domain, TCP, TLS 1.3 / mTLS, and WebSocket (`ws://` / `wss://`)
//! multiplexed client & server channels (`faber:channel/*`).
//!
//! Speaks the canonical `FCH1` wire format (`crates/faber-channel-wire`) over
//! one lazily started `kqueue`/`epoll` background reactor thread. Supports both
//! outbound peer connections (`connect`, `discover`, `call`, `open`, `send`, `close`)
//! and inbound listeners (`listen`, `listener_addr`, `stop_listen`, `reply`,
//! `reply_error`, `push_item`, `finish`) with peer-UID verification on Unix sockets,
//! optional TLS 1.3 / mTLS with SHA-256 certificate pinning, RFC 6455 WebSocket
//! upgrades with custom headers, and credit-paced flow control.

#[cfg(unix)]
mod client;
pub(crate) mod codec;
#[cfg(unix)]
pub(crate) mod conn;
#[cfg(unix)]
mod dispatch;
#[cfg(unix)]
mod engine;
#[cfg(unix)]
mod rx;
#[cfg(unix)]
mod server;
mod stream;
#[cfg(unix)]
pub(crate) mod tls;
#[cfg(unix)]
pub(crate) mod transport;
#[cfg(unix)]
mod types;
#[cfg(unix)]
pub(crate) mod ws;

#[cfg(test)]
#[path = "channel_backpressure_test.rs"]
mod backpressure_tests;
#[cfg(test)]
#[path = "readiness_test.rs"]
mod readiness_tests;
#[cfg(test)]
#[path = "ready_read_test.rs"]
mod ready_read_tests;
#[cfg(test)]
#[path = "channel_recovery_test.rs"]
mod recovery_tests;
#[cfg(test)]
#[path = "stream_test.rs"]
mod stream_tests;
#[cfg(test)]
#[path = "channel_test.rs"]
mod tests;
#[cfg(test)]
#[path = "transport_test.rs"]
pub(crate) mod transport_tests;
#[cfg(all(test, unix))]
#[path = "channel_wait_test.rs"]
mod wait_tests;
#[cfg(test)]
#[path = "ws_test.rs"]
mod ws_tests;

pub use stream::{ChannelStream, StreamEvent, open_external_stream, stream_error};
#[cfg(unix)]
pub use types::ChannelReadinessFilter;
#[cfg(unix)]
pub use unix_client::ChannelWait;

/// Predicate selecting which queued channel events satisfy a readiness subscription.
#[cfg(not(unix))]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChannelReadinessFilter {
    /// Ready when at least one `"inbound_open"` event for the named listener is queued.
    Listener(String),
    /// Ready when at least one event not owned by a managed listener is queued.
    Unmanaged,
}

#[cfg(not(unix))]
#[derive(Clone, Debug)]
pub struct ChannelWait;

#[cfg(not(unix))]
impl ChannelWait {
    pub fn drain(&self, _max_events: usize) -> Result<Vec<Reply>, LeafError> {
        Ok(Vec::new())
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

use crate::error::LeafError;
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};

/// Route names owned by the channel transport leaf under `channel:*`.
pub(crate) const ROUTES: &[&str] = &[
    "channel:connect",
    "channel:disconnect",
    "channel:discover",
    "channel:call",
    "channel:open",
    "channel:send",
    "channel:close",
    "channel:next_events",
    "channel:listen",
    "channel:listener_addr",
    "channel:stop_listen",
    "channel:reply",
    "channel:reply_error",
    "channel:push_item",
    "channel:finish",
    "channel:set_default_peer",
];

/// Look up the static route name owned by the channel transport leaf.
#[doc(hidden)]
pub fn static_route(route: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|&candidate| candidate == route)
}

/// Whether `route` belongs to the channel transport leaf.
#[must_use]
pub fn is_route(route: &str) -> bool {
    static_route(route).is_some()
}

#[cfg(unix)]
mod unix_client {
    use super::engine::run_channel_thread;
    use super::types::{ChannelCmd, ChannelReadinessFilter, EventInbox};
    use crate::error::LeafError;
    use crate::reactor_wake::{CommandSender, wake_channel};
    use crate::readiness::{
        RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
    };
    use faber_channel_wire::Value;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
    use std::time::{Duration, Instant};

    pub(super) struct ChannelClient {
        cmd_sender: CommandSender<ChannelCmd>,
        events: Arc<(Mutex<EventInbox>, Condvar)>,
        default_peer: Mutex<Option<String>>,
    }

    /// Cloneable, source-bound nonblocking handle to the channel event inbox.
    #[derive(Clone)]
    pub struct ChannelWait {
        pub(super) events: Arc<(Mutex<EventInbox>, Condvar)>,
        pub(super) filter: ChannelReadinessFilter,
        pub(super) generation: u64,
        pub(super) listener_identity: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    impl ChannelWait {
        pub(super) fn valid(&self, inbox: &EventInbox) -> bool {
            inbox.generation == self.generation
                && match (&self.filter, self.listener_identity.as_ref()) {
                    (ChannelReadinessFilter::Listener(name), Some(identity)) => {
                        identity.load(Ordering::Acquire)
                            && (inbox
                                .listener_identities
                                .get(name)
                                .is_some_and(|current| Arc::ptr_eq(current, &identity))
                                || inbox.listener_identities.get(name).is_none()
                                    && inbox
                                        .pending_listener_identities
                                        .get(name)
                                        .and_then(std::sync::Weak::upgrade)
                                        .is_some_and(|current| Arc::ptr_eq(&current, &identity)))
                    }
                    _ => true,
                }
        }

        pub(super) fn should_wait(&self, inbox: &EventInbox) -> bool {
            self.valid(inbox) && !inbox.is_ready(&self.filter)
        }

        /// Consume up to `max_events` matching events without waiting.
        pub fn drain(&self, max_events: usize) -> Result<Vec<crate::Reply>, LeafError> {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !self.valid(&inbox) {
                return Ok(Vec::new());
            }
            let (events, grants) = match &self.filter {
                ChannelReadinessFilter::Listener(name) => {
                    inbox.pop_listener_batch(name, max_events)
                }
                ChannelReadinessFilter::Unmanaged => inbox.pop_batch(max_events),
            };
            drop(inbox);
            if !grants.is_empty()
                && let Some(Ok(client)) = CLIENT.get()
            {
                drop(client.send_cmd(ChannelCmd::GrantCredit { grants }));
            }
            Ok(events
                .into_iter()
                .map(super::codec::value_to_reply)
                .collect())
        }

        /// Register a readiness notification while retaining this source identity.
        pub fn subscribe(&self, mode: SubscriptionMode, target: WakeTarget) -> RegisterStatus {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !self.valid(&inbox) {
                return RegisterStatus::Closed;
            }
            inbox.subscribe_readiness(&self.filter, mode, target)
        }

        /// Rearm a persistent readiness subscription on this source.
        pub fn rearm(&self, lease: SubscriptionLease) -> RearmStatus {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !self.valid(&inbox) {
                return RearmStatus::Closed;
            }
            inbox.rearm_readiness(lease, &self.filter)
        }

        /// Cancel a readiness subscription on this source.
        pub fn cancel(&self, lease: SubscriptionLease) -> bool {
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            self.valid(&inbox) && inbox.cancel_readiness(lease, &self.filter)
        }
    }

    impl Drop for ChannelWait {
        fn drop(&mut self) {
            let (ChannelReadinessFilter::Listener(name), Some(identity)) =
                (&self.filter, self.listener_identity.as_ref())
            else {
                return;
            };
            let (lock, _) = &*self.events;
            let mut inbox = match lock.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if Arc::strong_count(identity) != 1 {
                return;
            }
            if inbox
                .pending_listener_identities
                .get(name)
                .and_then(std::sync::Weak::upgrade)
                .is_some_and(|pending| Arc::ptr_eq(&pending, identity))
            {
                inbox.pending_listener_identities.remove(name);
            }
        }
    }

    static CLIENT: OnceLock<Result<ChannelClient, String>> = OnceLock::new();

    impl ChannelClient {
        fn start() -> Result<Self, String> {
            let (cmd_sender, mut cmd_receiver) =
                wake_channel::<ChannelCmd>().map_err(|err| format!("channel wake pipe: {err}"))?;
            let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
            let events_bg = Arc::clone(&events);

            if let Err(err) = std::thread::Builder::new()
                .name("faber-channel".to_owned())
                .spawn(move || run_channel_thread(&mut cmd_receiver, events_bg))
            {
                cmd_sender.close_write_fd();
                return Err(format!("spawn faber-channel: {err}"));
            }

            Ok(Self {
                cmd_sender,
                events,
                default_peer: Mutex::new(None),
            })
        }

        pub(super) fn send_cmd(&self, cmd: ChannelCmd) -> Result<(), String> {
            if self.cmd_sender.send(cmd).is_accepted() {
                Ok(())
            } else {
                Err("channel reactor stopped".to_owned())
            }
        }

        pub(super) fn subscribe_readiness(
            &self,
            filter: &ChannelReadinessFilter,
            mode: SubscriptionMode,
            target: WakeTarget,
        ) -> RegisterStatus {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.subscribe_readiness(filter, mode, target)
        }

        pub(super) fn rearm_readiness(
            &self,
            lease: SubscriptionLease,
            filter: &ChannelReadinessFilter,
        ) -> RearmStatus {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.rearm_readiness(lease, filter)
        }

        pub(super) fn cancel_readiness(
            &self,
            lease: SubscriptionLease,
            filter: &ChannelReadinessFilter,
        ) -> bool {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.cancel_readiness(lease, filter)
        }

        pub(super) fn next_events_filtered(
            &self,
            timeout_ms: i64,
            max_batch: usize,
            listener: Option<&str>,
        ) -> Vec<Value> {
            let (lock, cvar) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let filter = match listener {
                Some(name) => ChannelReadinessFilter::Listener(name.to_owned()),
                None => ChannelReadinessFilter::Unmanaged,
            };
            let listener_identity = match &filter {
                ChannelReadinessFilter::Listener(name) => Some(guard.bind_listener_identity(name)),
                ChannelReadinessFilter::Unmanaged => None,
            };
            let wait = ChannelWait {
                events: Arc::clone(&self.events),
                filter,
                generation: guard.generation,
                listener_identity,
            };
            let should_wait = |inbox: &EventInbox| wait.should_wait(inbox);
            if should_wait(&guard) && timeout_ms != 0 {
                if timeout_ms < 0 {
                    while should_wait(&guard) {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                } else if let Ok(ms) = u64::try_from(timeout_ms) {
                    let deadline = Instant::now() + Duration::from_millis(ms);
                    while should_wait(&guard) {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        if rem.is_zero() {
                            break;
                        }
                        let (g, res) = match cvar.wait_timeout(guard, rem) {
                            Ok(pair) => pair,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        guard = g;
                        if res.timed_out() {
                            break;
                        }
                    }
                }
            }
            if !wait.valid(&guard) {
                drop(guard);
                drop(wait);
                return Vec::new();
            }
            let (out, grants) = match listener {
                Some(name) => guard.pop_listener_batch(name, max_batch),
                None => guard.pop_batch(max_batch),
            };
            drop(guard);
            drop(wait);
            if !grants.is_empty() {
                drop(self.send_cmd(ChannelCmd::GrantCredit { grants }));
            }
            out
        }
    }

    pub(super) fn client(route: &'static str) -> Result<&'static ChannelClient, LeafError> {
        match CLIENT.get_or_init(ChannelClient::start) {
            Ok(c) => Ok(c),
            Err(msg) => Err(LeafError::unavailable(route, msg.clone())),
        }
    }

    pub(super) fn bind_wait(filter: ChannelReadinessFilter) -> Result<ChannelWait, LeafError> {
        let ch = client("channel:wait")?;
        let (lock, _) = &*ch.events;
        let mut inbox = match lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let listener_identity = match &filter {
            ChannelReadinessFilter::Listener(name) => Some(inbox.bind_listener_identity(name)),
            ChannelReadinessFilter::Unmanaged => None,
        };
        Ok(ChannelWait {
            events: Arc::clone(&ch.events),
            filter,
            generation: inbox.generation,
            listener_identity,
        })
    }

    pub(super) fn set_default_peer(
        route: &'static str,
        peer: Option<String>,
    ) -> Result<(), LeafError> {
        let ch = client(route)?;
        let mut guard = match ch.default_peer.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = peer;
        Ok(())
    }

    pub(super) fn default_peer_name() -> Option<String> {
        let ch = CLIENT.get()?.as_ref().ok()?;
        let guard = match ch.default_peer.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    pub(super) fn subscribe_readiness(
        filter: &ChannelReadinessFilter,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let Ok(ch) = client("channel:readiness") else {
            return RegisterStatus::Closed;
        };
        ch.subscribe_readiness(filter, mode, target)
    }

    pub(super) fn rearm_readiness(
        lease: SubscriptionLease,
        filter: &ChannelReadinessFilter,
    ) -> RearmStatus {
        let Some(Ok(ch)) = CLIENT.get() else {
            return RearmStatus::Rejected;
        };
        ch.rearm_readiness(lease, filter)
    }

    pub(super) fn cancel_readiness(
        lease: SubscriptionLease,
        filter: &ChannelReadinessFilter,
    ) -> bool {
        let Some(Ok(ch)) = CLIENT.get() else {
            return false;
        };
        ch.cancel_readiness(lease, filter)
    }

    /// Close all active channel peers, listeners, and queued events between execution runs.
    pub(super) fn reset_handles() {
        if let Some(Ok(ch)) = CLIENT.get() {
            let mut guard = match ch.default_peer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = None;
            drop(guard);
            let (tx, rx) = mpsc::channel();
            if ch.send_cmd(ChannelCmd::Reset { tx }).is_ok() {
                rx.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
    }
}

/// Dispatch a `channel:*` route.
#[cfg(unix)]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    dispatch::serve(route, args)
}

/// Non-Unix stub rejecting `channel:*` routes with `Unavailable`.
#[cfg(not(unix))]
pub fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let static_route = static_route(route)?;
    Some(Err(LeafError::unavailable(
        static_route,
        "channel UDS transport requires Unix",
    )))
}

/// Whether a default fallback peer is currently registered for unmatched scoped routes.
#[cfg(unix)]
#[must_use]
pub fn has_default_peer() -> bool {
    unix_client::default_peer_name().is_some()
}

/// Non-Unix stub returning `false`.
#[cfg(not(unix))]
#[must_use]
pub const fn has_default_peer() -> bool {
    false
}

/// Forward an unmatched scoped `@owner/pkg:...` route over the registered default peer, if any.
#[cfg(unix)]
pub fn call_default_peer(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    dispatch::call_default_peer(route, args)
}

/// Non-Unix stub returning `None`.
#[cfg(not(unix))]
pub fn call_default_peer(_route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    None
}

/// Register a filtered readiness subscription on the shared channel event inbox.
///
/// Readiness checks never consume events or grant stream credit (`WindowUpdate`).
/// Notifications are delivered strictly after releasing the inbox lock.
#[cfg(unix)]
#[must_use]
pub fn subscribe_readiness(
    filter: &ChannelReadinessFilter,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    unix_client::subscribe_readiness(filter, mode, target)
}

/// Non-Unix stub returning [`RegisterStatus::Closed`].
#[cfg(not(unix))]
#[must_use]
pub fn subscribe_readiness(
    _filter: &ChannelReadinessFilter,
    _mode: SubscriptionMode,
    _target: WakeTarget,
) -> RegisterStatus {
    RegisterStatus::Closed
}

/// Re-arm a persistent channel readiness subscription when no matching events are queued.
///
/// Returns [`RearmStatus::Ready`] without re-arming if matching events remain queued so callers
/// drain again without losing a wakeup.
#[cfg(unix)]
#[must_use]
pub fn rearm_readiness(lease: SubscriptionLease, filter: &ChannelReadinessFilter) -> RearmStatus {
    unix_client::rearm_readiness(lease, filter)
}

/// Non-Unix stub returning [`RearmStatus::Rejected`].
#[cfg(not(unix))]
#[must_use]
pub fn rearm_readiness(_lease: SubscriptionLease, _filter: &ChannelReadinessFilter) -> RearmStatus {
    RearmStatus::Rejected
}

/// Cancel a channel readiness subscription.
///
/// Returns `false` if `lease` is stale, already cancelled, or does not match `filter`.
#[cfg(unix)]
#[must_use]
pub fn cancel_readiness(lease: SubscriptionLease, filter: &ChannelReadinessFilter) -> bool {
    unix_client::cancel_readiness(lease, filter)
}

/// Non-Unix stub returning `false`.
#[cfg(not(unix))]
#[must_use]
pub fn cancel_readiness(_lease: SubscriptionLease, _filter: &ChannelReadinessFilter) -> bool {
    false
}

/// Attach a cloneable nonblocking wait handle to the current channel inbox source.
#[cfg(unix)]
pub fn bind_wait(filter: ChannelReadinessFilter) -> Result<ChannelWait, LeafError> {
    unix_client::bind_wait(filter)
}

/// Non-Unix channel waits are closed because the transport requires Unix.
#[cfg(not(unix))]
pub fn bind_wait(_filter: ChannelReadinessFilter) -> Result<ChannelWait, LeafError> {
    Err(LeafError::unavailable(
        "channel:wait",
        "channel UDS transport requires Unix",
    ))
}

/// Reset active channel listeners, connections, and default peer between executions.
#[cfg(unix)]
pub fn reset_handles() {
    unix_client::reset_handles();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
