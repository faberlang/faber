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
#[cfg(test)]
#[path = "ws_test.rs"]
mod ws_tests;

pub use stream::{ChannelStream, StreamEvent, open_external_stream, stream_error};

use crate::error::LeafError;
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
pub(crate) fn static_route(route: &str) -> Option<&'static str> {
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
    use super::types::{ChannelCmd, EventInbox};
    use crate::error::LeafError;
    use faber_channel_wire::Value;
    use faber_channel_wire::sys::{make_wake_pipe, trigger_wake};
    use std::os::unix::io::RawFd;
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
    use std::time::{Duration, Instant};

    pub(super) struct ChannelClient {
        cmd_tx: Mutex<mpsc::Sender<ChannelCmd>>,
        wake_tx: RawFd,
        events: Arc<(Mutex<EventInbox>, Condvar)>,
        default_peer: Mutex<Option<String>>,
    }

    static CLIENT: OnceLock<Result<ChannelClient, String>> = OnceLock::new();

    impl ChannelClient {
        fn start() -> Result<Self, String> {
            let (wake_rx, wake_tx) =
                make_wake_pipe().map_err(|err| format!("channel wake pipe: {err}"))?;
            let (cmd_tx, cmd_rx) = mpsc::channel::<ChannelCmd>();
            let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
            let events_bg = Arc::clone(&events);

            std::thread::Builder::new()
                .name("faber-channel".to_owned())
                .spawn(move || run_channel_thread(wake_rx, cmd_rx, events_bg))
                .map_err(|err| format!("spawn faber-channel: {err}"))?;

            Ok(Self {
                cmd_tx: Mutex::new(cmd_tx),
                wake_tx,
                events,
                default_peer: Mutex::new(None),
            })
        }

        pub(super) fn send_cmd(&self, cmd: ChannelCmd) -> Result<(), String> {
            let guard = match self.cmd_tx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .send(cmd)
                .map_err(|_| "channel reactor stopped".to_owned())?;
            drop(guard);
            trigger_wake(self.wake_tx);
            Ok(())
        }

        pub(super) fn next_events_filtered(
            &self,
            timeout_ms: i64,
            max_batch: usize,
            listener: Option<&str>,
        ) -> Vec<Value> {
            let is_ready = |inbox: &EventInbox| match listener {
                Some(name) => inbox.has_listener_open(name),
                None => inbox.has_unmanaged_events(),
            };
            let (lock, cvar) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !is_ready(&guard) && timeout_ms != 0 {
                if timeout_ms < 0 {
                    while !is_ready(&guard) {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                } else if let Ok(ms) = u64::try_from(timeout_ms) {
                    let deadline = Instant::now() + Duration::from_millis(ms);
                    while !is_ready(&guard) {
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
            let (out, grants) = match listener {
                Some(name) => guard.pop_listener_batch(name, max_batch),
                None => guard.pop_batch(max_batch),
            };
            drop(guard);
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

/// Reset active channel listeners, connections, and default peer between executions.
#[cfg(unix)]
pub fn reset_handles() {
    unix_client::reset_handles();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
