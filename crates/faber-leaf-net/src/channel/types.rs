//! Shared internal state types, commands, token packing, and event inbox for `faber:channel`.

use super::conn::WireConn;
use super::tls::{TlsClientBundle, TlsServerBundle};
use super::transport::{ResolvedEndpoint, TransportListener, TransportStream};
use crate::readiness::{
    ReadinessHub, RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeBatch,
    WakeTarget,
};
use crate::ready_queue::ReadyToken;
use faber_channel_wire::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::mpsc;
use std::time::Instant;

/// Reactor wake-pipe token.
pub(super) const TOKEN_WAKE: u64 = 0;
/// Token kind for established outbound client peers.
pub(super) const KIND_CLIENT_PEER: u64 = 1;
/// Token kind for inbound listeners.
pub(super) const KIND_LISTENER: u64 = 2;
/// Token kind for accepted inbound server client connections.
pub(super) const KIND_SERVER_CLIENT: u64 = 3;
/// Token kind for in-progress non-blocking outbound `connect()` / TLS handshake sockets.
pub(super) const KIND_CONNECTING_PEER: u64 = 4;

/// Maximum bytes read from a single socket per reactor wake to guarantee fairness.
pub(super) const MAX_READ_BYTES_PER_TURN: usize = 256 * 1024;
/// Scratch read chunk size per `read(2)` syscall.
pub(super) const READ_CHUNK_BYTES: usize = 64 * 1024;
/// Maximum wall-clock duration to retry an `EAGAIN` saturated-backlog connect.
pub(super) const CONNECT_RETRY_TIMEOUT_MS: u64 = 5_000;

pub(super) const fn make_token(kind: u64, id: u64) -> u64 {
    (kind << 56) | (id & 0x00ff_ffff_ffff_ffff)
}

pub(super) const fn split_token(token: u64) -> (u64, u64) {
    (token >> 56, token & 0x00ff_ffff_ffff_ffff)
}

/// Dedicated per-stream delivery item routed directly to a [`super::ChannelStream`]
/// instead of the shared [`EventInbox`].
pub(super) enum SinkEvent {
    Item(Value, u32),
    Done,
    Error(String),
}

/// Commands dispatched from callers to the background `faber-channel` reactor thread.
pub(super) enum ChannelCmd {
    Connect {
        name: String,
        endpoint: String,
        target: ResolvedEndpoint,
        tls: Option<TlsClientBundle>,
        headers: Vec<(String, String)>,
        tx: mpsc::Sender<io::Result<bool>>,
    },
    Disconnect {
        name: String,
        tx: mpsc::Sender<bool>,
    },
    Call {
        peer_name: String,
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<Value, String>>,
    },
    Open {
        peer_name: String,
        route: String,
        payload: Value,
        sink: Option<mpsc::Sender<SinkEvent>>,
        tx: mpsc::Sender<Result<i64, String>>,
    },
    Send {
        stream_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    FinishSend {
        stream_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Close {
        stream_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    GrantCredit {
        grants: Vec<(i64, u32)>,
    },
    Listen {
        name: String,
        target: ResolvedEndpoint,
        same_uid_only: bool,
        managed: bool,
        tls: Option<TlsServerBundle>,
        headers: Vec<(String, String)>,
        tx: mpsc::Sender<io::Result<bool>>,
    },
    ListenerAddr {
        name: String,
        tx: mpsc::Sender<Option<String>>,
    },
    StopListen {
        name: String,
        tx: mpsc::Sender<bool>,
    },
    Reply {
        in_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    ReplyError {
        in_id: i64,
        message: String,
        tx: mpsc::Sender<Result<(), String>>,
    },
    PushItem {
        in_id: i64,
        payload: Value,
        shed_on_backpressure: bool,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    Finish {
        in_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Reset {
        tx: mpsc::Sender<()>,
    },
}

/// One in-flight single-reply client RPC waiting for `Item`/`Done`/`Error`.
pub(super) struct CallWaiter {
    pub item: Option<Value>,
    pub tx: mpsc::Sender<Result<Value, String>>,
}

/// Metadata for one open bidirectional client stream.
pub(super) struct ClientStreamMeta {
    pub stream_id: i64,
    pub peer_name: String,
    pub unacked_bytes: u32,
    pub send_finished: bool,
    pub sink: Option<mpsc::Sender<SinkEvent>>,
}

/// Peer identity tracked in [`ChannelEngine`]'s intrusive ready-read queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadPeer {
    ClientPeer(u64),
    ServerClient(u64),
}

/// Connected outbound client peer managed by the reactor.
pub(super) struct ClientPeer {
    pub name: String,
    pub endpoint: String,
    pub conn: WireConn,
    pub ready_token: ReadyToken,
    next_conv_id: u32,
    pub calls: HashMap<u32, CallWaiter>,
    pub streams: HashMap<u32, ClientStreamMeta>,
}

impl ClientPeer {
    pub(super) fn new(
        id: u64,
        ready_token: ReadyToken,
        name: String,
        endpoint: String,
        stream: TransportStream,
    ) -> Self {
        Self {
            name,
            endpoint,
            conn: WireConn::new(make_token(KIND_CLIENT_PEER, id), stream),
            ready_token,
            next_conv_id: 1,
            calls: HashMap::new(),
            streams: HashMap::new(),
        }
    }

    pub(super) fn alloc_conv(&mut self) -> u32 {
        let id = self.next_conv_id;
        let next = id.wrapping_add(1);
        self.next_conv_id = if next == 0 { 1 } else { next };
        id
    }
}

/// Stage of an in-progress non-blocking outbound peer connection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConnectStage {
    /// Awaiting non-blocking `connect(2)` completion via `SO_ERROR`.
    SocketConnect,
    /// Socket connected; driving non-blocking TLS 1.3 / mTLS and/or WebSocket Upgrade handshake.
    TransportHandshake,
}

/// In-progress non-blocking outbound `connect()` or transport handshake awaiting reactor readiness.
pub(super) struct ConnectingPeer {
    pub name: String,
    pub endpoint: String,
    pub target: ResolvedEndpoint,
    pub addr_idx: usize,
    pub tls: Option<TlsClientBundle>,
    pub headers: Vec<(String, String)>,
    pub stage: ConnectStage,
    pub stream: TransportStream,
    pub read_armed: bool,
    pub write_armed: bool,
    pub tx: mpsc::Sender<io::Result<bool>>,
}

/// Outbound `connect()` deferred after `EAGAIN` (saturated listener backlog).
pub(super) struct RetryConnect {
    pub name: String,
    pub endpoint: String,
    pub target: ResolvedEndpoint,
    pub addr_idx: usize,
    pub tls: Option<TlsClientBundle>,
    pub headers: Vec<(String, String)>,
    pub deadline: Instant,
    pub tx: mpsc::Sender<io::Result<bool>>,
}

/// Bound transport listener managed by the reactor.
pub(super) struct ListenerEntry {
    pub name: String,
    pub same_uid_only: bool,
    pub listener: TransportListener,
}

/// One active inbound server conversation awaiting replies or stream pushes.
pub(super) struct InboundConv {
    pub scid: u64,
    pub conv_id: u32,
    pub seq: u32,
    pub peer_credit: u32,
    pub lagged_bytes: u64,
    pub lagged_chunks: u64,
}

/// One accepted inbound client connection on a listener.
pub(super) struct ServerClient {
    pub listener_name: String,
    pub conn: WireConn,
    pub ready_token: ReadyToken,
    pub convs: HashMap<u32, i64>,
}

/// Event item paired with optional stream credit accounting for `WindowUpdate` feedback.
pub(super) struct QueuedEvent {
    pub value: Value,
    pub credit_stream_id: Option<(i64, u32)>,
}

/// Predicate selecting which queued channel events satisfy a readiness subscription.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChannelReadinessFilter {
    /// Ready when at least one `"inbound_open"` event for the named listener is queued.
    Listener(String),
    /// Ready when at least one event not owned by a managed listener is queued.
    Unmanaged,
}

/// Condvar- and readiness-hub-backed event inbox shared between the reactor thread and callers.
#[derive(Default)]
pub(super) struct EventInbox {
    items: VecDeque<QueuedEvent>,
    managed_listeners: HashSet<String>,
    unmanaged_readiness: ReadinessHub<()>,
    listener_readiness: HashMap<String, ReadinessHub<()>>,
}

impl EventInbox {
    #[cfg(test)]
    pub(super) fn push(&mut self, value: Value, credit_stream_id: Option<(i64, u32)>) {
        let mut batch = WakeBatch::new();
        self.push_with_wakes(value, credit_stream_id, &mut batch);
        batch.flush();
    }

    pub(super) fn push_with_wakes(
        &mut self,
        value: Value,
        credit_stream_id: Option<(i64, u32)>,
        batch: &mut WakeBatch,
    ) {
        let (listener_hub_present, managed) = if value.get_str("kind") == Some("inbound_open") {
            if let Some(name) = value.get_str("listener") {
                (
                    self.listener_readiness.contains_key(name),
                    self.managed_listeners.contains(name),
                )
            } else {
                (false, false)
            }
        } else {
            (false, false)
        };

        self.items.push_back(QueuedEvent {
            value,
            credit_stream_id,
        });

        if listener_hub_present
            && let Some(name) = self
                .items
                .back()
                .and_then(|ev| ev.value.get_str("listener"))
        {
            let empty_after = if let Some(hub) = self.listener_readiness.get_mut(name) {
                hub.collect_key(&(), batch);
                hub.stats().active == 0
            } else {
                false
            };
            if empty_after {
                self.listener_readiness.remove(name);
            }
        }
        if !managed {
            self.unmanaged_readiness.collect_key(&(), batch);
        }
    }

    #[cfg(test)]
    pub(super) fn set_managed_listener(&mut self, name: String, managed: bool) {
        let mut batch = WakeBatch::new();
        self.set_managed_listener_with_wakes(name, managed, &mut batch);
        batch.flush();
    }

    pub(super) fn set_managed_listener_with_wakes(
        &mut self,
        name: String,
        managed: bool,
        batch: &mut WakeBatch,
    ) {
        if managed {
            self.managed_listeners.insert(name);
            return;
        }
        let was_managed = self.managed_listeners.remove(&name);
        if let Some(mut hub) = self.listener_readiness.remove(&name) {
            hub.close(batch);
        }
        if was_managed && self.has_listener_open(&name) {
            self.unmanaged_readiness.collect_key(&(), batch);
        }
    }

    fn is_managed_listener_open(&self, ev: &QueuedEvent) -> bool {
        ev.value.get_str("kind") == Some("inbound_open")
            && ev
                .value
                .get_str("listener")
                .is_some_and(|name| self.managed_listeners.contains(name))
    }

    pub(super) fn is_ready(&self, filter: &ChannelReadinessFilter) -> bool {
        match filter {
            ChannelReadinessFilter::Listener(name) => self.has_listener_open(name),
            ChannelReadinessFilter::Unmanaged => self.has_unmanaged_events(),
        }
    }

    pub(super) fn subscribe_readiness(
        &mut self,
        filter: &ChannelReadinessFilter,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let ready = self.is_ready(filter);
        match filter {
            ChannelReadinessFilter::Unmanaged => {
                self.unmanaged_readiness
                    .register_and_recheck((), mode, target, ready)
            }
            ChannelReadinessFilter::Listener(name) => {
                if ready && mode == SubscriptionMode::OneShot {
                    return RegisterStatus::Ready(None);
                }
                let hub = self.listener_readiness.entry(name.clone()).or_default();
                let status = hub.register_and_recheck((), mode, target, ready);
                if hub.stats().active == 0 {
                    self.listener_readiness.remove(name);
                }
                status
            }
        }
    }

    pub(super) fn rearm_readiness(
        &mut self,
        lease: SubscriptionLease,
        filter: &ChannelReadinessFilter,
    ) -> RearmStatus {
        let ready = self.is_ready(filter);
        match filter {
            ChannelReadinessFilter::Unmanaged => self.unmanaged_readiness.rearm(lease, ready),
            ChannelReadinessFilter::Listener(name) => {
                let Some(hub) = self.listener_readiness.get_mut(name) else {
                    return RearmStatus::Rejected;
                };
                hub.rearm(lease, ready)
            }
        }
    }

    pub(super) fn cancel_readiness(
        &mut self,
        lease: SubscriptionLease,
        filter: &ChannelReadinessFilter,
    ) -> bool {
        match filter {
            ChannelReadinessFilter::Unmanaged => self.unmanaged_readiness.cancel(lease),
            ChannelReadinessFilter::Listener(name) => {
                let Some(hub) = self.listener_readiness.get_mut(name) else {
                    return false;
                };
                let removed = hub.cancel(lease);
                if hub.stats().active == 0 {
                    self.listener_readiness.remove(name);
                }
                removed
            }
        }
    }

    pub(super) fn has_unmanaged_events(&self) -> bool {
        self.items
            .iter()
            .any(|ev| !self.is_managed_listener_open(ev))
    }

    pub(super) fn clear_with_wakes(&mut self, batch: &mut WakeBatch) {
        self.items.clear();
        self.managed_listeners.clear();
        self.unmanaged_readiness.close(batch);
        self.unmanaged_readiness = ReadinessHub::new();
        for (_, mut hub) in self.listener_readiness.drain() {
            hub.close(batch);
        }
    }

    pub(super) fn has_listener_open(&self, listener_name: &str) -> bool {
        self.items.iter().any(|ev| {
            ev.value.get_str("kind") == Some("inbound_open")
                && ev.value.get_str("listener") == Some(listener_name)
        })
    }

    /// Pop up to `max_batch` `"inbound_open"` events belonging to `listener_name`,
    /// preserving all unrelated listener and client events in FIFO order.
    pub(super) fn pop_listener_batch(
        &mut self,
        listener_name: &str,
        max_batch: usize,
    ) -> (Vec<Value>, Vec<(i64, u32)>) {
        let limit = max_batch.max(1);
        let mut out = Vec::new();
        let mut credits = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.items.len());
        while let Some(ev) = self.items.pop_front() {
            let matches = out.len() < limit
                && ev.value.get_str("kind") == Some("inbound_open")
                && ev.value.get_str("listener") == Some(listener_name);
            if matches {
                out.push(ev.value);
                if let Some(credit) = ev.credit_stream_id {
                    credits.push(credit);
                }
            } else {
                remaining.push_back(ev);
            }
        }
        self.items = remaining;
        if self.items.is_empty() && self.items.capacity() > 4096 {
            self.items.shrink_to(1024);
        }
        (out, credits)
    }

    /// Pop up to `max_batch` unmanaged events and return `(events, credit_grants)`,
    /// preserving `"inbound_open"` events owned by managed listeners in FIFO order.
    pub(super) fn pop_batch(&mut self, max_batch: usize) -> (Vec<Value>, Vec<(i64, u32)>) {
        let limit = max_batch.max(1);
        let mut out = Vec::new();
        let mut credits = Vec::new();
        // Without a managed listener every event is eligible. Leave the
        // untouched suffix in place while holding the shared inbox lock.
        if self.managed_listeners.is_empty() {
            let count = limit.min(self.items.len());
            out.reserve(count);
            for ev in self.items.drain(..count) {
                out.push(ev.value);
                if let Some(credit) = ev.credit_stream_id {
                    credits.push(credit);
                }
            }
            if self.items.is_empty() && self.items.capacity() > 4096 {
                self.items.shrink_to(1024);
            }
            return (out, credits);
        }
        let mut remaining = VecDeque::with_capacity(self.items.len());
        while let Some(ev) = self.items.pop_front() {
            if out.len() < limit && !self.is_managed_listener_open(&ev) {
                out.push(ev.value);
                if let Some(credit) = ev.credit_stream_id {
                    credits.push(credit);
                }
            } else {
                remaining.push_back(ev);
            }
        }
        self.items = remaining;
        if self.items.is_empty() && self.items.capacity() > 4096 {
            self.items.shrink_to(1024);
        }
        (out, credits)
    }
}
