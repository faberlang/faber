//! Reactor event shapes, shard command enum, shared inbox, and handle routing cleanup.

use super::slab::SlabKey;
#[cfg(unix)]
use crate::error::LeafError;
use crate::readiness::{
    ReadinessHub, RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeBatch,
    WakeTarget,
};
use crate::value::Reply;
use std::collections::{HashMap, VecDeque};
#[cfg(unix)]
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex};

/// Event delivered from reactor shards to `http:server_next_events`.
#[derive(Clone, Debug)]
pub(crate) enum ServerEvent {
    Request {
        id: String,
        connection: i64,
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    RequestHead {
        id: String,
        connection: i64,
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        content_length: i64,
    },
    RequestChunk {
        id: String,
        connection: i64,
        data: Vec<u8>,
    },
    RequestEnd {
        id: String,
        connection: i64,
    },
    Writable {
        connection: i64,
        writer: i64,
        ws_id: i64,
    },
    WsText {
        connection: i64,
        ws_id: i64,
        text: String,
    },
    WsBytes {
        connection: i64,
        ws_id: i64,
        data: Vec<u8>,
    },
    WsClose {
        connection: i64,
        ws_id: i64,
        code: i64,
        reason: String,
    },
    Closed {
        id: String,
        connection: i64,
        writer: i64,
        ws_id: i64,
        reason: String,
    },
}

impl ServerEvent {
    /// Convert this event into the exact `Reply::Map` contract of `http:server_next_events`.
    pub(crate) fn into_reply(self) -> Reply {
        match self {
            Self::Request {
                id,
                connection,
                method,
                path,
                headers,
                body,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("request".to_owned())),
                ("id".to_owned(), Reply::Str(id)),
                ("connection".to_owned(), Reply::Int(connection)),
                ("method".to_owned(), Reply::Str(method)),
                ("path".to_owned(), Reply::Str(path)),
                ("headers".to_owned(), crate::http::headers_reply(&headers)),
                ("body".to_owned(), Reply::Bytes(body)),
            ]),
            Self::RequestHead {
                id,
                connection,
                method,
                path,
                headers,
                content_length,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("request_head".to_owned())),
                ("id".to_owned(), Reply::Str(id)),
                ("connection".to_owned(), Reply::Int(connection)),
                ("method".to_owned(), Reply::Str(method)),
                ("path".to_owned(), Reply::Str(path)),
                ("headers".to_owned(), crate::http::headers_reply(&headers)),
                ("content_length".to_owned(), Reply::Int(content_length)),
            ]),
            Self::RequestChunk {
                id,
                connection,
                data,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("request_chunk".to_owned())),
                ("id".to_owned(), Reply::Str(id)),
                ("connection".to_owned(), Reply::Int(connection)),
                ("data".to_owned(), Reply::Bytes(data)),
            ]),
            Self::RequestEnd { id, connection } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("request_end".to_owned())),
                ("id".to_owned(), Reply::Str(id)),
                ("connection".to_owned(), Reply::Int(connection)),
            ]),
            Self::Writable {
                connection,
                writer,
                ws_id,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("writable".to_owned())),
                ("connection".to_owned(), Reply::Int(connection)),
                ("writer".to_owned(), Reply::Int(writer)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
            ]),
            Self::WsText {
                connection,
                ws_id,
                text,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_text".to_owned())),
                ("connection".to_owned(), Reply::Int(connection)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("text".to_owned(), Reply::Str(text)),
            ]),
            Self::WsBytes {
                connection,
                ws_id,
                data,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_bytes".to_owned())),
                ("connection".to_owned(), Reply::Int(connection)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("data".to_owned(), Reply::Bytes(data)),
            ]),
            Self::WsClose {
                connection,
                ws_id,
                code,
                reason,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_close".to_owned())),
                ("connection".to_owned(), Reply::Int(connection)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("code".to_owned(), Reply::Int(code)),
                ("reason".to_owned(), Reply::Str(reason)),
            ]),
            Self::Closed {
                id,
                connection,
                writer,
                ws_id,
                reason,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("closed".to_owned())),
                ("id".to_owned(), Reply::Str(id)),
                ("connection".to_owned(), Reply::Int(connection)),
                ("writer".to_owned(), Reply::Int(writer)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("reason".to_owned(), Reply::Str(reason)),
            ]),
        }
    }
}

/// Detached raw socket and optional server TLS session returned for legacy `websocket:accept`.
#[cfg(unix)]
pub(crate) struct DetachedUpgrade {
    pub fd: std::os::unix::io::RawFd,
    pub tls: Option<rustls::ServerConnection>,
    pub headers: Vec<(String, String)>,
}

/// Commands dispatched to a single owning shard thread.
#[cfg(unix)]
pub(crate) enum ShardCmd {
    Accept {
        fd: std::os::unix::io::RawFd,
    },
    Reply {
        req_id: String,
        conn_key: SlabKey,
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        result: SyncSender<Result<bool, LeafError>>,
    },
    OpenStream {
        req_id: String,
        conn_key: SlabKey,
        status: u16,
        headers: Vec<(String, String)>,
        writer_id: i64,
        result: SyncSender<Result<(), LeafError>>,
    },
    PushChunk {
        writer_id: i64,
        conn_key: SlabKey,
        data: Vec<u8>,
        shed: bool,
        result: SyncSender<Result<bool, LeafError>>,
    },
    FinishWriter {
        writer_id: i64,
        conn_key: SlabKey,
        keep_alive: bool,
        result: SyncSender<Result<(), LeafError>>,
    },
    UpgradeWs {
        req_id: String,
        conn_key: SlabKey,
        ws_id: i64,
        result: SyncSender<Result<(), LeafError>>,
    },
    WsSend {
        ws_id: i64,
        conn_key: SlabKey,
        is_binary: bool,
        data: Vec<u8>,
        shed: bool,
        result: SyncSender<Result<bool, LeafError>>,
    },
    WsClose {
        ws_id: i64,
        conn_key: SlabKey,
        code: Option<u16>,
        reason: String,
    },
    BodyCredit {
        req_id: String,
        conn_key: SlabKey,
        bytes: usize,
        result: SyncSender<Result<(), LeafError>>,
    },
    DetachUpgrade {
        req_id: String,
        conn_key: SlabKey,
        result: SyncSender<Result<DetachedUpgrade, LeafError>>,
    },
    Shutdown,
}

/// Shared batched event inbox woken by shards and drained by `http:server_next_events`.
#[derive(Default)]
pub(crate) struct EventInbox {
    pub events: VecDeque<ServerEvent>,
    pub closed: bool,
    pub hub: ReadinessHub<()>,
}

/// Shared synchronization handle for a listener's [`EventInbox`].
pub(crate) type SharedInbox = Arc<(Mutex<EventInbox>, Condvar)>;

/// Push a batch of events into the shared inbox with a single lock acquisition.
pub(crate) fn push_events(inbox: &SharedInbox, events: &mut Vec<ServerEvent>) {
    if events.is_empty() {
        return;
    }
    let mut batch = WakeBatch::new();
    let (lock, cv) = &**inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.events.extend(events.drain(..));
    guard.hub.collect_key(&(), &mut batch);
    drop(guard);
    cv.notify_one();
    batch.flush();
}

/// Mark the inbox closed so blocked `next_events` / `accept_blocking` waiters wake up.
pub(crate) fn close_inbox(inbox: &SharedInbox) {
    let mut batch = WakeBatch::new();
    let (lock, cv) = &**inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.closed = true;
    guard.hub.close(&mut batch);
    drop(guard);
    cv.notify_all();
    batch.flush();
}

/// Register a readiness subscription on the listener inbox under the inbox lock.
pub(crate) fn subscribe_inbox(
    inbox: &SharedInbox,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    let (lock, _) = &**inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let ready = !guard.events.is_empty();
    guard.hub.register_and_recheck((), mode, target, ready)
}

/// Re-arm a persistent readiness subscription on the listener inbox after draining.
pub(crate) fn rearm_inbox(inbox: &SharedInbox, lease: SubscriptionLease) -> RearmStatus {
    let (lock, _) = &**inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let ready = !guard.events.is_empty();
    guard.hub.rearm(lease, ready)
}

/// Cancel a readiness subscription on the listener inbox.
pub(crate) fn cancel_inbox(inbox: &SharedInbox, lease: SubscriptionLease) -> bool {
    let (lock, _) = &**inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.hub.cancel(lease)
}

/// Owning listener, shard index, and slab key for a request/writer/WebSocket handle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteTarget {
    pub listener_id: i64,
    pub shard_idx: usize,
    pub conn_key: SlabKey,
}

/// Shared routing-table references used when shards register or clean up active IDs.
pub(crate) struct HandleCleanup {
    pub requests: Arc<Mutex<HashMap<String, RouteTarget>>>,
    pub writers: Arc<Mutex<HashMap<i64, RouteTarget>>>,
    pub websockets: Arc<Mutex<HashMap<i64, RouteTarget>>>,
}

impl HandleCleanup {
    pub(crate) fn register_request(&self, id: String, target: RouteTarget) {
        let mut map = match self.requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.insert(id, target);
    }

    pub(crate) fn remove_request(&self, id: &str) {
        let mut map = match self.requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.remove(id);
    }

    pub(crate) fn remove_writer(&self, id: i64) {
        let mut map = match self.writers.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.remove(&id);
    }

    pub(crate) fn remove_ws(&self, id: i64) {
        let mut map = match self.websockets.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.remove(&id);
    }
}
