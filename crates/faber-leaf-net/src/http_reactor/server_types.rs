//! Shared configuration and atomic telemetry counters for the sharded HTTP/SSE/WS server reactor.

#[cfg(unix)]
pub(crate) use super::server_events::{DetachedUpgrade, ShardCmd};
pub(crate) use super::server_events::{
    EventInbox, HandleCleanup, RouteTarget, ServerEvent, SharedInbox, close_inbox, push_events,
};

use super::parser::{DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES};
use super::sys::DEFAULT_LISTEN_BACKLOG;
use super::ws_codec::DEFAULT_MAX_MESSAGE_BYTES;
use crate::value::Reply;
use rustls::ServerConfig as TlsServerConfig;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Default outbound high-water mark before signaling backpressure (256 KiB).
pub(crate) const DEFAULT_WRITE_HIGH_WATER: usize = 256 * 1024;
/// Default outbound low-water mark at which `"writable"` is emitted (64 KiB).
pub(crate) const DEFAULT_WRITE_LOW_WATER: usize = 64 * 1024;
/// Default maximum concurrent connections per listener.
pub(crate) const DEFAULT_MAX_CONNECTIONS: usize = 16_384;
/// Default maximum in-flight requests per listener.
pub(crate) const DEFAULT_MAX_IN_FLIGHT: usize = 16_384;
/// Default per-connection fairness quantum (64 KiB read/write per turn).
pub(crate) const IO_QUANTUM_BYTES: usize = 64 * 1024;

/// Configuration parsed from `http:server_bind`.
#[derive(Clone)]
pub(crate) struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub workers: usize,
    pub backlog: i32,
    pub reuse_port: bool,
    pub max_connections: usize,
    pub max_in_flight: usize,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub stream_bodies: bool,
    pub write_high_water: usize,
    pub write_low_water: usize,
    pub max_ws_message_bytes: usize,
    pub handshake_timeout: Duration,
    pub header_timeout: Duration,
    pub body_timeout: Duration,
    pub idle_timeout: Duration,
    pub write_stall_timeout: Duration,
    pub tls: Option<Arc<TlsServerConfig>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let default_workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 4);
        Self {
            host: "0.0.0.0".to_owned(),
            port: 0,
            workers: default_workers,
            backlog: DEFAULT_LISTEN_BACKLOG,
            reuse_port: false,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            stream_bodies: false,
            write_high_water: DEFAULT_WRITE_HIGH_WATER,
            write_low_water: DEFAULT_WRITE_LOW_WATER,
            max_ws_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            handshake_timeout: Duration::from_secs(10),
            header_timeout: Duration::from_secs(10),
            body_timeout: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(60),
            write_stall_timeout: Duration::from_secs(30),
            tls: None,
        }
    }
}

/// Lock-free atomic telemetry counters owned by one server listener.
#[derive(Default)]
pub(crate) struct ServerStats {
    pub active_conns: AtomicU64,
    pub idle_conns: AtomicU64,
    pub ws_conns: AtomicU64,
    pub in_flight_reqs: AtomicU64,
    pub streaming_resps: AtomicU64,
    pub total_accepted: AtomicU64,
    pub total_requests: AtomicU64,
    pub total_ws_messages: AtomicU64,
    pub timeouts_handshake: AtomicU64,
    pub timeouts_header: AtomicU64,
    pub timeouts_body: AtomicU64,
    pub timeouts_idle: AtomicU64,
    pub timeouts_write: AtomicU64,
    pub emfile_pauses: AtomicU64,
    pub backpressure_events: AtomicU64,
    pub peer_resets: AtomicU64,
    pub bytes_in: AtomicU64,
    pub bytes_out: AtomicU64,
}

impl ServerStats {
    /// Snapshot all counters into the exact `Reply::Map` shape of `http:server_stats`.
    pub(crate) fn snapshot_reply(&self) -> Reply {
        let get = |c: &AtomicU64| {
            Reply::Int(i64::try_from(c.load(Ordering::Relaxed)).unwrap_or(i64::MAX))
        };
        Reply::Map(vec![
            ("active_conns".to_owned(), get(&self.active_conns)),
            ("idle_conns".to_owned(), get(&self.idle_conns)),
            ("ws_conns".to_owned(), get(&self.ws_conns)),
            ("in_flight_reqs".to_owned(), get(&self.in_flight_reqs)),
            ("streaming_resps".to_owned(), get(&self.streaming_resps)),
            ("total_accepted".to_owned(), get(&self.total_accepted)),
            ("total_requests".to_owned(), get(&self.total_requests)),
            ("total_ws_messages".to_owned(), get(&self.total_ws_messages)),
            (
                "timeouts_handshake".to_owned(),
                get(&self.timeouts_handshake),
            ),
            ("timeouts_header".to_owned(), get(&self.timeouts_header)),
            ("timeouts_body".to_owned(), get(&self.timeouts_body)),
            ("timeouts_idle".to_owned(), get(&self.timeouts_idle)),
            ("timeouts_write".to_owned(), get(&self.timeouts_write)),
            ("emfile_pauses".to_owned(), get(&self.emfile_pauses)),
            (
                "backpressure_events".to_owned(),
                get(&self.backpressure_events),
            ),
            ("peer_resets".to_owned(), get(&self.peer_resets)),
            ("bytes_in".to_owned(), get(&self.bytes_in)),
            ("bytes_out".to_owned(), get(&self.bytes_out)),
        ])
    }
}

/// Convert raw HTTP header bytes to owned `(name, lossy_utf8_value)` pairs.
pub(crate) fn headers_to_strings(raw: &[(String, Vec<u8>)]) -> Vec<(String, String)> {
    raw.iter()
        .map(|(name, value)| (name.clone(), String::from_utf8_lossy(value).into_owned()))
        .collect()
}

/// Decrement a counter only while nonzero (saturating at zero).
pub(crate) fn dec_stat(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

/// Add `n` bytes to a monotonic byte counter.
pub(crate) fn add_bytes(counter: &AtomicU64, n: usize) {
    if n > 0 {
        counter.fetch_add(u64::try_from(n).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

/// Return true if `headers` contains the case-insensitive comma-separated `Connection` token.
pub(crate) fn has_conn_token(headers: &[(String, String)], token: &str) -> bool {
    headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("connection")
            && value
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(token))
    })
}
