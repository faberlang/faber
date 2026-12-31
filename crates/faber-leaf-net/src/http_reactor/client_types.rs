//! Shared types, configuration, atomic statistics, URL parsing, and event/command
//! enums for the non-blocking pooled HTTP/1.1 + WebSocket client reactor.

use crate::error::LeafError;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

/// Default maximum idle keep-alive sockets retained per origin host.
pub(crate) const DEFAULT_MAX_IDLE_PER_HOST: usize = 64;
/// Default maximum total active connections managed by one pool.
pub(crate) const DEFAULT_MAX_TOTAL_CONNS: usize = 4096;
/// Default idle keep-alive timeout before evicting a pooled socket (60 s).
pub(crate) const DEFAULT_IDLE_TIMEOUT_MS: u64 = 60_000;
/// Default TCP + TLS connect timeout (10 s).
pub(crate) const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 10_000;
/// Default timeout waiting for HTTP response headers (30 s).
pub(crate) const DEFAULT_HEADER_TIMEOUT_MS: u64 = 30_000;
/// Default total response deadline (60 s).
pub(crate) const DEFAULT_RESPONSE_TIMEOUT_MS: u64 = 60_000;
/// Default maximum HTTP header block size (64 KiB).
pub(crate) const DEFAULT_MAX_HEADER_BYTES: usize = 65_536;
/// Default maximum buffered HTTP response body size (16 MiB).
pub(crate) const DEFAULT_MAX_BODY_BYTES: usize = 16_777_216;
/// Default maximum reassembled WebSocket message size (16 MiB).
pub(crate) const DEFAULT_MAX_WS_MESSAGE_BYTES: usize = 16_777_216;
/// Default outbound write queue high-water mark for backpressure (256 KiB).
pub(crate) const DEFAULT_WRITE_HIGH_WATER: usize = 262_144;

/// Configuration governing connection pooling, timeouts, bounds, and TLS trust roots.
#[derive(Clone, Debug)]
pub(crate) struct ClientPoolConfig {
    pub max_idle_per_host: usize,
    pub max_total_conns: usize,
    pub idle_timeout_ms: u64,
    pub connect_timeout_ms: u64,
    pub header_timeout_ms: u64,
    pub response_timeout_ms: u64,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub max_ws_message_bytes: usize,
    pub write_high_water: usize,
    pub ca_pem: Option<String>,
}

impl Default for ClientPoolConfig {
    fn default() -> Self {
        Self {
            max_idle_per_host: DEFAULT_MAX_IDLE_PER_HOST,
            max_total_conns: DEFAULT_MAX_TOTAL_CONNS,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
            connect_timeout_ms: DEFAULT_CONNECT_TIMEOUT_MS,
            header_timeout_ms: DEFAULT_HEADER_TIMEOUT_MS,
            response_timeout_ms: DEFAULT_RESPONSE_TIMEOUT_MS,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_ws_message_bytes: DEFAULT_MAX_WS_MESSAGE_BYTES,
            write_high_water: DEFAULT_WRITE_HIGH_WATER,
            ca_pem: None,
        }
    }
}

/// Lock-free atomic pool statistics updated by the reactor thread.
#[derive(Debug, Default)]
pub(crate) struct ClientStats {
    pub active_conns: AtomicI64,
    pub idle_conns: AtomicI64,
    pub in_flight_reqs: AtomicI64,
    pub ws_conns: AtomicI64,
    pub pool_hits: AtomicU64,
    pub pool_misses: AtomicU64,
    pub total_requests: AtomicU64,
    pub total_ws_messages: AtomicU64,
    pub timeouts: AtomicU64,
    pub errors: AtomicU64,
    pub bytes_in: AtomicU64,
    pub bytes_out: AtomicU64,
}

/// Point-in-time snapshot of [`ClientStats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClientStatsSnapshot {
    pub active_conns: i64,
    pub idle_conns: i64,
    pub in_flight_reqs: i64,
    pub ws_conns: i64,
    pub pool_hits: i64,
    pub pool_misses: i64,
    pub total_requests: i64,
    pub total_ws_messages: i64,
    pub timeouts: i64,
    pub errors: i64,
    pub bytes_in: i64,
    pub bytes_out: i64,
}

impl ClientStats {
    /// Capture all counters with relaxed ordering for diagnostic reporting.
    pub(crate) fn snapshot(&self) -> ClientStatsSnapshot {
        let to_i64 = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
        ClientStatsSnapshot {
            active_conns: self.active_conns.load(Ordering::Relaxed).max(0),
            idle_conns: self.idle_conns.load(Ordering::Relaxed).max(0),
            in_flight_reqs: self.in_flight_reqs.load(Ordering::Relaxed).max(0),
            ws_conns: self.ws_conns.load(Ordering::Relaxed).max(0),
            pool_hits: to_i64(self.pool_hits.load(Ordering::Relaxed)),
            pool_misses: to_i64(self.pool_misses.load(Ordering::Relaxed)),
            total_requests: to_i64(self.total_requests.load(Ordering::Relaxed)),
            total_ws_messages: to_i64(self.total_ws_messages.load(Ordering::Relaxed)),
            timeouts: to_i64(self.timeouts.load(Ordering::Relaxed)),
            errors: to_i64(self.errors.load(Ordering::Relaxed)),
            bytes_in: to_i64(self.bytes_in.load(Ordering::Relaxed)),
            bytes_out: to_i64(self.bytes_out.load(Ordering::Relaxed)),
        }
    }
}

/// Pool key uniquely identifying an origin host, port, and TLS mode.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HostKey {
    pub secure: bool,
    pub host: String,
    pub port: u16,
}

/// Parsed HTTP or WebSocket client URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedUrl {
    pub secure: bool,
    pub host: String,
    pub host_header: String,
    pub port: u16,
    pub target: String,
}

impl ParsedUrl {
    /// Return the connection pool key for this URL.
    pub(crate) fn host_key(&self) -> HostKey {
        HostKey {
            secure: self.secure,
            host: self.host.clone(),
            port: self.port,
        }
    }
}

/// Parse an `http`/`https` or `ws`/`wss` URL, preserving IPv6 brackets and exact query strings.
pub(crate) fn parse_client_url(
    route: &'static str,
    url: &str,
    expect_ws: bool,
) -> Result<ParsedUrl, LeafError> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| LeafError::invalid_argument(route, format!("invalid URL `{url}`")))?;
    let secure = if expect_ws {
        match scheme {
            "wss" => true,
            "ws" => false,
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    format!("unsupported WebSocket scheme `{scheme}`"),
                ));
            }
        }
    } else {
        match scheme {
            "https" => true,
            "http" => false,
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    format!("unsupported HTTP scheme `{scheme}`"),
                ));
            }
        }
    };
    let (authority_raw, path) = match rest.find(['/', '?', '#']) {
        Some(idx) if rest.as_bytes()[idx] == b'#' => (&rest[..idx], "/"),
        Some(idx) => {
            let suffix = &rest[idx..];
            let trimmed = suffix.split('#').next().unwrap_or(suffix);
            (&rest[..idx], trimmed)
        }
        None => (rest, "/"),
    };
    if authority_raw.is_empty() {
        return Err(LeafError::invalid_argument(
            route,
            format!("missing host in URL `{url}`"),
        ));
    }
    let port_colon = match authority_raw.rfind(']') {
        Some(close) => authority_raw[close..].find(':').map(|off| close + off),
        None => authority_raw.rfind(':'),
    };
    let default_port = if secure { 443 } else { 80 };
    let (host, port) =
        match port_colon.map(|idx| (&authority_raw[..idx], &authority_raw[idx + 1..])) {
            Some((h, p)) if !h.is_empty() => {
                let parsed = p.parse::<u16>().map_err(|_| {
                    LeafError::invalid_argument(route, format!("invalid port `{p}`"))
                })?;
                (h.to_owned(), parsed)
            }
            _ => (authority_raw.to_owned(), default_port),
        };
    let host_header = if port == default_port {
        host.clone()
    } else {
        format!("{host}:{port}")
    };
    let target = if path.is_empty() {
        "/".to_owned()
    } else if path.starts_with('?') {
        format!("/{path}")
    } else {
        path.to_owned()
    };
    Ok(ParsedUrl {
        secure,
        host,
        host_header,
        port,
        target,
    })
}

/// Event delivered from the client reactor thread to `http:client_next_events`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClientEvent {
    Response {
        req_id: i64,
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    ResponseHead {
        req_id: i64,
        status: u16,
        headers: Vec<(String, String)>,
    },
    ResponseChunk {
        req_id: i64,
        data: Vec<u8>,
    },
    ResponseEnd {
        req_id: i64,
    },
    Writable {
        req_id: i64,
        ws_id: i64,
    },
    WsOpen {
        ws_id: i64,
        headers: Vec<(String, String)>,
    },
    WsText {
        ws_id: i64,
        text: String,
    },
    WsBytes {
        ws_id: i64,
        data: Vec<u8>,
    },
    WsClose {
        ws_id: i64,
        code: i64,
        reason: String,
    },
    Error {
        req_id: i64,
        ws_id: i64,
        error_kind: String,
        message: String,
    },
}

/// Command sent from route handlers into the client reactor thread.
#[derive(Debug)]
pub(crate) enum ClientCmd {
    StartHttp {
        req_id: i64,
        url: ParsedUrl,
        method: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        streaming_req: bool,
        stream_response: bool,
        timeout_ms: Option<u64>,
    },
    SendBody {
        req_id: i64,
        data: Vec<u8>,
        reply_tx: std::sync::mpsc::SyncSender<bool>,
    },
    FinishBody {
        req_id: i64,
    },
    Cancel {
        req_id: i64,
    },
    WsConnect {
        ws_id: i64,
        url: ParsedUrl,
        headers: Vec<(String, String)>,
        timeout_ms: Option<u64>,
    },
    WsSend {
        ws_id: i64,
        is_binary: bool,
        data: Vec<u8>,
        shed_on_backpressure: bool,
        reply_tx: std::sync::mpsc::SyncSender<bool>,
    },
    WsClose {
        ws_id: i64,
        code: Option<u16>,
        reason: String,
    },
    Shutdown,
}

/// Stackless per-connection client state machine phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConnPhase {
    ResolvingDns,
    Connecting,
    TlsHandshake,
    HttpSending,
    HttpReadingHead,
    HttpReadingBody,
    IdlePooled,
    WsHandshake,
    WebSocket,
}

/// How decoded HTTP response body bytes are delivered to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResponseDelivery {
    Buffered,
    Streaming,
}
