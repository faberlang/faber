//! Non-blocking RFC 6455 WebSocket (`ws://` and `wss://`) byte-stream transport
//! adapter shared by `faber:channel` and `faber:mesh`.
//!
//! Carries `FCH1` wire bytes inside binary WebSocket frames, chunking outbound
//! writes at [`MAX_WS_FRAME_PAYLOAD`] (512 KiB) so large `FCH1` frames stay well
//! below 1 MiB edge-proxy WebSocket message limits while preserving single-frame
//! delivery for normal messages.

use super::tls::NonBlockingTls;
use crate::error::LeafError;
use crate::http_reactor::parser::{HttpHeadParser, HttpParserConfig};
use crate::http_reactor::ws_codec::{
    DEFAULT_MAX_MESSAGE_BYTES, Role, WsDecoder, WsMessage, build_client_upgrade_request,
    encode_binary, encode_close, encode_pong, serialize_server_upgrade_response,
    validate_client_upgrade_response, validate_server_upgrade_headers,
};
use crate::value::Arg;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::unix::io::{AsRawFd, RawFd};

/// Maximum `FCH1` payload bytes packed into a single outbound WebSocket binary frame (512 KiB).
///
/// Keeps every outbound WebSocket message well beneath 1 MiB edge-proxy limits even when a
/// single `FCH1` frame carries a multi-megabyte prompt or tensor payload.
pub(crate) const MAX_WS_FRAME_PAYLOAD: usize = 512 * 1024;
/// Buffer shrink target retained once idle (64 KiB).
const BUFFER_SHRINK_TARGET: usize = 64 * 1024;
/// Maximum consecutive control or zero-length WebSocket frames accepted per read pass.
const MAX_IDLE_WS_FRAMES: u32 = 64;
/// Maximum raw wire bytes buffered in `tx_wire` before declining unsolicited Pong replies.
const MAX_CTRL_TX_BYTES: usize = 256 * 1024;
/// Scratch read chunk pulled from the underlying TCP/TLS carrier per iteration.
const CARRIER_READ_CHUNK: usize = 16 * 1024;

/// Underlying non-blocking byte stream carrying a WebSocket connection.
pub(crate) enum WsCarrier {
    Tcp(TcpStream),
    Tls(Box<NonBlockingTls>),
}

impl WsCarrier {
    pub(crate) fn as_raw_fd(&self) -> RawFd {
        match self {
            Self::Tcp(s) => s.as_raw_fd(),
            Self::Tls(s) => s.as_raw_fd(),
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        match self {
            Self::Tcp(_) => true,
            Self::Tls(s) => s.is_ready(),
        }
    }

    pub(crate) fn wants_write(&self) -> bool {
        match self {
            Self::Tcp(_) => false,
            Self::Tls(s) => s.wants_write(),
        }
    }

    pub(crate) fn drive_write(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(_) => Ok(()),
            Self::Tls(s) => s.drive_write(),
        }
    }

    pub(crate) fn step_handshake(&mut self) -> io::Result<bool> {
        match self {
            Self::Tcp(_) => Ok(true),
            Self::Tls(s) => s.step_handshake(),
        }
    }
}

impl Read for WsCarrier {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(dst),
            Self::Tls(s) => s.read(dst),
        }
    }
}

impl Write for WsCarrier {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(src),
            Self::Tls(s) => s.write(src),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

enum WsStage {
    ClientUpgrade {
        parser: HttpHeadParser,
        expected_key: String,
        upgrade_req: Vec<u8>,
        upgrade_queued: bool,
        rx_head: Vec<u8>,
    },
    ServerUpgrade {
        parser: HttpHeadParser,
        expected_path: String,
        required_headers: Vec<(String, String)>,
        rx_head: Vec<u8>,
    },
    Open {
        decoder: WsDecoder,
    },
}

/// Non-blocking RFC 6455 WebSocket stream over TCP (`ws://`) or TLS 1.3 (`wss://`).
pub(crate) struct NonBlockingWs {
    carrier: WsCarrier,
    role: Role,
    stage: WsStage,
    tx_wire: Vec<u8>,
    tx_head: usize,
    rx_wire: Vec<u8>,
    rx_wire_head: usize,
    rx_app: Vec<u8>,
    rx_app_head: usize,
    peer_eof: bool,
    close_sent: bool,
}

impl NonBlockingWs {
    /// Wrap a connected TCP or TLS carrier in a client-side RFC 6455 WebSocket upgrade.
    pub(crate) fn new_client(
        carrier: WsCarrier,
        host_header: &str,
        path_and_query: &str,
        extra_headers: &[(String, String)],
    ) -> io::Result<Self> {
        let refs: Vec<(&str, &str)> = extra_headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let mut upgrade_req = Vec::with_capacity(256 + host_header.len() + path_and_query.len());
        let expected_key =
            build_client_upgrade_request(&mut upgrade_req, host_header, path_and_query, &refs)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        let mut ws = Self {
            carrier,
            role: Role::Client,
            stage: WsStage::ClientUpgrade {
                parser: HttpHeadParser::new(HttpParserConfig::default()),
                expected_key,
                upgrade_req,
                upgrade_queued: false,
                rx_head: Vec::new(),
            },
            tx_wire: Vec::new(),
            tx_head: 0,
            rx_wire: Vec::new(),
            rx_wire_head: 0,
            rx_app: Vec::new(),
            rx_app_head: 0,
            peer_eof: false,
            close_sent: false,
        };
        ws.queue_client_upgrade_if_ready();
        Ok(ws)
    }

    /// Wrap an accepted TCP or TLS carrier in a server-side RFC 6455 WebSocket upgrade.
    pub(crate) fn new_server(
        carrier: WsCarrier,
        expected_path: String,
        required_headers: Vec<(String, String)>,
    ) -> Self {
        Self {
            carrier,
            role: Role::Server,
            stage: WsStage::ServerUpgrade {
                parser: HttpHeadParser::new(HttpParserConfig::default()),
                expected_path,
                required_headers,
                rx_head: Vec::new(),
            },
            tx_wire: Vec::new(),
            tx_head: 0,
            rx_wire: Vec::new(),
            rx_wire_head: 0,
            rx_app: Vec::new(),
            rx_app_head: 0,
            peer_eof: false,
            close_sent: false,
        }
    }

    pub(crate) fn as_raw_fd(&self) -> RawFd {
        self.carrier.as_raw_fd()
    }

    pub(crate) const fn is_ready(&self) -> bool {
        matches!(self.stage, WsStage::Open { .. })
    }

    pub(crate) fn has_buffered_read(&self) -> bool {
        self.rx_app_head < self.rx_app.len() || self.rx_wire_head < self.rx_wire.len()
    }

    pub(crate) fn wants_write(&self) -> bool {
        self.tx_head < self.tx_wire.len() || self.carrier.wants_write()
    }

    pub(crate) fn should_arm_write(&self, has_app_bytes: bool) -> bool {
        if self.is_ready() {
            has_app_bytes || self.wants_write()
        } else {
            self.wants_write()
        }
    }

    fn queue_client_upgrade_if_ready(&mut self) {
        if !self.carrier.is_ready() {
            return;
        }
        if let WsStage::ClientUpgrade {
            upgrade_req,
            upgrade_queued,
            ..
        } = &mut self.stage
            && !*upgrade_queued
        {
            self.tx_wire.extend_from_slice(upgrade_req);
            upgrade_req.clear();
            *upgrade_queued = true;
        }
    }

    fn flush_tx_wire(&mut self) -> io::Result<()> {
        self.carrier.drive_write()?;
        self.queue_client_upgrade_if_ready();
        if !self.carrier.is_ready() {
            return Ok(());
        }
        while self.tx_head < self.tx_wire.len() {
            match self.carrier.write(&self.tx_wire[self.tx_head..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "websocket carrier closed during write",
                    ));
                }
                Ok(n) => self.tx_head += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        if self.tx_head >= self.tx_wire.len() {
            self.tx_wire.clear();
            self.tx_head = 0;
            if self.tx_wire.capacity() > BUFFER_SHRINK_TARGET * 2 {
                self.tx_wire.shrink_to(BUFFER_SHRINK_TARGET);
            }
        }
        self.carrier.drive_write()
    }

    /// Flush queued TLS ciphertext or WebSocket wire frames without blocking.
    pub(crate) fn drive_write(&mut self) -> io::Result<()> {
        if !self.carrier.is_ready() && !self.carrier.step_handshake()? {
            return Ok(());
        }
        self.flush_tx_wire()
    }

    /// Advance non-blocking TLS + HTTP/1.1 WebSocket Upgrade handshake.
    ///
    /// Returns `Ok(true)` once the connection is in RFC 6455 binary frame mode.
    pub(crate) fn step_handshake(&mut self) -> io::Result<bool> {
        if self.is_ready() {
            self.flush_tx_wire()?;
            return Ok(true);
        }
        if !self.carrier.step_handshake()? {
            return Ok(false);
        }
        self.flush_tx_wire()?;
        match self.role {
            Role::Client => self.step_client_upgrade(),
            Role::Server => self.step_server_upgrade(),
        }
    }

    fn step_client_upgrade(&mut self) -> io::Result<bool> {
        let mut scratch = [0u8; 4096];
        loop {
            let parsed = {
                let WsStage::ClientUpgrade {
                    parser, rx_head, ..
                } = &mut self.stage
                else {
                    return Ok(true);
                };
                if rx_head.is_empty() {
                    None
                } else {
                    parser.parse_response(rx_head, false).map_err(|err| {
                        io::Error::new(io::ErrorKind::InvalidData, err.to_string())
                    })?
                }
            };
            if let Some((head, end)) = parsed {
                if head.status == 401 || head.status == 403 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("websocket upgrade rejected: HTTP {}", head.status),
                    ));
                }
                let hdrs = decode_http_headers(&head.headers);
                let WsStage::ClientUpgrade {
                    expected_key,
                    rx_head,
                    ..
                } = &mut self.stage
                else {
                    return Ok(true);
                };
                validate_client_upgrade_response(head.status, &hdrs, expected_key).map_err(
                    |err| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("websocket upgrade failed (HTTP {}): {err}", head.status),
                        )
                    },
                )?;
                if end < rx_head.len() {
                    self.rx_wire.extend_from_slice(&rx_head[end..]);
                }
                self.stage = WsStage::Open {
                    decoder: WsDecoder::new(Role::Client, DEFAULT_MAX_MESSAGE_BYTES),
                };
                return Ok(true);
            }
            match self.carrier.read(&mut scratch) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "peer closed during websocket upgrade",
                    ));
                }
                Ok(n) => {
                    if let WsStage::ClientUpgrade { rx_head, .. } = &mut self.stage {
                        rx_head.extend_from_slice(&scratch[..n]);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
    }

    fn step_server_upgrade(&mut self) -> io::Result<bool> {
        let mut scratch = [0u8; 4096];
        loop {
            let parsed = {
                let WsStage::ServerUpgrade {
                    parser, rx_head, ..
                } = &mut self.stage
                else {
                    return Ok(true);
                };
                if rx_head.is_empty() {
                    None
                } else {
                    parser.parse_request(rx_head).map_err(|err| {
                        io::Error::new(io::ErrorKind::InvalidData, err.to_string())
                    })?
                }
            };
            if let Some((head, end)) = parsed {
                let hdrs = decode_http_headers(&head.headers);
                let (expected_path, required_headers) = match &self.stage {
                    WsStage::ServerUpgrade {
                        expected_path,
                        required_headers,
                        ..
                    } => (expected_path.clone(), required_headers.clone()),
                    WsStage::ClientUpgrade { .. } | WsStage::Open { .. } => return Ok(true),
                };
                if head.method != "GET" {
                    self.send_http_reject(405, "Method Not Allowed");
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "websocket upgrade requires GET",
                    ));
                }
                let req_path = head.target.split('?').next().unwrap_or("");
                if expected_path != "/" && req_path != expected_path {
                    self.send_http_reject(404, "Not Found");
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!(
                            "websocket path mismatch: expected {expected_path}, got {req_path}"
                        ),
                    ));
                }
                if !verify_required_headers(&head.headers, &required_headers) {
                    self.send_http_reject(401, "Unauthorized");
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "websocket upgrade rejected: missing or invalid required header",
                    ));
                }
                let accept_key = match validate_server_upgrade_headers(&hdrs) {
                    Ok(k) => k,
                    Err(err) => {
                        self.send_http_reject(400, "Bad Request");
                        return Err(io::Error::new(io::ErrorKind::InvalidData, err.to_string()));
                    }
                };
                serialize_server_upgrade_response(&mut self.tx_wire, &accept_key, &[])
                    .map_err(|err| io::Error::other(err.to_string()))?;
                if let WsStage::ServerUpgrade { rx_head, .. } = &mut self.stage
                    && end < rx_head.len()
                {
                    self.rx_wire.extend_from_slice(&rx_head[end..]);
                }
                self.stage = WsStage::Open {
                    decoder: WsDecoder::new(Role::Server, DEFAULT_MAX_MESSAGE_BYTES),
                };
                self.flush_tx_wire()?;
                return Ok(true);
            }
            match self.carrier.read(&mut scratch) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "client closed during websocket upgrade",
                    ));
                }
                Ok(n) => {
                    if let WsStage::ServerUpgrade { rx_head, .. } = &mut self.stage {
                        rx_head.extend_from_slice(&scratch[..n]);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
    }

    fn send_http_reject(&mut self, status: u16, reason: &str) {
        let resp =
            format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        self.tx_wire.extend_from_slice(resp.as_bytes());
        drop(self.flush_tx_wire());
    }

    fn drain_rx_wire(&mut self) -> io::Result<()> {
        let mut idle_frames = 0u32;
        while self.rx_wire_head < self.rx_wire.len() {
            let decoded = {
                let WsStage::Open { decoder } = &mut self.stage else {
                    return Ok(());
                };
                decoder
                    .feed(&self.rx_wire, &mut self.rx_wire_head)
                    .map_err(|err| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("websocket frame: {err}"),
                        )
                    })?
            };
            let Some(msg) = decoded else {
                break;
            };
            match msg {
                WsMessage::Binary(data) => {
                    if data.is_empty() {
                        idle_frames = idle_frames.saturating_add(1);
                        if idle_frames > MAX_IDLE_WS_FRAMES {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "too many empty websocket binary frames",
                            ));
                        }
                    } else {
                        self.rx_app.extend_from_slice(&data);
                        break;
                    }
                }
                WsMessage::Ping(data) => {
                    idle_frames = idle_frames.saturating_add(1);
                    if idle_frames > MAX_IDLE_WS_FRAMES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "too many consecutive websocket ping frames",
                        ));
                    }
                    if self.tx_wire.len().saturating_sub(self.tx_head) < MAX_CTRL_TX_BYTES {
                        drop(encode_pong(&mut self.tx_wire, self.role, &data));
                        self.flush_tx_wire()?;
                    }
                }
                WsMessage::Pong(_) => {
                    idle_frames = idle_frames.saturating_add(1);
                    if idle_frames > MAX_IDLE_WS_FRAMES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "too many consecutive websocket pong frames",
                        ));
                    }
                }
                WsMessage::Close { .. } => {
                    if !self.close_sent {
                        drop(encode_close(&mut self.tx_wire, self.role, Some(1000), ""));
                        self.close_sent = true;
                        drop(self.flush_tx_wire());
                    }
                    self.peer_eof = true;
                    break;
                }
                WsMessage::Text(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected text websocket frame on FCH1 transport",
                    ));
                }
            }
        }
        compact_buffer(&mut self.rx_wire, &mut self.rx_wire_head);
        Ok(())
    }
}

impl Read for NonBlockingWs {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if !self.is_ready() && !self.step_handshake()? {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let mut scratch = [0u8; CARRIER_READ_CHUNK];
        loop {
            if self.rx_app_head < self.rx_app.len() {
                let avail = self.rx_app.len() - self.rx_app_head;
                let take = avail.min(dst.len());
                dst[..take]
                    .copy_from_slice(&self.rx_app[self.rx_app_head..self.rx_app_head + take]);
                self.rx_app_head += take;
                compact_buffer(&mut self.rx_app, &mut self.rx_app_head);
                return Ok(take);
            }
            if self.rx_wire_head < self.rx_wire.len() {
                self.drain_rx_wire()?;
                if self.rx_app_head < self.rx_app.len() {
                    continue;
                }
            }
            if self.peer_eof {
                return Ok(0);
            }
            self.flush_tx_wire()?;
            match self.carrier.read(&mut scratch) {
                Ok(0) => {
                    self.peer_eof = true;
                    return Ok(0);
                }
                Ok(n) => {
                    self.rx_wire.extend_from_slice(&scratch[..n]);
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return Err(io::Error::from(io::ErrorKind::WouldBlock));
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
    }
}

impl Write for NonBlockingWs {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        self.drive_write()?;
        if !self.is_ready() {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        if src.is_empty() {
            return Ok(0);
        }
        if self.tx_head < self.tx_wire.len() || self.carrier.wants_write() {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let chunk_len = src.len().min(MAX_WS_FRAME_PAYLOAD);
        encode_binary(&mut self.tx_wire, self.role, &src[..chunk_len])
            .map_err(|err| io::Error::other(err.to_string()))?;
        self.flush_tx_wire()?;
        Ok(chunk_len)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.drive_write()
    }
}

fn compact_buffer(buf: &mut Vec<u8>, head: &mut usize) {
    if *head >= buf.len() {
        buf.clear();
        *head = 0;
        if buf.capacity() > BUFFER_SHRINK_TARGET * 2 {
            buf.shrink_to(BUFFER_SHRINK_TARGET);
        }
    } else if *head >= BUFFER_SHRINK_TARGET / 2 {
        buf.drain(..*head);
        *head = 0;
    }
}

fn decode_http_headers(raw: &[(String, Vec<u8>)]) -> Vec<(String, String)> {
    raw.iter()
        .map(|(k, v)| (k.clone(), String::from_utf8_lossy(v).into_owned()))
        .collect()
}

fn verify_required_headers(received: &[(String, Vec<u8>)], required: &[(String, String)]) -> bool {
    for (req_name, req_val) in required {
        let mut matched: Option<&[u8]> = None;
        for (name, val) in received {
            if name.eq_ignore_ascii_case(req_name) {
                if matched.is_some() {
                    return false;
                }
                matched = Some(val.as_slice());
            }
        }
        let Some(actual) = matched else {
            return false;
        };
        if !constant_time_eq(trim_http_ows(actual), req_val.as_bytes()) {
            return false;
        }
    }
    true
}

fn trim_http_ows(mut bytes: &[u8]) -> &[u8] {
    while let Some(&b) = bytes.first() {
        if b == b' ' || b == b'\t' {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = bytes.last() {
        if b == b' ' || b == b'\t' {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Format an RFC 9110 `Host` header value from `host`, `port`, and `tls`.
pub(crate) fn format_ws_host_header(host: &str, port: u16, tls: bool) -> String {
    let default_port = if tls { 443 } else { 80 };
    let bracketed = host.contains(':') && !host.starts_with('[');
    match (bracketed, port == default_port) {
        (true, true) => format!("[{host}]"),
        (true, false) => format!("[{host}]:{port}"),
        (false, true) => host.to_owned(),
        (false, false) => format!("{host}:{port}"),
    }
}

/// Parse and validate an optional `headers` map (`map<string, string>`) passed to a `ws://`/`wss://` leaf.
pub(crate) fn parse_ws_headers(
    route: &'static str,
    arg: Option<&Arg>,
) -> Result<Vec<(String, String)>, LeafError> {
    let Some(arg) = arg else {
        return Ok(Vec::new());
    };
    let rows = match arg {
        Arg::Nil => return Ok(Vec::new()),
        Arg::Map(rows) => rows,
        _ => {
            return Err(LeafError::invalid_argument(
                route,
                "headers must be map<string, string> or nil",
            ));
        }
    };
    let mut out = Vec::with_capacity(rows.len());
    for (name, val) in rows {
        let value = match val {
            Arg::Str(s) => s.as_str(),
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    format!("header value for '{name}' must be string"),
                ));
            }
        };
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
        {
            return Err(LeafError::invalid_argument(
                route,
                format!("invalid WebSocket header name: {name}"),
            ));
        }
        if is_reserved_ws_header(name) {
            return Err(LeafError::invalid_argument(
                route,
                format!("reserved WebSocket handshake header cannot be overridden: {name}"),
            ));
        }
        if value.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            return Err(LeafError::invalid_argument(
                route,
                format!("invalid WebSocket header value for '{name}'"),
            ));
        }
        out.push((name.clone(), value.to_owned()));
    }
    Ok(out)
}

fn is_reserved_ws_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("host")
        || name.eq_ignore_ascii_case("upgrade")
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("sec-websocket-key")
        || name.eq_ignore_ascii_case("sec-websocket-version")
        || name.eq_ignore_ascii_case("sec-websocket-accept")
}
