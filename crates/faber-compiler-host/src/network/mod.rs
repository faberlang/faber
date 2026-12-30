//! Outbound and inbound HTTP, TCP, and `faber:mesh` [`AgentTool`] plugins.
//!
//! All outbound calls (`http_request`, `tcp_request`, `mesh_call`) integrate
//! with `faber:compiler/tasks_submit` for parallel batch execution and optional
//! `detached: true` / `notify: true|false` background execution. All inbound
//! listeners (`http_server_start`, `tcp_listen`, `mesh_node_start`) spawn
//! detached background tasks on the calling agent's [`TaskSupervisor`], push
//! live inbox notifications when requested, and tear down cleanly via
//! their stop tools, `task_cancel`, or session exit (`cancel_all`).

mod http_client;
mod http_server;
mod http_wire;
mod mesh;
mod tcp;

#[cfg(test)]
#[path = "http_test.rs"]
mod http_test;

#[cfg(test)]
#[path = "tcp_test.rs"]
mod tcp_test;

#[cfg(test)]
#[path = "mesh_test.rs"]
mod mesh_test;

use crate::CliDispatch;
use faber_leaf::{Arg, Reply};
use radix_mcp::protocol::ToolAnnotations;
use serde_json::{Map, Value, json};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, WaitTimeoutResult};
use std::time::Duration;

/// Default outbound HTTP timeout (30 seconds).
pub const DEFAULT_HTTP_TIMEOUT_MS: u64 = 30_000;

/// Default outbound TCP timeout (5 seconds).
pub const DEFAULT_TCP_TIMEOUT_MS: u64 = 5_000;

/// Default outbound mesh call timeout (10 seconds).
pub const DEFAULT_MESH_TIMEOUT_MS: u64 = 10_000;

/// Default response body cap returned to the agent (256 KiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 256 * 1024;

/// Maximum entries retained per listener/node history ring buffer.
pub(super) const MAX_RECORDED_EVENTS: usize = 256;

/// Maximum concurrent connection handler threads per HTTP/TCP listener.
pub(super) const MAX_CONCURRENT_CONNS: usize = 32;

/// Only the listener owns this list. A handler holds its shutdown socket
/// until it finishes, so cancellation can interrupt blocked reads and wait
/// for handlers without keeping a completed connection open.
#[derive(Default)]
struct Connections(Vec<std::sync::Weak<std::net::TcpStream>>);

impl Connections {
    fn active(&mut self) -> usize {
        self.0.retain(|conn| conn.strong_count() != 0);
        self.0.len()
    }

    fn track(&mut self, stream: &std::net::TcpStream) -> std::io::Result<Arc<std::net::TcpStream>> {
        let socket = Arc::new(stream.try_clone()?);
        self.0.push(Arc::downgrade(&socket));
        Ok(socket)
    }

    fn interrupt_and_drain(&mut self, timeout: Duration) -> bool {
        for socket in self.0.iter().filter_map(std::sync::Weak::upgrade) {
            drop(socket.shutdown(std::net::Shutdown::Both));
        }
        let deadline = std::time::Instant::now() + timeout;
        while self.active() != 0 {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        true
    }
}

/// Host configuration for [`register_network_tools`].
#[derive(Clone, Debug)]
pub struct NetworkConfig {
    /// Default timeout in milliseconds for `http_request`.
    pub http_timeout_ms: u64,
    /// Default timeout in milliseconds for `tcp_request`.
    pub tcp_timeout_ms: u64,
    /// Default timeout in milliseconds for `mesh_call`.
    pub mesh_timeout_ms: u64,
    /// Maximum response body bytes returned by `http_request` before truncation.
    pub max_body_bytes: usize,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            http_timeout_ms: DEFAULT_HTTP_TIMEOUT_MS,
            tcp_timeout_ms: DEFAULT_TCP_TIMEOUT_MS,
            mesh_timeout_ms: DEFAULT_MESH_TIMEOUT_MS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

/// Shared registry owning active local HTTP servers, TCP listeners, and Mesh
/// nodes started by network tools in a session.
struct NetworkManager {
    config: NetworkConfig,
    http: http_server::HttpServerRegistry,
    tcp: tcp::TcpListenerRegistry,
    mesh: mesh::MeshRegistry,
}

impl NetworkManager {
    fn new(config: NetworkConfig) -> Self {
        Self {
            config,
            http: http_server::HttpServerRegistry::new(),
            tcp: tcp::TcpListenerRegistry::new(),
            mesh: mesh::MeshRegistry::new(),
        }
    }

    fn shutdown_all(&self) {
        self.http.stop_all();
        self.tcp.stop_all();
        self.mesh.stop_all();
    }
}

/// Handle returned by [`register_network_tools`] for explicit session teardown.
#[derive(Clone)]
pub struct NetworkHandle {
    manager: Arc<NetworkManager>,
}

impl NetworkHandle {
    /// Stop all active HTTP servers, TCP listeners, and Mesh nodes synchronously.
    pub fn shutdown_all(&self) {
        self.manager.shutdown_all();
    }
}

/// Register outbound and inbound HTTP, TCP, and Mesh plugins on `dispatch`.
///
/// Every tool declares `read_only_hint: false` and `open_world_hint: true`, so
/// `--read-only` sessions omit and refuse them automatically.
pub fn register_network_tools(dispatch: &CliDispatch, config: NetworkConfig) -> NetworkHandle {
    let manager = Arc::new(NetworkManager::new(config));
    http_client::register(dispatch, Arc::clone(&manager));
    http_server::register(dispatch, Arc::clone(&manager));
    tcp::register(dispatch, Arc::clone(&manager));
    mesh::register(dispatch, Arc::clone(&manager));
    NetworkHandle { manager }
}

pub(super) fn network_annotations(title: &str) -> ToolAnnotations {
    ToolAnnotations {
        title: Some(title.to_owned()),
        read_only_hint: Some(false),
        destructive_hint: Some(false),
        idempotent_hint: Some(false),
        open_world_hint: Some(true),
    }
}

pub(super) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn wait_timeout_unpoisoned<'a, T>(
    cvar: &Condvar,
    guard: MutexGuard<'a, T>,
    timeout: Duration,
) -> (MutexGuard<'a, T>, WaitTimeoutResult) {
    match cvar.wait_timeout(guard, timeout) {
        Ok(pair) => pair,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Slot holding a listener/node task's completion waiter handle once spawned.
pub(super) type DoneSignalSlot = Mutex<Option<crate::tasks::DoneSignal>>;

pub(super) fn wait_done_signal(slot: &DoneSignalSlot, timeout: Duration) -> bool {
    let signal = lock_unpoisoned(slot).clone();
    let Some(signal) = signal else {
        return false;
    };
    let deadline = std::time::Instant::now() + timeout;
    let mut done = lock_unpoisoned(&signal.0);
    while done.is_none() {
        let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
            break;
        };
        let (next, _) = wait_timeout_unpoisoned(&signal.1, done, rem);
        done = next;
    }
    matches!(
        *done,
        Some(crate::TaskStatus::Completed | crate::TaskStatus::Cancelled)
    )
}

pub(super) fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    let Some(value) = args.get(key) else {
        return Err(format!("missing required argument: {key}"));
    };
    let text = value
        .as_str()
        .ok_or_else(|| format!("argument '{key}' must be a string"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("argument '{key}' must not be empty"));
    }
    Ok(trimmed)
}

pub(super) fn optional_str<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = value
        .as_str()
        .ok_or_else(|| format!("argument '{key}' must be a string"))?;
    Ok(Some(text))
}

pub(super) fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, String> {
    let Some(value) = args.get(key) else {
        return Ok(default);
    };
    if value.is_null() {
        return Ok(default);
    }
    value
        .as_bool()
        .ok_or_else(|| format!("argument '{key}' must be a boolean"))
}

pub(super) fn optional_u64(
    args: &Value,
    key: &str,
    default: u64,
    min: u64,
    max: u64,
) -> Result<u64, String> {
    let Some(value) = args.get(key) else {
        return Ok(default);
    };
    if value.is_null() {
        return Ok(default);
    }
    let parsed = value
        .as_u64()
        .ok_or_else(|| format!("argument '{key}' must be a non-negative integer"))?;
    if parsed < min || parsed > max {
        return Err(format!("argument '{key}' must be within {min}..={max}"));
    }
    Ok(parsed)
}

pub(super) fn require_i64(args: &Value, key: &str) -> Result<i64, String> {
    let Some(value) = args.get(key) else {
        return Err(format!("missing required argument: {key}"));
    };
    value
        .as_i64()
        .ok_or_else(|| format!("argument '{key}' must be an integer"))
}

pub(super) fn parse_headers_object(value: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let map = value
        .as_object()
        .ok_or_else(|| "argument 'headers' must be an object of string pairs".to_owned())?;
    let mut headers = Vec::with_capacity(map.len());
    for (name, val) in map {
        let Some(text) = val.as_str() else {
            return Err(format!("header '{name}' value must be a string"));
        };
        validate_header_pair(name, text)?;
        headers.push((name.clone(), text.to_owned()));
    }
    Ok(headers)
}

pub(super) fn validate_header_pair(name: &str, value: &str) -> Result<(), String> {
    if name.is_empty()
        || name
            .bytes()
            .any(|b| b <= 0x20 || b == b':' || b == 0x7f || b >= 0x80)
    {
        return Err(format!("invalid HTTP header name '{name}'"));
    }
    if value
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == b'\0')
    {
        return Err(format!(
            "HTTP header '{name}' value contains forbidden control characters"
        ));
    }
    Ok(())
}

pub(super) fn encode_payload(text: &str, encoding: &str) -> Result<Vec<u8>, String> {
    match encoding {
        "utf8" | "utf-8" => Ok(text.as_bytes().to_vec()),
        "hex" => decode_hex(text),
        _ => Err(format!(
            "unsupported encoding '{encoding}' (expected 'utf8' or 'hex')"
        )),
    }
}

fn decode_hex(raw: &str) -> Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = raw.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !cleaned.len().is_multiple_of(2) {
        return Err("hex payload must contain an even number of hex digits".to_owned());
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    let (pairs, _) = cleaned.as_chunks::<2>();
    for pair in pairs {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(format!("invalid hex character '{}'", char::from(byte))),
    }
}

pub(super) fn bytes_to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

pub(super) fn truncate_utf8_preview(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_owned(), true)
}

pub(super) fn json_to_leaf_arg(value: &Value) -> Arg {
    match value {
        Value::Null => Arg::Nil,
        Value::Bool(v) => Arg::Bool(*v),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                Arg::Int(i)
            } else if let Some(f) = num.as_f64() {
                Arg::Float(f)
            } else {
                Arg::Str(num.to_string())
            }
        }
        Value::String(s) => Arg::Str(s.clone()),
        Value::Array(items) => Arg::List(items.iter().map(json_to_leaf_arg).collect()),
        Value::Object(entries) => Arg::Map(
            entries
                .iter()
                .map(|(k, v)| (k.clone(), json_to_leaf_arg(v)))
                .collect(),
        ),
    }
}

pub(super) fn leaf_reply_to_json(reply: &Reply) -> Value {
    match reply {
        Reply::Unit | Reply::Nil => Value::Null,
        Reply::Bool(v) => Value::Bool(*v),
        Reply::Int(i) => json!(*i),
        Reply::Float(f) => json!(*f),
        Reply::Str(s) => Value::String(s.clone()),
        Reply::Bytes(bytes) => Value::Array(bytes.iter().map(|b| json!(*b)).collect()),
        Reply::Strs(items) => Value::Array(items.iter().cloned().map(Value::String).collect()),
        Reply::List(items) => Value::Array(items.iter().map(leaf_reply_to_json).collect()),
        Reply::Map(entries) => {
            let mut map = Map::new();
            for (k, v) in entries {
                map.insert(k.clone(), leaf_reply_to_json(v));
            }
            Value::Object(map)
        }
    }
}
