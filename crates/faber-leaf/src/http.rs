//! Blocking HTTP/1.1 effects, plus a byte-preserving one-shot download API.
//!
//! Route callers supply positional `Arg` values and receive owned `Reply` values or `LeafError`.
//! Integer handles index process-global agents, listeners, readers, writers, and sent requests;
//! accepted server requests instead use string ids in a separate table. No HIR/MIR or compiler
//! side tables enter this layer. The runtime adapters own frame delivery and scheduling; this
//! module owns sockets, HTTP framing with httparse, and TLS streams/configuration with rustls.
//!
//! Callers must serialize operations on a handle and reset only between executions. Stream I/O
//! happens after removing or cloning a resource out of its mutex-protected table; in-flight work
//! is not cancelled by clearing that table. Client calls open fresh connections and ask the peer
//! to close them. Socket timeouts cover reads/writes, not DNS resolution, TCP connect, or accept.
//!
//! Failures return structured errors rather than diagnostics; effects are not rolled back.
//! Parsing has header/chunk bounds and body-length checks, but streaming reads are not a total
//! download quota. Calls can block, bind ports, contact remote hosts, read PEM files, and install
//! a process-wide TLS provider. HTTP status failures remain successful responses; only [`fetch`]
//! follows redirects. Framing checks are partial, not a strict HTTP conformance or security gate.
//! [`crate::serve`] owns registration; [`crate::websocket`] consumes accepted upgrade requests.

#[cfg(test)]
#[path = "http_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, ServerConfig, ServerConnection};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default buffered-body ceiling, also used for declared lengths when opening a reader (1 MiB).
const DEFAULT_MAX_BODY: usize = 1_048_576;
/// Default socket read/write timeout; not a connection or whole-operation deadline.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
/// Buffering bound used for incoming chunk-size lines, not a chunk-payload limit.
const MAX_CHUNK_LINE: usize = 64;

// Allocation counters survive reset; ids are process-local, not persistent resource identities.
static NEXT_ID: AtomicI64 = AtomicI64::new(1);
static NEXT_CONN: AtomicI64 = AtomicI64::new(1);
// None means the table has not been allocated yet, not that the transport is unavailable.
static HANDLES: Mutex<Option<HashMap<i64, Handle>>> = Mutex::new(None);
static REQUESTS: Mutex<Option<HashMap<String, RequestSlot>>> = Mutex::new(None);

/// Resources sharing the integer-id namespace; variant checks prevent using the wrong kind.
/// Active streams are temporarily removed during I/O, so another call can observe them as closed.
enum Handle {
    /// Reusable timeout/CA-path settings, not a connection pool. None adds no custom roots.
    Agent {
        /// Positive socket read/write timeout, applied after each new connection is established.
        timeout: Duration,
        /// Optional PEM file read on each HTTPS use; its certificates extend bundled trust roots.
        ca_path: Option<String>,
    },
    /// Bound socket and per-request body ceiling; None means plaintext, not deferred TLS setup.
    Listener {
        /// Bound listener; accept uses a cloned OS socket so the registry lock is not held.
        listener: TcpListener,
        /// Parser body ceiling for each accepted request, not a listener-wide byte budget.
        max_body: usize,
        /// Shared server configuration, or plaintext when absent; keys are loaded before storage.
        tls: Option<Arc<ServerConfig>>,
    },
    /// Incremental response body. `leftover` is buffered wire data; `remaining` counts undelivered
    /// Content-Length bytes, or is None for no usable length. Chunked framing uses its own end
    /// marker. A `done` reader stays registered until explicitly stopped or reset.
    Reader {
        /// Sole owned response transport, retained even after framing reaches `done`.
        stream: IoStream,
        /// Wire bytes read past the head; chunked readers must decode them before delivery.
        leftover: Vec<u8>,
        /// Declared Content-Length minus delivered bytes, saturating at zero; not a quota.
        remaining: Option<u64>,
        /// Whether chunk parsing, rather than length/EOF parsing, selects the next payload.
        chunked: bool,
        /// Completion already observed; subsequent reads return empty bytes without more I/O.
        done: bool,
    },
    /// Accepted server stream after emitting a chunked response head.
    Writer {
        /// Stream whose response head has already announced chunked transfer encoding.
        stream: IoStream,
    },
    /// Client request already sent; no response head has been consumed yet.
    ClientPending {
        /// Stream retained between `request_send` and the consuming `request_head` call.
        stream: IoStream,
    },
}

/// Accepted request awaiting exactly one response or upgrade; headers accompany the upgrade.
struct RequestSlot {
    /// One accepted request's transport; response/upgrade removes the entire slot before I/O.
    stream: IoStream,
    /// Original header order and duplicates for the WebSocket handshake; no buffered tail is kept.
    headers: Vec<(String, String)>,
}

/// Owned transport shared with WebSocket framing; Read/Write delegate to TCP or rustls.
/// TLS handshakes progress during I/O, so constructing a wrapper alone proves no handshake.
pub(crate) enum IoStream {
    /// Plain TCP; Drop additionally attempts a bidirectional shutdown.
    Plain(TcpStream),
    /// Client-side TLS connection that verifies the server using the configured trust roots.
    TlsClient(rustls::StreamOwned<ClientConnection, TcpStream>),
    /// Server TLS connection without client-certificate authentication.
    TlsServer(rustls::StreamOwned<ServerConnection, TcpStream>),
}

impl Read for IoStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::TlsClient(stream) => stream.read(buf),
            Self::TlsServer(stream) => stream.read(buf),
        }
    }
}

impl Write for IoStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::TlsClient(stream) => stream.write(buf),
            Self::TlsServer(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            Self::TlsClient(stream) => stream.flush(),
            Self::TlsServer(stream) => stream.flush(),
        }
    }
}

/// Lazily initialize and exclusively borrow the handle table, recovering poisoned state.
/// The callback must not re-enter this table or perform blocking socket I/O while holding it.
fn with_handles<T>(f: impl FnOnce(&mut HashMap<i64, Handle>) -> T) -> T {
    let mut guard = match HANDLES.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

/// Borrow the separate accepted-request table with the same poison-recovery policy as handles.
/// The callback must not re-enter this table or perform blocking socket I/O while holding it.
fn with_requests<T>(f: impl FnOnce(&mut HashMap<String, RequestSlot>) -> T) -> T {
    let mut guard = match REQUESTS.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

/// Allocate a process-local integer id; relaxed ordering is enough because the mutex publishes
/// the resource itself. This counter is not restarted by reset.
fn insert_handle(handle: Handle) -> i64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    with_handles(|map| {
        map.insert(id, handle);
    });
    id
}

/// Drop all registered HTTP resources and unclaimed accepted requests.
///
/// This closes owned sockets without sending application-level responses, and discards agent
/// settings. Allocation counters and the installed TLS provider are unchanged. Calls using
/// removed/cloned resources can still finish or register new state, so callers must quiesce HTTP
/// work before resetting at an execution boundary. Streams already transferred to WebSocket
/// belong to that leaf and are not reset here.
pub fn reset_handles() {
    with_handles(HashMap::clear);
    with_requests(HashMap::clear);
}

/// Consume an accepted request for WebSocket upgrade, transferring its stream and header rows.
/// A missing/already-consumed id returns `Closed` on `websocket:accept`; no HTTP response is sent.
/// The upgrade implementation owns handshake validation after this one-way transfer. Only the
/// transport and headers survive: method, target, and any bytes over-read by the HTTP parser are
/// not carried into WebSocket framing.
pub(crate) fn take_upgrade(
    request_id: &str,
) -> Result<(IoStream, Vec<(String, String)>), LeafError> {
    with_requests(|map| match map.remove(request_id) {
        Some(slot) => Ok((slot.stream, slot.headers)),
        None => Err(LeafError::closed("websocket:accept", "request closed")),
    })
}

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "http:agent",
    "http:get",
    "http:delete",
    "http:post",
    "http:put",
    "http:patch",
    "http:request",
    "http:request_open",
    "http:read",
    "http:request_send",
    "http:request_head",
    "http:listen",
    "http:listen_tls",
    "http:accept",
    "http:respond",
    "http:respond_open",
    "http:respond_chunk",
    "http:respond_finish",
    "http:stop",
    "http:port",
];

/// Test exact registered route membership without opening sockets or validating arguments.
///
/// An unregistered `http:` name returns `false`; the Rust-only [`fetch`] API is not a route.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Execute one registered `http:*` operation synchronously, with process-global resource state.
///
/// `None` means an unknown route and has no effects. `Some(Ok(reply))` owns the result;
/// `Some(Err(error))` means a recognized route failed, not that another leaf should retry it.
/// Positional forms below omit the `http:` prefix. Extra arguments are generally ignored.
///
/// # Client calls
///
/// - `agent(timeout_ms?, ca_path?)` returns an integer settings handle. Missing, mistyped, or
///   nonpositive timeouts use 60 seconds; the optional PEM path is read only for HTTPS requests.
/// - `get`/`delete` take `[agent?, url, headers?]`; `post`/`put`/`patch` accept
///   `[agent?, url, headers?, body?]` or `[agent?, url, body]`. A leading integer is an agent id;
///   unknown or wrong-kind agent ids silently select default settings.
/// - `request`/`request_open`/`request_send` take `[agent?, method, url, headers?, body?]`.
///   Ordinary requests return a map with integer `status`, header rows, and lossy UTF-8 `body`.
///   They do not follow redirects. `request_open` returns `reader`, `status`, and `headers` after
///   the response head; `request_send` instead returns a pending integer id before reading it.
/// - `request_head(pending_id)` consumes that pending id and returns the same reader map.
///   `read(reader, max?)` returns binary `bytes` and boolean `done`; absent/nonpositive limits
///   default to 65,536 bytes. Chunked reads consume whole chunks and refuse an individual chunk
///   above that limit, rather than splitting it; combining whole chunks can exceed the requested
///   result size. Finished readers stay registered and return empty bytes with `done: true`.
///   EOF or recognized peer-close errors can also set `done` before a declared length is met;
///   completion is not a certificate that the peer supplied the whole declared body. Buffered
///   head over-read bytes are delivered without trimming them to the declared remaining length.
///
/// # Server calls and ownership
///
/// - `listen(port, host?, max_body?)` accepts host strings and body limits in either trailing
///   slot; defaults are `0.0.0.0` and 1 MiB. `listen_tls(port, cert, key, host?, max_body?)` uses
///   PEM file paths in fixed slots. Ports must fit `0..=65535`; zero asks the OS to choose one.
/// - `port(listener)` returns the bound port. `accept(listener)` blocks for one parsed request,
///   returning string `id`, integer `connection`, `method`, `path`, header rows, and lossy UTF-8
///   `body`. Retain the string id for a response or WebSocket upgrade; it is not a listener id.
/// - `respond(id, status, headers?, body?)` consumes that request. `respond_open(id, status,
///   headers?)` consumes it and returns an integer chunked writer. `respond_chunk(writer, body)`
///   writes a whole chunk; an empty body emits the terminator. `respond_finish(writer)` consumes
///   the writer, emits the terminator, flushes, and closes the response. Validation of argument
///   types happens before taking the request; a write failure after taking it still consumes it.
///   Chunk-write failure instead restores the writer for explicit cleanup. Status values outside
///   `u16` fall back to 200.
/// - `stop(integer_id)` drops any integer handle, succeeding even if absent. It does not remove
///   pending string-id requests; response, upgrade, or [`reset_handles`] consumes those.
///
/// Headers accept a string-pair map or a list of maps with string `name`/`value` fields; incomplete
/// list rows are skipped. `Nil`, string lists, or an absent headers slot mean no headers. Bodies
/// accept text or bytes; other/missing values become empty bytes. Header replies are lists of
/// `name`/`value` maps in parsed order. Callers must supply trusted methods and header text: this
/// layer does not escape them or reconcile user framing headers with generated ones. Dropping
/// a returned id does not close its resource; use `stop`, finish the response, or reset when idle.
///
/// Buffered client responses and declared lengths when opening readers use a 1 MiB parser ceiling.
/// Streaming reads have no cumulative quota. For unframed/EOF-delimited bodies, initial head
/// over-read bytes can bypass the ceiling; see [`fetch`] for the same parser's bound limitations.
/// Response parsing consumes one head; it does not skip informational responses or infer bodyless
/// responses from the method/status. Chunked decoders skip trailing delimiter bytes without
/// validating their contents. Do not use successful parsing as validation of an untrusted peer.
///
/// # Errors
///
/// `Some(Err(error))` reports missing/mistyped required arguments, unsupported URL schemes,
/// invalid ports/framing, body-limit checks, TLS setup failures, or host I/O failures. Missing or
/// consumed resource ids return `Closed`; wrong resource kinds usually return `InvalidArgument`.
/// Helper failures may name a canonical route such as `http:request` rather than the alias used.
/// Network effects are not rolled back; a failed reader operation can consume its handle.
/// Non-2xx status codes are ordinary successful response data, not leaf errors.
///
/// # Panics
///
/// Read limits and listener body limits have no vector-capacity ceiling. Oversized allocations
/// can panic on capacity overflow; allocation failure follows the allocator's policy instead of
/// returning a leaf error. A panic after removing a resource does not restore its table entry.
#[must_use]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "http:agent" => Ok(agent(args)),
        "http:get" => client_call("GET", args, false),
        "http:delete" => client_call("DELETE", args, false),
        "http:post" => client_call("POST", args, true),
        "http:put" => client_call("PUT", args, true),
        "http:patch" => client_call("PATCH", args, true),
        "http:request" => generic(args, false),
        "http:request_open" => generic(args, true),
        "http:read" => read_chunk(args),
        "http:request_send" => request_send(args),
        "http:request_head" => request_head(args),
        "http:listen" => listen(args, false),
        "http:listen_tls" => listen(args, true),
        "http:accept" => accept(args),
        "http:respond" => respond(args),
        "http:respond_open" => respond_open(args),
        "http:respond_chunk" => respond_chunk(args),
        "http:respond_finish" => respond_finish(args),
        "http:stop" => stop(args),
        "http:port" => port(args),
        _ => return None,
    };
    Some(result)
}

/// Require a signed integer slot; handle identity and port bounds are checked by each operation.
fn expect_int(
    route: &'static str,
    args: &[Arg],
    index: usize,
    name: &str,
) -> Result<i64, LeafError> {
    match args.get(index) {
        Some(Arg::Int(value)) => Ok(*value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be numerus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Borrow a required positional string without coercion, distinguishing missing and wrong types.
fn expect_str<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
    name: &str,
) -> Result<&'a str, LeafError> {
    match args.get(index) {
        Some(Arg::Str(value)) => Ok(value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be textus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Normalize supported header carriers, preserving row order and duplicates.
/// Nil/string lists represent no headers; malformed rows in a recursive list are ignored.
/// Unsupported top-level types fail on the canonical `http:request` route, even for server calls.
fn headers_from_arg(arg: &Arg) -> Result<Vec<(String, String)>, LeafError> {
    match arg {
        Arg::Nil | Arg::Strs(_) => Ok(Vec::new()),
        Arg::List(items) => {
            let mut headers = Vec::new();
            for item in items {
                let Arg::Map(fields) = item else {
                    continue;
                };
                let name = fields
                    .iter()
                    .find(|(key, _)| key == "name")
                    .map(|(_, value)| value.clone());
                let value = fields
                    .iter()
                    .find(|(key, _)| key == "value")
                    .map(|(_, value)| value.clone());
                if let (Some(name), Some(value)) = (name, value) {
                    headers.push((name, value));
                }
            }
            Ok(headers)
        }
        Arg::Map(fields) => Ok(fields.clone()),
        _ => Err(LeafError::invalid_argument(
            "http:request",
            "headers must be a list of maps",
        )),
    }
}

/// Headers argument or none at `index`; absent means no headers.
fn optional_headers(args: &[Arg], index: usize) -> Result<Vec<(String, String)>, LeafError> {
    match args.get(index) {
        Some(arg) => headers_from_arg(arg),
        None => Ok(Vec::new()),
    }
}

/// Copy text as UTF-8 or raw bytes; all other argument kinds deliberately mean an empty body.
fn body_from_arg(arg: &Arg) -> Vec<u8> {
    match arg {
        Arg::Str(text) => text.as_bytes().to_vec(),
        Arg::Bytes(bytes) => bytes.clone(),
        _ => Vec::new(),
    }
}

/// Preserve header order and duplicates as nested `name`/`value` reply maps.
fn headers_reply(headers: &[(String, String)]) -> Reply {
    Reply::List(
        headers
            .iter()
            .map(|(name, value)| {
                Reply::Map(vec![
                    ("name".to_owned(), Reply::Str(name.clone())),
                    ("value".to_owned(), Reply::Str(value.clone())),
                ])
            })
            .collect(),
    )
}

/// Store timeout and optional CA-file settings without opening a connection or reading the file.
fn agent(args: &[Arg]) -> Reply {
    let timeout = match args.first() {
        Some(Arg::Int(ms)) if *ms > 0 => {
            Duration::from_millis(u64::try_from(*ms).unwrap_or(60_000))
        }
        _ => DEFAULT_TIMEOUT,
    };
    let ca_path = match args.get(1) {
        Some(Arg::Str(path)) => Some(path.clone()),
        _ => None,
    };
    Reply::Int(insert_handle(Handle::Agent { timeout, ca_path }))
}

/// Resolve an agent's settings, treating missing and wrong-kind ids as default settings.
fn lookup_agent(id: i64) -> (Duration, Option<String>) {
    with_handles(|map| match map.get(&id) {
        Some(Handle::Agent { timeout, ca_path }) => (*timeout, ca_path.clone()),
        _ => (DEFAULT_TIMEOUT, None),
    })
}

/// Owned normalized request input; None uses default client settings, and empty headers/body
/// mean no caller additions/payload. Methods, targets, and header text are not sanitized here.
struct ClientOpener {
    /// Optional settings id; an absent, unknown, or wrong-kind id selects defaults.
    agent: Option<i64>,
    /// Caller text copied directly into the request line, without method validation.
    method: String,
    /// Original URL, split at send time rather than normalized during argument conversion.
    url: String,
    /// Caller header rows appended after generated framing, preserving duplicates and order.
    headers: Vec<(String, String)>,
    /// Owned request bytes; an empty body omits the generated Content-Length header.
    body: Vec<u8>,
}

/// Execute a fixed-method convenience call as one buffered response, without redirect handling.
fn client_call(method: &str, args: &[Arg], has_body: bool) -> Result<Reply, LeafError> {
    let opener = parse_client_args(method, args, has_body)?;
    exchange(&opener, false)
}

/// Parse method/URL/header/body slots, shifted by one when a leading agent id is present.
fn opener_from_args(args: &[Arg]) -> Result<ClientOpener, LeafError> {
    let (offset, agent) = match args.first() {
        Some(Arg::Int(id)) => (1, Some(*id)),
        _ => (0, None),
    };
    let method = expect_str("http:request", args, offset, "method")?;
    let url = expect_str("http:request", args, offset + 1, "url")?;
    let headers = optional_headers(args, offset + 2)?;
    let body = args.get(offset + 3).map(body_from_arg).unwrap_or_default();
    Ok(ClientOpener {
        agent,
        method: method.to_owned(),
        url: url.to_owned(),
        headers,
        body,
    })
}

/// Share request normalization between the buffered and response-head-only generic calls.
fn generic(args: &[Arg], open: bool) -> Result<Reply, LeafError> {
    exchange(&opener_from_args(args)?, open)
}

/// Normalize convenience-call arguments; body methods allow either a header container followed
/// by a body or a body directly after the URL. Nil is a body in this positional shorthand.
fn parse_client_args(
    method: &str,
    args: &[Arg],
    has_body: bool,
) -> Result<ClientOpener, LeafError> {
    let (offset, agent) = match args.first() {
        Some(Arg::Int(id)) => (1, Some(*id)),
        _ => (0, None),
    };
    let url = expect_str("http:request", args, offset, "url")?.to_owned();
    if has_body {
        // Header containers disambiguate `[url, headers, body]` from `[url, body]`.
        // A non-header second slot is already the body; no later slot is consulted.
        let (headers, body) = match args.get(offset + 1) {
            Some(arg @ (Arg::List(_) | Arg::Map(_) | Arg::Strs(_))) => (
                headers_from_arg(arg)?,
                args.get(offset + 2).map(body_from_arg).unwrap_or_default(),
            ),
            Some(other) => (Vec::new(), body_from_arg(other)),
            None => (Vec::new(), Vec::new()),
        };
        return Ok(ClientOpener {
            agent,
            method: method.to_owned(),
            url,
            headers,
            body,
        });
    }
    let headers = optional_headers(args, offset + 1)?;
    Ok(ClientOpener {
        agent,
        method: method.to_owned(),
        url,
        headers,
        body: Vec::new(),
    })
}

/// Minimal URL pieces for socket addressing and the HTTP request line, not a general URL model.
struct UrlParts {
    /// Select TLS and the default port; only lowercase `http` and `https` are admitted.
    https: bool,
    /// Literal authority host, keeping IPv6 brackets for socket addressing and Host headers.
    host: String,
    /// Explicit or scheme-default TCP port, without connection-policy restrictions.
    port: u16,
    /// Verbatim path/query suffix, or `/` when absent; no percent-decoding is performed.
    target: String,
}

/// Split a lowercase `http`/`https` URL, keeping IPv6 brackets and defaulting the scheme's port.
/// Missing paths become `/`; query-only targets are retained verbatim. Explicit ports must fit
/// `u16`, but authority syntax, userinfo, fragments, and percent escapes are not validated here.
fn split_url(url: &str) -> Result<UrlParts, LeafError> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| {
        LeafError::invalid_argument("http:request", format!("invalid URL `{url}`"))
    })?;
    let https = match scheme {
        "https" => true,
        "http" => false,
        _ => {
            return Err(LeafError::invalid_argument(
                "http:request",
                format!("unsupported scheme `{scheme}`"),
            ));
        }
    };
    let (authority, path) = match rest.find(['/', '?']) {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/"),
    };
    // WHY: an IPv6 literal carries colons of its own, so the port separator is
    // only a colon after the closing bracket.
    let port_colon = match authority.rfind(']') {
        Some(close) => authority[close..].find(':').map(|offset| close + offset),
        None => authority.rfind(':'),
    };
    let (host, port) = match port_colon.map(|index| (&authority[..index], &authority[index + 1..]))
    {
        Some((host, port)) if !host.is_empty() => {
            let parsed = port.parse::<u16>().map_err(|_| {
                LeafError::invalid_argument("http:request", format!("invalid port `{port}`"))
            })?;
            (host.to_owned(), parsed)
        }
        _ => (authority.to_owned(), if https { 443 } else { 80 }),
    };
    Ok(UrlParts {
        https,
        host,
        port,
        target: path.to_owned(),
    })
}

/// Open a fresh TCP/TLS stream and flush an HTTP/1.1 request with `Connection: close`.
/// Add Content-Length only for a nonempty body, then append caller headers verbatim; callers
/// must avoid conflicting framing/Host headers. Timeouts are installed only after TCP connect.
/// TLS uses bundled and platform/environment roots plus optional agent PEM roots; no client
/// authentication is performed.
fn send_request(opener: &ClientOpener) -> Result<IoStream, LeafError> {
    let (timeout, ca_path) = opener.agent.map_or((DEFAULT_TIMEOUT, None), lookup_agent);
    let url = split_url(&opener.url)?;
    let addr = format!("{}:{}", url.host, url.port);
    let tcp =
        TcpStream::connect(&addr).map_err(|err| LeafError::from_io("http:request", &addr, &err))?;
    configure_stream(&tcp, &addr, timeout, "http:request")?;
    let mut stream = if url.https {
        wrap_tls_client(tcp, &url.host, ca_path.as_deref())?
    } else {
        IoStream::Plain(tcp)
    };
    let host_header = if (url.https && url.port == 443) || (!url.https && url.port == 80) {
        url.host.clone()
    } else {
        format!("{}:{}", url.host, url.port)
    };
    let mut request = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        opener.method, url.target, host_header
    );
    if !opener.body.is_empty() {
        request.push_str("Content-Length: ");
        request.push_str(&opener.body.len().to_string());
        request.push_str("\r\n");
    }
    for (name, value) in &opener.headers {
        request.push_str(name);
        request.push_str(": ");
        request.push_str(value);
        request.push_str("\r\n");
    }
    request.push_str("\r\n");
    stream
        .write_all(request.as_bytes())
        .and_then(|()| {
            if opener.body.is_empty() {
                Ok(())
            } else {
                stream.write_all(&opener.body)
            }
        })
        .and_then(|()| stream.flush())
        .map_err(|err| LeafError::from_io("http:request", &addr, &err))?;
    Ok(stream)
}

/// Transfer the stream and over-read body bytes into a reader handle and expose the parsed head.
/// Content-Length starts as the full length because no body bytes have been delivered yet.
fn reader_reply(parsed: ParsedMessage, stream: IoStream) -> Reply {
    let remaining = parsed.content_length;
    let id = insert_handle(Handle::Reader {
        leftover: parsed.body,
        remaining,
        chunked: parsed.chunked,
        done: false,
        stream,
    });
    Reply::Map(vec![
        ("reader".to_owned(), Reply::Int(id)),
        ("status".to_owned(), Reply::Int(i64::from(parsed.status))),
        ("headers".to_owned(), headers_reply(&parsed.headers)),
    ])
}

/// Send once, then either drain the response as lossy text or register an incremental reader.
/// Both modes check a declared Content-Length against the default body ceiling when parsing.
fn exchange(opener: &ClientOpener, open: bool) -> Result<Reply, LeafError> {
    let mut stream = send_request(opener)?;
    let parsed = read_http_message(&mut stream, DEFAULT_MAX_BODY, true, !open)?;
    if open {
        return Ok(reader_reply(parsed, stream));
    }
    Ok(Reply::Map(vec![
        ("status".to_owned(), Reply::Int(i64::from(parsed.status))),
        ("headers".to_owned(), headers_reply(&parsed.headers)),
        (
            "body".to_owned(),
            Reply::Str(String::from_utf8_lossy(&parsed.body).into_owned()),
        ),
    ]))
}

/// Owned response returned by [`fetch`], including non-2xx statuses as ordinary data.
///
/// The fetch operation registers no handle. Body framing has been removed, but no text decoding
/// or content-encoding decompression is performed; headers can still describe those wire encodings.
#[derive(Debug)]
pub struct Fetched {
    /// Parsed status of the returned head; redirect responses followed by `fetch` are omitted.
    pub status: u16,
    /// Header names and lossy UTF-8 values in parsed arrival order, preserving duplicates.
    /// An empty vector means the returned response had no headers.
    pub headers: Vec<(String, String)>,
    /// Binary payload after transfer framing is removed, without UTF-8 conversion or decompression.
    /// Empty bodies are valid; HTTP chunk-size lines are not part of this vector.
    pub body: Vec<u8>,
}

/// Maximum redirect hops [`fetch`] follows; the initial GET is additional to these five hops.
/// A redirect received on the last permitted request exhausts the chain and returns an error.
pub const MAX_REDIRECTS: usize = 5;

/// Perform a blocking GET and return an owned binary response, following limited redirects.
///
/// `url` must use lowercase `http://` or `https://`. Headers are appended verbatim to each request;
/// callers must supply trusted, nonconflicting header text. Each hop opens a fresh connection,
/// uses the default 60-second read/write timeout and bundled and platform/environment TLS roots,
/// and drains its response.
/// No agent, custom CA path, connection pool, or registered reader is used.
///
/// Statuses 301, 302, 303, 307, and 308 follow the first case-insensitive `Location` header, up to
/// [`MAX_REDIRECTS`] hops. Absolute URLs and leading-slash paths are supported, not ordinary
/// relative paths. Leading `//` is treated as a path, not a new authority. Authorization headers
/// are removed once a destination's literal `host[:port]` differs from the initial authority;
/// comparisons are case-sensitive, ignore the scheme, and removal is not reversed on later hops.
/// Other headers are retained. This is not an origin or HTTPS-only policy: a same-authority
/// redirect to plaintext keeps Authorization. Other statuses, including HTTP errors, return a
/// [`Fetched`] value. Informational responses are not skipped to find a final response.
///
/// `max_body` applies to each hop independently. Declared lengths and cumulative chunk payloads
/// are checked before their full allocation; EOF-delimited bodies are checked after new socket
/// reads. Bytes already over-read with the head are not checked again if EOF follows immediately,
/// so this is not a strict size guarantee for all framing. It is also not a total chain budget.
/// Payloads remain bytes after transfer framing, so archives need no lossy text round trip.
///
/// # Errors
///
/// Returns [`LeafError`] on URL/port rejection, connect, TLS, parse, checked body-limit, or I/O
/// failure; an unusable/missing redirect `Location`; or exhaustion of [`MAX_REDIRECTS`]. Helpers
/// can identify `http:request` rather than `http:fetch`. Earlier network requests are not undone.
/// A declared-length short read is an error, but EOF before the next chunk-size line currently
/// returns the chunk payloads accumulated so far rather than rejecting the truncated message.
///
/// # Panics
///
/// No vector-capacity limit is imposed on `max_body`. A peer-declared length within that bound
/// can cause a capacity-overflow panic; allocation failure follows the allocator's policy.
pub fn fetch(
    url: &str,
    headers: &[(String, String)],
    max_body: usize,
) -> Result<Fetched, LeafError> {
    fetch_inner(url, headers, max_body, false)
}

/// Fetch over HTTPS only, including every redirect. Suitable for bearer credentials.
///
/// # Errors
/// Returns an error for insecure URLs, redirects, or transport failures.
pub fn fetch_https(
    url: &str,
    headers: &[(String, String)],
    max_body: usize,
) -> Result<Fetched, LeafError> {
    fetch_inner(url, headers, max_body, true)
}

fn fetch_inner(
    url: &str,
    headers: &[(String, String)],
    max_body: usize,
    https_only: bool,
) -> Result<Fetched, LeafError> {
    const ROUTE: &str = "http:fetch";
    if https_only && !url.starts_with("https://") {
        return Err(LeafError::invalid_argument(ROUTE, "HTTPS required"));
    }
    let mut url = url.to_owned();
    let original_authority = authority_of(&url)
        .ok_or_else(|| LeafError::invalid_argument(ROUTE, format!("invalid URL `{url}`")))?;
    let mut hop_headers = headers.to_vec();
    for _hop in 0..=MAX_REDIRECTS {
        let opener = ClientOpener {
            agent: None,
            method: "GET".to_owned(),
            url: url.clone(),
            headers: hop_headers.clone(),
            body: Vec::new(),
        };
        let mut stream = send_request(&opener)?;
        let parsed = read_http_message(&mut stream, max_body, true, true)?;
        if matches!(parsed.status, 301 | 302 | 303 | 307 | 308) {
            let location = parsed
                .headers
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case("location"))
                .map(|(_, value)| value.clone());
            let Some(next) = location.and_then(|location| resolve_location(&url, &location)) else {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    format!("redirect from `{url}` carries no usable `Location`"),
                ));
            };
            if https_only && !next.starts_with("https://") {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "HTTPS required for redirects",
                ));
            }
            if authority_of(&next).is_some_and(|authority| authority != original_authority) {
                hop_headers.retain(|(name, _)| !name.eq_ignore_ascii_case("authorization"));
            }
            url = next;
            continue;
        }
        return Ok(Fetched {
            status: parsed.status,
            headers: parsed.headers,
            body: parsed.body,
        });
    }
    Err(LeafError::invalid_argument(
        ROUTE,
        format!("more than {MAX_REDIRECTS} redirects starting at `{url}`"),
    ))
}

/// Extract a nonempty literal authority before `/` or `?`; None means missing separator/authority.
/// This helper does not validate the scheme or normalize case/default ports; `split_url` owns
/// scheme/port rejection when a request is sent.
#[must_use]
fn authority_of(url: &str) -> Option<String> {
    let (_scheme, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?']).next()?;
    if authority.is_empty() {
        None
    } else {
        Some(authority.to_owned())
    }
}

/// Resolve an absolute URL or leading-slash path; reject ordinary relative references with None.
/// This is deliberately not full URL resolution: it performs no dot-segment normalization and
/// treats a network-path reference (`//host/path`) as a path on the current authority.
#[must_use]
fn resolve_location(current: &str, location: &str) -> Option<String> {
    if location.contains("://") {
        return Some(location.to_owned());
    }
    let path = location.strip_prefix('/')?;
    let (scheme, authority_rest) = current.split_once("://")?;
    let authority = authority_rest.split(['/', '?']).next()?;
    Some(format!("{scheme}://{authority}/{path}"))
}

/// Send and register a pending client stream without waiting for its response head.
/// A successful reply is an integer handle for exactly one later `http:request_head` call.
fn request_send(args: &[Arg]) -> Result<Reply, LeafError> {
    let opener = opener_from_args(args)?;
    let stream = send_request(&opener)?;
    let id = insert_handle(Handle::ClientPending { stream });
    Ok(Reply::Int(id))
}

/// Consume a pending client stream and register a reader after parsing its response head.
/// Wrong-kind handles are restored; parse/I/O failure after taking a pending stream closes it.
fn request_head(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:request_head";
    let id = expect_int(ROUTE, args, 0, "request")?;
    let mut stream = with_handles(|map| match map.remove(&id) {
        Some(Handle::ClientPending { stream }) => Ok(stream),
        Some(other) => {
            map.insert(id, other);
            Err(LeafError::invalid_argument(
                ROUTE,
                "id is not a pending request",
            ))
        }
        None => Err(LeafError::closed(ROUTE, "request closed")),
    })?;
    let parsed = read_http_message(&mut stream, DEFAULT_MAX_BODY, true, false)?;
    Ok(reader_reply(parsed, stream))
}

/// Temporarily take a reader, deliver buffered/streamed bytes, and restore it even when done.
/// Errors after taking it drop the stream instead of restoring the id. Nonpositive/missing read
/// limits use 64 KiB; this is a call/chunk limit, not a cumulative response-body limit.
fn read_chunk(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:read";
    let id = expect_int(ROUTE, args, 0, "reader")?;
    let max = match args.get(1) {
        Some(Arg::Int(value)) if *value > 0 => usize::try_from(*value).unwrap_or(65_536),
        _ => 65_536,
    };
    // The map lookup filtered for `Handle::Reader`; the insert-back arm keeps
    // every other handle kind in place under its id.
    let (mut stream, mut leftover, mut remaining, chunked, mut done) =
        with_handles(|map| match map.remove(&id) {
            Some(Handle::Reader {
                stream,
                leftover,
                remaining,
                chunked,
                done,
            }) => Ok((stream, leftover, remaining, chunked, done)),
            Some(other) => {
                map.insert(id, other);
                Err(LeafError::invalid_argument(ROUTE, "id is not a reader"))
            }
            None => Err(LeafError::closed(ROUTE, "reader closed")),
        })?;
    let mut out = Vec::new();
    if !done && !chunked {
        take_leftover(&mut leftover, remaining.as_mut(), max, &mut out);
    }
    if !done && out.is_empty() {
        fill_reader(
            &mut stream,
            &mut leftover,
            remaining.as_mut(),
            chunked,
            &mut done,
            max,
            &mut out,
        )?;
    }
    if remaining == Some(0) && leftover.is_empty() {
        done = true;
    }
    // A finished reader stays registered, so a later read reports `done` rather
    // than a closed handle.
    with_handles(|map| {
        map.insert(
            id,
            Handle::Reader {
                stream,
                leftover,
                remaining,
                chunked,
                done,
            },
        );
    });
    Ok(Reply::Map(vec![
        ("bytes".to_owned(), Reply::Bytes(out)),
        ("done".to_owned(), Reply::Bool(done)),
    ]))
}

/// Deliver up to `max` buffered bytes and saturating-subtract them from a known remaining length.
/// The caller supplies the delivery bound; this helper does not clamp to Content-Length.
fn take_leftover(
    leftover: &mut Vec<u8>,
    remaining: Option<&mut u64>,
    max: usize,
    out: &mut Vec<u8>,
) {
    if leftover.is_empty() {
        return;
    }
    let take = leftover.len().min(max);
    out.extend_from_slice(&leftover[..take]);
    leftover.drain(..take);
    if let Some(left) = remaining {
        *left = left.saturating_sub(take as u64);
    }
}

/// Fill one read result until its bound is reached or transport/framing signals completion.
/// EOF/reset count as completion even with a nonzero remaining length. Whole chunked reads use
/// `max` per chunk, so concatenating chunks can overshoot the result bound. Nonchunked reads
/// decrement a declared remaining length as bytes are delivered.
fn fill_reader(
    stream: &mut IoStream,
    leftover: &mut Vec<u8>,
    mut remaining: Option<&mut u64>,
    chunked: bool,
    done: &mut bool,
    max: usize,
    out: &mut Vec<u8>,
) -> Result<(), LeafError> {
    while out.len() < max && !*done {
        if chunked {
            match read_next_chunk(stream, leftover, max) {
                Ok(Some(chunk)) if !chunk.is_empty() => out.extend(chunk),
                Ok(_) => *done = true,
                Err(err) if is_peer_closed(&err) => *done = true,
                Err(err) => return Err(err),
            }
            continue;
        }
        if leftover.is_empty() && remaining.as_deref() != Some(&0) {
            let want = remaining
                .as_deref()
                .map_or(max - out.len(), |left| {
                    usize::try_from(*left).unwrap_or(max - out.len())
                })
                .min(max - out.len());
            let mut buf = vec![0_u8; want.max(1)];
            match stream.read(&mut buf) {
                Ok(0) => *done = true,
                Ok(n) => {
                    leftover.extend_from_slice(&buf[..n]);
                }
                Err(err) if is_conn_reset(&err) => *done = true,
                Err(err) => return Err(LeafError::from_io("http:read", "", &err)),
            }
            continue;
        }
        if leftover.is_empty() {
            if remaining.as_deref() == Some(&0) {
                *done = true;
            }
            break;
        }
        take_leftover(leftover, remaining.as_deref_mut(), max - out.len(), out);
    }
    Ok(())
}

/// Whether this I/O error means the peer went away mid-stream; reading past a
/// closed peer ends the message instead of raising.
fn is_conn_reset(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::BrokenPipe
    )
}

/// Recognize chunk-reader peer closure by rendered error text rather than structured kind.
/// This intentionally shares the streaming policy that a closed peer ends the reader.
fn is_peer_closed(err: &LeafError) -> bool {
    let text = err.to_string();
    text.contains("UnexpectedEof")
        || text.contains("Connection reset")
        || text.contains("Broken pipe")
        || text.contains("peer closed")
}

/// Prefer a buffered byte so header/body over-read data is never lost before reading the socket.
/// EOF and recognized connection-close errors return None; other I/O failures remain errors.
fn read_byte(stream: &mut IoStream, pending: &mut Vec<u8>) -> Result<Option<u8>, LeafError> {
    if !pending.is_empty() {
        return Ok(Some(pending.remove(0)));
    }
    let mut byte = [0_u8; 1];
    match stream.read(&mut byte) {
        Ok(0) => Ok(None),
        Ok(_) => Ok(Some(byte[0])),
        Err(err) if is_conn_reset(&err) => Ok(None),
        Err(err) => Err(LeafError::from_io("http:read", "", &err)),
    }
}

/// Consume exactly `want` buffered/socket bytes, rejecting EOF before the requested count.
/// Growth follows received data rather than trusting a peer-supplied allocation size.
fn read_exact_pending(
    stream: &mut IoStream,
    pending: &mut Vec<u8>,
    want: usize,
) -> Result<Vec<u8>, LeafError> {
    // Never reserve from an untrusted size; grow as bytes actually arrive.
    let mut out = Vec::with_capacity(want.min(8192));
    while out.len() < want {
        if !pending.is_empty() {
            let take = pending.len().min(want - out.len());
            out.extend_from_slice(&pending[..take]);
            pending.drain(..take);
            continue;
        }
        let mut buf = vec![0_u8; (want - out.len()).min(8192)];
        match stream.read(&mut buf) {
            Ok(0) => {
                return Err(LeafError::closed("http:read", "truncated chunk"));
            }
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(err) => return Err(LeafError::from_io("http:read", "", &err)),
        }
    }
    Ok(out)
}

/// Decode one entire chunk bounded by `max`, ignoring extensions after the size's semicolon.
/// None means EOF before a size line; an empty vector means a zero chunk. Payloads are not split
/// across calls. Consume two trailing bytes without validating CRLF; trailers are not parsed.
fn read_next_chunk(
    stream: &mut IoStream,
    pending: &mut Vec<u8>,
    max: usize,
) -> Result<Option<Vec<u8>>, LeafError> {
    let mut line = Vec::new();
    loop {
        match read_byte(stream, pending)? {
            None if line.is_empty() => return Ok(None),
            None => return Err(LeafError::closed("http:read", "truncated chunk size")),
            Some(byte) => {
                line.push(byte);
                if line.ends_with(b"\r\n") {
                    break;
                }
                if line.len() > MAX_CHUNK_LINE {
                    return Err(LeafError::invalid_argument(
                        "http:read",
                        "chunk size line too long",
                    ));
                }
            }
        }
    }
    let hex = std::str::from_utf8(&line[..line.len() - 2])
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim();
    let size = usize::from_str_radix(hex, 16).map_err(|_| {
        LeafError::invalid_argument("http:read", format!("invalid chunk size `{hex}`"))
    })?;
    if size > max {
        return Err(LeafError::invalid_argument(
            "http:read",
            "chunk size exceeds read limit",
        ));
    }
    if size == 0 {
        // The terminator CRLF frames the end of the chunked body; a short read
        // is a truncated message the caller must hear about.
        read_exact_pending(stream, pending, 2)?;
        return Ok(Some(Vec::new()));
    }
    let mut data = read_exact_pending(stream, pending, size + 2)?;
    data.truncate(size);
    Ok(Some(data))
}

/// Bind a blocking plaintext/TLS listener and store its per-request body bound.
/// TLS configuration reads certificate/key files after binding; any failure drops that listener.
/// A zero port selects an ephemeral port, and negative/unrepresentable body limits use defaults.
fn listen(args: &[Arg], tls: bool) -> Result<Reply, LeafError> {
    let route = if tls {
        "http:listen_tls"
    } else {
        "http:listen"
    };
    let port = expect_int(route, args, 0, "port")?;
    if !(0..=65_535).contains(&port) {
        return Err(LeafError::invalid_argument(route, "port out of range"));
    }
    let mut host = "0.0.0.0";
    let mut max_body = DEFAULT_MAX_BODY;
    let mut cert = None;
    let mut key = None;
    if tls {
        cert = Some(expect_str(route, args, 1, "cert")?);
        key = Some(expect_str(route, args, 2, "key")?);
        if let Some(Arg::Str(value)) = args.get(3) {
            host = value;
        }
        if let Some(Arg::Int(value)) = args.get(4) {
            max_body = usize::try_from(*value).unwrap_or(DEFAULT_MAX_BODY);
        }
    } else {
        for index in [1, 2] {
            match args.get(index) {
                Some(Arg::Str(value)) => host = value,
                Some(Arg::Int(value)) => {
                    max_body = usize::try_from(*value).unwrap_or(DEFAULT_MAX_BODY);
                }
                _ => {}
            }
        }
    }
    let listener = TcpListener::bind((host, u16::try_from(port).unwrap_or(0)))
        .map_err(|err| LeafError::from_io(route, host, &err))?;
    listener
        .set_nonblocking(false)
        .map_err(|err| LeafError::from_io(route, host, &err))?;
    let tls = match (cert, key) {
        (Some(cert), Some(key)) => Some(server_config(cert, key)?),
        _ => None,
    };
    Ok(Reply::Int(insert_handle(Handle::Listener {
        listener,
        max_body,
        tls,
    })))
}

/// Clone a listener out of the table, accept/read one request, then register its stream separately.
/// The integer connection number is also rendered as the string request id consumed by response
/// or upgrade. Request bodies are returned as lossy text; no keep-alive request loop is installed.
fn accept(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:accept";
    let id = expect_int(ROUTE, args, 0, "handle")?;
    let (listener, max_body, tls) = with_handles(|map| match map.get(&id) {
        Some(Handle::Listener {
            listener,
            max_body,
            tls,
        }) => listener
            .try_clone()
            .map(|cloned| (cloned, *max_body, tls.clone()))
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(_) => Err(LeafError::invalid_argument(ROUTE, "id is not a listener")),
        None => Err(LeafError::closed(ROUTE, "listener closed")),
    })?;
    let (tcp, _) = listener
        .accept()
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    configure_stream(&tcp, "", DEFAULT_TIMEOUT, ROUTE)?;
    let mut stream = match tls {
        Some(config) => {
            let conn = ServerConnection::new(config).map_err(|err| {
                LeafError::unavailable(ROUTE, format!("tls server handshake: {err}"))
            })?;
            IoStream::TlsServer(rustls::StreamOwned::new(conn, tcp))
        }
        None => IoStream::Plain(tcp),
    };
    let parsed = read_http_message(&mut stream, max_body, false, true)?;
    let connection = NEXT_CONN.fetch_add(1, Ordering::Relaxed);
    let request_id = connection.to_string();
    with_requests(|map| {
        map.insert(
            request_id.clone(),
            RequestSlot {
                stream,
                headers: parsed.headers.clone(),
            },
        );
    });
    Ok(Reply::Map(vec![
        ("id".to_owned(), Reply::Str(request_id)),
        ("connection".to_owned(), Reply::Int(connection)),
        ("method".to_owned(), Reply::Str(parsed.method)),
        ("path".to_owned(), Reply::Str(parsed.target)),
        ("headers".to_owned(), headers_reply(&parsed.headers)),
        (
            "body".to_owned(),
            Reply::Str(String::from_utf8_lossy(&parsed.body).into_owned()),
        ),
    ]))
}

/// Remove a request slot permanently; response and upgrade paths compete for this ownership.
fn take_request(id: &str, route: &'static str) -> Result<RequestSlot, LeafError> {
    with_requests(|map| match map.remove(id) {
        Some(slot) => Ok(slot),
        None => Err(LeafError::closed(route, "request closed")),
    })
}

/// Consume a server request and write a single length-framed response; failure still closes it.
fn respond(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:respond";
    let id = expect_str(ROUTE, args, 0, "id")?;
    let status = expect_int(ROUTE, args, 1, "status")?;
    let headers = optional_headers(args, 2)?;
    let body = args.get(3).map(body_from_arg).unwrap_or_default();
    let mut slot = take_request(id, ROUTE)?;
    write_response(&mut slot.stream, status, &headers, Some(&body), false)?;
    Ok(Reply::Unit)
}

/// Consume a request, emit a chunked response head, and register a writer only on success.
fn respond_open(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:respond_open";
    let id = expect_str(ROUTE, args, 0, "id")?;
    let status = expect_int(ROUTE, args, 1, "status")?;
    let headers = optional_headers(args, 2)?;
    let slot = take_request(id, ROUTE)?;
    let mut stream = slot.stream;
    write_response(&mut stream, status, &headers, None, true)?;
    Ok(Reply::Int(insert_handle(Handle::Writer { stream })))
}

/// Write one chunk, restoring the writer even after I/O failure so the caller can stop it.
/// An empty or unsupported body becomes a zero chunk and therefore terminates HTTP framing.
fn respond_chunk(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:respond_chunk";
    let id = expect_int(ROUTE, args, 0, "writer")?;
    let data = args.get(1).map(body_from_arg).unwrap_or_default();
    let mut handle = take_writer(id, ROUTE)?;
    let result = write_chunk(&mut handle, &data);
    put_writer(id, handle);
    result.map(|()| Reply::Unit)
}

/// Consume a writer, emit the zero chunk, and close it whether writing/flushing succeeds or fails.
fn respond_finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:respond_finish";
    let id = expect_int(ROUTE, args, 0, "writer")?;
    let mut handle = take_writer(id, ROUTE)?;
    write_chunk(&mut handle, &[])?;
    handle
        .flush()
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    drop(handle);
    Ok(Reply::Unit)
}

/// Temporarily remove only a writer; preserve unrelated kinds under the same id on type error.
fn take_writer(id: i64, route: &'static str) -> Result<IoStream, LeafError> {
    with_handles(|map| match map.remove(&id) {
        Some(Handle::Writer { stream }) => Ok(stream),
        Some(other) => {
            map.insert(id, other);
            Err(LeafError::invalid_argument(route, "id is not a writer"))
        }
        None => Err(LeafError::closed(route, "writer closed")),
    })
}

/// Restore a temporarily taken writer after an operation that leaves ownership with the caller.
fn put_writer(id: i64, stream: IoStream) {
    with_handles(|map| {
        map.insert(id, Handle::Writer { stream });
    });
}

/// Emit and flush one hexadecimal-size chunk; empty data writes the protocol terminator.
fn write_chunk(stream: &mut IoStream, data: &[u8]) -> Result<(), LeafError> {
    let header = format!("{:x}\r\n", data.len());
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(data))
        .and_then(|()| stream.write_all(b"\r\n"))
        .and_then(|()| stream.flush())
        .map_err(|err| LeafError::from_io("http:respond_chunk", "", &err))
}

/// Emit a response head plus an optional nonchunked body; None leaves the body unwritten.
/// Generated framing precedes unvalidated caller headers, so duplicate/conflicting fields remain
/// possible. Unrepresentable status integers select 200; unknown `u16` codes have an empty reason.
fn write_response(
    stream: &mut IoStream,
    status: i64,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    chunked: bool,
) -> Result<(), LeafError> {
    let code = u16::try_from(status).unwrap_or(200);
    let mut head = format!("HTTP/1.1 {code} {}\r\n", reason(code));
    if chunked {
        head.push_str("transfer-encoding: chunked\r\n");
    } else if let Some(body) = body {
        head.push_str("Content-Length: ");
        head.push_str(&body.len().to_string());
        head.push_str("\r\n");
    }
    for (name, value) in headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .and_then(|()| match body {
            Some(body) if !chunked => stream.write_all(body),
            _ => Ok(()),
        })
        .and_then(|()| stream.flush())
        .map_err(|err| LeafError::from_io("http:respond", "", &err))
}

/// Idempotently remove any integer handle; accepted string-id request slots are a separate table.
fn stop(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:stop";
    let id = expect_int(ROUTE, args, 0, "handle")?;
    with_handles(|map| {
        map.remove(&id);
    });
    Ok(Reply::Unit)
}

/// Query only listener handles for their actual bound port, including an OS-selected port.
fn port(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:port";
    let id = expect_int(ROUTE, args, 0, "handle")?;
    with_handles(|map| match map.get(&id) {
        Some(Handle::Listener { listener, .. }) => listener
            .local_addr()
            .map(|addr| Reply::Int(i64::from(addr.port())))
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(_) => Err(LeafError::invalid_argument(ROUTE, "id is not a listener")),
        None => Err(LeafError::closed(ROUTE, "listener closed")),
    })
}

/// Parsed head plus either drained payload or raw over-read bytes, depending on `drain_body`.
/// Response-only fields are status (zero for requests); method/target are empty for responses.
/// None for Content-Length means no successfully parsed length, not necessarily no body.
struct ParsedMessage {
    /// Parsed response code, or zero when parsing a request.
    status: u16,
    /// Request-line method, or empty for responses.
    method: String,
    /// Request-line target (including query text), or empty for responses.
    target: String,
    /// Owned header rows in parser order; names and duplicate fields are not normalized.
    headers: Vec<(String, String)>,
    /// Decoded payload when draining, otherwise all wire bytes already read after the head.
    body: Vec<u8>,
    /// First successfully parsed unsigned length; malformed and conflicting rows are not rejected.
    content_length: Option<u64>,
    /// Any Transfer-Encoding field containing `chunked`, case-insensitively, selects this mode.
    chunked: bool,
}

/// Parse one request/response head, optionally draining its body according to framing.
/// Header parsing has 64 slots and a 64 KiB incomplete-head guard. The first parseable length is
/// checked even for head-only reads; chunked framing takes precedence for draining. Without
/// framing, requests keep only bytes already read, while responses read through connection EOF.
/// A head-only result retains wire bytes for a reader and makes no total streaming-size promise.
/// This routine has no request-method context and does not special-case 1xx/204/304 responses.
/// Draining therefore follows the framing headers or EOF even when HTTP would prescribe no body.
fn read_http_message(
    stream: &mut IoStream,
    max_body: usize,
    response: bool,
    drain_body: bool,
) -> Result<ParsedMessage, LeafError> {
    // A client reads a response on behalf of an `http:request*` call; a server
    // reads a request for `http:accept`. Every failure names its own side.
    let route = if response {
        "http:request"
    } else {
        "http:accept"
    };
    let mut buf = Vec::new();
    let mut scratch = [0_u8; 4096];
    let header_end = loop {
        let n = stream
            .read(&mut scratch)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        if n == 0 {
            return Err(LeafError::closed(route, "peer closed"));
        }
        buf.extend_from_slice(&scratch[..n]);
        if let Some(index) = find_header_end(&buf) {
            break index;
        }
        if buf.len() > 64 * 1024 {
            return Err(LeafError::invalid_argument(route, "headers too large"));
        }
    };
    let header_bytes = &buf[..header_end];
    let leftover = buf[header_end..].to_vec();
    let mut parsed_headers = [httparse::EMPTY_HEADER; 64];
    let (status, method, target, headers) = if response {
        let mut resp = httparse::Response::new(&mut parsed_headers);
        match resp.parse(header_bytes) {
            Ok(httparse::Status::Complete(_)) => {}
            _ => return Err(LeafError::invalid_argument(route, "malformed response")),
        }
        let status = resp.code.unwrap_or(0);
        (
            status,
            String::new(),
            String::new(),
            collect_headers(resp.headers),
        )
    } else {
        let mut req = httparse::Request::new(&mut parsed_headers);
        match req.parse(header_bytes) {
            Ok(httparse::Status::Complete(_)) => {}
            _ => return Err(LeafError::invalid_argument(route, "malformed request")),
        }
        (
            0,
            req.method.unwrap_or("").to_owned(),
            req.path.unwrap_or("/").to_owned(),
            collect_headers(req.headers),
        )
    };
    let chunked = headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("transfer-encoding")
            && value.to_ascii_lowercase().contains("chunked")
    });
    let content_length = headers.iter().find_map(|(name, value)| {
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.parse::<u64>().ok())
            .flatten()
    });
    // The length check precedes the head-only return: opening a reader still refuses a declared
    // oversized length, even though future chunked or EOF-delimited reads have no total quota.
    if let Some(length) = content_length
        && usize::try_from(length).unwrap_or(usize::MAX) > max_body
    {
        return Err(LeafError::invalid_argument(
            route,
            "body exceeds max_body_bytes",
        ));
    }
    let body = if !drain_body {
        leftover
    } else if chunked {
        read_chunked_body(stream, leftover, max_body, route)?
    } else if content_length.is_some() || response {
        read_length_body(stream, leftover, content_length, max_body, route)?
    } else {
        leftover
    };
    Ok(ParsedMessage {
        status,
        method,
        target,
        headers,
        body,
        content_length,
        chunked,
    })
}

/// Copy parser-borrowed header rows, retaining duplicates/order and replacing invalid UTF-8 values.
fn collect_headers(headers: &[httparse::Header<'_>]) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|header| {
            (
                header.name.to_owned(),
                String::from_utf8_lossy(header.value).into_owned(),
            )
        })
        .collect()
}

/// Return the position just after the first complete CRLF head terminator, or None if incomplete.
fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| index + 4)
}

/// With a declared length, retain exactly that many bytes and error on a short socket read.
/// Without one, append through EOF and check the ceiling after each new socket read. Initial
/// over-read bytes are already buffered; this function does not separately check their size.
fn read_length_body(
    stream: &mut IoStream,
    leftover: Vec<u8>,
    length: Option<u64>,
    max_body: usize,
    route: &'static str,
) -> Result<Vec<u8>, LeafError> {
    let mut body = leftover;
    let already = body.len();
    if let Some(length) = length {
        let target = usize::try_from(length).unwrap_or(max_body);
        if already >= target {
            body.truncate(target);
            return Ok(body);
        }
        body.resize(target, 0);
        stream
            .read_exact(&mut body[already..])
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        return Ok(body);
    }
    let mut scratch = [0_u8; 4096];
    loop {
        let n = stream
            .read(&mut scratch)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&scratch[..n]);
        if body.len() > max_body {
            return Err(LeafError::invalid_argument(
                route,
                "body exceeds max_body_bytes",
            ));
        }
    }
    Ok(body)
}

/// Drain chunked payloads under a cumulative decoded-byte bound, ignoring size extensions.
/// Size lines are bounded before further buffering; payload EOF is an error. EOF while waiting
/// for a new size line currently returns the accumulated body. Zero chunks end parsing without
/// consuming trailers, and two bytes after nonzero payloads are skipped without CRLF validation.
fn read_chunked_body(
    stream: &mut IoStream,
    leftover: Vec<u8>,
    max_body: usize,
    route: &'static str,
) -> Result<Vec<u8>, LeafError> {
    let mut pending = leftover;
    let mut body = Vec::new();
    loop {
        // A chunk-size line is only parseable once its closing `\r\n` has
        // arrived; anything shorter reads more bytes, and a line longer than
        // the cap is hostile and must not be buffered.
        let end = pending
            .windows(2)
            .position(|window| window == b"\r\n")
            .filter(|end| end + 2 <= MAX_CHUNK_LINE);
        let Some(end) = end else {
            if pending.len() > MAX_CHUNK_LINE {
                return Err(LeafError::invalid_argument(
                    route,
                    "chunk size line too long",
                ));
            }
            let mut scratch = [0_u8; 1024];
            let n = stream
                .read(&mut scratch)
                .map_err(|err| LeafError::from_io(route, "", &err))?;
            if n == 0 {
                break;
            }
            pending.extend_from_slice(&scratch[..n]);
            continue;
        };
        let hex = std::str::from_utf8(&pending[..end]).unwrap_or("");
        let size = usize::from_str_radix(hex.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| LeafError::invalid_argument(route, "invalid chunk size"))?;
        if size > max_body || body.len().saturating_add(size) > max_body {
            return Err(LeafError::invalid_argument(
                route,
                "body exceeds max_body_bytes",
            ));
        }
        pending.drain(..end + 2);
        if size == 0 {
            break;
        }
        let want = size
            .checked_add(2)
            .ok_or_else(|| LeafError::invalid_argument(route, "invalid chunk size"))?;
        while pending.len() < want {
            let mut scratch = [0_u8; 4096];
            let n = stream
                .read(&mut scratch)
                .map_err(|err| LeafError::from_io(route, "", &err))?;
            if n == 0 {
                return Err(LeafError::closed(route, "truncated chunk"));
            }
            pending.extend_from_slice(&scratch[..n]);
        }
        body.extend_from_slice(&pending[..size]);
        pending.drain(..size + 2);
        if body.len() > max_body {
            return Err(LeafError::invalid_argument(
                route,
                "body exceeds max_body_bytes",
            ));
        }
    }
    Ok(body)
}

/// Install socket read/write timeouts after connect/accept; DNS and those operations are unbounded
/// by this duration. Failure leaves socket ownership with the caller for cleanup.
fn configure_stream(
    stream: &TcpStream,
    addr: &str,
    timeout: Duration,
    route: &'static str,
) -> Result<(), LeafError> {
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|err| LeafError::from_io(route, addr, &err))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|err| LeafError::from_io(route, addr, &err))
}

/// Attempt process-wide provider installation, keeping an already-installed provider unchanged.
fn install_ring() {
    // WHY: installing the process-wide crypto provider is idempotent; an error
    // only means another caller installed one first.
    drop(rustls::crypto::ring::default_provider().install_default());
}

/// Build a server-verifying TLS client stream with bundled and platform/environment roots,
/// plus optional PEM certificates.
/// Custom roots extend rather than replace bundled trust. File I/O, PEM/root validation, and
/// server-name validation can return errors. Strip URL IPv6 brackets for rustls server names;
/// the actual handshake occurs during I/O.
fn wrap_tls_client(
    stream: TcpStream,
    host: &str,
    ca_path: Option<&str>,
) -> Result<IoStream, LeafError> {
    install_ring();
    let mut roots = crate::tls_roots::client_roots();
    if let Some(path) = ca_path {
        let bytes =
            std::fs::read(path).map_err(|err| LeafError::from_io("http:request", path, &err))?;
        for cert in rustls_pemfile::certs(&mut bytes.as_slice()) {
            let cert = cert.map_err(|err| {
                LeafError::invalid_argument("http:request", format!("ca pem: {err}"))
            })?;
            roots
                .add(cert)
                .map_err(|err| LeafError::invalid_argument("http:request", format!("ca: {err}")))?;
        }
    }
    let config = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    // WHY: the URL host keeps its brackets for `addr` and the Host header, but
    // a TLS server name is the bare IP literal.
    let bare_host = host.trim_start_matches('[').trim_end_matches(']');
    let name = ServerName::try_from(bare_host.to_owned()).map_err(|_| {
        LeafError::invalid_argument("http:request", format!("invalid TLS server name `{host}`"))
    })?;
    let conn = ClientConnection::new(config, name)
        .map_err(|err| LeafError::unavailable("http:request", format!("tls client: {err}")))?;
    Ok(IoStream::TlsClient(rustls::StreamOwned::new(conn, stream)))
}

/// Read a PEM chain and first supported private key, rejecting an absent key or invalid TLS config.
/// The server does not request client certificates; handshake failures can occur later on I/O.
fn server_config(cert_path: &str, key_path: &str) -> Result<Arc<ServerConfig>, LeafError> {
    const ROUTE: &str = "http:listen_tls";
    install_ring();
    let cert_bytes =
        std::fs::read(cert_path).map_err(|err| LeafError::from_io(ROUTE, cert_path, &err))?;
    let key_bytes =
        std::fs::read(key_path).map_err(|err| LeafError::from_io(ROUTE, key_path, &err))?;
    let certs = rustls_pemfile::certs(&mut cert_bytes.as_slice())
        .collect::<Result<Vec<CertificateDer<'static>>, _>>()
        .map_err(|err| LeafError::invalid_argument(ROUTE, format!("cert pem: {err}")))?;
    let key = rustls_pemfile::private_key(&mut key_bytes.as_slice())
        .map_err(|err| LeafError::invalid_argument(ROUTE, format!("key pem: {err}")))?
        .ok_or_else(|| LeafError::invalid_argument(ROUTE, "key pem is empty"))?;
    ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map(Arc::new)
        .map_err(|err| LeafError::unavailable(ROUTE, format!("tls server config: {err}")))
}

/// Supply the small set of reason phrases used here; unknown codes keep a valid empty phrase.
fn reason(status: u16) -> &'static str {
    match status {
        101 => "Switching Protocols",
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "",
    }
}

impl Drop for IoStream {
    fn drop(&mut self) {
        if let Self::Plain(stream) = self {
            // WHY: Drop cannot report failure; a shutdown error on a stream
            // already being torn down is not actionable.
            drop(stream.shutdown(Shutdown::Both));
        }
    }
}

/// Transport alias for the WebSocket leaf; ownership moves rather than duplicating TLS state.
pub(crate) use IoStream as HttpStream;
