//! Blocking WebSocket connections and HTTP upgrades for `websocket:*`.
//!
//! Positional `Arg` values identify URLs, payloads, or this module's process-global socket ids;
//! replies carry ids, receive records, or unit. tungstenite owns frame processing with its default
//! WebSocket configuration. The shared HTTP stream carrier supports plain TCP and rustls, while
//! `http::take_upgrade` transfers a pending server request into this module. HTTP listeners stay
//! in `http.rs`; TCP-leaf handles do not transfer transport ownership into this table.
//!
//! A socket is either a pending split client handshake or a ready framed connection. Ordinary
//! I/O temporarily removes ready sockets from the table, avoiding a lock across blocking reads
//! and sends; another caller then sees the id as closed. Close/reset do not cancel removed sockets
//! and cannot prevent their reinsertion. Callers must serialize use and quiesce execution resets.
//! Close of a stored ready socket sends a best-effort close frame while holding the table lock.
//!
//! TCP streams have 60-second read/write timeouts, not a whole-operation deadline; DNS/connect
//! have no explicit deadline. Secure clients use bundled and platform/environment roots plus
//! optional PEM roots and no client certificate. The split client and server upgrade paths perform
//! only the checks described below, not full handshake validation. Both client paths require caller-validated URL text;
//! the split path interpolates its request target into HTTP without checking for CR/LF. Errors
//! become [`LeafError`], never compiler diagnostics; [`crate::serve`] owns registration and
//! [`crate::reset_execution_state`] coordinates resets.
//! The `native/norma/src/websocket.fab` wrapper reads `text`/`done`; raw binary replies also carry
//! `bytes`. TLS setup can read PEM roots and install a process-wide crypto provider.

#[cfg(test)]
#[path = "websocket_test.rs"]
mod tests;

use crate::entropy::fill_random;
use crate::error::LeafError;
use crate::http::{self, HttpStream};
use crate::value::{Arg, Reply};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tungstenite::protocol::{Role, WebSocket};
use tungstenite::{Message, client::IntoClientRequest};

/// Socket ids survive resets; allocation ordering is independent of table synchronization.
/// The relaxed counter reserves distinct ids until signed wraparound; it is not an OS descriptor
/// or a capability that authenticates the caller.
static NEXT_ID: AtomicI64 = AtomicI64::new(1);
/// Own ready sockets and pending streams; absence may also mean I/O is currently using an id.
static HANDLES: Mutex<Option<HashMap<i64, Socket>>> = Mutex::new(None);

/// Protocol state associated with one id; only ready sockets accept frame operations.
enum Socket {
    /// Framed connection whose role was established by a client or server upgrade.
    Ready(Box<WebSocket<HttpStream>>),
    /// Stream after request transmission plus the exact base64 key needed to check its response.
    /// Closing or resetting this state drops the transport without sending a WebSocket close.
    ClientPending(Box<HttpStream>, String),
}

/// Parsed status, owned header pairs, and bytes read beyond the HTTP header terminator.
type ResponseHead = (u16, Vec<(String, String)>, Vec<u8>);

/// Initialize the table lazily and recover poisoned ownership state for later lookups.
/// Callbacks must not re-enter this lock. Frame I/O normally happens through `with_socket` outside
/// the lock; `close` is the exception and can delay all table users during its close-frame send.
fn with_handles<T>(f: impl FnOnce(&mut HashMap<i64, Socket>) -> T) -> T {
    let mut guard = match HANDLES.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

/// Publish a ready connection under a new id in the WebSocket namespace.
/// The relaxed counter reserves ids; the table mutex publishes socket state to other callers.
fn insert(socket: WebSocket<HttpStream>) -> i64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    with_handles(|map| {
        map.insert(id, Socket::Ready(Box::new(socket)));
    });
    id
}

/// Drop all currently stored pending and ready connections without a closing handshake.
///
/// The id counter is not reset. This neither cancels nor joins I/O on temporarily removed sockets;
/// such operations can reinsert state afterward, including a completing split handshake. Call at
/// an execution boundary only after users are quiescent. Pending HTTP requests are separate state
/// owned and reset by `http.rs`; once transferred by `accept`, their transports belong here.
pub fn reset_handles() {
    with_handles(HashMap::clear);
}

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "websocket:connect",
    "websocket:connect_open",
    "websocket:connect_finish",
    "websocket:accept",
    "websocket:send",
    "websocket:send_bytes",
    "websocket:receive",
    "websocket:close",
];

/// Whether `route` is an exact, case-sensitive registered WebSocket name; opens no peer.
///
/// Recognition does not validate a URL, authenticate a server, or check the state of a socket id.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch a WebSocket operation; unknown routes return `None` without effects.
///
/// `connect(url, ca_path?)` performs a blocking client handshake and returns a socket id.
/// `connect_open` uses the same arguments but returns a pending id after writing the request;
/// `connect_finish(id)` reads the response and changes that id to ready, returning unit. Missing
/// or non-text CA slots add no roots; plaintext `ws` ignores the CA path entirely.
/// `accept(request_id)` consumes a string request id from the HTTP leaf and returns a new ready
/// server socket id; it does not accept a TCP listener id. Callers should supply well-formed
/// `ws://` or `wss://` URLs: the splitter does not normalize userinfo, fragments, or query-only
/// request targets. In particular, `connect_open` performs no CR/LF validation before interpolating
/// the target into its HTTP request, so callers must reject such input before dispatch.
///
/// `send(id, text)` and `send_bytes(id, data)` return unit after a framed send; binary data may
/// be `Arg::Bytes` or UTF-8 text. `receive(id)` returns `{kind, text, done}`, adding `bytes`
/// for binary messages. Kind is text, binary, or close; control messages are skipped.
/// Close frames and `AlreadyClosed` have `done: true`.
/// `close(id)` removes pending or ready state and succeeds for absent ids. Unused trailing
/// arguments are ignored. No async runtime or background message reader is installed.
///
/// Socket operations must be serialized per id. A pending socket refuses frame operations;
/// ordinary ready-socket I/O restores the socket after success or an error. Finishing a handshake
/// consumes its entry before validation and does not restore it on failure, including a mistaken
/// call on an already ready socket. Receiving a close does not remove the entry automatically.
/// Copying or dropping the returned integer does not close the socket; use `close` or a quiescent
/// execution reset. Socket ids and HTTP request ids belong to separate tables.
///
/// # Errors
///
/// Known routes return `Some(Err(_))` for required argument mismatches, malformed URLs/PEM,
/// absent ids except on close, protocol-state mismatches, handshake rejection, or transport/frame
/// failures. `connect_finish` checks HTTP 101 and the accept key, but not Upgrade/Connection
/// headers; server `accept` requires a key without validating its base64/length or the other
/// upgrade headers. The full `connect` path instead delegates response validation to tungstenite.
/// Some shared URL/TLS helpers report `websocket:connect` even when called from `connect_open`.
/// TCP I/O errors keep their host classification, while send/receive tungstenite failures are
/// wrapped as the generic `Io` kind. Failed sends may have transmitted bytes; close suppresses
/// close-frame errors.
#[must_use]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "websocket:connect" => connect(args),
        "websocket:connect_open" => connect_open(args),
        "websocket:connect_finish" => connect_finish(args),
        "websocket:accept" => accept(args),
        "websocket:send" => send_text(args),
        "websocket:send_bytes" => send_bytes(args),
        "websocket:receive" => receive(args),
        "websocket:close" => close(args),
        _ => return None,
    };
    Some(result)
}

/// Require an integer slot; table membership and protocol state are checked by its caller.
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

/// Borrow a required text slot without enforcing total argument count.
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

/// An open peer stream plus the URL pieces its handshake is built from.
struct Peer {
    /// Connected plain/TLS transport with socket read/write timeouts installed.
    stream: HttpStream,
    /// Host-and-port text used for connecting and I/O error context.
    addr: String,
    /// URL host, preserving IPv6 brackets for the Host header.
    host: String,
    /// Explicit port, or the scheme default of 80/443.
    port: u16,
    /// Request target returned by URL splitting, with `/` for no supplied path/query.
    target: String,
}

/// Open TCP for the URL and optionally wrap it in TLS, deferring TLS progress until I/O.
/// Read/write timeouts are 60 seconds; they do not bound DNS lookup, TCP connect, or the total
/// handshake. A second text argument adds PEM trust roots; other values are treated as absent.
fn open_peer(route: &'static str, args: &[Arg]) -> Result<Peer, LeafError> {
    let url = expect_str(route, args, 0, "url")?;
    let ca_path = match args.get(1) {
        Some(Arg::Str(path)) => Some(path.as_str()),
        _ => None,
    };
    let (secure, host, port, target) = split_ws_url(url)?;
    let addr = format!("{host}:{port}");
    let tcp = TcpStream::connect(&addr).map_err(|err| LeafError::from_io(route, &addr, &err))?;
    tcp.set_read_timeout(Some(Duration::from_secs(60)))
        .and_then(|()| tcp.set_write_timeout(Some(Duration::from_secs(60))))
        .map_err(|err| LeafError::from_io(route, &addr, &err))?;
    let stream = if secure {
        wrap_tls(tcp, &host, ca_path)?
    } else {
        HttpStream::Plain(tcp)
    };
    Ok(Peer {
        stream,
        addr,
        host,
        port,
        target,
    })
}

/// Delegate the complete HTTP upgrade to tungstenite before publishing a ready socket.
/// The synthesized handshake URL uses `ws` even on a TLS-wrapped transport: TLS is already chosen
/// by `open_peer`, and tungstenite receives an established stream rather than opening one.
fn connect(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:connect";
    let Peer {
        stream,
        host,
        port,
        target,
        ..
    } = open_peer(ROUTE, args)?;
    let handshake = format!("ws://{host}:{port}{target}");
    let request = handshake
        .into_client_request()
        .map_err(|err| LeafError::invalid_argument(ROUTE, format!("websocket request: {err}")))?;
    let (socket, _) = tungstenite::client(request, stream)
        .map_err(|err| LeafError::unavailable(ROUTE, format!("websocket handshake: {err}")))?;
    Ok(Reply::Int(insert(socket)))
}

/// Send a manually formed upgrade request and retain its random key with the pending stream.
/// Unlike `connect`, this returns before reading any response so the caller can sequence work
/// between request transmission and `connect_finish`, including accepting a local server request
/// on the same thread. This split is a protocol state transition, not a background handshake.
/// Randomness comes from `entropy.rs`; `fill_random` can fall back to a PRNG on entropy failure,
/// so this path does not guarantee a cryptographically unpredictable nonce on every host.
/// Only successful transmission publishes the pending id; an error drops the stream but cannot
/// retract any request prefix already sent to the peer. The raw target is not HTTP-escaped here.
fn connect_open(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:connect_open";
    let Peer {
        mut stream,
        addr,
        host,
        port,
        target,
    } = open_peer(ROUTE, args)?;
    let mut random = [0_u8; 16];
    fill_random(&mut random);
    let key = base64(&random);
    let request = format!(
        "GET {target} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    with_handles(|map| {
        map.insert(id, Socket::ClientPending(Box::new(stream), key));
    });
    Ok(Reply::Int(id))
}

/// Consume a pending stream and validate status 101 plus its derived accept key.
/// Failure drops the removed entry, including when the supplied id was already ready. No
/// Upgrade/Connection check is performed here; extra frame bytes are preserved on success.
/// The same id is reused, not a newly allocated id. Until reinsertion, concurrent operations see
/// it as closed; a reset during this interval does not prevent a successful finish publishing it.
fn connect_finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:connect_finish";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let (mut stream, key) = with_handles(|map| match map.remove(&id) {
        Some(Socket::ClientPending(stream, key)) => Ok((stream, key)),
        Some(Socket::Ready(_)) => Err(LeafError::invalid_argument(
            ROUTE,
            "socket is not finishing a handshake",
        )),
        None => Err(LeafError::closed(ROUTE, "socket closed")),
    })?;
    let (status, headers, tail) = read_response_head(&mut stream)?;
    if status != 101 {
        return Err(LeafError::unavailable(
            ROUTE,
            format!("websocket handshake: HTTP {status}"),
        ));
    }
    // Only the first matching header is used. This verifies the request nonce's response value,
    // not the other mandatory upgrade fields or the absence of conflicting duplicate headers.
    let accept = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-accept"))
        .map(|(_, value)| value.as_str())
        .ok_or_else(|| LeafError::invalid_argument(ROUTE, "missing Sec-WebSocket-Accept"))?;
    let expected = tungstenite::handshake::derive_accept_key(key.as_bytes());
    if accept != expected {
        return Err(LeafError::unavailable(
            ROUTE,
            "websocket handshake: accept key mismatch",
        ));
    }
    // A server may coalesce the first frame with its upgrade response. Passing the tail into
    // tungstenite avoids losing those bytes at the HTTP-to-WebSocket ownership boundary.
    let socket = WebSocket::from_partially_read(*stream, tail, Role::Client, None);
    with_handles(|map| {
        map.insert(id, Socket::Ready(Box::new(socket)));
    });
    Ok(Reply::Unit)
}

/// Read through CRLF-CRLF and retain any coalesced frame bytes separately from the headers.
/// Parsing permits at most 64 header entries and decodes values lossily. The 64 KiB guard applies
/// to the header block even when its terminator arrives in the same read. Premature EOF is
/// `Closed`, transport errors keep their I/O classification, and incomplete or invalid HTTP
/// parsing is `InvalidArgument`. The first response must be the 101 response; this reader does not
/// skip informational responses before the upgrade.
fn read_response_head(stream: &mut HttpStream) -> Result<ResponseHead, LeafError> {
    const ROUTE: &str = "websocket:connect_finish";
    let mut buf = Vec::new();
    let mut scratch = [0_u8; 4096];
    let header_end = loop {
        let count = stream
            .read(&mut scratch)
            .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
        if count == 0 {
            return Err(LeafError::closed(ROUTE, "peer closed"));
        }
        buf.extend_from_slice(&scratch[..count]);
        if let Some(index) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            let header_end = index + 4;
            if header_end > 64 * 1024 {
                return Err(LeafError::invalid_argument(ROUTE, "headers too large"));
            }
            break header_end;
        }
        if buf.len() > 64 * 1024 {
            return Err(LeafError::invalid_argument(ROUTE, "headers too large"));
        }
    };
    let tail = buf.split_off(header_end);
    let mut parsed_headers = [httparse::EMPTY_HEADER; 64];
    let mut response = httparse::Response::new(&mut parsed_headers);
    match response.parse(&buf) {
        Ok(httparse::Status::Complete(_)) => {}
        _ => return Err(LeafError::invalid_argument(ROUTE, "malformed response")),
    }
    let status = response.code.unwrap_or(0);
    let headers = response
        .headers
        .iter()
        .map(|header| {
            (
                header.name.to_owned(),
                String::from_utf8_lossy(header.value).into_owned(),
            )
        })
        .collect();
    Ok((status, headers, tail))
}

/// Transfer one HTTP request stream, require a key, send 101, and install server framing.
/// Taking the request is destructive even if the key or write subsequently fails. This path does
/// not validate method, protocol version, or other upgrade headers before accepting the key.
/// The transferred carrier contains only a stream and headers, not the HTTP method or buffered
/// post-header bytes; this path does not pass an over-read tail into tungstenite. A client should
/// wait for the 101 response before sending frames: bytes coalesced with the HTTP request can
/// already have been consumed by the HTTP parser and are not recoverable from this carrier.
fn accept(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:accept";
    let request_id = expect_str(ROUTE, args, 0, "id")?;
    let (mut stream, headers) = http::take_upgrade(request_id)?;
    let key = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-key"))
        .map(|(_, value)| value.as_str())
        .ok_or_else(|| LeafError::invalid_argument(ROUTE, "missing Sec-WebSocket-Key"))?;
    let accept = tungstenite::handshake::derive_accept_key(key.as_bytes());
    let reply = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
Upgrade: websocket\r\n\
Connection: Upgrade\r\n\
Sec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream
        .write_all(reply.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    let socket = WebSocket::from_raw_socket(stream, Role::Server, None);
    Ok(Reply::Int(insert(socket)))
}

/// Send one UTF-8 text message through a ready socket, preserving its state on frame errors.
fn send_text(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:send";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let text = expect_str(ROUTE, args, 1, "text")?.to_owned();
    with_socket(id, ROUTE, |socket| {
        socket
            .send(Message::Text(text.into()))
            .map_err(|err| LeafError::from_io(ROUTE, "", &std::io::Error::other(err)))
    })
    .map(|()| Reply::Unit)
}

/// Send binary bytes unchanged, or encode a text argument as UTF-8 before sending it as binary.
fn send_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:send_bytes";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let data = match args.get(1) {
        Some(Arg::Bytes(bytes)) => bytes.clone(),
        Some(Arg::Str(text)) => text.as_bytes().to_vec(),
        _ => return Err(LeafError::invalid_argument(ROUTE, "missing data")),
    };
    with_socket(id, ROUTE, |socket| {
        socket
            .send(Message::Binary(data.into()))
            .map_err(|err| LeafError::from_io(ROUTE, "", &std::io::Error::other(err)))
    })
    .map(|()| Reply::Unit)
}

/// Read the next data message or close, skipping control messages.
fn receive(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:receive";
    let id = expect_int(ROUTE, args, 0, "id")?;
    with_socket(id, ROUTE, |socket| {
        loop {
            match socket.read() {
                Ok(Message::Text(text)) => {
                    return Ok(Reply::Map(vec![
                        ("kind".to_owned(), Reply::Str("text".to_owned())),
                        ("text".to_owned(), Reply::Str(text.to_string())),
                        ("done".to_owned(), Reply::Bool(false)),
                    ]));
                }
                Ok(Message::Binary(bytes)) => {
                    return Ok(Reply::Map(vec![
                        ("kind".to_owned(), Reply::Str("binary".to_owned())),
                        ("text".to_owned(), Reply::Str(String::new())),
                        ("bytes".to_owned(), Reply::Bytes(bytes.to_vec())),
                        ("done".to_owned(), Reply::Bool(false)),
                    ]));
                }
                Ok(Message::Close(_)) | Err(tungstenite::Error::AlreadyClosed) => {
                    return Ok(empty_text_frame(true));
                }
                Ok(Message::Ping(_)) => {
                    // Tungstenite queues the pong while reading; flush it before waiting again.
                    socket.flush().map_err(|err| {
                        LeafError::from_io(ROUTE, "", &std::io::Error::other(err))
                    })?;
                }
                Ok(_) => continue,
                Err(err) => return Err(LeafError::from_io(ROUTE, "", &std::io::Error::other(err))),
            }
        }
    })
}

/// Construct an empty text or close record.
fn empty_text_frame(done: bool) -> Reply {
    Reply::Map(vec![
        (
            "kind".to_owned(),
            Reply::Str(if done { "close" } else { "text" }.to_owned()),
        ),
        ("text".to_owned(), Reply::Str(String::new())),
        ("done".to_owned(), Reply::Bool(done)),
    ])
}

/// Remove pending/ready state idempotently and attempt one close-frame send for ready sockets.
/// Teardown errors are suppressed; the frame send occurs inside the table lock.
fn close(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "websocket:close";
    let id = expect_int(ROUTE, args, 0, "id")?;
    with_handles(|map| {
        if let Some(Socket::Ready(mut socket)) = map.remove(&id) {
            // WHY: close is best-effort teardown; the socket is discarded and
            // a close-frame error is not actionable.
            drop(socket.close(None));
        }
    });
    Ok(Reply::Unit)
}

/// Run `f` with the socket taken out of the table, then put it back. The id is
/// absent for the call, so a second caller on the same id sees `socket closed`.
/// A pending socket is restored without invoking `f`. Ready sockets are reinserted on ordinary
/// errors but not panic unwinding; reinsertion does not remember concurrent close/reset requests.
fn with_socket<T>(
    id: i64,
    route: &'static str,
    f: impl FnOnce(&mut WebSocket<HttpStream>) -> Result<T, LeafError>,
) -> Result<T, LeafError> {
    let mut socket = with_handles(|map| match map.remove(&id) {
        Some(Socket::Ready(socket)) => Ok(socket),
        Some(Socket::ClientPending(stream, key)) => {
            map.insert(id, Socket::ClientPending(stream, key));
            Err(LeafError::invalid_argument(route, "handshake not finished"))
        }
        None => Err(LeafError::closed(route, "socket closed")),
    })?;
    let result = f(&mut socket);
    with_handles(|map| {
        map.insert(id, Socket::Ready(socket));
    });
    result
}

/// Encode with the standard base64 alphabet and `=` padding, without line wrapping.
/// Empty input yields empty text; the handshake uses this for its sixteen-byte client nonce,
/// producing 24 characters ending in `==`. This is encoding only, not nonce generation or hashing.
fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied();
        let third = chunk.get(2).copied();
        encoded.push(char::from(ALPHABET[usize::from(first >> 2)]));
        encoded.push(char::from(
            ALPHABET[usize::from(((first & 0x03) << 4) | (second.unwrap_or(0) >> 4))],
        ));
        if let Some(second) = second {
            encoded.push(char::from(
                ALPHABET[usize::from(((second & 0x0f) << 2) | (third.unwrap_or(0) >> 6))],
            ));
        } else {
            encoded.push('=');
        }
        if let Some(third) = third {
            encoded.push(char::from(ALPHABET[usize::from(third & 0x3f)]));
        } else {
            encoded.push('=');
        }
    }
    encoded
}

/// Split a `ws` or `wss` URL into `(secure, host, port, target)`; the host
/// keeps IPv6 brackets and the port defaults from the scheme.
/// This is a narrow splitter, not general URL validation: no decoding or fragment/userinfo
/// normalization is performed, and a query-only suffix is retained without adding a leading `/`.
/// Explicit ports use `u16` parsing, which accepts zero; host emptiness, bracket balance, and CR/LF
/// in the request target are not checked here. Callers must not treat successful splitting as
/// admission of an arbitrary untrusted URL for manual HTTP request construction.
/// Errors identify the canonical `websocket:connect` route even for a split handshake.
fn split_ws_url(url: &str) -> Result<(bool, String, u16, String), LeafError> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| {
        LeafError::invalid_argument("websocket:connect", format!("invalid URL `{url}`"))
    })?;
    let secure = match scheme {
        "wss" => true,
        "ws" => false,
        _ => {
            return Err(LeafError::invalid_argument(
                "websocket:connect",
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
    let split = port_colon.map(|index| (&authority[..index], &authority[index + 1..]));
    let (host, port) = match split {
        Some((host, port)) if !host.is_empty() => {
            let parsed = port.parse::<u16>().map_err(|_| {
                LeafError::invalid_argument("websocket:connect", format!("invalid port `{port}`"))
            })?;
            (host.to_owned(), parsed)
        }
        _ => (authority.to_owned(), if secure { 443 } else { 80 }),
    };
    Ok((secure, host, port, path.to_owned()))
}

/// Build a client TLS stream with bundled and platform/environment roots, optional PEM roots,
/// and no client certificate.
/// Strip IPv6 brackets only for rustls server-name validation; transport/handshake header spelling
/// retains them. Certificate authentication happens during later I/O, not during this wrapper.
fn wrap_tls(stream: TcpStream, host: &str, ca_path: Option<&str>) -> Result<HttpStream, LeafError> {
    // WHY: installing the process-wide crypto provider is idempotent; an error
    // only means another caller installed one first.
    drop(rustls::crypto::ring::default_provider().install_default());
    let mut roots = crate::tls_roots::client_roots();
    if let Some(path) = ca_path {
        let bytes = std::fs::read(path)
            .map_err(|err| LeafError::from_io("websocket:connect", path, &err))?;
        for cert in rustls_pemfile::certs(&mut bytes.as_slice()) {
            let cert = cert.map_err(|err| {
                LeafError::invalid_argument("websocket:connect", format!("ca pem: {err}"))
            })?;
            roots.add(cert).map_err(|err| {
                LeafError::invalid_argument("websocket:connect", format!("ca: {err}"))
            })?;
        }
    }
    let config = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    // WHY: the URL host keeps its brackets for `addr` and the handshake URL,
    // but a TLS server name is the bare IP literal.
    let bare_host = host.trim_start_matches('[').trim_end_matches(']');
    let name = ServerName::try_from(bare_host.to_owned()).map_err(|_| {
        LeafError::invalid_argument(
            "websocket:connect",
            format!("invalid TLS server name `{host}`"),
        )
    })?;
    let conn = ClientConnection::new(config, name)
        .map_err(|err| LeafError::unavailable("websocket:connect", format!("tls client: {err}")))?;
    Ok(HttpStream::TlsClient(rustls::StreamOwned::new(
        conn, stream,
    )))
}
