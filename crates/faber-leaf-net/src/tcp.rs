//! Blocking TCP listeners and plain/rustls streams for `caelum:*`.
//!
//! Positional `Arg` values open resources or address this module's process-global integer handle
//! table. Norma socket/listener values carry only ids; the table owns the OS resources and TLS
//! state. Replies contain ids, bytes, endpoint records, or unit; host failures become
//! [`LeafError`]. No compiler arenas or runtime response frames enter this module: host adapters
//! supply/consume the value carriers, and the Norma wrappers interpret records and EOF.
//! Handle ids are opaque, not file descriptors, and have no ownership behavior when
//! copied or dropped. Callers must supply an id from the correct leaf and close it explicitly or
//! arrange a quiescent reset. TLS setup constructs state but does not finish a handshake.
//!
//! Accept clones a listener before blocking; reads and writes remove a stream and restore it after
//! success or error. This keeps unrelated I/O off the table lock, but concurrent use of that id
//! sees it as closed. Close/reset do not cancel in-flight I/O or prevent reinsertion, so callers
//! must quiesce users at execution boundaries. Close removes the handle before best-effort
//! teardown so TLS flushing never holds the table lock.
//!
//! Connected streams have 60-second read/write timeouts, not an end-to-end deadline. DNS/connect
//! and listener accept have no explicit deadline. TLS clients verify servers against bundled
//! Web PKI roots and send no client certificate; listeners read PEM credentials and request no
//! client certificate either. There is no application framing or async scheduler; half-close
//! (`caelum:claude_scribe`) and full-duplex stream relay routes live in `tcp_relay.rs`. See [`crate::serve`] for registration and [`crate::reset_execution_state`] for
//! cleanup. Norma's `native/norma/src/net/connection.fab` wrapper maps empty bytes to EOF; HTTP and
//! WebSocket own separate tables and framing. TLS setup can install a process-wide crypto provider.

#[cfg(test)]
#[path = "tcp_test.rs"]
mod tests;

#[doc(hidden)]
#[path = "tcp_mdns.rs"]
pub mod mdns;

#[path = "tcp_relay.rs"]
mod relay;

#[path = "tcp_udp.rs"]
mod udp;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, ServerConfig, ServerConnection};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, UdpSocket};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Allocate ids independently of table resets; the mutex publishes resources, not this atomic.
/// Relaxed ordering gives distinct allocations until the signed counter eventually wraps.
static NEXT_ID: AtomicI64 = AtomicI64::new(1);
/// Lazy table of owned resources; absence also represents a temporarily borrowed stream.
static HANDLES: Mutex<Option<HashMap<i64, Handle>>> = Mutex::new(None);

/// Distinguish listeners from connected streams before any route performs stream I/O.
enum Handle {
    #[cfg(unix)]
    UnixListener(UnixListener),
    #[cfg(unix)]
    UnixStream(UnixStream),
    /// Blocking plaintext listener; accepted streams receive independent ids.
    Listener(TcpListener),
    /// Listener whose accepted TCP streams acquire server-side TLS state.
    TlsListener {
        /// Listening socket, cloned out before accept.
        listener: TcpListener,
        /// Parsed certificate/key configuration shared by all accepted connections.
        config: Arc<ServerConfig>,
    },
    /// Connected plaintext stream.
    Stream(TcpStream),
    /// Outgoing TLS connection; the handshake may still be pending on first I/O.
    TlsClient(rustls::StreamOwned<ClientConnection, TcpStream>),
    /// Accepted TLS connection with the same deferred-handshake behavior.
    TlsServer(rustls::StreamOwned<ServerConnection, TcpStream>),
    /// Bound UDP datagram socket (unconnected or connected to a default peer).
    Udp(UdpSocket),
}

/// Lazily initialize the table and recover poisoned ownership state for subsequent callers.
/// This lock protects table membership only, not the duration of an operation on a removed
/// stream. Callbacks must not re-enter the table; most blocking I/O uses owned state outside it.
fn with_handles<T>(f: impl FnOnce(&mut HashMap<i64, Handle>) -> T) -> T {
    let mut guard = match HANDLES.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

/// Allocate a unique handle id shared across sockets, listeners, and background relays.
fn next_id() -> i64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Publish an owned resource under a new id; ids have meaning only in this module.
fn insert_handle(handle: Handle) -> i64 {
    let id = next_id();
    with_handles(|map| {
        map.insert(id, handle);
    });
    id
}

/// Drop every resource currently in the table, leaving the id counter unchanged.
///
/// This closes stored listeners and streams without a TLS closing handshake or reporting teardown
/// failures. It does not cancel an accept using a cloned listener or I/O using a removed stream;
/// those operations may publish handles afterward. Call only where users are quiescent. Already
/// closed ids remain absent; callers must not reuse an old id as if reset opened a new resource.
/// Reset drops stored TLS state directly, unlike `claude`'s best-effort flush; neither path sends
/// an explicit TLS close-notify or restores an execution's prior network effects.
pub fn reset_handles() {
    with_handles(HashMap::clear);
    relay::reset_state();
    mdns::reset_handles();
}

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "caelum:ausculta_unix",
    "caelum:necte_unix",
    "caelum:ausculta",
    "caelum:auscultabit",
    "caelum:necte",
    "caelum:nectet",
    "caelum:accipe",
    "caelum:accipiet",
    "caelum:hauri",
    "caelum:hauriet",
    "caelum:funde",
    "caelum:fundet",
    "caelum:claude",
    "caelum:claude_scribe",
    "caelum:relay",
    "caelum:relay_start",
    "caelum:relay_wait",
    "caelum:portus",
    "caelum:remotus",
    "caelum:locus",
    "caelum:udp_bind",
    "caelum:udp_send_to",
    "caelum:udp_recv_from",
    "caelum:udp_connect",
    "caelum:udp_send",
    "caelum:udp_recv",
    "caelum:udp_set_timeout",
    "caelum:udp_set_broadcast",
    "caelum:mdns_host",
    "caelum:mdns_browse",
    "caelum:mdns_next",
    "caelum:mdns_close",
    "caelum:mdns_resolve",
    "caelum:mdns_publish",
    "caelum:mdns_check_listener",
];

/// Whether `route` is an exact, case-sensitive registered TCP name; opens no socket.
///
/// This does not validate an opener, check handle membership, or establish TLS availability.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch a TCP/TLS operation, or return `None` for an unknown route without effects.
///
/// `ausculta(port, host?)` binds a plaintext listener (defaulting `host` to `0.0.0.0`), while
/// `ausculta(port, cert, key, host?)` enables TLS when both PEM text paths are present; port zero
/// requests an ephemeral port. With three or more arguments, both optional text paths enable TLS,
/// neither selects plaintext, and only one is invalid. Non-text or empty host slots count as
/// absent. `necte(host, port, secure?, server_name?)` opens a stream, requiring port 1 through
/// 65535; boolean true or a nonzero integer enables TLS. An absent, non-text, or empty
/// `server_name` falls back to `host` for TLS SNI and certificate verification while TCP always
/// dials `host`. Other secure-slot values select plaintext, so callers requiring TLS must supply
/// a correctly typed true/nonzero value rather than rely on a malformed slot being rejected.
/// `accipe(listener_id)` returns a new stream id, leaving the listener open. Plain streams carry
/// bytes without message boundaries; a read may split one write or combine several writes.
/// TLS does not change this byte-stream contract. A secure connect/accept result proves only
/// TCP establishment and TLS-state construction; the handshake is deferred to stream I/O.
/// Clients therefore verify the server later; servers do not authenticate client certificates.
///
/// `hauri(id, limit?)` returns a single possibly short byte read, with empty bytes for EOF.
/// Missing, non-integer, or nonpositive limits select 65536 bytes; positive limits have no policy
/// ceiling. `funde(id, bytes)` writes all bytes and flushes before returning unit. `claude(id)`
/// removes a resource and succeeds even when absent. `portus(listener_id)` returns its bound port;
/// `remotus(id)` and `locus(id)` return `{host, port}` maps for connected streams, with numeric IP
/// text and the remote or local port. Indexed arguments ignore unused trailing slots.
///
/// Async-spelled aliases use the same blocking handlers and canonical route names in errors.
/// Stream reads/writes temporarily make the id absent: serialize operations on a single stream,
/// including close/reset, rather than using absence as a cancellation mechanism.
///
/// # Errors
///
/// Known routes return `Some(Err(_))` for missing/wrong required arguments, invalid ports,
/// resource-kind mismatches, unknown ids except on close, malformed PEM/TLS setup, or OS I/O
/// failures. TLS authentication errors can surface on first read/write; they do not trigger a
/// plaintext retry. A failed write can have emitted a prefix; read/write errors restore the handle.
/// Close suppresses shutdown/flush errors. Socket timeout classification follows the host I/O
/// kind: `TimedOut` is preserved, while `WouldBlock` becomes the generic `Io` category.
///
/// # Panics
///
/// Positive read limits are used for allocation without an upper bound. A limit beyond vector
/// capacity can panic; allocation failure can terminate the process. A panic after taking a stream
/// drops it without restoring the table entry; only ordinary success/error paths restore it.
#[must_use]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "caelum:ausculta_unix" => listen_unix(args),
        "caelum:necte_unix" => connect_unix(args),
        "caelum:ausculta" | "caelum:auscultabit" => listen(args),
        "caelum:necte" | "caelum:nectet" => connect(args),
        "caelum:accipe" | "caelum:accipiet" => accept(args),
        "caelum:hauri" | "caelum:hauriet" => read_bytes(args),
        "caelum:funde" | "caelum:fundet" => write_bytes(args),
        "caelum:claude" => close(args),
        "caelum:claude_scribe" => relay::shutdown_write(args),
        "caelum:relay" => relay::relay(args),
        "caelum:relay_start" => relay::relay_start(args),
        "caelum:relay_wait" => relay::relay_wait(args),
        "caelum:portus" => port(args),
        "caelum:remotus" => remote(args),
        "caelum:locus" => local(args),
        "caelum:udp_bind" => udp::bind(args),
        "caelum:udp_send_to" => udp::send_to(args),
        "caelum:udp_recv_from" => udp::recv_from(args),
        "caelum:udp_connect" => udp::connect(args),
        "caelum:udp_send" => udp::send(args),
        "caelum:udp_recv" => udp::recv(args),
        "caelum:udp_set_timeout" => udp::set_timeout(args),
        "caelum:udp_set_broadcast" => udp::set_broadcast(args),
        "caelum:mdns_host" => mdns::host::resolve_host_route(args),
        "caelum:mdns_browse" => mdns::browse::browse_route(args),
        "caelum:mdns_next" => mdns::browse::next_route(args),
        "caelum:mdns_close" => mdns::close_route(args),
        "caelum:mdns_resolve" => mdns::browse::resolve_service_route(args),
        "caelum:mdns_publish" => mdns::publish::publish_route(args),
        "caelum:mdns_check_listener" => mdns::iface::check_listener_route(args),
        _ => return None,
    };
    Some(result)
}

/// Require an integer at this position without enforcing total arity or range.
pub(super) fn expect_int(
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

/// Borrow a required text argument; range and content checks belong to its handler.
pub(super) fn expect_str<'a>(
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

/// Treat missing and non-text optional slots alike as absent; no type error is produced.
fn optional_str(args: &[Arg], index: usize) -> Option<&str> {
    match args.get(index) {
        Some(Arg::Str(value)) => Some(value.as_str()),
        _ => None,
    }
}

/// Treat missing, non-text, and empty optional slots alike as absent; no type error is produced.
fn optional_non_empty_str(args: &[Arg], index: usize) -> Option<&str> {
    optional_str(args, index).filter(|value| !value.is_empty())
}

/// Accept booleans or integer truthiness; every other optional value defaults to false.
fn optional_bool(args: &[Arg], index: usize) -> bool {
    match args.get(index) {
        Some(Arg::Bool(value)) => *value,
        Some(Arg::Int(value)) => *value != 0,
        _ => false,
    }
}

/// Bind first, then build optional TLS configuration; later errors drop the unregistered socket.
/// Port zero is accepted here so callers can query an OS-selected port through `portus`.
/// Two arguments select plaintext `ausculta(port, host?)`; three or more select
/// `ausculta(port, cert, key, host?)`. Absent, non-text, or empty `host` defaults to `0.0.0.0`.
/// A successful TLS listener retains parsed credentials, not file paths to be reread on accept;
/// changing the PEM files afterward does not rotate that listener's configuration.
fn listen(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:ausculta";
    let port = expect_int(ROUTE, args, 0, "port")?;
    let bind_port =
        u16::try_from(port).map_err(|_| LeafError::invalid_argument(ROUTE, "port out of range"))?;
    let (host, cert, key) = if args.len() == 2 {
        (
            optional_non_empty_str(args, 1).unwrap_or("0.0.0.0"),
            None,
            None,
        )
    } else {
        (
            optional_non_empty_str(args, 3).unwrap_or("0.0.0.0"),
            optional_str(args, 1),
            optional_str(args, 2),
        )
    };
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind((host, bind_port))
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    listener
        .set_nonblocking(false)
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    let handle = match (cert, key) {
        (Some(cert), Some(key)) => Handle::TlsListener {
            listener,
            config: server_config(cert, key)?,
        },
        (None, None) => Handle::Listener(listener),
        _ => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "cert and key must both be present for TLS",
            ));
        }
    };
    Ok(Reply::Int(insert_handle(handle)))
}

/// Connect TCP and configure I/O timeouts before publishing plain or pending TLS state.
/// TLS configuration uses optional `server_name` (slot 3) when present and non-empty, falling back
/// to `host`; no eager handshake is performed.
/// TCP connect happens before server-name validation, so even an invalid TLS name can contact a
/// peer. The host text is interpolated into `host:port` for resolution, not parsed as a URL.
fn connect(args: &[Arg]) -> Result<Reply, LeafError> {
    connect_with_roots(args, crate::tls_roots::client_roots)
}

/// Open a plain or pending-TLS TCP stream using caller-supplied trust roots.
fn connect_with_roots(
    args: &[Arg],
    load_roots: impl FnOnce() -> rustls::RootCertStore,
) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:necte";
    let host = expect_str(ROUTE, args, 0, "host")?;
    let port = expect_int(ROUTE, args, 1, "port")?;
    if !(1..=65_535).contains(&port) {
        return Err(LeafError::invalid_argument(ROUTE, "port out of range"));
    }
    let secure = optional_bool(args, 2);
    let server_name = optional_non_empty_str(args, 3).unwrap_or(host);
    let addr = format!("{host}:{port}");
    let stream = TcpStream::connect(&addr).map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    configure_stream(&stream, &addr, ROUTE)?;
    if !secure {
        return Ok(Reply::Int(insert_handle(Handle::Stream(stream))));
    }
    let config = client_config_with_roots(load_roots());
    let name = ServerName::try_from(server_name.to_owned()).map_err(|_| {
        LeafError::invalid_argument(ROUTE, format!("invalid TLS server name `{server_name}`"))
    })?;
    let conn = ClientConnection::new(config, name)
        .map_err(|err| LeafError::unavailable(ROUTE, format!("tls client handshake: {err}")))?;
    Ok(Reply::Int(insert_handle(Handle::TlsClient(
        rustls::StreamOwned::new(conn, stream),
    ))))
}

/// Bind without unlinking an existing pathname, including stale sockets.
#[cfg(unix)]
fn listen_unix(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:ausculta_unix";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let listener = UnixListener::bind(path).map_err(|e| LeafError::from_io(ROUTE, path, &e))?;
    Ok(Reply::Int(insert_handle(Handle::UnixListener(listener))))
}

#[cfg(unix)]
fn connect_unix(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:necte_unix";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let stream = UnixStream::connect(path).map_err(|e| LeafError::from_io(ROUTE, path, &e))?;
    configure_unix_stream(&stream, path, ROUTE)?;
    Ok(Reply::Int(insert_handle(Handle::UnixStream(stream))))
}

#[cfg(not(unix))]
fn listen_unix(_args: &[Arg]) -> Result<Reply, LeafError> {
    Err(LeafError::unavailable(
        "caelum:ausculta_unix",
        "Unix sockets unavailable",
    ))
}

#[cfg(not(unix))]
fn connect_unix(_args: &[Arg]) -> Result<Reply, LeafError> {
    Err(LeafError::unavailable(
        "caelum:necte_unix",
        "Unix sockets unavailable",
    ))
}

#[cfg(unix)]
fn configure_unix_stream(
    stream: &UnixStream,
    path: &str,
    route: &'static str,
) -> Result<(), LeafError> {
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| LeafError::from_io(route, path, &e))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| LeafError::from_io(route, path, &e))
}

/// Clone listener ownership before waiting so another resource can progress concurrently.
/// Closing the table's listener cannot interrupt this cloned socket's blocking accept.
fn accept(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:accipe";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let pending = with_handles(|map| match map.get(&id) {
        #[cfg(unix)]
        Some(Handle::UnixListener(listener)) => listener
            .try_clone()
            .map(PendingAccept::Unix)
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(Handle::Listener(listener)) => listener
            .try_clone()
            .map(PendingAccept::Plain)
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(Handle::TlsListener { listener, config }) => listener
            .try_clone()
            .map(|cloned| PendingAccept::Tls {
                listener: cloned,
                config: Arc::clone(config),
            })
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(_) => Err(LeafError::invalid_argument(ROUTE, "id is not a listener")),
        None => Err(LeafError::closed(ROUTE, "listener closed")),
    })?;
    let child = match pending {
        #[cfg(unix)]
        PendingAccept::Unix(listener) => {
            let (stream, _) = listener
                .accept()
                .map_err(|e| LeafError::from_io(ROUTE, "", &e))?;
            configure_unix_stream(&stream, "", ROUTE)?;
            Handle::UnixStream(stream)
        }
        PendingAccept::Plain(listener) => {
            let (stream, _) = listener
                .accept()
                .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
            configure_stream(&stream, "", ROUTE)?;
            Handle::Stream(stream)
        }
        PendingAccept::Tls { listener, config } => {
            let (stream, _) = listener
                .accept()
                .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
            configure_stream(&stream, "", ROUTE)?;
            let conn = ServerConnection::new(config).map_err(|err| {
                LeafError::unavailable(ROUTE, format!("tls server handshake: {err}"))
            })?;
            Handle::TlsServer(rustls::StreamOwned::new(conn, stream))
        }
    };
    Ok(Reply::Int(insert_handle(child)))
}

/// Listener state detached from the table lock for a single blocking accept.
enum PendingAccept {
    #[cfg(unix)]
    Unix(UnixListener),
    /// A cloned plaintext listener.
    Plain(TcpListener),
    /// A cloned listener plus configuration for the accepted stream.
    Tls {
        /// Clone whose lifetime can exceed the original table entry.
        listener: TcpListener,
        /// Shared server credentials; cloning does not reread PEM files.
        config: Arc<ServerConfig>,
    },
}

/// Perform one read rather than filling the requested capacity; preserve the handle on I/O error.
/// The optional limit has no upper bound and falls back to 65536 for all nonpositive/wrong shapes.
fn read_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:hauri";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let limit = match args.get(1) {
        Some(Arg::Int(value)) if *value > 0 => usize::try_from(*value).unwrap_or(usize::MAX),
        _ => 65_536,
    };
    // A read can block until its socket timeout. Owning the stream outside the table lets other
    // resources progress, at the cost of making this id temporarily unavailable to all routes.
    let mut handle = take_stream(id, ROUTE)?;
    let mut buf = vec![0_u8; limit];
    let read = match &mut handle {
        #[cfg(unix)]
        Handle::UnixStream(stream) => stream.read(&mut buf),
        #[cfg(unix)]
        Handle::UnixListener(_) => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a listener"));
        }
        Handle::Stream(stream) => stream.read(&mut buf),
        Handle::TlsClient(stream) => stream.read(&mut buf),
        Handle::TlsServer(stream) => stream.read(&mut buf),
        Handle::Listener(_) | Handle::TlsListener { .. } => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a listener"));
        }
        Handle::Udp(_) => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a UDP socket"));
        }
    };
    let n = match read {
        Ok(n) => n,
        Err(err) => {
            put_handle(id, handle);
            return Err(LeafError::from_io(ROUTE, "", &err));
        }
    };
    put_handle(id, handle);
    buf.truncate(n);
    Ok(Reply::Bytes(buf))
}

/// Remove a stream for the duration of one blocking call. A listener or UDP socket goes back
/// into the table and is reported as such. A caller receiving `Ok(handle)` must restore it with
/// `put_handle` on both ordinary success and error; while absent, other routes cannot distinguish
/// in-flight I/O from a closed id.
fn take_stream(id: i64, route: &'static str) -> Result<Handle, LeafError> {
    with_handles(|map| match map.remove(&id) {
        #[cfg(unix)]
        Some(handle @ Handle::UnixStream(_)) => Ok(handle),
        Some(handle @ (Handle::Stream(_) | Handle::TlsClient(_) | Handle::TlsServer(_))) => {
            Ok(handle)
        }
        Some(handle @ Handle::Udp(_)) => {
            map.insert(id, handle);
            Err(LeafError::invalid_argument(route, "id is a UDP socket"))
        }
        Some(handle) => {
            map.insert(id, handle);
            Err(LeafError::invalid_argument(route, "id is a listener"))
        }
        None => Err(LeafError::closed(route, "socket closed")),
    })
}

/// Return a stream after ordinary success or error, not after panic unwinding.
/// Reinsertion is unconditional: a concurrent close/reset while the stream was absent is not
/// remembered. Callers must therefore serialize resource teardown against stream operations.
fn put_handle(id: i64, handle: Handle) {
    with_handles(|map| {
        map.insert(id, handle);
    });
}

/// Require binary data, write it completely, then flush; errors may follow partial transmission.
/// Rejects writes to a half-closed TLS stream with `Closed` without disturbing the read side.
/// Restoring the stream preserves TLS state as well as the underlying socket on failure.
fn write_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:funde";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let data = match args.get(1) {
        Some(Arg::Bytes(value)) => value.as_slice(),
        Some(_) => {
            return Err(LeafError::invalid_argument(ROUTE, "data must be list<b8>"));
        }
        None => return Err(LeafError::invalid_argument(ROUTE, "missing data")),
    };
    let mut handle = take_stream(id, ROUTE)?;
    if matches!(handle, Handle::TlsClient(_) | Handle::TlsServer(_)) && relay::is_write_closed(id) {
        put_handle(id, handle);
        return Err(LeafError::closed(ROUTE, "socket write closed"));
    }
    let result = match &mut handle {
        #[cfg(unix)]
        Handle::UnixStream(stream) => stream.write_all(data).and_then(|()| stream.flush()),
        #[cfg(unix)]
        Handle::UnixListener(_) => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a listener"));
        }
        Handle::Stream(stream) => stream.write_all(data).and_then(|()| stream.flush()),
        Handle::TlsClient(stream) => stream.write_all(data).and_then(|()| stream.flush()),
        Handle::TlsServer(stream) => stream.write_all(data).and_then(|()| stream.flush()),
        Handle::Listener(_) | Handle::TlsListener { .. } => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a listener"));
        }
        Handle::Udp(_) => {
            put_handle(id, handle);
            return Err(LeafError::invalid_argument(ROUTE, "id is a UDP socket"));
        }
    };
    put_handle(id, handle);
    result
        .map(|()| Reply::Unit)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))
}

/// Idempotently remove a resource and perform best-effort teardown.
/// Plain streams receive shutdown-both; TLS streams flush outside the table lock only after the
/// handshake has completed (an aborted or pending handshake shuts down the underlying socket
/// instead of driving TLS I/O during close). Neither path sends an explicit TLS close-notify.
/// Removing a listener drops this table's ownership but cannot revoke a clone held by `accept`.
fn close(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:claude";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let handle = with_handles(|map| map.remove(&id));
    relay::clear_id(id);
    if let Some(handle) = handle {
        close_handle(handle);
    }
    Ok(Reply::Unit)
}

/// Perform best-effort teardown on an owned handle removed from the table.
fn close_handle(handle: Handle) {
    match handle {
        #[cfg(unix)]
        Handle::UnixStream(stream) => {
            drop(stream.shutdown(Shutdown::Both));
        }
        #[cfg(unix)]
        Handle::UnixListener(_) => {}
        Handle::Stream(stream) => {
            // WHY: close is best-effort teardown; the stream is discarded and
            // a shutdown error is not actionable.
            drop(stream.shutdown(Shutdown::Both));
        }
        Handle::TlsClient(mut stream) => {
            // WHY: close is best-effort teardown; do not drive a pending or
            // failed TLS handshake during close or block other handles on the
            // table lock.
            if stream.conn.is_handshaking() {
                drop(stream.sock.shutdown(Shutdown::Both));
            } else {
                drop(stream.flush());
            }
        }
        Handle::TlsServer(mut stream) => {
            // WHY: close is best-effort teardown; do not drive a pending or
            // failed TLS handshake during close or block other handles on the
            // table lock.
            if stream.conn.is_handshaking() {
                drop(stream.sock.shutdown(Shutdown::Both));
            } else {
                drop(stream.flush());
            }
        }
        Handle::Listener(_) | Handle::TlsListener { .. } | Handle::Udp(_) => {}
    }
}

/// Query a listener's or UDP socket's local port, including an ephemeral port selected at bind.
fn port(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:portus";
    let id = expect_int(ROUTE, args, 0, "id")?;
    with_handles(|map| match map.get(&id) {
        Some(Handle::Listener(listener) | Handle::TlsListener { listener, .. }) => listener
            .local_addr()
            .map(|addr| Reply::Int(i64::from(addr.port())))
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(Handle::Udp(socket)) => socket
            .local_addr()
            .map(|addr| Reply::Int(i64::from(addr.port())))
            .map_err(|err| LeafError::from_io(ROUTE, "", &err)),
        Some(_) => Err(LeafError::invalid_argument(ROUTE, "id is not a listener")),
        None => Err(LeafError::closed(ROUTE, "listener closed")),
    })
}

/// Return the connected peer endpoint, or `Nil` for an unconnected UDP socket.
fn remote(args: &[Arg]) -> Result<Reply, LeafError> {
    endpoint_of(args, "caelum:remotus", true)
}

/// Return the stream's or UDP socket's local endpoint, including its ephemeral source port.
fn local(args: &[Arg]) -> Result<Reply, LeafError> {
    endpoint_of(args, "caelum:locus", false)
}

/// Inspect the underlying socket for plain/TLS streams and UDP sockets; listeners are invalid.
/// Address queries do not drive a TLS handshake or establish that the peer has authenticated.
/// The map's `host` is a numeric address without IPv6 brackets, separate from the integer `port`.
/// Unconnected UDP sockets return `Reply::Nil` on `remotus`.
fn endpoint_of(args: &[Arg], route: &'static str, remote: bool) -> Result<Reply, LeafError> {
    let id = expect_int(route, args, 0, "id")?;
    with_handles(|map| {
        let addr = match map.get(&id) {
            Some(Handle::Stream(stream)) => pick_addr(stream, remote),
            Some(Handle::TlsClient(stream)) => pick_addr(&stream.sock, remote),
            Some(Handle::TlsServer(stream)) => pick_addr(&stream.sock, remote),
            Some(Handle::Udp(socket)) => {
                if remote {
                    match socket.peer_addr() {
                        Ok(addr) => Ok(addr),
                        Err(err) if err.kind() == std::io::ErrorKind::NotConnected => {
                            return Ok(Reply::Nil);
                        }
                        Err(err) => Err(err),
                    }
                } else {
                    socket.local_addr()
                }
            }
            Some(_) => return Err(LeafError::invalid_argument(route, "id is a listener")),
            None => return Err(LeafError::closed(route, "socket closed")),
        }
        .map_err(|err| LeafError::from_io(route, "", &err))?;
        Ok(Reply::Map(vec![
            ("host".to_owned(), Reply::Str(addr.ip().to_string())),
            ("port".to_owned(), Reply::Int(i64::from(addr.port()))),
        ]))
    })
}

/// Select peer versus local socket address without name resolution.
fn pick_addr(stream: &TcpStream, remote: bool) -> std::io::Result<std::net::SocketAddr> {
    if remote {
        stream.peer_addr()
    } else {
        stream.local_addr()
    }
}

/// Bound individual stream read/write waits to 60 seconds, without changing connect/accept.
/// These socket timeouts are not a deadline for a whole multi-call write or TLS handshake.
fn configure_stream(stream: &TcpStream, addr: &str, route: &'static str) -> Result<(), LeafError> {
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|err| LeafError::from_io(route, addr, &err))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(60)))
        .map_err(|err| LeafError::from_io(route, addr, &err))
}

/// Attempt process-wide crypto-provider installation, retaining an already installed provider.
fn install_ring() {
    // WHY: installing the process-wide crypto provider is idempotent; an error
    // only means another caller installed one first.
    drop(rustls::crypto::ring::default_provider().install_default());
}

/// Build a TLS client config from the supplied trust roots and no client certificate.
fn client_config_with_roots(roots: rustls::RootCertStore) -> Arc<ClientConfig> {
    install_ring();
    Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    )
}

/// Read PEM credentials and construct a server config without client authentication.
/// File errors preserve the relevant path; PEM errors are invalid arguments, while rustls config
/// rejection is unavailable. The config owns parsed bytes and does not keep either file open.
/// Certificates retain PEM order for the leaf-plus-chain input to rustls; the first private key
/// found by `rustls_pemfile` is used. No trust roots for authenticating clients are installed.
fn server_config(cert_path: &str, key_path: &str) -> Result<Arc<ServerConfig>, LeafError> {
    const ROUTE: &str = "caelum:ausculta";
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
