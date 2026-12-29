//! Unified Unix-domain, TCP, TLS 1.3 / mTLS, and WebSocket (`ws://` / `wss://`)
//! endpoint parser, off-reactor resolver, non-blocking stream/listener wrappers,
//! and socket lifecycle helpers shared by `faber:channel` and `faber:mesh`.

use super::tls::{NonBlockingTls, TlsClientBundle, TlsServerBundle};
use super::ws::{NonBlockingWs, WsCarrier, format_ws_host_header};
use faber_channel_wire::sys::{DEFAULT_UDS_BUF_BYTES, set_nonblocking, tune_socket_buffers};
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

/// Parsed transport endpoint from a unified URI or bare Unix socket path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Endpoint {
    /// Unix domain socket path (`unix:///path` or bare `/path`).
    Unix(String),
    /// Plaintext TCP (`tcp://host:port`).
    Tcp { host: String, port: u16 },
    /// TLS 1.3 / mTLS over TCP (`tls://host:port`).
    Tls { host: String, port: u16 },
    /// RFC 6455 WebSocket over TCP (`ws://`) or TLS 1.3 (`wss://`).
    Ws {
        host: String,
        port: u16,
        path_and_query: String,
        tls: bool,
    },
}

/// Pre-resolved dial or bind target so DNS resolution never stalls a reactor thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedEndpoint {
    Unix(String),
    Tcp {
        host: String,
        addrs: Vec<SocketAddr>,
        tls: bool,
    },
    Ws {
        host: String,
        port: u16,
        path_and_query: String,
        addrs: Vec<SocketAddr>,
        tls: bool,
    },
}

impl ResolvedEndpoint {
    pub(crate) const fn is_tls(&self) -> bool {
        matches!(
            self,
            Self::Tcp { tls: true, .. } | Self::Ws { tls: true, .. }
        )
    }

    pub(crate) const fn is_ws(&self) -> bool {
        matches!(self, Self::Ws { .. })
    }

    pub(crate) fn tcp_addrs(&self) -> Option<&[SocketAddr]> {
        match self {
            Self::Unix(_) => None,
            Self::Tcp { addrs, .. } | Self::Ws { addrs, .. } => Some(addrs.as_slice()),
        }
    }
}

/// Unified non-blocking stream transport (Unix, TCP, TLS 1.3 / mTLS, or WebSocket `ws://`/`wss://`).
pub(crate) enum TransportStream {
    Unix(UnixStream),
    Tcp(TcpStream),
    Tls(Box<NonBlockingTls>),
    Ws(Box<NonBlockingWs>),
}

impl TransportStream {
    pub(crate) fn as_raw_fd(&self) -> RawFd {
        match self {
            Self::Unix(s) => s.as_raw_fd(),
            Self::Tcp(s) => s.as_raw_fd(),
            Self::Tls(s) => s.as_raw_fd(),
            Self::Ws(s) => s.as_raw_fd(),
        }
    }

    pub(crate) const fn is_unix(&self) -> bool {
        matches!(self, Self::Unix(_))
    }

    pub(crate) fn is_ready(&self) -> bool {
        match self {
            Self::Unix(_) | Self::Tcp(_) => true,
            Self::Tls(s) => s.is_ready(),
            Self::Ws(s) => s.is_ready(),
        }
    }

    pub(crate) fn has_buffered_read(&self) -> bool {
        match self {
            Self::Unix(_) | Self::Tcp(_) | Self::Tls(_) => false,
            Self::Ws(s) => s.has_buffered_read(),
        }
    }

    pub(crate) fn wants_write(&self) -> bool {
        match self {
            Self::Unix(_) | Self::Tcp(_) => false,
            Self::Tls(s) => s.wants_write(),
            Self::Ws(s) => s.wants_write(),
        }
    }

    pub(crate) fn should_arm_write(&self, has_app_bytes: bool) -> bool {
        match self {
            Self::Unix(_) | Self::Tcp(_) => has_app_bytes,
            Self::Tls(s) => s.should_arm_write(has_app_bytes),
            Self::Ws(s) => s.should_arm_write(has_app_bytes),
        }
    }

    /// Flush any transport-internal buffered bytes (TLS ciphertext or WebSocket wire frames).
    pub(crate) fn drive_write(&mut self) -> io::Result<()> {
        match self {
            Self::Unix(_) | Self::Tcp(_) => Ok(()),
            Self::Tls(s) => s.drive_write(),
            Self::Ws(s) => s.drive_write(),
        }
    }

    /// Wrap a connected TCP stream in client-side TLS 1.3.
    pub(crate) fn into_tls_client(
        self,
        bundle: &TlsClientBundle,
        default_host: &str,
    ) -> io::Result<Self> {
        match self {
            Self::Tcp(tcp) => Ok(Self::Tls(Box::new(NonBlockingTls::new_client(
                tcp,
                bundle,
                default_host,
            )?))),
            Self::Unix(_) | Self::Tls(_) | Self::Ws(_) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected plain tcp stream for TLS upgrade",
            )),
        }
    }

    /// Wrap a connected TCP stream in a client-side `ws://` or `wss://` WebSocket upgrade.
    pub(crate) fn into_ws_client(
        self,
        tls_bundle: Option<&TlsClientBundle>,
        host: &str,
        port: u16,
        path_and_query: &str,
        headers: &[(String, String)],
    ) -> io::Result<Self> {
        let Self::Tcp(tcp) = self else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected plain tcp stream for WebSocket upgrade",
            ));
        };
        let (carrier, is_tls) = match tls_bundle {
            Some(bundle) => (
                WsCarrier::Tls(Box::new(NonBlockingTls::new_client(tcp, bundle, host)?)),
                true,
            ),
            None => (WsCarrier::Tcp(tcp), false),
        };
        let host_header = format_ws_host_header(host, port, is_tls);
        Ok(Self::Ws(Box::new(NonBlockingWs::new_client(
            carrier,
            &host_header,
            path_and_query,
            headers,
        )?)))
    }

    /// Advance a non-blocking TLS or WebSocket handshake; immediately ready for Unix/TCP.
    pub(crate) fn step_handshake(&mut self) -> io::Result<bool> {
        match self {
            Self::Unix(_) | Self::Tcp(_) => Ok(true),
            Self::Tls(s) => s.step_handshake(),
            Self::Ws(s) => s.step_handshake(),
        }
    }
}

impl Read for TransportStream {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Unix(s) => s.read(dst),
            Self::Tcp(s) => s.read(dst),
            Self::Tls(s) => s.read(dst),
            Self::Ws(s) => s.read(dst),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        match self {
            Self::Unix(s) => s.write(src),
            Self::Tcp(s) => s.write(src),
            Self::Tls(s) => s.write(src),
            Self::Ws(s) => s.write(src),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Unix(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
            Self::Tls(s) => s.flush(),
            Self::Ws(s) => s.flush(),
        }
    }
}

/// Unified non-blocking listener (Unix, TCP, TLS 1.3 / mTLS, or WebSocket `ws://`/`wss://`).
pub(crate) enum TransportListener {
    Unix {
        listener: UnixListener,
        path: Option<PathBuf>,
        bound_addr: String,
    },
    Tcp {
        listener: TcpListener,
        bound_addr: String,
    },
    Tls {
        listener: TcpListener,
        tls: TlsServerBundle,
        bound_addr: String,
    },
    Ws {
        listener: TcpListener,
        path: String,
        required_headers: Vec<(String, String)>,
        bound_addr: String,
    },
    Wss {
        listener: TcpListener,
        tls: TlsServerBundle,
        path: String,
        required_headers: Vec<(String, String)>,
        bound_addr: String,
    },
}

impl TransportListener {
    /// Bind a non-blocking listener for pre-resolved `target` (performing no DNS on the reactor),
    /// returning the listener and canonical address.
    pub(crate) fn bind(
        target: &ResolvedEndpoint,
        tls_server: Option<TlsServerBundle>,
        ws_headers: Vec<(String, String)>,
    ) -> io::Result<Self> {
        if !target.is_ws() && !ws_headers.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "headers require a ws:// or wss:// endpoint",
            ));
        }
        match target {
            ResolvedEndpoint::Unix(raw_path) => Self::bind_unix(raw_path, tls_server.is_some()),
            ResolvedEndpoint::Tcp { addrs, tls, .. } => Self::bind_tcp(addrs, *tls, tls_server),
            ResolvedEndpoint::Ws {
                path_and_query,
                addrs,
                tls,
                ..
            } => Self::bind_ws(addrs, path_and_query, *tls, tls_server, ws_headers),
        }
    }

    fn bind_unix(raw_path: &str, has_tls: bool) -> io::Result<Self> {
        if has_tls {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "TLS configuration requires a tls:// or wss:// endpoint",
            ));
        }
        let path = PathBuf::from(raw_path);
        prepare_bind_path(&path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(&path)?;
        drop(std::fs::set_permissions(
            &path,
            std::fs::Permissions::from_mode(0o600),
        ));
        if let Err(err) = set_nonblocking(listener.as_raw_fd()) {
            drop(std::fs::remove_file(&path));
            return Err(err);
        }
        Ok(Self::Unix {
            listener,
            path: Some(path),
            bound_addr: raw_path.to_owned(),
        })
    }

    fn bind_tcp(
        addrs: &[SocketAddr],
        use_tls: bool,
        tls_server: Option<TlsServerBundle>,
    ) -> io::Result<Self> {
        if !use_tls {
            if tls_server.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "TLS configuration requires a tls:// or wss:// endpoint",
                ));
            }
            let listener = bind_tcp_listener(addrs)?;
            let local = listener.local_addr()?;
            return Ok(Self::Tcp {
                listener,
                bound_addr: format!("tcp://{local}"),
            });
        }
        let tls = tls_server.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "tls:// listener requires TlsConfig with cert and key",
            )
        })?;
        let listener = bind_tcp_listener(addrs)?;
        let local = listener.local_addr()?;
        Ok(Self::Tls {
            listener,
            tls,
            bound_addr: format!("tls://{local}"),
        })
    }

    fn bind_ws(
        addrs: &[SocketAddr],
        path_and_query: &str,
        use_tls: bool,
        tls_server: Option<TlsServerBundle>,
        ws_headers: Vec<(String, String)>,
    ) -> io::Result<Self> {
        let path = path_and_query.split('?').next().unwrap_or("/").to_owned();
        if !use_tls {
            if tls_server.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "TLS configuration requires a tls:// or wss:// endpoint",
                ));
            }
            let listener = bind_tcp_listener(addrs)?;
            let local = listener.local_addr()?;
            return Ok(Self::Ws {
                listener,
                bound_addr: format!("ws://{local}{path}"),
                path,
                required_headers: ws_headers,
            });
        }
        let tls = tls_server.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "wss:// listener requires TlsConfig with cert and key",
            )
        })?;
        let listener = bind_tcp_listener(addrs)?;
        let local = listener.local_addr()?;
        Ok(Self::Wss {
            listener,
            tls,
            bound_addr: format!("wss://{local}{path}"),
            path,
            required_headers: ws_headers,
        })
    }

    pub(crate) fn as_raw_fd(&self) -> RawFd {
        match self {
            Self::Unix { listener, .. } => listener.as_raw_fd(),
            Self::Tcp { listener, .. }
            | Self::Tls { listener, .. }
            | Self::Ws { listener, .. }
            | Self::Wss { listener, .. } => listener.as_raw_fd(),
        }
    }

    pub(crate) fn bound_addr(&self) -> &str {
        match self {
            Self::Unix { bound_addr, .. }
            | Self::Tcp { bound_addr, .. }
            | Self::Tls { bound_addr, .. }
            | Self::Ws { bound_addr, .. }
            | Self::Wss { bound_addr, .. } => bound_addr.as_str(),
        }
    }

    /// Accept one pending non-blocking connection, configuring TCP options and TLS/WS wrappers.
    pub(crate) fn accept(&self) -> io::Result<TransportStream> {
        match self {
            Self::Unix { listener, .. } => {
                let (stream, _) = listener.accept()?;
                Ok(TransportStream::Unix(stream))
            }
            Self::Tcp { listener, .. } => {
                let (stream, _) = listener.accept()?;
                configure_tcp_stream(&stream)?;
                Ok(TransportStream::Tcp(stream))
            }
            Self::Tls { listener, tls, .. } => {
                let (stream, _) = listener.accept()?;
                configure_tcp_stream(&stream)?;
                Ok(TransportStream::Tls(Box::new(NonBlockingTls::new_server(
                    stream, tls,
                )?)))
            }
            Self::Ws {
                listener,
                path,
                required_headers,
                ..
            } => {
                let (stream, _) = listener.accept()?;
                configure_tcp_stream(&stream)?;
                Ok(TransportStream::Ws(Box::new(NonBlockingWs::new_server(
                    WsCarrier::Tcp(stream),
                    path.clone(),
                    required_headers.clone(),
                ))))
            }
            Self::Wss {
                listener,
                tls,
                path,
                required_headers,
                ..
            } => {
                let (stream, _) = listener.accept()?;
                configure_tcp_stream(&stream)?;
                let tls_stream = NonBlockingTls::new_server(stream, tls)?;
                Ok(TransportStream::Ws(Box::new(NonBlockingWs::new_server(
                    WsCarrier::Tls(Box::new(tls_stream)),
                    path.clone(),
                    required_headers.clone(),
                ))))
            }
        }
    }

    /// Unlink any bound Unix socket file at most once; no-op for TCP/TLS listeners.
    pub(crate) fn cleanup(&mut self) {
        if let Self::Unix { path, .. } = self
            && let Some(p) = path.take()
        {
            drop(std::fs::remove_file(p));
        }
    }
}

/// Outcome of initiating a non-blocking stream `connect(2)`.
pub(crate) enum NonBlockingConnect {
    /// Connection completed synchronously.
    Connected(TransportStream),
    /// Kernel accepted `connect(2)` asynchronously (`EINPROGRESS`); await reactor writability.
    InProgress(TransportStream),
    /// Listener accept queue is saturated (`EAGAIN`); retry later without blocking the reactor.
    BacklogFull,
}

/// Parse a unified endpoint URI (`ws://`, `wss://`, `tcp://`, `tls://`, `unix://`, or bare path).
pub(crate) fn parse_endpoint(raw: &str) -> io::Result<Endpoint> {
    if raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "endpoint must be non-empty without NUL bytes",
        ));
    }
    if let Some(rest) = raw.strip_prefix("ws://") {
        let (host, port, path_and_query) = parse_ws_authority_and_path(rest, 80)?;
        return Ok(Endpoint::Ws {
            host,
            port,
            path_and_query,
            tls: false,
        });
    }
    if let Some(rest) = raw.strip_prefix("wss://") {
        let (host, port, path_and_query) = parse_ws_authority_and_path(rest, 443)?;
        return Ok(Endpoint::Ws {
            host,
            port,
            path_and_query,
            tls: true,
        });
    }
    if let Some(rest) = raw.strip_prefix("tcp://") {
        let (host, port) = parse_host_port(rest)?;
        return Ok(Endpoint::Tcp { host, port });
    }
    if let Some(rest) = raw.strip_prefix("tls://") {
        let (host, port) = parse_host_port(rest)?;
        return Ok(Endpoint::Tls { host, port });
    }
    if let Some(rest) = raw.strip_prefix("unix://") {
        if rest.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unix:// endpoint path must be non-empty",
            ));
        }
        return Ok(Endpoint::Unix(rest.to_owned()));
    }
    if raw.contains("://") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported transport scheme in endpoint: {raw}"),
        ));
    }
    Ok(Endpoint::Unix(raw.to_owned()))
}

fn parse_ws_authority_and_path(rest: &str, default_port: u16) -> io::Result<(String, u16, String)> {
    if rest.is_empty() || rest.contains('#') || rest.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid ws/wss endpoint: {rest}"),
        ));
    }
    let split_idx = rest.find(['/', '?']);
    let (authority, tail) = match split_idx {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let path_and_query = if tail.is_empty() {
        "/".to_owned()
    } else if tail.starts_with('?') {
        format!("/{tail}")
    } else {
        tail.to_owned()
    };
    let (host, port) = parse_host_opt_port(authority, default_port)?;
    Ok((host, port, path_and_query))
}

fn parse_host_opt_port(authority: &str, default_port: u16) -> io::Result<(String, u16)> {
    if authority.is_empty() || authority.contains('@') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid ws/wss authority: {authority}"),
        ));
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((addr, tail)) = rest.split_once(']') else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unclosed IPv6 bracket in {authority}"),
            ));
        };
        if addr.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing host in {authority}"),
            ));
        }
        if tail.is_empty() {
            return Ok((addr.to_owned(), default_port));
        }
        let Some(port_str) = tail.strip_prefix(':') else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected :port after IPv6 host in {authority}"),
            ));
        };
        let port: u16 = port_str.parse().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid port in {authority}"),
            )
        })?;
        return Ok((addr.to_owned(), port));
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if h.contains(':') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("IPv6 host must be bracketed in {authority}"),
            ));
        }
        if h.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing host in {authority}"),
            ));
        }
        let port: u16 = p.parse().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid port in {authority}"),
            )
        })?;
        return Ok((h.to_owned(), port));
    }
    Ok((authority.to_owned(), default_port))
}

fn parse_host_port(authority: &str) -> io::Result<(String, u16)> {
    if authority.is_empty() || authority.contains('/') || authority.contains('?') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid tcp/tls authority: {authority}"),
        ));
    }
    let (host, port_str) = if let Some(rest) = authority.strip_prefix('[') {
        let (addr, tail) = rest.split_once("]:").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected [ipv6]:port in {authority}"),
            )
        })?;
        (addr, tail)
    } else {
        let (h, p) = authority.rsplit_once(':').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing :port in {authority}"),
            )
        })?;
        if h.contains(':') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("IPv6 host must be bracketed in {authority}"),
            ));
        }
        (h, p)
    };
    if host.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("missing host in {authority}"),
        ));
    }
    let port: u16 = port_str.parse().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid port in {authority}"),
        )
    })?;
    Ok((host.to_owned(), port))
}

/// Resolve an outbound connect endpoint on the caller thread (`port` must be `1..=65535`).
pub(crate) fn resolve_endpoint(raw: &str) -> io::Result<ResolvedEndpoint> {
    resolve_with_port_policy(raw, false)
}

/// Resolve a listener bind endpoint on the caller thread (`port == 0` allowed for ephemeral bind).
pub(crate) fn resolve_bind_endpoint(raw: &str) -> io::Result<ResolvedEndpoint> {
    resolve_with_port_policy(raw, true)
}

fn resolve_with_port_policy(raw: &str, allow_ephemeral: bool) -> io::Result<ResolvedEndpoint> {
    match parse_endpoint(raw)? {
        Endpoint::Unix(path) => Ok(ResolvedEndpoint::Unix(path)),
        Endpoint::Tcp { host, port } => {
            if !allow_ephemeral && port == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "connect port must be 1..=65535",
                ));
            }
            let addrs = resolve_tcp_addrs(&host, port)?;
            Ok(ResolvedEndpoint::Tcp {
                host,
                addrs,
                tls: false,
            })
        }
        Endpoint::Tls { host, port } => {
            if !allow_ephemeral && port == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "connect port must be 1..=65535",
                ));
            }
            let addrs = resolve_tcp_addrs(&host, port)?;
            Ok(ResolvedEndpoint::Tcp {
                host,
                addrs,
                tls: true,
            })
        }
        Endpoint::Ws {
            host,
            port,
            path_and_query,
            tls,
        } => {
            if !allow_ephemeral && port == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "connect port must be 1..=65535",
                ));
            }
            let addrs = resolve_tcp_addrs(&host, port)?;
            Ok(ResolvedEndpoint::Ws {
                host,
                port,
                path_and_query,
                addrs,
                tls,
            })
        }
    }
}

fn resolve_tcp_addrs(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs()?.collect();
    if addrs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::AddrNotAvailable,
            format!("could not resolve host: {host}:{port}"),
        ));
    }
    Ok(addrs)
}

fn bind_tcp_listener(addrs: &[SocketAddr]) -> io::Result<TcpListener> {
    let mut last_err = None;
    for &addr in addrs {
        match TcpListener::bind(addr) {
            Ok(listener) => {
                set_nonblocking(listener.as_raw_fd())?;
                return Ok(listener);
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::AddrNotAvailable, "unable to bind tcp socket")
    }))
}

/// Apply non-blocking mode, `TCP_NODELAY`, `SO_KEEPALIVE`, and socket buffer tuning.
pub(crate) fn configure_tcp_stream(stream: &TcpStream) -> io::Result<()> {
    let fd = stream.as_raw_fd();
    set_nonblocking(fd)?;
    drop(stream.set_nodelay(true));
    enable_tcp_keepalive(fd);
    tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
    Ok(())
}

fn enable_tcp_keepalive(fd: RawFd) {
    let enable: libc::c_int = 1;
    let Ok(opt_len) = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>()) else {
        return;
    };
    // SAFETY: `enable` lives across the `setsockopt` call with exact `opt_len`.
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            std::ptr::from_ref(&enable).cast(),
            opt_len,
        );
    }
}

/// Check whether `path` currently exists and is a Unix domain socket (without following symlinks).
pub(crate) fn is_unix_socket(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_socket())
}

fn build_sockaddr_un(path: &str) -> io::Result<(libc::sockaddr_un, libc::socklen_t)> {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid unix socket path",
        ));
    }
    // SAFETY: `sockaddr_un` is a plain C struct where all-zero bytes are valid.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.len() >= addr.sun_path.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unix socket path exceeds sun_path limit",
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    }
    for (dst, &src) in addr.sun_path.iter_mut().zip(bytes.iter()) {
        #[allow(clippy::cast_possible_wrap)]
        {
            *dst = src as libc::c_char;
        }
    }
    let path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
    let total_len = path_offset + bytes.len() + 1;
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "ios"
    ))]
    {
        addr.sun_len = u8::try_from(total_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "sockaddr_un len overflow"))?;
    }
    let socklen = libc::socklen_t::try_from(total_len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "sockaddr_un len overflow"))?;
    Ok((addr, socklen))
}

/// Initiate a non-blocking `AF_UNIX` stream `connect(2)` without stalling the reactor thread.
pub(crate) fn start_nonblocking_connect(path: &str) -> io::Result<NonBlockingConnect> {
    let (addr, socklen) = build_sockaddr_un(path)?;
    // SAFETY: creating a new Unix stream socket has no preconditions.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a newly created valid socket descriptor owned exclusively here.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    set_nonblocking(stream.as_raw_fd())?;
    tune_socket_buffers(stream.as_raw_fd(), DEFAULT_UDS_BUF_BYTES);

    // SAFETY: `addr` is a properly initialized `sockaddr_un` of length `socklen`.
    let rc = unsafe {
        libc::connect(
            stream.as_raw_fd(),
            std::ptr::from_ref(&addr).cast::<libc::sockaddr>(),
            socklen,
        )
    };
    if rc == 0 {
        return Ok(NonBlockingConnect::Connected(TransportStream::Unix(stream)));
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EINPROGRESS) => Ok(NonBlockingConnect::InProgress(TransportStream::Unix(
            stream,
        ))),
        Some(libc::EAGAIN) => Ok(NonBlockingConnect::BacklogFull),
        _ => Err(err),
    }
}

/// Initiate a non-blocking `AF_INET` / `AF_INET6` TCP `connect(2)`.
pub(crate) fn start_nonblocking_tcp_connect(addr: SocketAddr) -> io::Result<NonBlockingConnect> {
    let domain = match addr {
        SocketAddr::V4(_) => libc::AF_INET,
        SocketAddr::V6(_) => libc::AF_INET6,
    };
    // SAFETY: creating a new TCP stream socket has no preconditions.
    let fd = unsafe { libc::socket(domain, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a newly created valid TCP socket descriptor owned exclusively here.
    let stream = unsafe { TcpStream::from_raw_fd(fd) };
    configure_tcp_stream(&stream)?;

    let rc = match addr {
        SocketAddr::V4(v4) => {
            // SAFETY: `sockaddr_in` is a POD C struct valid when zeroed.
            let mut raw: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            #[allow(clippy::cast_possible_truncation)]
            {
                raw.sin_family = libc::AF_INET as libc::sa_family_t;
            }
            raw.sin_port = v4.port().to_be();
            raw.sin_addr = libc::in_addr {
                s_addr: u32::from_ne_bytes(v4.ip().octets()),
            };
            let len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in>())
                .map_err(|_| io::Error::other("sockaddr_in len overflow"))?;
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd",
                target_os = "ios"
            ))]
            {
                raw.sin_len = u8::try_from(len)
                    .map_err(|_| io::Error::other("sockaddr_in sin_len overflow"))?;
            }
            // SAFETY: `raw` is a properly initialized `sockaddr_in` of size `len`.
            unsafe {
                libc::connect(
                    stream.as_raw_fd(),
                    std::ptr::from_ref(&raw).cast::<libc::sockaddr>(),
                    len,
                )
            }
        }
        SocketAddr::V6(v6) => {
            // SAFETY: `sockaddr_in6` is a POD C struct valid when zeroed.
            let mut raw: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
            #[allow(clippy::cast_possible_truncation)]
            {
                raw.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            }
            raw.sin6_port = v6.port().to_be();
            raw.sin6_flowinfo = v6.flowinfo();
            raw.sin6_addr = libc::in6_addr {
                s6_addr: v6.ip().octets(),
            };
            raw.sin6_scope_id = v6.scope_id();
            let len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in6>())
                .map_err(|_| io::Error::other("sockaddr_in6 len overflow"))?;
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd",
                target_os = "ios"
            ))]
            {
                raw.sin6_len = u8::try_from(len)
                    .map_err(|_| io::Error::other("sockaddr_in6 sin6_len overflow"))?;
            }
            // SAFETY: `raw` is a properly initialized `sockaddr_in6` of size `len`.
            unsafe {
                libc::connect(
                    stream.as_raw_fd(),
                    std::ptr::from_ref(&raw).cast::<libc::sockaddr>(),
                    len,
                )
            }
        }
    };
    if rc == 0 {
        return Ok(NonBlockingConnect::Connected(TransportStream::Tcp(stream)));
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EINPROGRESS) => Ok(NonBlockingConnect::InProgress(TransportStream::Tcp(stream))),
        Some(libc::EAGAIN) => Ok(NonBlockingConnect::BacklogFull),
        _ => Err(err),
    }
}

/// Query and clear `SO_ERROR` on a socket finishing a non-blocking `connect(2)`.
pub(crate) fn take_socket_error(fd: RawFd) -> io::Result<()> {
    let mut so_err: libc::c_int = 0;
    let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>())
        .map_err(|_| io::Error::other("socklen overflow"))?;
    // SAFETY: `so_err` and `len` are valid writable stack locals for `getsockopt`.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            std::ptr::from_mut(&mut so_err).cast(),
            &raw mut len,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    if so_err == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(so_err))
    }
}

/// Ensure `path` is safe to bind as a Unix domain socket listener.
///
/// Refuses existing non-socket paths (`AlreadyExists`) and live listeners (`AddrInUse`);
/// unlinks `path` only when it is verified to be a stale socket (`ConnectionRefused`).
pub(crate) fn prepare_bind_path(path: &Path) -> io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if !meta.file_type().is_socket() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing to remove non-socket path: {}", path.display()),
        ));
    }
    let path_str = path.to_string_lossy();
    match start_nonblocking_connect(&path_str) {
        Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => std::fs::remove_file(path),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            format!("socket path is already served: {}", path.display()),
        )),
        Err(err) => Err(err),
    }
}
