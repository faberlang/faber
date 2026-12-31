//! Non-blocking TLS 1.3 / mTLS configuration, PEM loading, SHA-256 certificate
//! pinning, and sans-I/O stream adapter shared by `faber:channel` and `faber:mesh`.

use crate::error::LeafError;
use crate::sha256::Sha256;
use crate::value::Arg;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{
    ClientConfig, ClientConnection, Connection, RootCertStore, ServerConfig, ServerConnection,
};
use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::unix::io::{AsRawFd, RawFd};
use std::sync::Arc;

/// Maximum consecutive zero-plaintext TLS records tolerated during one read pass
/// before terminating the connection (guards against `KeyUpdate` record floods).
const MAX_IDLE_TLS_RECORDS: u32 = 64;

/// Parsed TLS / mTLS credential options supplied by Norma or native callers.
///
/// `cert`, `key`, and `ca` accept either a filesystem path or raw PEM text
/// (auto-detected via a `-----BEGIN ` prefix) so ephemeral in-memory cluster PKI
/// credentials never need to touch disk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TlsOptions {
    pub cert: Option<String>,
    pub key: Option<String>,
    pub ca: Option<String>,
    pub server_name: Option<String>,
    pub pinned_peers: Vec<[u8; 32]>,
}

/// Pre-built TLS 1.3 server credentials + optional SHA-256 leaf peer cert pins.
#[derive(Clone)]
pub(crate) struct TlsServerBundle {
    pub config: Arc<ServerConfig>,
    pub pinned_peers: Arc<HashSet<[u8; 32]>>,
}

/// Pre-built TLS 1.3 client credentials + optional SNI override and SHA-256 peer pins.
#[derive(Clone)]
pub(crate) struct TlsClientBundle {
    pub config: Arc<ClientConfig>,
    pub server_name: Option<String>,
    pub pinned_peers: Arc<HashSet<[u8; 32]>>,
}

fn install_ring() {
    // WHY: installing the process-wide crypto provider is idempotent; an error
    // only means another caller installed one first.
    drop(rustls::crypto::ring::default_provider().install_default());
}

fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    install_ring();
    Arc::new(rustls::crypto::ring::default_provider())
}

fn opt_nonempty_str(
    route: &'static str,
    rows: &[(String, Arg)],
    key: &str,
) -> Result<Option<String>, LeafError> {
    let Some((_, val)) = rows.iter().find(|(k, _)| k == key) else {
        return Ok(None);
    };
    match val {
        Arg::Nil => Ok(None),
        Arg::Str(s) if s.trim().is_empty() => Ok(None),
        Arg::Str(s) => Ok(Some(s.clone())),
        _ => Err(LeafError::invalid_argument(
            route,
            format!("tls.{key} must be string"),
        )),
    }
}

fn parse_sha256_hex(route: &'static str, raw: &str) -> Result<[u8; 32], LeafError> {
    let cleaned: String = raw
        .chars()
        .filter(|ch| !matches!(ch, ':' | ' ' | '\t' | '\r' | '\n'))
        .collect();
    let hex = cleaned
        .strip_prefix("sha256:")
        .or_else(|| cleaned.strip_prefix("SHA256:"))
        .unwrap_or(&cleaned);
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(LeafError::invalid_argument(
            route,
            format!("tls.pinned_peers entry must be 64 hex chars (SHA-256): {raw}"),
        ));
    }
    let mut out = [0u8; 32];
    let (chunks, _) = bytes.as_chunks::<2>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let hi = hex_nibble(chunk[0]).ok_or_else(|| {
            LeafError::invalid_argument(route, format!("invalid hex in tls.pinned_peers: {raw}"))
        })?;
        let lo = hex_nibble(chunk[1]).ok_or_else(|| {
            LeafError::invalid_argument(route, format!("invalid hex in tls.pinned_peers: {raw}"))
        })?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parse an optional TLS configuration map passed as a leaf `Arg`.
pub(crate) fn parse_tls_options(
    route: &'static str,
    arg: Option<&Arg>,
) -> Result<Option<TlsOptions>, LeafError> {
    let Some(arg) = arg else {
        return Ok(None);
    };
    let rows = match arg {
        Arg::Nil => return Ok(None),
        Arg::Map(rows) => rows,
        _ => {
            return Err(LeafError::invalid_argument(
                route,
                "tls config must be a TlsConfig record or nil",
            ));
        }
    };
    let cert = opt_nonempty_str(route, rows, "cert")?;
    let key = opt_nonempty_str(route, rows, "key")?;
    let ca = opt_nonempty_str(route, rows, "ca")?;
    let server_name = opt_nonempty_str(route, rows, "server_name")?;
    let mut pinned_peers = Vec::new();
    if let Some((_, raw_pins)) = rows.iter().find(|(k, _)| k == "pinned_peers") {
        match raw_pins {
            Arg::Nil => {}
            Arg::Strs(items) => {
                for item in items {
                    if !item.trim().is_empty() {
                        pinned_peers.push(parse_sha256_hex(route, item)?);
                    }
                }
            }
            Arg::List(items) => {
                for item in items {
                    match item {
                        Arg::Str(s) if !s.trim().is_empty() => {
                            pinned_peers.push(parse_sha256_hex(route, s)?);
                        }
                        Arg::Str(_) => {}
                        _ => {
                            return Err(LeafError::invalid_argument(
                                route,
                                "tls.pinned_peers entries must be strings",
                            ));
                        }
                    }
                }
            }
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    "tls.pinned_peers must be list<string>",
                ));
            }
        }
    }
    Ok(Some(TlsOptions {
        cert,
        key,
        ca,
        server_name,
        pinned_peers,
    }))
}

fn load_pem_bytes(route: &'static str, source: &str) -> Result<Vec<u8>, LeafError> {
    if source.trim_start().starts_with("-----BEGIN ") {
        Ok(source.as_bytes().to_vec())
    } else {
        std::fs::read(source).map_err(|err| LeafError::from_io(route, source, &err))
    }
}

fn load_cert_chain(
    route: &'static str,
    source: &str,
    label: &str,
) -> Result<Vec<CertificateDer<'static>>, LeafError> {
    let bytes = load_pem_bytes(route, source)?;
    let certs = rustls_pemfile::certs(&mut bytes.as_slice())
        .collect::<Result<Vec<CertificateDer<'static>>, _>>()
        .map_err(|err| LeafError::invalid_argument(route, format!("tls.{label} pem: {err}")))?;
    if certs.is_empty() {
        return Err(LeafError::invalid_argument(
            route,
            format!("tls.{label} contains no certificates"),
        ));
    }
    Ok(certs)
}

fn load_private_key(
    route: &'static str,
    source: &str,
) -> Result<PrivateKeyDer<'static>, LeafError> {
    let bytes = load_pem_bytes(route, source)?;
    rustls_pemfile::private_key(&mut bytes.as_slice())
        .map_err(|err| LeafError::invalid_argument(route, format!("tls.key pem: {err}")))?
        .ok_or_else(|| LeafError::invalid_argument(route, "tls.key contains no private key"))
}

fn load_root_store(route: &'static str, ca_source: &str) -> Result<RootCertStore, LeafError> {
    let certs = load_cert_chain(route, ca_source, "ca")?;
    let mut roots = RootCertStore::empty();
    for cert in certs {
        roots
            .add(cert)
            .map_err(|err| LeafError::invalid_argument(route, format!("tls.ca cert: {err}")))?;
    }
    Ok(roots)
}

/// Build a TLS 1.3 server bundle (`mTLS` is required whenever `opts.ca` is provided).
pub(crate) fn build_server_bundle(
    route: &'static str,
    opts: &TlsOptions,
) -> Result<TlsServerBundle, LeafError> {
    let cert_src = opts.cert.as_deref().ok_or_else(|| {
        LeafError::invalid_argument(route, "tls:// listener requires tls.cert and tls.key")
    })?;
    let key_src = opts.key.as_deref().ok_or_else(|| {
        LeafError::invalid_argument(route, "tls:// listener requires tls.cert and tls.key")
    })?;
    let certs = load_cert_chain(route, cert_src, "cert")?;
    let key = load_private_key(route, key_src)?;
    let provider = ring_provider();
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| LeafError::unavailable(route, format!("tls13 server protocol: {err}")))?;

    let mut config = if let Some(ca_src) = opts.ca.as_deref() {
        let roots = load_root_store(route, ca_src)?;
        let verifier =
            rustls::server::WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|err| {
                    LeafError::invalid_argument(route, format!("tls client verifier: {err}"))
                })?;
        builder
            .with_client_cert_verifier(verifier)
            .with_single_cert(certs, key)
            .map_err(|err| LeafError::invalid_argument(route, format!("tls server cert: {err}")))?
    } else {
        if !opts.pinned_peers.is_empty() {
            return Err(LeafError::invalid_argument(
                route,
                "tls.pinned_peers on a listener requires tls.ca for client authentication (mTLS)",
            ));
        }
        builder
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|err| LeafError::invalid_argument(route, format!("tls server cert: {err}")))?
    };
    // Suppress post-handshake NewSessionTicket records to avoid idle zero-plaintext churn.
    config.send_tls13_tickets = 0;
    let pinned_peers: HashSet<[u8; 32]> = opts.pinned_peers.iter().copied().collect();
    Ok(TlsServerBundle {
        config: Arc::new(config),
        pinned_peers: Arc::new(pinned_peers),
    })
}

/// Build a TLS 1.3 client bundle (presents a client cert for mTLS when `cert` + `key` are set).
pub(crate) fn build_client_bundle(
    route: &'static str,
    opts: Option<&TlsOptions>,
) -> Result<TlsClientBundle, LeafError> {
    let provider = ring_provider();
    let roots = match opts.and_then(|o| o.ca.as_deref()) {
        Some(ca_src) => load_root_store(route, ca_src)?,
        None => crate::tls_roots::client_roots(),
    };
    let builder = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| LeafError::unavailable(route, format!("tls13 client protocol: {err}")))?
        .with_root_certificates(roots);

    let config = match (
        opts.and_then(|o| o.cert.as_deref()),
        opts.and_then(|o| o.key.as_deref()),
    ) {
        (Some(cert_src), Some(key_src)) => {
            let certs = load_cert_chain(route, cert_src, "cert")?;
            let key = load_private_key(route, key_src)?;
            builder.with_client_auth_cert(certs, key).map_err(|err| {
                LeafError::invalid_argument(route, format!("tls client cert: {err}"))
            })?
        }
        (None, None) => builder.with_no_client_auth(),
        _ => {
            return Err(LeafError::invalid_argument(
                route,
                "tls client auth requires both tls.cert and tls.key",
            ));
        }
    };
    let pinned_peers: HashSet<[u8; 32]> = opts
        .map(|o| o.pinned_peers.iter().copied().collect())
        .unwrap_or_default();
    Ok(TlsClientBundle {
        config: Arc::new(config),
        server_name: opts.and_then(|o| o.server_name.clone()),
        pinned_peers: Arc::new(pinned_peers),
    })
}

/// Non-blocking sans-I/O `rustls` TLS 1.3 stream driven directly by `kqueue`/`epoll`.
pub(crate) struct NonBlockingTls {
    tcp: TcpStream,
    conn: Connection,
    pinned_peers: Arc<HashSet<[u8; 32]>>,
    pin_verified: bool,
    peer_eof: bool,
}

impl NonBlockingTls {
    /// Wrap a non-blocking `TcpStream` in a client-side TLS 1.3 connection.
    pub(crate) fn new_client(
        tcp: TcpStream,
        bundle: &TlsClientBundle,
        default_host: &str,
    ) -> io::Result<Self> {
        let sni = bundle.server_name.as_deref().unwrap_or(default_host);
        let server_name = ServerName::try_from(sni.to_owned()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid TLS server name: {sni}"),
            )
        })?;
        let client = ClientConnection::new(Arc::clone(&bundle.config), server_name)
            .map_err(|err| io::Error::other(format!("tls client init: {err}")))?;
        Ok(Self {
            tcp,
            conn: Connection::Client(client),
            pinned_peers: Arc::clone(&bundle.pinned_peers),
            pin_verified: false,
            peer_eof: false,
        })
    }

    /// Wrap an accepted non-blocking `TcpStream` in a server-side TLS 1.3 connection.
    pub(crate) fn new_server(tcp: TcpStream, bundle: &TlsServerBundle) -> io::Result<Self> {
        let server = ServerConnection::new(Arc::clone(&bundle.config))
            .map_err(|err| io::Error::other(format!("tls server init: {err}")))?;
        Ok(Self {
            tcp,
            conn: Connection::Server(server),
            pinned_peers: Arc::clone(&bundle.pinned_peers),
            pin_verified: false,
            peer_eof: false,
        })
    }

    pub(crate) fn as_raw_fd(&self) -> RawFd {
        self.tcp.as_raw_fd()
    }

    pub(crate) fn is_ready(&self) -> bool {
        !self.conn.is_handshaking() && self.pin_verified
    }

    pub(crate) fn wants_write(&self) -> bool {
        self.conn.wants_write()
    }

    /// Determine whether the reactor should arm `EVFILT_WRITE` / `EPOLLOUT`.
    ///
    /// While handshaking, only arm write readiness when `rustls` actually has outbound
    /// ciphertext queued — never for buffered application bytes waiting on a peer handshake
    /// flight — so the reactor never busy-spins on an idle writable socket.
    pub(crate) fn should_arm_write(&self, has_app_bytes: bool) -> bool {
        if self.is_ready() {
            has_app_bytes || self.conn.wants_write()
        } else {
            self.conn.wants_write()
        }
    }

    fn check_peer_pin(&mut self) -> io::Result<()> {
        if self.conn.is_handshaking() || self.pin_verified {
            return Ok(());
        }
        if !self.pinned_peers.is_empty() {
            let leaf = self
                .conn
                .peer_certificates()
                .and_then(|certs| certs.first())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "tls peer presented no certificate",
                    )
                })?;
            let mut hasher = Sha256::new();
            hasher.update(leaf.as_ref());
            let digest = hasher.finalize();
            if !self.pinned_peers.contains(&digest) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "tls peer certificate pin mismatch",
                ));
            }
        }
        self.pin_verified = true;
        Ok(())
    }

    /// Flush as much queued TLS ciphertext to the non-blocking socket as the kernel accepts.
    pub(crate) fn drive_write(&mut self) -> io::Result<()> {
        while self.conn.wants_write() {
            match self.conn.write_tls(&mut self.tcp) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "tls socket closed during write",
                    ));
                }
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Advance a non-blocking TLS handshake; returns `Ok(true)` once handshaking is done,
    /// peer certificate pinning has passed, and the final handshake flight is flushed.
    pub(crate) fn step_handshake(&mut self) -> io::Result<bool> {
        self.drive_write()?;
        let mut idle_records = 0u32;
        while self.conn.is_handshaking() {
            match self.conn.read_tls(&mut self.tcp) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "peer closed during tls handshake",
                    ));
                }
                Ok(_) => {
                    if let Err(err) = self.conn.process_new_packets() {
                        drop(self.drive_write());
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("tls handshake: {err}"),
                        ));
                    }
                    self.drive_write()?;
                    idle_records = idle_records.saturating_add(1);
                    if idle_records > MAX_IDLE_TLS_RECORDS {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "tls handshake exceeded record budget",
                        ));
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        self.drive_write()?;
        if self.conn.is_handshaking() {
            return Ok(false);
        }
        self.check_peer_pin()?;
        Ok(!self.conn.wants_write())
    }
}

impl Read for NonBlockingTls {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let mut empty_records = 0u32;
        loop {
            if self.is_ready() {
                match self.conn.reader().read(dst) {
                    Ok(n) => return Ok(n),
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                    Err(err) => return Err(err),
                }
            }
            if self.peer_eof {
                if self.conn.is_handshaking() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "peer closed during tls handshake",
                    ));
                }
                return Ok(0);
            }
            self.drive_write()?;
            match self.conn.read_tls(&mut self.tcp) {
                Ok(0) => {
                    self.peer_eof = true;
                    if let Err(err) = self.conn.process_new_packets() {
                        drop(self.drive_write());
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("tls read: {err}"),
                        ));
                    }
                    if self.conn.is_handshaking() {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "peer closed during tls handshake",
                        ));
                    }
                    self.check_peer_pin()?;
                }
                Ok(_) => {
                    let state = match self.conn.process_new_packets() {
                        Ok(s) => s,
                        Err(err) => {
                            drop(self.drive_write());
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("tls read: {err}"),
                            ));
                        }
                    };
                    self.drive_write()?;
                    self.check_peer_pin()?;
                    if state.plaintext_bytes_to_read() == 0 {
                        empty_records = empty_records.saturating_add(1);
                        if empty_records > MAX_IDLE_TLS_RECORDS {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "too many zero-plaintext tls records",
                            ));
                        }
                    } else {
                        empty_records = 0;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return Err(io::Error::from(io::ErrorKind::WouldBlock));
                }
                Err(err) => return Err(err),
            }
        }
    }
}

impl Write for NonBlockingTls {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        self.drive_write()?;
        if !self.is_ready() {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        if src.is_empty() {
            return Ok(0);
        }
        // Keep backpressure in the caller's priority queues rather than buffering
        // unbounded ciphertext inside `rustls` while the kernel send buffer is full.
        if self.conn.wants_write() {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let n = self.conn.writer().write(src)?;
        self.drive_write()?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.drive_write()
    }
}
