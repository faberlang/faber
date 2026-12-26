//! One TCP/TLS transport for local, remote and direct worker-peer channels.

use crate::protocol::{
    Admission, ChannelRole, Digest, Envelope, Identity, JobId, Limits, Message, PROTOCOL_VERSION,
    ProtocolError, SessionId,
};
use rustls::{
    ClientConnection, ServerConnection, StreamOwned,
    pki_types::{CertificateDer, PrivateKeyDer, ServerName},
};
use std::{
    collections::BTreeSet,
    fmt,
    io::{self, Read, Write},
    net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::Arc,
    time::{Duration, Instant},
};

const MAGIC: [u8; 4] = *b"FKCP";
const HEADER_BYTES: usize = 10;
/// Maximum consecutive zero-plaintext TLS 1.3 records (e.g., `KeyUpdate`) tolerated while idle
/// before latching `self.timeout` to prevent a control-record spin denial of service.
const MAX_IDLE_ZERO_PLAINTEXT_RECORDS: u64 = 8;

#[derive(Clone)]
pub struct Credentials {
    pub certificate_chain: Vec<Vec<u8>>,
    /// PKCS#8, PKCS#1 or SEC1 DER. Never transmitted in plaintext or logged.
    pub private_key_der: Vec<u8>,
    pub trust_roots: Vec<Vec<u8>>,
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("certificate_chain_len", &self.certificate_chain.len())
            .field("private_key_der", &"<redacted>")
            .field("trust_roots_len", &self.trust_roots.len())
            .finish()
    }
}

#[derive(Clone)]
pub struct TlsClientConfig {
    config: Arc<rustls::ClientConfig>,
    peers: BTreeSet<Digest>,
}
#[derive(Clone)]
pub struct TlsServerConfig {
    config: Arc<rustls::ServerConfig>,
    peers: BTreeSet<Digest>,
}

fn roots(credentials: &Credentials) -> Result<rustls::RootCertStore, TransportError> {
    let mut roots = rustls::RootCertStore::empty();
    if credentials.trust_roots.is_empty() {
        return Err(ProtocolError::Identity.into());
    }
    for cert in &credentials.trust_roots {
        roots
            .add(CertificateDer::from(cert.clone()))
            .map_err(|_| TransportError::Tls)?;
    }
    Ok(roots)
}

fn key_pair(
    credentials: Credentials,
) -> Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>), TransportError> {
    if credentials.certificate_chain.is_empty() {
        return Err(ProtocolError::Identity.into());
    }
    let key =
        PrivateKeyDer::try_from(credentials.private_key_der).map_err(|_| TransportError::Tls)?;
    Ok((
        credentials
            .certificate_chain
            .into_iter()
            .map(CertificateDer::from)
            .collect(),
        key,
    ))
}

impl TlsClientConfig {
    /// # Errors
    /// Rejects empty peer/root sets, invalid DER certificates/keys or incompatible credentials.
    pub fn new(
        credentials: Credentials,
        peers: impl IntoIterator<Item = Digest>,
    ) -> Result<Self, TransportError> {
        let peers: BTreeSet<_> = peers.into_iter().collect();
        if peers.is_empty() {
            return Err(ProtocolError::Identity.into());
        }
        let roots = roots(&credentials)?;
        let (certs, key) = key_pair(credentials)?;
        let config = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|_| TransportError::Tls)?
        .with_root_certificates(roots)
        .with_client_auth_cert(certs, key)
        .map_err(|_| TransportError::Tls)?;
        Ok(Self {
            config: Arc::new(config),
            peers,
        })
    }
}

impl TlsServerConfig {
    /// # Errors
    /// Rejects empty peer/root sets, invalid DER certificates/keys or incompatible credentials.
    pub fn new(
        credentials: Credentials,
        peers: impl IntoIterator<Item = Digest>,
    ) -> Result<Self, TransportError> {
        let peers: BTreeSet<_> = peers.into_iter().collect();
        if peers.is_empty() {
            return Err(ProtocolError::Identity.into());
        }
        let roots = roots(&credentials)?;
        let verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
            Arc::new(roots),
            Arc::new(rustls::crypto::ring::default_provider()),
        )
        .build()
        .map_err(|_| TransportError::Tls)?;
        let (certs, key) = key_pair(credentials)?;
        let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|_| TransportError::Tls)?
        .with_client_cert_verifier(verifier)
        .with_single_cert(certs, key)
        .map_err(|_| TransportError::Tls)?;
        // Ephemeral per-job mTLS does not use TLS 1.3 session resumption; suppressing
        // post-handshake `NewSessionTicket` records avoids unnecessary zero-plaintext traffic.
        config.send_tls13_tickets = 0;
        Ok(Self {
            config: Arc::new(config),
            peers,
        })
    }
}

/// Explicit per-job identity binding, required in addition to TLS trust and certificate pinning.
#[derive(Clone, Debug)]
pub struct PeerAuthorization {
    pub job: JobId,
    pub session: SessionId,
    pub identity: Identity,
    pub certificate: Digest,
    pub capabilities: Admission,
}

/// The wrapper refreshes the *remaining total deadline* before every socket syscall and
/// stops reads at each TLS record boundary (5-byte header + record length) so a previous
/// frame never reads ahead into the beginning of a subsequent stalled TLS record.
struct DeadlineSocket {
    socket: TcpStream,
    deadline: Instant,
    records_read: u64,
    record_header: [u8; 5],
    header_filled: usize,
    record_remaining: usize,
}
impl DeadlineSocket {
    fn new(socket: TcpStream, deadline: Instant) -> Self {
        Self {
            socket,
            deadline,
            records_read: 0,
            record_header: [0; 5],
            header_filled: 0,
            record_remaining: 0,
        }
    }
    fn in_partial_record(&self) -> bool {
        self.header_filled > 0 || self.record_remaining > 0
    }
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "cluster operation deadline"))
    }
}
impl Read for DeadlineSocket {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        self.socket.set_read_timeout(Some(self.remaining()?))?;
        let cap = if self.record_remaining > 0 {
            self.record_remaining.min(bytes.len())
        } else {
            (5 - self.header_filled).min(bytes.len())
        };
        let count = self.socket.read(&mut bytes[..cap])?;
        if count > 0 {
            if self.record_remaining > 0 {
                self.record_remaining -= count;
                if self.record_remaining == 0 {
                    self.records_read = self.records_read.saturating_add(1);
                }
            } else {
                self.record_header[self.header_filled..self.header_filled + count]
                    .copy_from_slice(&bytes[..count]);
                self.header_filled += count;
                if self.header_filled == 5 {
                    self.record_remaining = usize::from(u16::from_be_bytes([
                        self.record_header[3],
                        self.record_header[4],
                    ]));
                    self.header_filled = 0;
                    if self.record_remaining == 0 {
                        self.records_read = self.records_read.saturating_add(1);
                    }
                }
            }
        }
        Ok(count)
    }
}
impl Write for DeadlineSocket {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.socket.set_write_timeout(Some(self.remaining()?))?;
        self.socket.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.remaining()?;
        self.socket.flush()
    }
}

fn drain_close_notify<Data>(conn: &mut rustls::ConnectionCommon<Data>, sock: &mut DeadlineSocket) {
    conn.send_close_notify();
    while conn.wants_write() {
        match conn.write_tls(sock) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    drop(sock.flush());
}

enum TlsStream {
    Client(StreamOwned<ClientConnection, DeadlineSocket>),
    Server(StreamOwned<ServerConnection, DeadlineSocket>),
}
impl TlsStream {
    fn socket(&mut self) -> &mut DeadlineSocket {
        match self {
            Self::Client(s) => &mut s.sock,
            Self::Server(s) => &mut s.sock,
        }
    }
    fn certificates(&self) -> Option<&[CertificateDer<'static>]> {
        match self {
            Self::Client(s) => s.conn.peer_certificates(),
            Self::Server(s) => s.conn.peer_certificates(),
        }
    }
    fn handshake(&mut self) -> io::Result<()> {
        match self {
            Self::Client(s) => {
                while s.conn.is_handshaking() {
                    s.conn.complete_io(&mut s.sock)?;
                }
            }
            Self::Server(s) => {
                while s.conn.is_handshaking() {
                    s.conn.complete_io(&mut s.sock)?;
                }
            }
        }
        Ok(())
    }
    fn send_close_notify(&mut self) {
        if let Ok(deadline) = make_deadline(Duration::from_secs(1)) {
            self.socket().deadline = deadline;
        }
        match self {
            Self::Client(s) => drain_close_notify(&mut s.conn, &mut s.sock),
            Self::Server(s) => drain_close_notify(&mut s.conn, &mut s.sock),
        }
    }
}
impl Read for TlsStream {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Client(s) => s.read(bytes),
            Self::Server(s) => s.read(bytes),
        }
    }
}
impl Write for TlsStream {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Self::Client(s) => s.write(bytes),
            Self::Server(s) => s.write(bytes),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Client(s) => s.flush(),
            Self::Server(s) => s.flush(),
        }
    }
}

/// A channel becomes unusable after *any* framing, identity, TLS or I/O failure.
/// The owner must abort the session; reconnecting never implies launch retry safety.
pub struct Channel {
    stream: TlsStream,
    peer: Digest,
    limits: Limits,
    timeout: Duration,
    authorization: Option<PeerAuthorization>,
    phase: Phase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    New,
    Requested,
    Received,
    Admitted,
    Closed,
}

impl Channel {
    /// # Errors
    /// Rejects invalid limits, connection/TLS/deadline failure, hostname mismatch or an unpinned peer.
    pub fn connect(
        endpoint: SocketAddr,
        server_name: &str,
        config: &TlsClientConfig,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        limits.validate()?;
        let deadline = make_deadline(timeout)?;
        let socket = TcpStream::connect_timeout(&endpoint, timeout)?;
        socket.set_nodelay(true)?;
        enable_tcp_keepalive(&socket)?;
        let name = parse_server_name(server_name)?;
        let conn =
            ClientConnection::new(config.config.clone(), name).map_err(|_| TransportError::Tls)?;
        Self::finish(
            TlsStream::Client(StreamOwned::new(
                conn,
                DeadlineSocket::new(socket, deadline),
            )),
            &config.peers,
            limits,
            timeout,
        )
    }

    /// # Errors
    /// Rejects invalid limits, connection/TLS/deadline failure or an unauthenticated/unpinned peer.
    pub fn accept(
        socket: TcpStream,
        config: &TlsServerConfig,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        limits.validate()?;
        socket.set_nodelay(true)?;
        enable_tcp_keepalive(&socket)?;
        let conn = ServerConnection::new(config.config.clone()).map_err(|_| TransportError::Tls)?;
        let deadline = make_deadline(timeout)?;
        Self::finish(
            TlsStream::Server(StreamOwned::new(
                conn,
                DeadlineSocket::new(socket, deadline),
            )),
            &config.peers,
            limits,
            timeout,
        )
    }

    fn finish(
        mut stream: TlsStream,
        peers: &BTreeSet<Digest>,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        stream.handshake()?;
        let certificate = stream
            .certificates()
            .and_then(|certs| certs.first())
            .ok_or(ProtocolError::Identity)?;
        let peer = Digest::of(certificate.as_ref());
        if !peers.contains(&peer) {
            return Err(ProtocolError::Identity.into());
        }
        Ok(Self {
            stream,
            peer,
            limits,
            timeout,
            authorization: None,
            phase: Phase::New,
        })
    }

    pub fn peer_certificate(&self) -> Digest {
        self.peer
    }

    /// Set the total time allowed for each subsequent frame operation.
    /// Listener polling and TLS admission can use a shorter bound independently.
    /// # Errors
    /// Rejects zero/unrepresentable timeouts or a closed channel.
    pub fn set_timeout(&mut self, timeout: Duration) -> Result<(), TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        make_deadline(timeout)?;
        self.timeout = timeout;
        Ok(())
    }

    /// # Errors
    /// Rejects a second binding, a certificate mismatch, invalid limits or a closed channel.
    pub fn authorize(&mut self, authorization: PeerAuthorization) -> Result<(), TransportError> {
        if self.phase == Phase::Closed
            || self.authorization.is_some()
            || authorization.certificate != self.peer
        {
            self.abort();
            return Err(ProtocolError::Identity.into());
        }
        if let Err(error) = authorization.capabilities.limits.validate() {
            self.abort();
            return Err(error.into());
        }
        self.authorization = Some(authorization);
        Ok(())
    }

    /// # Errors
    /// Rejects wrong sessions, pre-admission work, oversized/malformed messages or I/O failure.
    pub fn send(&mut self, envelope: &Envelope) -> Result<(), TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        let result = (|| -> Result<(), TransportError> {
            let deadline = make_deadline(self.timeout)?;
            self.send_inner(envelope, true, deadline)
        })();
        if result.is_err() {
            self.abort();
        }
        result
    }

    /// Write a pipeline of multiple frames in order and flush the TLS stream once.
    ///
    /// # Errors
    /// Rejects wrong sessions, pre-admission work, oversized/malformed messages or I/O failure.
    /// Any error aborts the channel.
    pub fn send_batch(&mut self, envelopes: &[Envelope]) -> Result<(), TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        if envelopes.is_empty() {
            return Ok(());
        }
        let result = (|| -> Result<(), TransportError> {
            let deadline = make_deadline(self.timeout)?;
            for (index, envelope) in envelopes.iter().enumerate() {
                let is_last = index + 1 == envelopes.len();
                self.send_inner(envelope, is_last, deadline)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.abort();
        }
        result
    }

    fn send_inner(
        &mut self,
        envelope: &Envelope,
        flush: bool,
        deadline: Instant,
    ) -> Result<(), TransportError> {
        self.begin(envelope, deadline)?;
        match &envelope.message {
            Message::Admit(_) if self.phase == Phase::New => {}
            Message::Admitted(_) if self.phase == Phase::Received => {}
            Message::Admit(_) | Message::Admitted(_) => return Err(ProtocolError::Duplicate.into()),
            Message::Cancel | Message::Close => {}
            _ if self.phase == Phase::Admitted => {}
            _ => return Err(ProtocolError::NotAdmitted.into()),
        }
        envelope.validate(&self.limits)?;
        // Size first: do not allocate an attacker/caller-sized control buffer.
        let size = postcard::experimental::serialized_size(envelope)
            .map_err(|_| ProtocolError::Malformed)?;
        if size == 0 || size > self.limits.max_frame_bytes as usize {
            return Err(ProtocolError::Budget.into());
        }
        let payload = postcard::to_allocvec(envelope).map_err(|_| ProtocolError::Malformed)?;
        let mut header = [0_u8; HEADER_BYTES];
        header[..4].copy_from_slice(&MAGIC);
        header[4..6].copy_from_slice(&PROTOCOL_VERSION.to_be_bytes());
        header[6..10].copy_from_slice(
            &u32::try_from(payload.len())
                .map_err(|_| ProtocolError::Budget)?
                .to_be_bytes(),
        );
        self.stream.write_all(&header)?;
        self.stream.write_all(&payload)?;
        if flush {
            self.stream.flush()?;
        }
        match &envelope.message {
            Message::Admit(admission) => {
                self.narrow_limits(&admission.limits);
                self.phase = Phase::Requested;
            }
            Message::Admitted(admission) => {
                self.narrow_limits(&admission.limits);
                self.phase = Phase::Admitted;
            }
            _ => {}
        }
        Ok(())
    }

    /// # Errors
    /// Rejects malformed/oversized frames, identity/admission/session mismatch or I/O/deadline failure.
    pub fn receive(&mut self) -> Result<Envelope, TransportError> {
        let result = self.receive_inner();
        if result.is_err() {
            self.abort();
        }
        result
    }

    /// Wait for the next frame on an idle admitted channel without treating idle time between
    /// commands as a transport deadline error.
    ///
    /// Polls every `poll` interval for `should_stop()`, returning `Ok(None)` when stopped or
    /// when the peer cleanly closes the TLS stream with `close_notify` between frames. Once the
    /// first byte of a frame arrives, the remainder of the frame is bounded by `self.timeout`.
    ///
    /// # Errors
    /// Rejects closed/unadmitted channels, malformed/oversized frames, session/role violations,
    /// mid-frame deadline expiry, or I/O failures. Any error aborts the channel.
    pub fn receive_idle(
        &mut self,
        poll: Duration,
        should_stop: impl Fn() -> bool,
    ) -> Result<Option<Envelope>, TransportError> {
        let result = self.receive_idle_inner(poll, should_stop);
        if result.is_err() {
            self.abort();
        }
        result
    }

    fn receive_inner(&mut self) -> Result<Envelope, TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        if self.authorization.is_none() {
            return Err(ProtocolError::NotAdmitted.into());
        }
        self.stream.socket().deadline = make_deadline(self.timeout)?;
        let mut header = [0_u8; HEADER_BYTES];
        self.stream.read_exact(&mut header)?;
        self.finish_receive(header)
    }

    fn receive_idle_inner(
        &mut self,
        poll: Duration,
        should_stop: impl Fn() -> bool,
    ) -> Result<Option<Envelope>, TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        if self.authorization.is_none() {
            return Err(ProtocolError::NotAdmitted.into());
        }
        let start_records = self.stream.socket().records_read;
        let mut frame_deadline: Option<Instant> = if self.stream.socket().in_partial_record() {
            Some(make_deadline(self.timeout)?)
        } else {
            None
        };
        let mut header = [0_u8; HEADER_BYTES];
        loop {
            if should_stop() {
                return Ok(None);
            }
            let poll_deadline = make_deadline(poll)?;
            if let Some(deadline) = frame_deadline {
                if Instant::now() >= deadline {
                    return Err(TransportError::Deadline);
                }
                // Keep socket reads bounded by `poll` even after latching `frame_deadline` so
                // cooperative shutdown via `should_stop()` never stalls for the full timeout.
                self.stream.socket().deadline = deadline.min(poll_deadline);
            } else {
                self.stream.socket().deadline = poll_deadline;
            }
            match self.stream.read(&mut header[..1]) {
                Ok(0) => return Ok(None),
                Ok(_) => break,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    if let Some(deadline) = frame_deadline {
                        if Instant::now() >= deadline {
                            return Err(TransportError::Deadline);
                        }
                    } else {
                        // Latch `frame_deadline` when a partial TLS record is mid-flight, or if a
                        // peer sends more than `MAX_IDLE_ZERO_PLAINTEXT_RECORDS` complete
                        // zero-plaintext TLS records (e.g., `KeyUpdate` flood) without yielding an
                        // application byte. Normal TLS 1.3 control records leave the socket idle.
                        let zero_plaintext_records = self
                            .stream
                            .socket()
                            .records_read
                            .saturating_sub(start_records);
                        if self.stream.socket().in_partial_record()
                            || zero_plaintext_records > MAX_IDLE_ZERO_PLAINTEXT_RECORDS
                        {
                            let latched = make_deadline(self.timeout)?;
                            frame_deadline = Some(latched);
                            if Instant::now() >= latched {
                                return Err(TransportError::Deadline);
                            }
                        }
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
        let deadline = match frame_deadline {
            Some(existing) => existing,
            None => make_deadline(self.timeout)?,
        };
        self.stream.socket().deadline = deadline;
        self.stream.read_exact(&mut header[1..])?;
        self.finish_receive(header).map(Some)
    }

    fn finish_receive(&mut self, header: [u8; HEADER_BYTES]) -> Result<Envelope, TransportError> {
        if header[..4] != MAGIC || u16::from_be_bytes([header[4], header[5]]) != PROTOCOL_VERSION {
            return Err(ProtocolError::Version.into());
        }
        let size = u32::from_be_bytes([header[6], header[7], header[8], header[9]]) as usize;
        if size == 0 || size > self.limits.max_frame_bytes as usize {
            return Err(ProtocolError::Budget.into());
        }
        let mut payload = vec![0_u8; size];
        self.stream.read_exact(&mut payload)?;
        let (envelope, remainder): (Envelope, _) =
            postcard::take_from_bytes(&payload).map_err(|_| ProtocolError::Malformed)?;
        if !remainder.is_empty() {
            return Err(ProtocolError::Malformed.into());
        }
        self.check_session(&envelope)?;
        envelope.validate(&self.limits)?;
        let authorization = self
            .authorization
            .as_ref()
            .ok_or(ProtocolError::NotAdmitted)?;
        check_role(authorization.identity.role, &envelope.message)?;
        match &envelope.message {
            Message::Admit(admission) | Message::Admitted(admission) => {
                let expected = if matches!(envelope.message, Message::Admit(_)) {
                    Phase::New
                } else {
                    Phase::Requested
                };
                if self.phase != expected {
                    return Err(ProtocolError::Duplicate.into());
                }
                let authorization = self
                    .authorization
                    .as_ref()
                    .ok_or(ProtocolError::NotAdmitted)?;
                if admission.identity != authorization.identity {
                    return Err(ProtocolError::Identity.into());
                }
                admission.validate_against(&authorization.capabilities)?;
                self.narrow_limits(&admission.limits);
                self.phase = if expected == Phase::New {
                    Phase::Received
                } else {
                    Phase::Admitted
                };
            }
            Message::Cancel | Message::Close => {}
            _ if self.phase == Phase::Admitted => {}
            _ => return Err(ProtocolError::NotAdmitted.into()),
        }
        Ok(envelope)
    }

    fn begin(&mut self, envelope: &Envelope, deadline: Instant) -> Result<(), TransportError> {
        if self.phase == Phase::Closed {
            return Err(ProtocolError::Closed.into());
        }
        self.check_session(envelope)?;
        self.stream.socket().deadline = deadline;
        Ok(())
    }

    fn check_session(&self, envelope: &Envelope) -> Result<(), TransportError> {
        let authorization = self
            .authorization
            .as_ref()
            .ok_or(ProtocolError::NotAdmitted)?;
        if envelope.job != authorization.job || envelope.session != authorization.session {
            return Err(ProtocolError::Session.into());
        }
        Ok(())
    }

    /// Gracefully send TLS `close_notify` and shut down the write half so the peer receives
    /// `close_notify` cleanly without an `UnexpectedEof` or TCP RST diagnostic.
    pub fn close(&mut self) {
        if self.phase != Phase::Closed {
            self.phase = Phase::Closed;
            self.stream.send_close_notify();
            drop(self.stream.socket().socket.shutdown(Shutdown::Write));
        }
    }

    pub fn abort(&mut self) {
        self.phase = Phase::Closed;
        let _ = self.stream.socket().socket.shutdown(Shutdown::Both);
    }

    fn narrow_limits(&mut self, limits: &Limits) {
        self.limits.max_frame_bytes = self.limits.max_frame_bytes.min(limits.max_frame_bytes);
        self.limits.max_chunk_bytes = self.limits.max_chunk_bytes.min(limits.max_chunk_bytes);
        self.limits.max_artifact_bytes = self
            .limits
            .max_artifact_bytes
            .min(limits.max_artifact_bytes);
        self.limits.max_inflight_bytes = self
            .limits
            .max_inflight_bytes
            .min(limits.max_inflight_bytes);
        self.limits.max_inflight_commands = self
            .limits
            .max_inflight_commands
            .min(limits.max_inflight_commands);
    }
}

#[cfg(unix)]
fn set_sockopt_int(
    fd: std::os::fd::RawFd,
    level: libc::c_int,
    optname: libc::c_int,
    value: libc::c_int,
) -> io::Result<()> {
    let len = libc::socklen_t::try_from(std::mem::size_of_val(&value))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "socklen overflow"))?;
    // SAFETY: `fd` is a valid open socket descriptor owned by the caller for this syscall, and
    // `&value` points to a live, properly aligned `c_int` of length `len`.
    let rc = unsafe {
        libc::setsockopt(
            fd,
            level,
            optname,
            (&raw const value).cast::<libc::c_void>(),
            len,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn enable_tcp_keepalive(socket: &TcpStream) -> io::Result<()> {
    use std::os::fd::AsRawFd as _;

    let fd = socket.as_raw_fd();
    set_sockopt_int(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1)?;
    // Tune keepalive probes so hard-killed peers surface in ~60s rather than the OS 2-hour
    // default; ignore unsupported kernel overrides while requiring SO_KEEPALIVE itself.
    #[cfg(target_os = "linux")]
    drop(set_sockopt_int(
        fd,
        libc::IPPROTO_TCP,
        libc::TCP_KEEPIDLE,
        30,
    ));
    #[cfg(target_os = "macos")]
    drop(set_sockopt_int(
        fd,
        libc::IPPROTO_TCP,
        libc::TCP_KEEPALIVE,
        30,
    ));
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        drop(set_sockopt_int(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_KEEPINTVL,
            10,
        ));
        drop(set_sockopt_int(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3));
    }
    Ok(())
}

#[cfg(windows)]
fn enable_tcp_keepalive(socket: &TcpStream) -> io::Result<()> {
    use std::os::windows::io::AsRawSocket as _;
    use windows_sys::Win32::Networking::WinSock::{
        SIO_KEEPALIVE_VALS, SO_KEEPALIVE, SOCKET, SOCKET_ERROR, SOL_SOCKET, WSAGetLastError,
        WSAIoctl, setsockopt, tcp_keepalive,
    };

    let raw = SOCKET::try_from(socket.as_raw_socket())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "socket handle overflow"))?;
    let enable: i32 = 1;
    let optlen = i32::try_from(std::mem::size_of_val(&enable))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "socklen overflow"))?;
    // SAFETY: `socket` owns a valid open WinSock handle for this call, and `&enable` points to a
    // live, properly aligned `i32` of length `optlen`.
    let rc = unsafe {
        setsockopt(
            raw,
            SOL_SOCKET,
            SO_KEEPALIVE,
            (&raw const enable).cast::<u8>(),
            optlen,
        )
    };
    if rc == SOCKET_ERROR {
        // SAFETY: `WSAGetLastError` reads the thread-local WinSock error code set by `setsockopt`.
        return Err(io::Error::from_raw_os_error(unsafe { WSAGetLastError() }));
    }

    // Tune keepalive probe timing (30s idle, 10s probe interval) so dead peers surface promptly
    // rather than waiting for the Windows 2-hour default; ignore unsupported kernel overrides.
    let vals = tcp_keepalive {
        onoff: 1,
        keepalivetime: 30_000,
        keepaliveinterval: 10_000,
    };
    let in_len = u32::try_from(std::mem::size_of_val(&vals))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "ioctl length overflow"))?;
    let mut bytes_returned: u32 = 0;
    // SAFETY: `raw` is a valid open WinSock handle, `&vals` has `in_len` readable bytes, and
    // `&mut bytes_returned` is a valid writable out-pointer.
    let _rc = unsafe {
        WSAIoctl(
            raw,
            SIO_KEEPALIVE_VALS,
            (&raw const vals).cast::<std::ffi::c_void>(),
            in_len,
            std::ptr::null_mut(),
            0,
            &raw mut bytes_returned,
            std::ptr::null_mut(),
            None,
        )
    };
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn enable_tcp_keepalive(_socket: &TcpStream) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "TCP keepalive configuration is unsupported on this target",
    ))
}

fn parse_server_name(server_name: &str) -> Result<ServerName<'static>, TransportError> {
    let normalized = server_name
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(server_name);
    if normalized.is_empty() {
        return Err(TransportError::Tls);
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        return Ok(ServerName::IpAddress(ip.into()));
    }
    ServerName::try_from(normalized.to_owned()).map_err(|_| TransportError::Tls)
}

fn check_role(role: ChannelRole, message: &Message) -> Result<(), ProtocolError> {
    let allowed = match role {
        ChannelRole::Coordinator => matches!(
            message,
            Message::Admit(_)
                | Message::Prepare(_)
                | Message::ArtifactChunk { .. }
                | Message::Allocate { .. }
                | Message::AllocZeroed { .. }
                | Message::AllocSlabWindow { .. }
                | Message::ClearRange { .. }
                | Message::Write { .. }
                | Message::Read { .. }
                | Message::SubmitBatch { .. }
                | Message::SubmitGpuBatch { .. }
                | Message::SubmitSubSpan(_)
                | Message::Sync { .. }
                | Message::SetGpuTiming { .. }
                | Message::LocalPeerCopy { .. }
                | Message::Transfer(_)
                | Message::BeginTransfer(_)
                | Message::BeginBroadcastPeer(_)
                | Message::BeginCollectivePlan(_)
                | Message::RetireCompleted { .. }
                | Message::Inspect
                | Message::ReduceI32 { .. }
                | Message::Release { .. }
                | Message::Cancel
                | Message::Close
                | Message::Fault { .. }
        ),
        ChannelRole::Worker => matches!(
            message,
            Message::Admitted(_)
                | Message::Prepared { .. }
                | Message::Allocated { .. }
                | Message::ReadChunk { .. }
                | Message::Accepted { .. }
                | Message::Completed { .. }
                | Message::Fault { .. }
                | Message::ReducedI64 { .. }
                | Message::Stats(_)
                | Message::Retired { .. }
                | Message::Released { .. }
                | Message::Cancelled
                | Message::Closed
        ),
        ChannelRole::Peer => matches!(
            message,
            Message::Admit(_)
                | Message::Admitted(_)
                | Message::PeerChunk { .. }
                | Message::PeerBroadcastChunk { .. }
                | Message::Accepted { .. }
                | Message::Completed { .. }
                | Message::Fault { .. }
                | Message::Cancel
                | Message::Cancelled
                | Message::Close
                | Message::Closed
        ),
    };
    if !allowed {
        return Err(ProtocolError::Identity);
    }
    Ok(())
}

/// A bounded accept loop. Loopback is the default; other addresses require explicit opt-in.
pub struct Listener {
    listener: TcpListener,
}
impl Listener {
    /// # Errors
    /// Returns a socket error if the loopback port cannot be bound.
    pub fn loopback(port: u16) -> Result<Self, TransportError> {
        Self::bind(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            false,
        )
    }
    /// # Errors
    /// Rejects non-loopback binding without opt-in, or returns the socket binding error.
    pub fn bind(endpoint: SocketAddr, allow_non_loopback: bool) -> Result<Self, TransportError> {
        if !endpoint.ip().is_loopback() && !allow_non_loopback {
            return Err(ProtocolError::Identity.into());
        }
        let listener = TcpListener::bind(endpoint)?;
        listener.set_nonblocking(true)?;
        Ok(Self { listener })
    }
    /// Adopt an already-bound TCP listener while enforcing the loopback opt-in policy.
    ///
    /// # Errors
    /// Rejects non-loopback bindings without opt-in or returns socket errors.
    pub fn from_tcp(
        listener: TcpListener,
        allow_non_loopback: bool,
    ) -> Result<Self, TransportError> {
        let local = listener.local_addr()?;
        if !local.ip().is_loopback() && !allow_non_loopback {
            return Err(ProtocolError::Identity.into());
        }
        listener.set_nonblocking(true)?;
        Ok(Self { listener })
    }
    /// # Errors
    /// Returns the socket error if its local address cannot be queried.
    pub fn local_addr(&self) -> Result<SocketAddr, TransportError> {
        Ok(self.listener.local_addr()?)
    }
    /// # Errors
    /// Returns accept, TLS, authentication or total-deadline failure.
    pub fn accept(
        &self,
        config: &TlsServerConfig,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Channel, TransportError> {
        let deadline = make_deadline(timeout)?;
        let socket = self.accept_socket(timeout)?;
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or(TransportError::Deadline)?;
        Channel::accept(socket, config, limits, remaining)
    }

    /// Poll for a TCP connection independently of the subsequent TLS handshake budget.
    /// # Errors
    /// Returns socket acceptance errors or expiration of this idle polling deadline.
    pub fn accept_socket(&self, timeout: Duration) -> Result<TcpStream, TransportError> {
        let deadline = make_deadline(timeout)?;
        loop {
            match self.listener.accept() {
                Ok((socket, _)) => {
                    socket.set_nonblocking(false)?;
                    return Ok(socket);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let remaining = deadline
                        .checked_duration_since(Instant::now())
                        .ok_or(TransportError::Deadline)?;
                    std::thread::sleep(remaining.min(Duration::from_millis(2)));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

fn make_deadline(timeout: Duration) -> Result<Instant, TransportError> {
    if timeout.is_zero() {
        return Err(TransportError::Deadline);
    }
    Instant::now()
        .checked_add(timeout)
        .ok_or(TransportError::Deadline)
}

#[derive(Debug)]
pub enum TransportError {
    Io(io::Error),
    Tls,
    Deadline,
    Protocol(ProtocolError),
}
impl From<io::Error> for TransportError {
    fn from(e: io::Error) -> Self {
        if matches!(
            e.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ) {
            Self::Deadline
        } else {
            Self::Io(e)
        }
    }
}
impl From<ProtocolError> for TransportError {
    fn from(e: ProtocolError) -> Self {
        Self::Protocol(e)
    }
}
impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cluster transport: {self:?}")
    }
}
impl std::error::Error for TransportError {}

#[cfg(test)]
#[path = "transport_test.rs"]
mod transport_test;
