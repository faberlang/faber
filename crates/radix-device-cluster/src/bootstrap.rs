//! Ephemeral job PKI and mutually authenticated rendezvous protocol for dynamic clusters.
//!
//! Node 0 generates an in-memory self-signed job CA and coordinator leaf certificate, serves a
//! short-lived challenge-response rendezvous listener authenticated by a shared secret token,
//! issues per-worker leaf DER certificates pinned by SHA-256, and seals each reply with
//! ChaCha20-Poly1305 AEAD derived from the token and per-connection nonce so ephemeral private
//! keys never travel in plaintext and never touch disk.

use crate::{Credentials, DeviceClass, Digest, Incarnation, JobId, SessionId, WorkerId};
use ring::{
    aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey},
    hmac,
    rand::{SecureRandom as _, SystemRandom},
};
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    io::{Read as _, Write as _},
    net::TcpStream,
    time::{Duration, Instant},
};

/// Wire version of the ephemeral rendezvous bootstrap handshake.
pub const BOOTSTRAP_PROTOCOL_VERSION: u16 = 1;

/// Maximum serialized frame size accepted during rendezvous (4 MiB).
pub const MAX_BOOTSTRAP_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Maximum serialized frame size accepted for an unauthenticated pre-HMAC join request (64 KiB).
pub const MAX_BOOTSTRAP_JOIN_REQUEST_BYTES: usize = 64 * 1024;

/// Minimum length in bytes required for a trimmed bootstrap shared secret token.
pub const MIN_BOOTSTRAP_TOKEN_BYTES: usize = 16;

/// Maximum number of partitions a single worker may declare during rendezvous.
pub const MAX_BOOTSTRAP_PARTITIONS_PER_WORKER: usize = 256;

const REQUEST_MAC_DOMAIN: &[u8] = b"faber-cluster-bootstrap-request-v1";
const REPLY_KEY_DOMAIN: &[u8] = b"faber-cluster-bootstrap-reply-key-v1";
const REPLY_AAD_DOMAIN: &[u8] = b"faber-cluster-bootstrap-reply-aad-v1";

/// Shared secret authenticating rendezvous participants.
///
/// `Debug` and `Display` intentionally redact the secret material so it cannot leak into logs
/// or diagnostic messages.
#[derive(Clone, PartialEq, Eq)]
pub struct BootstrapToken(Vec<u8>);

impl BootstrapToken {
    /// Construct a bootstrap token from raw UTF-8 text.
    ///
    /// # Errors
    /// Rejects empty/whitespace-only tokens and tokens shorter than `MIN_BOOTSTRAP_TOKEN_BYTES`
    /// bytes after trimming.
    pub fn new(raw: &str) -> Result<Self, BootstrapError> {
        let trimmed = raw.trim();
        if trimmed.len() < MIN_BOOTSTRAP_TOKEN_BYTES {
            return Err(BootstrapError::Auth(
                "bootstrap token must be at least 16 bytes after trimming",
            ));
        }
        Ok(Self(trimmed.as_bytes().to_vec()))
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for BootstrapToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BootstrapToken(<redacted>)")
    }
}

impl fmt::Display for BootstrapToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Errors produced by ephemeral PKI generation or rendezvous exchange.
#[derive(Debug)]
pub enum BootstrapError {
    Io(std::io::Error),
    Protocol(&'static str),
    Auth(&'static str),
    Crypto(String),
    Rejected(String),
}

impl fmt::Display for BootstrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "cluster bootstrap I/O: {err}"),
            Self::Protocol(msg) => write!(f, "cluster bootstrap protocol: {msg}"),
            Self::Auth(msg) => write!(f, "cluster bootstrap authentication: {msg}"),
            Self::Crypto(msg) => write!(f, "cluster bootstrap crypto: {msg}"),
            Self::Rejected(msg) => write!(f, "cluster bootstrap rejected: {msg}"),
        }
    }
}

impl std::error::Error for BootstrapError {}

impl From<std::io::Error> for BootstrapError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Server-to-client challenge sent immediately on TCP connect.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Challenge {
    pub protocol: u16,
    pub nonce: [u8; 32],
}

/// One local partition/GPU declared by a worker during rendezvous.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoinPartitionSpec {
    pub device_ordinal: Option<u32>,
    pub budget_bytes: u64,
    pub threads: u32,
}

/// Sub-cluster topology metadata reported by a recursive `faber controller` joining its parent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoinSubClusterSpec {
    /// Inner mesh dimensions owned by this controller (e.g. `[64, 8]` or `[2, 2, 2]`).
    pub mesh_shape: Vec<u32>,
    /// Total leaf partitions owned by this controller (`product(mesh_shape)`).
    pub total_partitions: u32,
    /// Minimum per-leaf partition budget in bytes across this sub-cluster.
    pub per_partition_budget_bytes: u64,
    /// Aggregate memory budget in bytes across all leaves in this sub-cluster.
    pub total_budget_bytes: u64,
}

/// Unsealed registration payload sent by a joining worker or sub-cluster controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JoinRequest {
    pub protocol: u16,
    pub node_rank: Option<u32>,
    pub worker_endpoint: String,
    pub server_name: Option<String>,
    pub device: DeviceClass,
    pub device_variant: String,
    pub partitions: Vec<JoinPartitionSpec>,
    pub build: Digest,
    /// Present when the joining process is a recursive `faber controller` hosting an inner mesh.
    pub sub_cluster: Option<JoinSubClusterSpec>,
}

/// HMAC-authenticated join request bound to the connection's challenge nonce.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthenticatedJoinRequest {
    pub payload: Vec<u8>,
    pub mac: [u8; 32],
}

/// Member descriptor distributed to all admitted workers for mutual TLS pinning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapMember {
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub endpoint: String,
    pub certificate_sha256: Digest,
    pub server_name: Option<String>,
}

/// Complete in-memory worker configuration and ephemeral TLS credentials issued by Node 0.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapAssignment {
    pub job: JobId,
    pub session: SessionId,
    pub worker: WorkerId,
    pub incarnation: Incarnation,
    pub endpoint: String,
    pub device_variant: String,
    pub partitions: Vec<(u32, JoinPartitionSpec)>,
    pub certificate_der: Vec<u8>,
    pub private_key_der: Vec<u8>,
    pub ca_der: Vec<u8>,
    pub members: Vec<BootstrapMember>,
    pub allow_non_loopback: bool,
    pub timeout_ms: u64,
}

impl fmt::Debug for BootstrapAssignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BootstrapAssignment")
            .field("job", &self.job)
            .field("session", &self.session)
            .field("worker", &self.worker)
            .field("incarnation", &self.incarnation)
            .field("endpoint", &self.endpoint)
            .field("device_variant", &self.device_variant)
            .field("partitions", &self.partitions)
            .field("certificate_der_len", &self.certificate_der.len())
            .field("private_key_der", &"<redacted>")
            .field("ca_der_len", &self.ca_der.len())
            .field("members", &self.members.len())
            .field("allow_non_loopback", &self.allow_non_loopback)
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

/// Coordinator reply sent back to a joining worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinReply {
    Assigned(BootstrapAssignment),
    Rejected(String),
}

/// AEAD-sealed reply authenticated and encrypted with a key derived from `(token, nonce)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedJoinReply {
    pub ciphertext: Vec<u8>,
}

/// Fill `out` with cryptographically secure random bytes.
///
/// # Errors
/// Returns `BootstrapError::Crypto` if the system CSPRNG fails.
pub fn fill_random(out: &mut [u8]) -> Result<(), BootstrapError> {
    let rng = SystemRandom::new();
    rng.fill(out)
        .map_err(|_| BootstrapError::Crypto("system CSPRNG failure".to_owned()))
}

/// Ephemeral in-memory job CA and coordinator TLS identity minted on Node 0.
pub struct EphemeralPki {
    ca_cert: rcgen::Certificate,
    ca_key: rcgen::KeyPair,
    ca_der: Vec<u8>,
    job: JobId,
    session: SessionId,
    coordinator_incarnation: Incarnation,
    coordinator_credentials: Credentials,
    coordinator_digest: Digest,
}

impl EphemeralPki {
    /// Generate a fresh ephemeral job CA, random job/session IDs, and coordinator leaf cert.
    ///
    /// # Errors
    /// Returns `BootstrapError::Crypto` if keypair generation or certificate signing fails.
    pub fn generate() -> Result<Self, BootstrapError> {
        let mut job_bytes = [0u8; 16];
        let mut session_bytes = [0u8; 16];
        let mut coord_inc = [0u8; 16];
        fill_random(&mut job_bytes)?;
        fill_random(&mut session_bytes)?;
        fill_random(&mut coord_inc)?;

        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new())
            .map_err(|err| BootstrapError::Crypto(format!("CA params: {err}")))?;
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![
            rcgen::KeyUsagePurpose::KeyCertSign,
            rcgen::KeyUsagePurpose::DigitalSignature,
            rcgen::KeyUsagePurpose::CrlSign,
        ];
        ca_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "faber-ephemeral-cluster-ca");
        let ca_key = rcgen::KeyPair::generate()
            .map_err(|err| BootstrapError::Crypto(format!("CA keypair: {err}")))?;
        let ca_cert = ca_params
            .self_signed(&ca_key)
            .map_err(|err| BootstrapError::Crypto(format!("CA self-sign: {err}")))?;
        let ca_der = ca_cert.der().to_vec();

        let (coordinator_credentials, coordinator_digest) = sign_leaf(
            &ca_cert,
            &ca_key,
            &ca_der,
            "faber-cluster-coordinator",
            &[
                "localhost".to_owned(),
                "127.0.0.1".to_owned(),
                "::1".to_owned(),
            ],
        )?;

        Ok(Self {
            ca_cert,
            ca_key,
            ca_der,
            job: JobId(job_bytes),
            session: SessionId(session_bytes),
            coordinator_incarnation: Incarnation(coord_inc),
            coordinator_credentials,
            coordinator_digest,
        })
    }

    #[must_use]
    pub const fn job(&self) -> JobId {
        self.job
    }

    #[must_use]
    pub const fn session(&self) -> SessionId {
        self.session
    }

    #[must_use]
    pub const fn coordinator_incarnation(&self) -> Incarnation {
        self.coordinator_incarnation
    }

    #[must_use]
    pub fn coordinator_credentials(&self) -> &Credentials {
        &self.coordinator_credentials
    }

    #[must_use]
    pub const fn coordinator_digest(&self) -> Digest {
        self.coordinator_digest
    }

    /// Mint an ephemeral leaf certificate and private key for `worker` covering `san_entries`.
    ///
    /// # Errors
    /// Returns `BootstrapError::Crypto` if key generation, SAN parsing, or signing fails.
    pub fn issue_worker(
        &self,
        worker: WorkerId,
        san_entries: &[String],
    ) -> Result<(Credentials, Digest, Incarnation), BootstrapError> {
        let mut inc_bytes = [0u8; 16];
        fill_random(&mut inc_bytes)?;
        let cn = format!("faber-cluster-worker-{}", worker.0);
        let (creds, digest) =
            sign_leaf(&self.ca_cert, &self.ca_key, &self.ca_der, &cn, san_entries)?;
        Ok((creds, digest, Incarnation(inc_bytes)))
    }
}

fn sign_leaf(
    ca_cert: &rcgen::Certificate,
    ca_key: &rcgen::KeyPair,
    ca_der: &[u8],
    common_name: &str,
    san_entries: &[String],
) -> Result<(Credentials, Digest), BootstrapError> {
    let mut normalized = Vec::with_capacity(san_entries.len().max(1));
    for entry in san_entries {
        let trimmed = entry
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .unwrap_or(entry);
        if !trimmed.is_empty() && !normalized.iter().any(|existing| existing == trimmed) {
            normalized.push(trimmed.to_owned());
        }
    }
    if normalized.is_empty() {
        normalized.push("127.0.0.1".to_owned());
    }
    let mut params = rcgen::CertificateParams::new(normalized)
        .map_err(|err| BootstrapError::Crypto(format!("leaf params for {common_name}: {err}")))?;
    params.is_ca = rcgen::IsCa::ExplicitNoCa;
    params.key_usages = vec![
        rcgen::KeyUsagePurpose::DigitalSignature,
        rcgen::KeyUsagePurpose::KeyEncipherment,
    ];
    params.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
    ];
    params
        .distinguished_name
        .push(rcgen::DnType::CommonName, common_name);
    let key = rcgen::KeyPair::generate()
        .map_err(|err| BootstrapError::Crypto(format!("leaf keypair for {common_name}: {err}")))?;
    let cert = params
        .signed_by(&key, ca_cert, ca_key)
        .map_err(|err| BootstrapError::Crypto(format!("leaf sign for {common_name}: {err}")))?;
    let cert_der = cert.der().to_vec();
    let digest = Digest::of(&cert_der);
    let creds = Credentials {
        certificate_chain: vec![cert_der],
        private_key_der: key.serialize_der(),
        trust_roots: vec![ca_der.to_vec()],
    };
    Ok((creds, digest))
}

/// Authenticate a `JoinRequest` using HMAC-SHA256 bound to the server's challenge nonce.
///
/// # Errors
/// Returns `BootstrapError::Protocol` if serialization fails.
pub fn authenticate_join_request(
    request: &JoinRequest,
    nonce: &[u8; 32],
    token: &BootstrapToken,
) -> Result<AuthenticatedJoinRequest, BootstrapError> {
    let payload = postcard::to_allocvec(request)
        .map_err(|_| BootstrapError::Protocol("failed to encode join request"))?;
    if payload.len() > MAX_BOOTSTRAP_JOIN_REQUEST_BYTES {
        return Err(BootstrapError::Protocol("join request exceeds frame limit"));
    }
    let key = hmac::Key::new(hmac::HMAC_SHA256, token.as_bytes());
    let mut ctx = hmac::Context::with_key(&key);
    ctx.update(REQUEST_MAC_DOMAIN);
    ctx.update(nonce);
    ctx.update(&payload);
    let tag = ctx.sign();
    let mac: [u8; 32] = tag
        .as_ref()
        .try_into()
        .map_err(|_| BootstrapError::Crypto("unexpected HMAC tag length".to_owned()))?;
    Ok(AuthenticatedJoinRequest { payload, mac })
}

/// Verify an `AuthenticatedJoinRequest` in constant time and decode its `JoinRequest`.
///
/// # Errors
/// Returns `BootstrapError::Auth` if MAC verification fails, or `BootstrapError::Protocol` if
/// the payload is malformed or exceeds bounds.
pub fn verify_join_request(
    auth: &AuthenticatedJoinRequest,
    nonce: &[u8; 32],
    token: &BootstrapToken,
) -> Result<JoinRequest, BootstrapError> {
    if auth.payload.len() > MAX_BOOTSTRAP_JOIN_REQUEST_BYTES {
        return Err(BootstrapError::Protocol("join request exceeds frame limit"));
    }
    let key = hmac::Key::new(hmac::HMAC_SHA256, token.as_bytes());
    let mut signed =
        Vec::with_capacity(REQUEST_MAC_DOMAIN.len() + nonce.len() + auth.payload.len());
    signed.extend_from_slice(REQUEST_MAC_DOMAIN);
    signed.extend_from_slice(nonce);
    signed.extend_from_slice(&auth.payload);
    hmac::verify(&key, &signed, &auth.mac)
        .map_err(|_| BootstrapError::Auth("invalid bootstrap token or tampered join request"))?;
    let req: JoinRequest = decode_exact(&auth.payload, "malformed join request payload")?;
    if req.protocol != BOOTSTRAP_PROTOCOL_VERSION {
        return Err(BootstrapError::Protocol(
            "bootstrap protocol version mismatch",
        ));
    }
    if req.partitions.is_empty() || req.partitions.len() > MAX_BOOTSTRAP_PARTITIONS_PER_WORKER {
        return Err(BootstrapError::Protocol(
            "join request partition count out of bounds",
        ));
    }
    if let Some(sub) = &req.sub_cluster {
        if sub.mesh_shape.is_empty() || sub.mesh_shape.len() > 16 || sub.total_partitions == 0 {
            return Err(BootstrapError::Protocol(
                "join request sub-cluster mesh shape out of bounds",
            ));
        }
        let mut product = 1u32;
        for &dim in &sub.mesh_shape {
            if dim == 0 {
                return Err(BootstrapError::Protocol(
                    "join request sub-cluster mesh dimension must be nonzero",
                ));
            }
            product = product.checked_mul(dim).ok_or(BootstrapError::Protocol(
                "join request sub-cluster mesh shape overflows",
            ))?;
        }
        if product != sub.total_partitions
            || sub.per_partition_budget_bytes == 0
            || sub.total_budget_bytes < sub.per_partition_budget_bytes
        {
            return Err(BootstrapError::Protocol(
                "join request sub-cluster partition count or budget mismatch",
            ));
        }
    }
    Ok(req)
}

fn derive_reply_aead(
    nonce: &[u8; 32],
    token: &BootstrapToken,
) -> Result<(LessSafeKey, Nonce, Vec<u8>), BootstrapError> {
    let mac_key = hmac::Key::new(hmac::HMAC_SHA256, token.as_bytes());
    let mut ctx = hmac::Context::with_key(&mac_key);
    ctx.update(REPLY_KEY_DOMAIN);
    ctx.update(nonce);
    let key_bytes = ctx.sign();
    let unbound = UnboundKey::new(&CHACHA20_POLY1305, key_bytes.as_ref())
        .map_err(|_| BootstrapError::Crypto("invalid AEAD key material".to_owned()))?;
    let aead_nonce_bytes: [u8; 12] = nonce[..12]
        .try_into()
        .map_err(|_| BootstrapError::Crypto("invalid AEAD nonce slice".to_owned()))?;
    let aead_nonce = Nonce::assume_unique_for_key(aead_nonce_bytes);
    let mut aad = Vec::with_capacity(REPLY_AAD_DOMAIN.len() + nonce.len());
    aad.extend_from_slice(REPLY_AAD_DOMAIN);
    aad.extend_from_slice(nonce);
    Ok((LessSafeKey::new(unbound), aead_nonce, aad))
}

/// Encrypt and authenticate a `JoinReply` using ChaCha20-Poly1305 derived from `(token, nonce)`.
///
/// # Errors
/// Returns `BootstrapError::Protocol` or `BootstrapError::Crypto` on encoding/sealing failure.
pub fn seal_join_reply(
    reply: &JoinReply,
    nonce: &[u8; 32],
    token: &BootstrapToken,
) -> Result<SealedJoinReply, BootstrapError> {
    let mut buf = postcard::to_allocvec(reply)
        .map_err(|_| BootstrapError::Protocol("failed to encode join reply"))?;
    let (key, aead_nonce, aad) = derive_reply_aead(nonce, token)?;
    key.seal_in_place_append_tag(aead_nonce, Aad::from(&aad), &mut buf)
        .map_err(|_| BootstrapError::Crypto("failed to seal join reply".to_owned()))?;
    Ok(SealedJoinReply { ciphertext: buf })
}

/// Authenticate and decrypt a `SealedJoinReply`, returning the coordinator's `JoinReply`.
///
/// # Errors
/// Returns `BootstrapError::Auth` if authentication fails, or `BootstrapError::Protocol` if the
/// decrypted payload is malformed.
pub fn open_join_reply(
    sealed: &SealedJoinReply,
    nonce: &[u8; 32],
    token: &BootstrapToken,
) -> Result<JoinReply, BootstrapError> {
    if sealed.ciphertext.len() > MAX_BOOTSTRAP_FRAME_BYTES {
        return Err(BootstrapError::Protocol("join reply exceeds frame limit"));
    }
    let (key, aead_nonce, aad) = derive_reply_aead(nonce, token)?;
    let mut buf = sealed.ciphertext.clone();
    let plaintext = key
        .open_in_place(aead_nonce, Aad::from(&aad), &mut buf)
        .map_err(|_| BootstrapError::Auth("invalid bootstrap token or tampered join reply"))?;
    decode_exact(plaintext, "malformed join reply payload")
}

fn decode_exact<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    err_msg: &'static str,
) -> Result<T, BootstrapError> {
    let (value, remainder) =
        postcard::take_from_bytes(bytes).map_err(|_| BootstrapError::Protocol(err_msg))?;
    if !remainder.is_empty() {
        return Err(BootstrapError::Protocol(err_msg));
    }
    Ok(value)
}

fn make_bootstrap_deadline(timeout: Duration) -> Result<Instant, BootstrapError> {
    if timeout.is_zero() {
        return Err(BootstrapError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "bootstrap deadline expired",
        )));
    }
    Instant::now()
        .checked_add(timeout)
        .ok_or(BootstrapError::Protocol("bootstrap timeout overflow"))
}

fn remaining_until(deadline: Instant, op: &'static str) -> Result<Duration, BootstrapError> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| BootstrapError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut, op)))
}

fn write_all_deadline(
    stream: &mut TcpStream,
    mut buf: &[u8],
    deadline: Instant,
) -> Result<(), BootstrapError> {
    while !buf.is_empty() {
        let remaining = remaining_until(deadline, "bootstrap frame write deadline expired")?;
        stream.set_write_timeout(Some(remaining))?;
        match stream.write(buf) {
            Ok(0) => {
                return Err(BootstrapError::Io(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "zero-byte write while sending bootstrap frame",
                )));
            }
            Ok(written) => {
                buf = &buf[written..];
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(BootstrapError::Io(err)),
        }
    }
    Ok(())
}

fn read_exact_deadline(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> Result<(), BootstrapError> {
    while !buf.is_empty() {
        let remaining = remaining_until(deadline, "bootstrap frame read deadline expired")?;
        stream.set_read_timeout(Some(remaining))?;
        match stream.read(buf) {
            Ok(0) => {
                return Err(BootstrapError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading bootstrap frame",
                )));
            }
            Ok(read) => {
                let (_, rest) = buf.split_at_mut(read);
                buf = rest;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(BootstrapError::Io(err)),
        }
    }
    Ok(())
}

/// Write one length-prefixed postcard frame to `stream` with bounded size and an absolute deadline.
///
/// # Errors
/// Returns `BootstrapError::Protocol` if the encoded frame exceeds `MAX_BOOTSTRAP_FRAME_BYTES`,
/// or `BootstrapError::Io` on socket write timeout or disconnect.
pub fn write_frame<T: Serialize>(
    stream: &mut TcpStream,
    value: &T,
    timeout: Duration,
) -> Result<(), BootstrapError> {
    let deadline = make_bootstrap_deadline(timeout)?;
    let bytes = postcard::to_allocvec(value)
        .map_err(|_| BootstrapError::Protocol("failed to serialize bootstrap frame"))?;
    if bytes.len() > MAX_BOOTSTRAP_FRAME_BYTES {
        return Err(BootstrapError::Protocol(
            "outbound bootstrap frame too large",
        ));
    }
    let len = u32::try_from(bytes.len())
        .map_err(|_| BootstrapError::Protocol("bootstrap frame length overflow"))?;
    write_all_deadline(stream, &len.to_be_bytes(), deadline)?;
    write_all_deadline(stream, &bytes, deadline)?;
    stream.set_write_timeout(Some(remaining_until(
        deadline,
        "bootstrap frame flush deadline expired",
    )?))?;
    stream.flush()?;
    Ok(())
}

/// Read one bounded length-prefixed postcard frame from `stream`, capping payload size at
/// `max_bytes.min(MAX_BOOTSTRAP_FRAME_BYTES)` and enforcing an absolute deadline across the
/// entire frame (so a trickling peer cannot extend the deadline byte-by-byte).
///
/// # Errors
/// Returns `BootstrapError::Protocol` if the frame is oversized, malformed, contains trailing
/// bytes, or has an unrepresentable timeout, or `BootstrapError::Io` on deadline expiration or
/// disconnect.
pub fn read_frame_bounded<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
    timeout: Duration,
    max_bytes: usize,
) -> Result<T, BootstrapError> {
    if max_bytes == 0 {
        return Err(BootstrapError::Protocol(
            "bootstrap frame size limit must be non-zero",
        ));
    }
    let cap = max_bytes.min(MAX_BOOTSTRAP_FRAME_BYTES);
    let deadline = make_bootstrap_deadline(timeout)?;
    let mut len_buf = [0u8; 4];
    read_exact_deadline(stream, &mut len_buf, deadline)?;
    let len = usize::try_from(u32::from_be_bytes(len_buf))
        .map_err(|_| BootstrapError::Protocol("bootstrap frame length exceeds usize"))?;
    if len == 0 || len > cap {
        return Err(BootstrapError::Protocol(
            "inbound bootstrap frame length out of bounds",
        ));
    }
    let mut payload = vec![0u8; len];
    read_exact_deadline(stream, &mut payload, deadline)?;
    decode_exact(&payload, "malformed bootstrap frame")
}

/// Read one bounded length-prefixed postcard frame from `stream` enforcing an absolute deadline
/// across the entire frame (so a trickling peer cannot extend the deadline byte-by-byte).
///
/// # Errors
/// Returns `BootstrapError::Protocol` if the frame is oversized or malformed, or
/// `BootstrapError::Io` on deadline expiration or disconnect.
pub fn read_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
    timeout: Duration,
) -> Result<T, BootstrapError> {
    read_frame_bounded(stream, timeout, MAX_BOOTSTRAP_FRAME_BYTES)
}

/// Read an unauthenticated (pre-HMAC) `AuthenticatedJoinRequest` frame capped at
/// `MAX_BOOTSTRAP_JOIN_REQUEST_BYTES` (64 KiB).
///
/// # Errors
/// Returns `BootstrapError::Protocol` if the frame exceeds 64 KiB or is malformed, or
/// `BootstrapError::Io` on deadline expiration or disconnect.
pub fn receive_join_request(
    stream: &mut TcpStream,
    timeout: Duration,
) -> Result<AuthenticatedJoinRequest, BootstrapError> {
    read_frame_bounded(stream, timeout, MAX_BOOTSTRAP_JOIN_REQUEST_BYTES)
}

/// Read an authenticated `SealedJoinReply` frame capped at `MAX_BOOTSTRAP_FRAME_BYTES` (4 MiB).
///
/// # Errors
/// Returns `BootstrapError::Protocol` if the frame exceeds 4 MiB or is malformed, or
/// `BootstrapError::Io` on deadline expiration or disconnect.
pub fn receive_join_reply(
    stream: &mut TcpStream,
    timeout: Duration,
) -> Result<SealedJoinReply, BootstrapError> {
    read_frame_bounded(stream, timeout, MAX_BOOTSTRAP_FRAME_BYTES)
}

#[cfg(test)]
#[path = "bootstrap_test.rs"]
mod tests;
