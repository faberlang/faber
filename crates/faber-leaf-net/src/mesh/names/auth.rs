//! Authenticated, member-confidential sealing and verification for `faber:mesh`
//! machine name records and withdrawals.
//!
//! Each sealed wire envelope uses a two-layer construction:
//! - An unencrypted 38-byte outer header (`"FNM\x01" || origin || epoch || session_salt || nonce_seq`)
//!   bound as AEAD Additional Authenticated Data (AAD).
//! - A `CHACHA20_POLY1305` ciphertext encrypting a canonical length-delimited
//!   inner body (`"FNMS\x01" || ...`) concatenated with a 64-byte Ed25519 signature
//!   over that inner body.
//!
//! Per-writer AEAD keys are derived via `HKDF_SHA256` from the epoch's shared
//! `directory_key` and a fresh random `session_salt`, domain-separated by
//! `scope_id`, `epoch`, and `origin`. Every seal allocates a strictly monotonic
//! `u64` nonce sequence via checked arithmetic before payload assembly so a
//! `(key, nonce)` pair is never reused across retries or restarts.
//!
//! This module is purely a local codec and trust verifier: it performs no
//! network I/O, touches no sockets, and never reads wall-clock or monotonic
//! system time (callers pass explicit `now: u64` timestamps).
//!
//! # Membership Revocation & Forward Secrecy
//!
//! Calling [`NameTrust::revoke_origin`] removes a member's Ed25519 signing pin
//! so future claims from that origin are rejected, without mutating keys or
//! [`NameIndex`]. However, revoking *read access* from a former member requires
//! rotating the membership `directory_key`, bumping `epoch`, and distributing
//! the new key only to remaining members.

use super::{MAX_ALIASES, MachineNames, NameError, NameIndex, NameUpdate, NameWithdraw};
use faber_channel_wire::routing::MAX_LSA_NAMES_RECORD;
use ring::aead;
use ring::hkdf;
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{self, KeyPair};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Maximum UTF-8 byte length permitted for `scope_id`.
pub const MAX_SCOPE_ID_LEN: usize = 128;

const OUTER_MAGIC: &[u8; 4] = b"FNM\x01";
const INNER_MAGIC: &[u8; 5] = b"FNMS\x01";
const HKDF_INFO_DOMAIN: &[u8] = b"faber-mesh-names-aead-v1";
const OUTER_HEADER_LEN: usize = 38;
const SIGNATURE_LEN: usize = 64;
const AEAD_TAG_LEN: usize = 16;
const PAYLOAD_KIND_RECORD: u8 = 1;
const PAYLOAD_KIND_WITHDRAWAL: u8 = 2;

/// Host-provisioned configuration for [`NameTrust`].
#[derive(Clone)]
pub struct NameTrustConfig {
    /// Non-empty mesh membership scope identifier (`1..=128` UTF-8 bytes).
    pub scope_id: String,
    /// Current membership epoch.
    pub epoch: u64,
    /// Local mesh origin identifier.
    pub local_origin: u16,
    /// Local 32-byte Ed25519 signing seed (redacted in `Debug` output).
    pub signing_seed: [u8; 32],
    /// Epoch-specific 32-byte shared membership AEAD key (redacted in `Debug` output).
    pub directory_key: [u8; 32],
    /// Per-origin Ed25519 public key pins (must contain `local_origin` with a unique key).
    pub pins: BTreeMap<u16, [u8; 32]>,
}

impl fmt::Debug for NameTrustConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NameTrustConfig")
            .field("scope_id", &self.scope_id)
            .field("epoch", &self.epoch)
            .field("local_origin", &self.local_origin)
            .field("signing_seed", &"<redacted>")
            .field("directory_key", &"<redacted>")
            .field("pins", &self.pins)
            .finish()
    }
}

/// Enclosing LSA metadata that a sealed name claim must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnclosingLsa {
    /// LSA originating node identifier.
    pub origin: u16,
    /// LSA incarnation counter.
    pub incarnation: u64,
    /// LSA sequence counter.
    pub seq: u64,
}

/// Decoded and verified inner payload of a sealed name claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifiedPayload {
    /// Active primary and alias names for the origin.
    Record(MachineNames),
    /// Explicit withdrawal of the origin's active names.
    Withdrawal,
}

/// Authenticated, decrypted, and validated machine name claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedClaim {
    /// Verified originating node identifier.
    pub origin: u16,
    /// Verified incarnation counter.
    pub incarnation: u64,
    /// Verified sequence counter.
    pub seq: u64,
    /// Claim expiration timestamp (`expired` when `expires_at <= now`).
    pub expires_at: u64,
    /// Verified inner payload.
    pub payload: VerifiedPayload,
}

/// Error returned when provisioning [`NameTrust`], sealing, opening, or applying claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthError {
    /// Host configuration failed validation.
    InvalidConfig(&'static str),
    /// Wire envelope or canonical signed body was structurally invalid.
    MalformedEnvelope,
    /// Wire envelope exceeds [`MAX_LSA_NAMES_RECORD`] bytes.
    RecordTooLarge,
    /// Origin is not pinned or was revoked.
    UnknownOrigin,
    /// Outer or inner epoch does not match the local trust epoch.
    EpochMismatch,
    /// Inner scope identifier does not match the local trust scope.
    ScopeMismatch,
    /// Sealed origin, incarnation, or seq disagrees with the enclosing LSA.
    EnclosingMismatch,
    /// AEAD authentication or decryption failed.
    DecryptionFailed,
    /// Ed25519 signature verification against the origin's pinned key failed.
    SignatureInvalid,
    /// Claim expiration timestamp is at or before `now` (`expires_at <= now`).
    Expired,
    /// Machine labels failed normalization or alias bounds validation.
    InvalidNames(NameError),
    /// Claim version was stale or conflicted with an existing active version.
    StaleVersion,
    /// Monotonic AEAD nonce counter is exhausted.
    NonceExhausted,
    /// System CSPRNG was unavailable when generating session salt.
    RngUnavailable,
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(f, "invalid name trust configuration: {reason}"),
            Self::MalformedEnvelope => f.write_str("malformed name envelope"),
            Self::RecordTooLarge => write!(
                f,
                "sealed name record exceeds maximum {MAX_LSA_NAMES_RECORD} bytes"
            ),
            Self::UnknownOrigin => f.write_str("origin has no pinned signing key"),
            Self::EpochMismatch => f.write_str("membership epoch mismatch"),
            Self::ScopeMismatch => f.write_str("membership scope mismatch"),
            Self::EnclosingMismatch => f.write_str("claim metadata does not match enclosing LSA"),
            Self::DecryptionFailed => f.write_str("name record AEAD decryption failed"),
            Self::SignatureInvalid => f.write_str("name record Ed25519 signature invalid"),
            Self::Expired => f.write_str("name claim has expired"),
            Self::InvalidNames(err) => write!(f, "invalid machine names: {err}"),
            Self::StaleVersion => f.write_str("name claim version is stale or conflicting"),
            Self::NonceExhausted => f.write_str("session AEAD nonce counter exhausted"),
            Self::RngUnavailable => f.write_str("system random source unavailable"),
        }
    }
}

impl std::error::Error for AuthError {}

impl From<NameError> for AuthError {
    fn from(err: NameError) -> Self {
        Self::InvalidNames(err)
    }
}

/// Local trust state for sealing and verifying member-confidential mesh name records.
pub struct NameTrust {
    scope_id: String,
    epoch: u64,
    local_origin: u16,
    local_public_key: [u8; 32],
    signer: signature::Ed25519KeyPair,
    directory_key: [u8; 32],
    session_salt: [u8; 16],
    next_nonce: u64,
    pins: BTreeMap<u16, [u8; 32]>,
}

impl fmt::Debug for NameTrust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NameTrust")
            .field("scope_id", &self.scope_id)
            .field("epoch", &self.epoch)
            .field("local_origin", &self.local_origin)
            .field("local_public_key", &self.local_public_key)
            .field("signer", &"<redacted>")
            .field("directory_key", &"<redacted>")
            .field("session_salt", &self.session_salt)
            .field("next_nonce", &self.next_nonce)
            .field("pins", &self.pins)
            .finish()
    }
}

enum SealPayload<'a> {
    Record(&'a MachineNames),
    Withdrawal,
}

impl NameTrust {
    /// Validate host-provisioned trust configuration and initialize a fresh writer session.
    ///
    /// # Errors
    ///
    /// Returns [`AuthError::InvalidConfig`] if `scope_id` is empty or exceeds
    /// [`MAX_SCOPE_ID_LEN`] bytes, `directory_key` is all zeros, `signing_seed`
    /// cannot construct an Ed25519 keypair, `pins` lacks `local_origin`,
    /// `pins[&local_origin]` mismatches `signing_seed`'s public key, or two
    /// origins share the same pinned public key. Returns [`AuthError::RngUnavailable`]
    /// if the system CSPRNG fails while generating `session_salt`.
    pub fn new(config: NameTrustConfig) -> Result<Self, AuthError> {
        if config.scope_id.is_empty() {
            return Err(AuthError::InvalidConfig("scope_id must not be empty"));
        }
        if config.scope_id.len() > MAX_SCOPE_ID_LEN {
            return Err(AuthError::InvalidConfig(
                "scope_id exceeds maximum byte length",
            ));
        }
        if config.directory_key.iter().all(|&byte| byte == 0) {
            return Err(AuthError::InvalidConfig(
                "directory_key must not be all zeros",
            ));
        }

        let signer = signature::Ed25519KeyPair::from_seed_unchecked(&config.signing_seed)
            .map_err(|_| AuthError::InvalidConfig("invalid Ed25519 signing seed"))?;
        let local_public_key: [u8; 32] = signer
            .public_key()
            .as_ref()
            .try_into()
            .map_err(|_| AuthError::InvalidConfig("unexpected Ed25519 public key length"))?;

        let Some(&local_pin) = config.pins.get(&config.local_origin) else {
            return Err(AuthError::InvalidConfig(
                "pins must contain an entry for local_origin",
            ));
        };
        if local_pin != local_public_key {
            return Err(AuthError::InvalidConfig(
                "local_origin pin does not match signing_seed",
            ));
        }

        let mut seen_keys = BTreeSet::new();
        for &pubkey in config.pins.values() {
            if !seen_keys.insert(pubkey) {
                return Err(AuthError::InvalidConfig(
                    "duplicate Ed25519 public key mapped to multiple origins",
                ));
            }
        }

        let mut session_salt = [0u8; 16];
        SystemRandom::new()
            .fill(&mut session_salt)
            .map_err(|_| AuthError::RngUnavailable)?;

        Ok(Self {
            scope_id: config.scope_id,
            epoch: config.epoch,
            local_origin: config.local_origin,
            local_public_key,
            signer,
            directory_key: config.directory_key,
            session_salt,
            next_nonce: 1,
            pins: config.pins,
        })
    }

    /// Configured mesh membership scope identifier.
    pub fn scope_id(&self) -> &str {
        &self.scope_id
    }

    /// Configured membership epoch.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Local mesh origin identifier.
    pub const fn local_origin(&self) -> u16 {
        self.local_origin
    }

    /// Local 32-byte Ed25519 public key derived from `signing_seed`.
    pub const fn local_public_key(&self) -> [u8; 32] {
        self.local_public_key
    }

    /// Whether `origin` currently has a pinned Ed25519 public key.
    pub fn has_pin(&self, origin: u16) -> bool {
        self.pins.contains_key(&origin)
    }

    /// Pinned Ed25519 public keys keyed by mesh origin.
    pub fn pins(&self) -> &BTreeMap<u16, [u8; 32]> {
        &self.pins
    }

    /// Remove `origin`'s pinned Ed25519 public key without mutating keys or [`NameIndex`].
    ///
    /// Returns `true` if a pin existed and was removed.
    pub fn revoke_origin(&mut self, origin: u16) -> bool {
        self.pins.remove(&origin).is_some()
    }

    /// Sign and AEAD-seal a machine name record for the local origin.
    ///
    /// # Errors
    ///
    /// Returns [`AuthError::NonceExhausted`] if the writer session's monotonic
    /// nonce counter is exhausted, [`AuthError::InvalidNames`] if any label
    /// length or alias count violates encoding bounds, or
    /// [`AuthError::RecordTooLarge`] if the sealed envelope exceeds
    /// [`MAX_LSA_NAMES_RECORD`].
    pub fn seal_record(
        &mut self,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
        names: &MachineNames,
    ) -> Result<Vec<u8>, AuthError> {
        self.seal_inner(incarnation, seq, expires_at, SealPayload::Record(names))
    }

    /// Sign and AEAD-seal a machine name withdrawal for the local origin.
    ///
    /// # Errors
    ///
    /// Returns [`AuthError::NonceExhausted`] if the writer session's monotonic
    /// nonce counter is exhausted, or [`AuthError::RecordTooLarge`] if the
    /// sealed envelope exceeds [`MAX_LSA_NAMES_RECORD`].
    pub fn seal_withdrawal(
        &mut self,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
    ) -> Result<Vec<u8>, AuthError> {
        self.seal_inner(incarnation, seq, expires_at, SealPayload::Withdrawal)
    }

    /// Decrypt, authenticate, and strictly validate an opaque sealed name envelope.
    ///
    /// # Errors
    ///
    /// Returns [`AuthError`] describing size-bound violations, malformed wire
    /// encodings, enclosing LSA mismatches, epoch or scope mismatches, unknown
    /// or revoked origins, AEAD decryption failures, invalid Ed25519 signatures,
    /// expired claims (`expires_at <= now`), or non-canonical/invalid names.
    pub fn open(
        &self,
        enclosing: EnclosingLsa,
        wire: &[u8],
        now: u64,
    ) -> Result<VerifiedClaim, AuthError> {
        if wire.len() > MAX_LSA_NAMES_RECORD {
            return Err(AuthError::RecordTooLarge);
        }
        if wire.len() < OUTER_HEADER_LEN + AEAD_TAG_LEN {
            return Err(AuthError::MalformedEnvelope);
        }

        let (header, ciphertext) = wire.split_at(OUTER_HEADER_LEN);
        let parsed_header = parse_outer_header(header)?;

        if parsed_header.origin != enclosing.origin {
            return Err(AuthError::EnclosingMismatch);
        }
        if parsed_header.epoch != self.epoch {
            return Err(AuthError::EpochMismatch);
        }

        let Some(&pinned_key) = self.pins.get(&parsed_header.origin) else {
            return Err(AuthError::UnknownOrigin);
        };

        let key = derive_aead_key(
            &self.directory_key,
            &parsed_header.session_salt,
            &self.scope_id,
            self.epoch,
            parsed_header.origin,
        )?;
        let mut scratch = ciphertext.to_vec();
        let plaintext = key
            .open_in_place(
                make_nonce(parsed_header.nonce_seq),
                aead::Aad::from(header),
                &mut scratch,
            )
            .map_err(|_| AuthError::DecryptionFailed)?;

        if plaintext.len() < SIGNATURE_LEN {
            return Err(AuthError::MalformedEnvelope);
        }
        let split = plaintext.len() - SIGNATURE_LEN;
        let (body, sig) = plaintext.split_at(split);

        signature::UnparsedPublicKey::new(&signature::ED25519, &pinned_key)
            .verify(body, sig)
            .map_err(|_| AuthError::SignatureInvalid)?;

        let decoded = decode_inner_body(body)?;
        if decoded.scope_id != self.scope_id {
            return Err(AuthError::ScopeMismatch);
        }
        if decoded.epoch != self.epoch {
            return Err(AuthError::EpochMismatch);
        }
        if decoded.origin != enclosing.origin
            || decoded.incarnation != enclosing.incarnation
            || decoded.seq != enclosing.seq
        {
            return Err(AuthError::EnclosingMismatch);
        }
        if decoded.expires_at <= now {
            return Err(AuthError::Expired);
        }

        let payload = match decoded.payload {
            DecodedPayload::Record { primary, aliases } => {
                let names = MachineNames::new(primary, &aliases)?;
                if names.primary() != primary
                    || names.aliases().len() != aliases.len()
                    || names
                        .aliases()
                        .iter()
                        .zip(aliases.iter())
                        .any(|(canon, raw)| canon != raw)
                {
                    return Err(AuthError::MalformedEnvelope);
                }
                VerifiedPayload::Record(names)
            }
            DecodedPayload::Withdrawal => VerifiedPayload::Withdrawal,
        };

        Ok(VerifiedClaim {
            origin: decoded.origin,
            incarnation: decoded.incarnation,
            seq: decoded.seq,
            expires_at: decoded.expires_at,
            payload,
        })
    }

    /// Verify `wire` against `enclosing` and atomically apply it to `index`.
    ///
    /// Guarantees that no failed verification mutates `index`.
    ///
    /// # Errors
    ///
    /// Returns any [`AuthError`] produced by [`Self::open`], or
    /// [`AuthError::StaleVersion`] if applying the verified claim to `index`
    /// yields a stale or conflicting version outcome.
    pub fn verify_and_apply(
        &self,
        index: &mut NameIndex,
        enclosing: EnclosingLsa,
        wire: &[u8],
        now: u64,
    ) -> Result<VerifiedClaim, AuthError> {
        let claim = self.open(enclosing, wire, now)?;
        match &claim.payload {
            VerifiedPayload::Record(names) => {
                match index.upsert_names(
                    claim.origin,
                    claim.incarnation,
                    claim.seq,
                    claim.expires_at,
                    now,
                    names.clone(),
                ) {
                    NameUpdate::Inserted | NameUpdate::Replaced | NameUpdate::Unchanged => {
                        Ok(claim)
                    }
                    NameUpdate::Expired => Err(AuthError::Expired),
                    NameUpdate::Stale | NameUpdate::ConflictingVersion => {
                        Err(AuthError::StaleVersion)
                    }
                }
            }
            VerifiedPayload::Withdrawal => {
                match index.withdraw(claim.origin, claim.incarnation, claim.seq) {
                    NameWithdraw::Withdrawn => Ok(claim),
                    NameWithdraw::Stale => Err(AuthError::StaleVersion),
                }
            }
        }
    }

    fn allocate_nonce(&mut self) -> Result<u64, AuthError> {
        let seq = self.next_nonce;
        self.next_nonce = seq.checked_add(1).ok_or(AuthError::NonceExhausted)?;
        Ok(seq)
    }

    fn seal_inner(
        &mut self,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
        payload: SealPayload<'_>,
    ) -> Result<Vec<u8>, AuthError> {
        let nonce_seq = self.allocate_nonce()?;
        let mut in_out = encode_inner_body(
            &self.scope_id,
            self.epoch,
            self.local_origin,
            incarnation,
            seq,
            expires_at,
            payload,
        )?;

        let expected_wire_len = OUTER_HEADER_LEN
            .checked_add(in_out.len())
            .and_then(|n| n.checked_add(SIGNATURE_LEN))
            .and_then(|n| n.checked_add(AEAD_TAG_LEN))
            .ok_or(AuthError::RecordTooLarge)?;
        if expected_wire_len > MAX_LSA_NAMES_RECORD {
            return Err(AuthError::RecordTooLarge);
        }

        let sig = self.signer.sign(&in_out);
        in_out.extend_from_slice(sig.as_ref());

        let header =
            encode_outer_header(self.local_origin, self.epoch, self.session_salt, nonce_seq);
        let key = derive_aead_key(
            &self.directory_key,
            &self.session_salt,
            &self.scope_id,
            self.epoch,
            self.local_origin,
        )?;
        key.seal_in_place_append_tag(make_nonce(nonce_seq), aead::Aad::from(&header), &mut in_out)
            .map_err(|_| AuthError::RecordTooLarge)?;

        let mut wire = Vec::with_capacity(OUTER_HEADER_LEN + in_out.len());
        wire.extend_from_slice(&header);
        wire.extend_from_slice(&in_out);
        if wire.len() > MAX_LSA_NAMES_RECORD {
            return Err(AuthError::RecordTooLarge);
        }
        Ok(wire)
    }
}

struct OuterHeader {
    origin: u16,
    epoch: u64,
    session_salt: [u8; 16],
    nonce_seq: u64,
}

fn encode_outer_header(
    origin: u16,
    epoch: u64,
    session_salt: [u8; 16],
    nonce_seq: u64,
) -> [u8; OUTER_HEADER_LEN] {
    let mut header = [0u8; OUTER_HEADER_LEN];
    header[0..4].copy_from_slice(OUTER_MAGIC);
    header[4..6].copy_from_slice(&origin.to_le_bytes());
    header[6..14].copy_from_slice(&epoch.to_le_bytes());
    header[14..30].copy_from_slice(&session_salt);
    header[30..38].copy_from_slice(&nonce_seq.to_le_bytes());
    header
}

fn parse_outer_header(header: &[u8]) -> Result<OuterHeader, AuthError> {
    if header.len() != OUTER_HEADER_LEN || &header[0..4] != OUTER_MAGIC {
        return Err(AuthError::MalformedEnvelope);
    }
    let origin = u16::from_le_bytes(
        header[4..6]
            .try_into()
            .map_err(|_| AuthError::MalformedEnvelope)?,
    );
    let epoch = u64::from_le_bytes(
        header[6..14]
            .try_into()
            .map_err(|_| AuthError::MalformedEnvelope)?,
    );
    let session_salt: [u8; 16] = header[14..30]
        .try_into()
        .map_err(|_| AuthError::MalformedEnvelope)?;
    let nonce_seq = u64::from_le_bytes(
        header[30..38]
            .try_into()
            .map_err(|_| AuthError::MalformedEnvelope)?,
    );
    if nonce_seq == 0 {
        return Err(AuthError::MalformedEnvelope);
    }
    Ok(OuterHeader {
        origin,
        epoch,
        session_salt,
        nonce_seq,
    })
}

fn derive_aead_key(
    directory_key: &[u8; 32],
    session_salt: &[u8; 16],
    scope_id: &str,
    epoch: u64,
    origin: u16,
) -> Result<aead::LessSafeKey, AuthError> {
    let scope_len = u16::try_from(scope_id.len())
        .map_err(|_| AuthError::InvalidConfig("scope_id exceeds u16 length"))?
        .to_le_bytes();
    let epoch_bytes = epoch.to_le_bytes();
    let origin_bytes = origin.to_le_bytes();
    let info = [
        HKDF_INFO_DOMAIN,
        scope_len.as_slice(),
        scope_id.as_bytes(),
        epoch_bytes.as_slice(),
        origin_bytes.as_slice(),
    ];
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, session_salt).extract(directory_key);
    let okm = prk
        .expand(&info, &aead::CHACHA20_POLY1305)
        .map_err(|_| AuthError::InvalidConfig("HKDF key derivation failed"))?;
    Ok(aead::LessSafeKey::new(aead::UnboundKey::from(okm)))
}

fn make_nonce(nonce_seq: u64) -> aead::Nonce {
    let mut nonce = [0u8; 12];
    nonce[4..12].copy_from_slice(&nonce_seq.to_le_bytes());
    aead::Nonce::assume_unique_for_key(nonce)
}

fn encode_inner_body(
    scope_id: &str,
    epoch: u64,
    origin: u16,
    incarnation: u64,
    seq: u64,
    expires_at: u64,
    payload: SealPayload<'_>,
) -> Result<Vec<u8>, AuthError> {
    let scope_len = u16::try_from(scope_id.len())
        .map_err(|_| AuthError::InvalidConfig("scope_id exceeds u16 length"))?;
    let mut body = Vec::with_capacity(64 + scope_id.len());
    body.extend_from_slice(INNER_MAGIC);
    body.extend_from_slice(&scope_len.to_le_bytes());
    body.extend_from_slice(scope_id.as_bytes());
    body.extend_from_slice(&epoch.to_le_bytes());
    body.extend_from_slice(&origin.to_le_bytes());
    body.extend_from_slice(&incarnation.to_le_bytes());
    body.extend_from_slice(&seq.to_le_bytes());
    body.extend_from_slice(&expires_at.to_le_bytes());
    match payload {
        SealPayload::Record(names) => {
            body.push(PAYLOAD_KIND_RECORD);
            push_label_u8(&mut body, names.primary())?;
            let alias_count =
                u8::try_from(names.aliases().len()).map_err(|_| NameError::TooManyAliases {
                    count: names.aliases().len(),
                })?;
            body.push(alias_count);
            for alias in names.aliases() {
                push_label_u8(&mut body, alias)?;
            }
        }
        SealPayload::Withdrawal => {
            body.push(PAYLOAD_KIND_WITHDRAWAL);
        }
    }
    Ok(body)
}

fn push_label_u8(out: &mut Vec<u8>, label: &str) -> Result<(), AuthError> {
    let len =
        u8::try_from(label.len()).map_err(|_| NameError::LabelTooLong { len: label.len() })?;
    out.push(len);
    out.extend_from_slice(label.as_bytes());
    Ok(())
}

enum DecodedPayload<'a> {
    Record {
        primary: &'a str,
        aliases: Vec<&'a str>,
    },
    Withdrawal,
}

struct DecodedInnerBody<'a> {
    scope_id: &'a str,
    epoch: u64,
    origin: u16,
    incarnation: u64,
    seq: u64,
    expires_at: u64,
    payload: DecodedPayload<'a>,
}

fn decode_inner_body(body: &[u8]) -> Result<DecodedInnerBody<'_>, AuthError> {
    let mut cursor = BodyCursor::new(body);
    let magic = cursor.read_bytes(INNER_MAGIC.len())?;
    if magic != INNER_MAGIC {
        return Err(AuthError::MalformedEnvelope);
    }
    let scope_id = cursor.read_str_u16_le()?;
    let epoch = cursor.read_u64_le()?;
    let origin = cursor.read_u16_le()?;
    let incarnation = cursor.read_u64_le()?;
    let seq = cursor.read_u64_le()?;
    let expires_at = cursor.read_u64_le()?;
    let payload_kind = cursor.read_u8()?;

    let payload = match payload_kind {
        PAYLOAD_KIND_RECORD => {
            let primary = cursor.read_str_u8()?;
            let alias_count = usize::from(cursor.read_u8()?);
            if alias_count > MAX_ALIASES {
                return Err(AuthError::InvalidNames(NameError::TooManyAliases {
                    count: alias_count,
                }));
            }
            let mut aliases = Vec::with_capacity(alias_count);
            for _ in 0..alias_count {
                aliases.push(cursor.read_str_u8()?);
            }
            if !cursor.is_empty() {
                return Err(AuthError::MalformedEnvelope);
            }
            DecodedPayload::Record { primary, aliases }
        }
        PAYLOAD_KIND_WITHDRAWAL => {
            if !cursor.is_empty() {
                return Err(AuthError::MalformedEnvelope);
            }
            DecodedPayload::Withdrawal
        }
        _ => return Err(AuthError::MalformedEnvelope),
    };

    Ok(DecodedInnerBody {
        scope_id,
        epoch,
        origin,
        incarnation,
        seq,
        expires_at,
        payload,
    })
}

struct BodyCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> BodyCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], AuthError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(AuthError::MalformedEnvelope)?;
        if end > self.bytes.len() {
            return Err(AuthError::MalformedEnvelope);
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, AuthError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16_le(&mut self) -> Result<u16, AuthError> {
        let bytes: [u8; 2] = self
            .read_bytes(2)?
            .try_into()
            .map_err(|_| AuthError::MalformedEnvelope)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn read_u64_le(&mut self) -> Result<u64, AuthError> {
        let bytes: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| AuthError::MalformedEnvelope)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_str_u8(&mut self) -> Result<&'a str, AuthError> {
        let len = usize::from(self.read_u8()?);
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes).map_err(|_| AuthError::MalformedEnvelope)
    }

    fn read_str_u16_le(&mut self) -> Result<&'a str, AuthError> {
        let len = usize::from(self.read_u16_le()?);
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes).map_err(|_| AuthError::MalformedEnvelope)
    }
}

#[cfg(test)]
#[path = "auth_test.rs"]
mod tests;
