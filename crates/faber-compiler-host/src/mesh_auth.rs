//! Host-provisioned end-to-end Mesh identities. Public keys are pinned to
//! runtime incarnations independently of incoming packets. Relays see only
//! signed opaque bytes and are not trusted to assert their sender.
use crate::agent_address::{MAX_ENVELOPE_BYTES, RuntimeId};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{self, KeyPair};
use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 4] = b"FMA1";
const PREFIX: usize = 64;
const SIGNATURE: usize = 64;
const LIFETIME_SECS: u64 = 60;
pub(crate) const MAX_AUTH_BYTES: usize = MAX_ENVELOPE_BYTES + PREFIX + SIGNATURE;

/// The seed and pins come from the embedding host's provisioning mechanism.
/// Use a distinct signing key for every runtime incarnation. Do not share the
/// private seed with peers or relays; rotate pins when a runtime restarts.
pub struct MeshIdentity {
    local: RuntimeId,
    signer: signature::Ed25519KeyPair,
    peers: HashMap<RuntimeId, [u8; 32]>,
}

impl MeshIdentity {
    pub fn new(
        local: RuntimeId,
        seed: &[u8; 32],
        peers: Vec<(RuntimeId, [u8; 32])>,
    ) -> Result<Self, String> {
        let signer = signature::Ed25519KeyPair::from_seed_unchecked(seed)
            .map_err(|_| "invalid signing identity")?;
        let mut unique = HashSet::new();
        unique.insert(signer.public_key().as_ref().to_vec());
        let mut pins = HashMap::new();
        for (runtime, key) in peers {
            if runtime == local
                || !unique.insert(key.to_vec())
                || pins.insert(runtime, key).is_some()
            {
                return Err("duplicate runtime or public key".into());
            }
        }
        Ok(Self {
            local,
            signer,
            peers: pins,
        })
    }

    pub fn local(&self) -> &RuntimeId {
        &self.local
    }

    pub fn public_key(&self) -> [u8; 32] {
        self.signer
            .public_key()
            .as_ref()
            .try_into()
            .expect("Ed25519 public key")
    }

    pub(crate) fn revoke(&mut self, peer: &RuntimeId) -> bool {
        self.peers.remove(peer).is_some()
    }

    pub(crate) fn has_peer(&self, peer: &RuntimeId) -> bool {
        peer == &self.local || self.peers.contains_key(peer)
    }

    pub(crate) fn seal(&self, destination: &RuntimeId, payload: &[u8]) -> Result<Vec<u8>, String> {
        if !self.has_peer(destination) {
            return Err("untrusted destination runtime".into());
        }
        if payload.len() > MAX_ENVELOPE_BYTES {
            return Err("envelope too large".into());
        }
        let mut wire = Vec::with_capacity(PREFIX + payload.len() + SIGNATURE);
        wire.extend_from_slice(MAGIC);
        wire.extend_from_slice(self.local.as_str().as_bytes());
        let expires = now()?.checked_add(LIFETIME_SECS).ok_or("clock overflow")?;
        wire.extend_from_slice(&expires.to_be_bytes());
        let mut nonce = [0; 16];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| "nonce unavailable")?;
        wire.extend_from_slice(&nonce);
        wire.extend_from_slice(payload);
        wire.extend_from_slice(self.signer.sign(&wire).as_ref());
        Ok(wire)
    }

    pub(crate) fn open<'a>(
        &self,
        wire: &'a [u8],
    ) -> Result<(RuntimeId, [u8; 16], u64, &'a [u8]), String> {
        if wire.len() < PREFIX + SIGNATURE || wire.len() > MAX_AUTH_BYTES || &wire[..4] != MAGIC {
            return Err("invalid authenticated envelope".into());
        }
        let source =
            std::str::from_utf8(&wire[4..40]).map_err(|_| "invalid authenticated envelope")?;
        let source = RuntimeId::parse(source)?;
        let key = if source == self.local {
            self.public_key()
        } else {
            *self.peers.get(&source).ok_or("unknown peer identity")?
        };
        let split = wire.len() - SIGNATURE;
        signature::UnparsedPublicKey::new(&signature::ED25519, key)
            .verify(&wire[..split], &wire[split..])
            .map_err(|_| "peer authentication failed")?;
        let expires = u64::from_be_bytes(wire[40..48].try_into().map_err(|_| "invalid expiry")?);
        let current = now()?;
        if expires <= current || expires > current.saturating_add(LIFETIME_SECS + 30) {
            return Err("expired or future envelope".into());
        }
        let nonce = wire[48..64].try_into().map_err(|_| "invalid nonce")?;
        Ok((source, nonce, expires, &wire[PREFIX..split]))
    }
}

pub(crate) fn now() -> Result<u64, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .map_err(|_| "clock unavailable".into())
}
