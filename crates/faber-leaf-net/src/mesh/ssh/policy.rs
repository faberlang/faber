//! Per-peer SSH transport pinning policy, monotonic generations, and
//! connection provenance authorization for `faber:mesh`.

use super::profile::SshDialProfile;
use crate::mesh::types::ConnProvenance;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Direction/role for an SSH-pinned peer link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshLinkRole {
    /// Outbound `/usr/bin/ssh` client dialing a remote `faber-mesh` subsystem.
    Dial,
    /// Inbound local Unix domain socket dedicated to one remote peer's SSH ingress.
    Ingress,
}

/// Authorized SSH link target pinned to a peer ID.
#[derive(Clone, PartialEq, Eq)]
pub enum SshPeerTarget {
    /// Outbound SSH client profile.
    Dial(SshDialProfile),
    /// Inbound local peer-specific Unix socket binding.
    Ingress { socket_path: PathBuf },
}

impl SshPeerTarget {
    /// Validate and construct an [`SshPeerTarget::Ingress`] target.
    ///
    /// # Errors
    ///
    /// Returns [`SshPolicyError::InvalidSocketPath`] if `socket_path` is empty,
    /// relative, ends with `/`, contains `~`, control bytes (including NUL),
    /// empty segments, `.`, or `..`.
    pub fn ingress(socket_path: impl AsRef<Path>) -> Result<Self, SshPolicyError> {
        let validated = validate_ingress_socket_path(socket_path.as_ref())?;
        Ok(Self::Ingress {
            socket_path: validated,
        })
    }

    /// Validate that `path` is a clean absolute Unix socket file path.
    ///
    /// # Errors
    ///
    /// Returns [`SshPolicyError::InvalidSocketPath`] when the path is non-UTF-8,
    /// empty, relative, directory-terminated, or contains `~`, control bytes,
    /// empty segments, `.`, or `..`.
    pub fn validate_ingress_socket_path(path: &Path) -> Result<PathBuf, SshPolicyError> {
        validate_ingress_socket_path(path)
    }

    /// Link role corresponding to this target variant.
    #[must_use]
    pub const fn role(&self) -> SshLinkRole {
        match self {
            Self::Dial(_) => SshLinkRole::Dial,
            Self::Ingress { .. } => SshLinkRole::Ingress,
        }
    }
}

impl fmt::Debug for SshPeerTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dial(profile) => f.debug_tuple("Dial").field(profile).finish(),
            Self::Ingress { .. } => f
                .debug_struct("Ingress")
                .field("socket_path", &"<redacted>")
                .finish(),
        }
    }
}

/// Active SSH pinning policy installed for one peer ID.
#[derive(Clone, PartialEq, Eq)]
pub struct SshPeerPolicy {
    pub peer_id: u16,
    pub generation: u64,
    pub target: SshPeerTarget,
    pub active_attempt_id: Option<u64>,
}

impl SshPeerPolicy {
    /// Link role required by this policy.
    #[must_use]
    pub const fn role(&self) -> SshLinkRole {
        self.target.role()
    }
}

impl fmt::Debug for SshPeerPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshPeerPolicy")
            .field("peer_id", &self.peer_id)
            .field("generation", &self.generation)
            .field("target", &self.target)
            .field("active_attempt_id", &self.active_attempt_id)
            .finish()
    }
}

/// Outcome of configuring an SSH peer policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshConfigureOutcome {
    /// New policy installed with a freshly allocated monotonic generation.
    Installed { generation: u64 },
    /// Identical policy was already installed; existing generation and link stay intact.
    AlreadyConfigured { generation: u64 },
}

impl SshConfigureOutcome {
    /// Policy generation associated with this outcome.
    #[must_use]
    pub const fn generation(self) -> u64 {
        match self {
            Self::Installed { generation } | Self::AlreadyConfigured { generation } => generation,
        }
    }
}

/// Redacted error returned by SSH policy preflight and table operations.
///
/// Both [`fmt::Display`] and [`fmt::Debug`] emit static category messages and
/// never embed caller-supplied paths, endpoints, or secrets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshPolicyError {
    /// Peer ID matches the local node ID.
    SelfPeer,
    /// Ingress socket path is missing, relative, malformed, or contains unsafe segments.
    InvalidSocketPath,
    /// Peer already has a conflicting SSH role or target; explicit `DropLink` is required first.
    RoleConflict,
}

impl fmt::Display for SshPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::SelfPeer => "cannot configure ssh link to local node id",
            Self::InvalidSocketPath => "ssh ingress socket path must be a clean absolute path",
            Self::RoleConflict => "peer already has a conflicting ssh link policy; drop link first",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for SshPolicyError {}

/// Node-owned table of SSH-pinned peer policies kept separate from `desired_peers`.
///
/// Monotonic `generation` and `attempt_id` counters never reset when policies
/// are removed or replaced, ensuring late completions from prior generations
/// or superseded attempts can never authorize a peer link.
#[derive(Debug)]
pub struct SshPolicyTable {
    policies: HashMap<u16, SshPeerPolicy>,
    next_generation: u64,
    next_attempt_id: u64,
}

impl Default for SshPolicyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SshPolicyTable {
    /// Create an empty policy table with monotonic counters starting at `1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policies: HashMap::new(),
            next_generation: 1,
            next_attempt_id: 1,
        }
    }

    /// Look up the active SSH policy for `peer_id`.
    #[must_use]
    pub fn get(&self, peer_id: u16) -> Option<&SshPeerPolicy> {
        self.policies.get(&peer_id)
    }

    /// Whether `peer_id` is currently pinned to an SSH requirement.
    #[must_use]
    pub fn is_protected(&self, peer_id: u16) -> bool {
        self.policies.contains_key(&peer_id)
    }

    /// Number of SSH-protected peers currently configured.
    #[must_use]
    pub fn len(&self) -> usize {
        self.policies.len()
    }

    /// Whether no SSH-protected peers are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.policies.is_empty()
    }

    /// Iterate over all active `(peer_id, policy)` entries.
    pub fn iter(&self) -> impl Iterator<Item = (&u16, &SshPeerPolicy)> {
        self.policies.iter()
    }

    /// Allocate a distinct monotonic `attempt_id` for a `Dial`-pinned peer and
    /// record it as `active_attempt_id`.
    ///
    /// Returns `Some((generation, attempt_id))` when `peer_id` has a `Dial`
    /// policy, or `None` when `peer_id` is absent or configured for `Ingress`.
    pub fn allocate_attempt(&mut self, peer_id: u16) -> Option<(u64, u64)> {
        let policy = self.policies.get_mut(&peer_id)?;
        if !matches!(policy.target, SshPeerTarget::Dial(_)) {
            return None;
        }
        let attempt_id = self.next_attempt_id;
        self.next_attempt_id = self.next_attempt_id.saturating_add(1);
        policy.active_attempt_id = Some(attempt_id);
        Some((policy.generation, attempt_id))
    }

    /// Clear `active_attempt_id` if it still matches `attempt_id`.
    pub fn clear_attempt(&mut self, peer_id: u16, attempt_id: u64) -> bool {
        let Some(policy) = self.policies.get_mut(&peer_id) else {
            return false;
        };
        if policy.active_attempt_id == Some(attempt_id) {
            policy.active_attempt_id = None;
            return true;
        }
        false
    }

    /// Install or verify idempotent reuse of an SSH policy for `peer_id`.
    ///
    /// # Errors
    ///
    /// Returns [`SshPolicyError::InvalidSocketPath`] if `target` is an
    /// `Ingress` variant with an invalid socket path, or
    /// [`SshPolicyError::RoleConflict`] if `peer_id` already has a different
    /// SSH policy.
    pub fn configure(
        &mut self,
        peer_id: u16,
        target: SshPeerTarget,
    ) -> Result<SshConfigureOutcome, SshPolicyError> {
        if let SshPeerTarget::Ingress { ref socket_path } = target {
            validate_ingress_socket_path(socket_path)?;
        }
        if let Some(existing) = self.policies.get(&peer_id) {
            if existing.target == target {
                return Ok(SshConfigureOutcome::AlreadyConfigured {
                    generation: existing.generation,
                });
            }
            return Err(SshPolicyError::RoleConflict);
        }
        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        self.policies.insert(
            peer_id,
            SshPeerPolicy {
                peer_id,
                generation,
                target,
                active_attempt_id: None,
            },
        );
        Ok(SshConfigureOutcome::Installed { generation })
    }

    /// Remove the SSH policy for `peer_id` on explicit `DropLink` or shutdown.
    ///
    /// Never resets `next_generation` or `next_attempt_id`.
    pub fn remove(&mut self, peer_id: u16) -> Option<SshPeerPolicy> {
        self.policies.remove(&peer_id)
    }

    /// Clear all active policies on node shutdown without resetting monotonic counters.
    pub fn clear(&mut self) {
        self.policies.clear();
    }

    /// Authorize whether a connection with local `provenance` may establish a
    /// mesh link claiming `peer_id`.
    #[must_use]
    pub(in crate::mesh) fn validate_hello_provenance(
        &self,
        peer_id: u16,
        provenance: ConnProvenance,
    ) -> bool {
        match self.policies.get(&peer_id) {
            Some(policy) => match (&policy.target, provenance) {
                (
                    SshPeerTarget::Dial(_),
                    ConnProvenance::SshDial {
                        peer_id: prov_peer,
                        generation,
                        attempt_id,
                    },
                ) => {
                    prov_peer == peer_id
                        && generation == policy.generation
                        && policy.active_attempt_id == Some(attempt_id)
                }
                (
                    SshPeerTarget::Ingress { .. },
                    ConnProvenance::SshIngress {
                        peer_id: prov_peer,
                        generation,
                    },
                ) => prov_peer == peer_id && generation == policy.generation,
                _ => false,
            },
            None => matches!(provenance, ConnProvenance::Ordinary),
        }
    }
}

fn validate_ingress_socket_path(path: &Path) -> Result<PathBuf, SshPolicyError> {
    let raw = path.to_str().ok_or(SshPolicyError::InvalidSocketPath)?;
    if raw.is_empty()
        || !raw.starts_with('/')
        || raw.ends_with('/')
        || raw.contains('~')
        || raw.chars().any(char::is_control)
        || raw
            .split('/')
            .skip(1)
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(SshPolicyError::InvalidSocketPath);
    }
    Ok(PathBuf::from(raw))
}

#[cfg(test)]
#[path = "policy_test.rs"]
mod policy_tests;
