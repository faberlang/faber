//! Peer-specific Unix domain socket ingress listener table for `faber:mesh` SSH links.
//!
//! Each binding strictly preflight-checks the parent directory (`0700`, owned by
//! the current service user, real directory without symlinks), refuses to bind
//! over or remove any pre-existing filesystem entry, sets `0600` permissions on
//! the bound socket, records its `(st_dev, st_ino)` identity for safe cleanup,
//! and isolates reactor events behind a dedicated monotonic token namespace.

use super::policy::SshPeerTarget;
use crate::mesh::types::SSH_INGRESS_TOKEN_BIT;
use faber_channel_wire::reactor::Reactor;
use faber_channel_wire::sys::{current_uid, set_nonblocking};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};

/// Maximum incoming connections accepted from one SSH ingress socket per reactor turn.
pub const MAX_SSH_INGRESS_ACCEPTS_PER_TURN: usize = 16;

/// Maximum simultaneous un-handshaked `PendingAccept` candidates retained per SSH ingress binding.
pub const MAX_PENDING_SSH_INGRESS_PER_PEER: usize = 4;

/// Redacted error returned when binding or registering a peer-specific SSH ingress Unix socket.
///
/// Both [`fmt::Display`] and [`fmt::Debug`] emit static category messages and
/// never embed caller-supplied paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshIngressError {
    /// Socket path failed clean-path validation.
    InvalidSocketPath,
    /// Socket path or its canonical alias is already bound by another peer on this node.
    PathAlreadyBound,
    /// Immediate parent directory does not exist.
    ParentMissing,
    /// Immediate parent directory is a symlink or non-directory object.
    ParentNotDirectory,
    /// Immediate parent directory is not owned by the current service user.
    ParentWrongOwner,
    /// Immediate parent directory does not have exact `0700` permissions.
    ParentUnsafePermissions,
    /// Target socket path already exists (pre-existing objects are never unlinked or overwritten).
    PathAlreadyExists,
    /// Failed to inspect filesystem metadata for the parent directory or socket path.
    MetadataFailed,
    /// Failed to bind or configure non-blocking mode on the Unix domain socket.
    BindFailed,
    /// Failed to apply or verify exact `0600` permissions on the bound socket.
    PermissionFailed,
    /// Monotonic ingress reactor token sequence exhausted.
    TokenExhausted,
}

impl fmt::Display for SshIngressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::InvalidSocketPath => "ssh ingress socket path must be a clean absolute path",
            Self::PathAlreadyBound => "ssh ingress socket path already bound",
            Self::ParentMissing => "ssh ingress parent directory does not exist",
            Self::ParentNotDirectory => "ssh ingress parent directory must be a real directory",
            Self::ParentWrongOwner => {
                "ssh ingress parent directory must be owned by current service user"
            }
            Self::ParentUnsafePermissions => {
                "ssh ingress parent directory must have exact 0700 permissions"
            }
            Self::PathAlreadyExists => "ssh ingress socket path already exists",
            Self::MetadataFailed => "failed to inspect ssh ingress socket metadata",
            Self::BindFailed => "failed to bind ssh ingress unix socket",
            Self::PermissionFailed => "failed to set 0600 permissions on ssh ingress socket",
            Self::TokenExhausted => "ssh ingress reactor token space exhausted",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for SshIngressError {}

/// Unlink `path` only if it is currently a Unix socket matching `expected_fs_id` `(st_dev, st_ino)`.
///
/// Foreign files, symlinks, directories, and replacement sockets with a different
/// inode or device are always preserved untouched.
pub(in crate::mesh) fn remove_verified_socket(path: &Path, expected_fs_id: (u64, u64)) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if !meta.file_type().is_socket() {
        return;
    }
    if (meta.dev(), meta.ino()) != expected_fs_id {
        return;
    }
    drop(std::fs::remove_file(path));
}

/// Active peer-specific Unix domain socket ingress listener bound to one expected `peer_id`.
pub struct SshIngressBinding {
    pub peer_id: u16,
    pub generation: u64,
    pub token: u64,
    listener: Option<UnixListener>,
    pub socket_path: PathBuf,
    canonical_path: PathBuf,
    pub fs_id: (u64, u64),
    cleaned: bool,
}

impl SshIngressBinding {
    pub(in crate::mesh) fn listener(&self) -> Option<&UnixListener> {
        self.listener.as_ref()
    }

    pub(in crate::mesh) fn as_raw_fd(&self) -> Option<RawFd> {
        self.listener.as_ref().map(AsRawFd::as_raw_fd)
    }

    /// Close the listening socket and remove the filesystem entry only if its `(st_dev, st_ino)` matches.
    pub(in crate::mesh) fn cleanup(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;
        drop(self.listener.take());
        remove_verified_socket(&self.socket_path, self.fs_id);
    }
}

impl Drop for SshIngressBinding {
    fn drop(&mut self) {
        self.cleanup();
    }
}

impl fmt::Debug for SshIngressBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshIngressBinding")
            .field("peer_id", &self.peer_id)
            .field("generation", &self.generation)
            .field("token", &self.token)
            .field("socket_path", &"<redacted>")
            .field("fs_id", &self.fs_id)
            .field("active", &self.listener.is_some())
            .finish()
    }
}

/// Bound but not yet committed SSH ingress listener; drops and unlinks safely on early rollback.
pub(in crate::mesh) struct PreparedSshIngress {
    peer_id: u16,
    token: u64,
    listener: Option<UnixListener>,
    socket_path: PathBuf,
    canonical_path: PathBuf,
    fs_id: (u64, u64),
    committed: bool,
}

impl PreparedSshIngress {
    pub(in crate::mesh) fn as_raw_fd(&self) -> RawFd {
        self.listener.as_ref().map_or(-1, AsRawFd::as_raw_fd)
    }

    pub(in crate::mesh) const fn token(&self) -> u64 {
        self.token
    }
}

impl Drop for PreparedSshIngress {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        drop(self.listener.take());
        remove_verified_socket(&self.socket_path, self.fs_id);
    }
}

/// Node-owned registry of active peer-specific SSH ingress Unix socket listeners.
#[derive(Debug)]
pub struct SshIngressTable {
    next_seq: u64,
    by_token: HashMap<u64, SshIngressBinding>,
    by_peer: HashMap<u16, u64>,
    occupied_raw: HashSet<PathBuf>,
    occupied_canonical: HashSet<PathBuf>,
}

impl Default for SshIngressTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SshIngressTable {
    /// Create an empty SSH ingress listener table with monotonic token sequence starting at `1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_seq: 1,
            by_token: HashMap::new(),
            by_peer: HashMap::new(),
            occupied_raw: HashSet::new(),
            occupied_canonical: HashSet::new(),
        }
    }

    /// Number of active SSH ingress listeners on this node.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_token.len()
    }

    /// Whether no SSH ingress listeners are currently bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_token.is_empty()
    }

    /// Whether `peer_id` currently owns a bound SSH ingress listener.
    #[must_use]
    pub fn has_peer(&self, peer_id: u16) -> bool {
        self.by_peer.contains_key(&peer_id)
    }

    /// Look up the active ingress binding for `peer_id`.
    #[must_use]
    pub fn get_by_peer(&self, peer_id: u16) -> Option<&SshIngressBinding> {
        let token = self.by_peer.get(&peer_id)?;
        self.by_token.get(token)
    }

    /// Look up the active ingress binding for reactor `token`.
    #[must_use]
    pub fn get_by_token(&self, token: u64) -> Option<&SshIngressBinding> {
        self.by_token.get(&token)
    }

    /// Whether `raw_path` matches any active ingress socket path before filesystem inspection.
    #[must_use]
    pub fn is_raw_path_occupied(&self, raw_path: &Path) -> bool {
        self.occupied_raw.contains(raw_path) || self.occupied_canonical.contains(raw_path)
    }

    fn is_path_occupied(&self, raw_path: &Path, canonical_path: &Path) -> bool {
        self.occupied_raw.contains(raw_path)
            || self.occupied_canonical.contains(raw_path)
            || self.occupied_raw.contains(canonical_path)
            || self.occupied_canonical.contains(canonical_path)
    }

    /// Validate parent directory permissions/ownership, refuse any pre-existing path,
    /// bind a `0600` non-blocking Unix listener, and allocate a monotonic reactor token.
    ///
    /// # Errors
    ///
    /// Returns [`SshIngressError`] without modifying any pre-existing filesystem entry
    /// or mutating table state if validation or binding fails.
    pub(in crate::mesh) fn prepare_bind(
        &mut self,
        peer_id: u16,
        socket_path: &Path,
    ) -> Result<PreparedSshIngress, SshIngressError> {
        let validated = SshPeerTarget::validate_ingress_socket_path(socket_path)
            .map_err(|_| SshIngressError::InvalidSocketPath)?;
        if self.is_raw_path_occupied(&validated) {
            return Err(SshIngressError::PathAlreadyBound);
        }
        let parent = validated
            .parent()
            .ok_or(SshIngressError::InvalidSocketPath)?;
        let file_name = validated
            .file_name()
            .ok_or(SshIngressError::InvalidSocketPath)?;

        let parent_meta = std::fs::symlink_metadata(parent).map_err(|err| {
            if err.kind() == io::ErrorKind::NotFound {
                SshIngressError::ParentMissing
            } else {
                SshIngressError::MetadataFailed
            }
        })?;
        if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
            return Err(SshIngressError::ParentNotDirectory);
        }
        if parent_meta.uid() != current_uid() {
            return Err(SshIngressError::ParentWrongOwner);
        }
        if (parent_meta.mode() & 0o777) != 0o700 {
            return Err(SshIngressError::ParentUnsafePermissions);
        }

        let canonical_parent =
            std::fs::canonicalize(parent).map_err(|_| SshIngressError::MetadataFailed)?;
        let canonical_path = canonical_parent.join(file_name);
        if self.is_path_occupied(&validated, &canonical_path) {
            return Err(SshIngressError::PathAlreadyBound);
        }

        match std::fs::symlink_metadata(&validated) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Ok(_) => return Err(SshIngressError::PathAlreadyExists),
            Err(_) => return Err(SshIngressError::MetadataFailed),
        }

        if self.next_seq >= SSH_INGRESS_TOKEN_BIT {
            return Err(SshIngressError::TokenExhausted);
        }

        let listener = UnixListener::bind(&validated).map_err(|err| {
            if err.kind() == io::ErrorKind::AddrInUse || err.kind() == io::ErrorKind::AlreadyExists
            {
                SshIngressError::PathAlreadyExists
            } else {
                SshIngressError::BindFailed
            }
        })?;

        let bound_meta = match std::fs::symlink_metadata(&validated) {
            Ok(meta) if meta.file_type().is_socket() => meta,
            _ => {
                drop(listener);
                return Err(SshIngressError::MetadataFailed);
            }
        };
        let fs_id = (bound_meta.dev(), bound_meta.ino());

        if set_nonblocking(listener.as_raw_fd()).is_err() {
            drop(listener);
            remove_verified_socket(&validated, fs_id);
            return Err(SshIngressError::BindFailed);
        }
        if std::fs::set_permissions(&validated, std::fs::Permissions::from_mode(0o600)).is_err() {
            drop(listener);
            remove_verified_socket(&validated, fs_id);
            return Err(SshIngressError::PermissionFailed);
        }
        let verified_perms = std::fs::symlink_metadata(&validated).is_ok_and(|meta| {
            meta.file_type().is_socket()
                && (meta.dev(), meta.ino()) == fs_id
                && (meta.mode() & 0o777) == 0o600
        });
        if !verified_perms {
            drop(listener);
            remove_verified_socket(&validated, fs_id);
            return Err(SshIngressError::PermissionFailed);
        }

        let token = SSH_INGRESS_TOKEN_BIT | self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);

        Ok(PreparedSshIngress {
            peer_id,
            token,
            listener: Some(listener),
            socket_path: validated,
            canonical_path,
            fs_id,
            committed: false,
        })
    }

    /// Commit a reactor-registered [`PreparedSshIngress`] under policy `generation`.
    pub(in crate::mesh) fn commit(&mut self, mut prepared: PreparedSshIngress, generation: u64) {
        prepared.committed = true;
        let listener = prepared.listener.take();
        let socket_path = std::mem::take(&mut prepared.socket_path);
        let canonical_path = std::mem::take(&mut prepared.canonical_path);
        let peer_id = prepared.peer_id;
        let token = prepared.token;
        let fs_id = prepared.fs_id;

        self.occupied_raw.insert(socket_path.clone());
        self.occupied_canonical.insert(canonical_path.clone());
        self.by_peer.insert(peer_id, token);
        self.by_token.insert(
            token,
            SshIngressBinding {
                peer_id,
                generation,
                token,
                listener,
                socket_path,
                canonical_path,
                fs_id,
                cleaned: false,
            },
        );
    }

    /// Unregister `peer_id`'s ingress listener from `reactor` first, then close and
    /// unlink only its verified `(st_dev, st_ino)` socket.
    pub(in crate::mesh) fn unregister_and_remove(
        &mut self,
        peer_id: u16,
        reactor: &mut Reactor,
    ) -> bool {
        let Some(token) = self.by_peer.remove(&peer_id) else {
            return false;
        };
        let Some(mut binding) = self.by_token.remove(&token) else {
            return false;
        };
        self.occupied_raw.remove(&binding.socket_path);
        self.occupied_canonical.remove(&binding.canonical_path);
        if let Some(fd) = binding.as_raw_fd() {
            reactor.del_read(fd);
        }
        binding.cleanup();
        true
    }

    /// Unregister all ingress listeners from `reactor`, close them, and unlink only
    /// verified `(st_dev, st_ino)` sockets without resetting monotonic token counters.
    pub(in crate::mesh) fn unregister_and_clear(&mut self, reactor: &mut Reactor) {
        self.by_peer.clear();
        self.occupied_raw.clear();
        self.occupied_canonical.clear();
        for (_, mut binding) in self.by_token.drain() {
            if let Some(fd) = binding.as_raw_fd() {
                reactor.del_read(fd);
            }
            binding.cleanup();
        }
    }
}

#[cfg(test)]
#[path = "ingress_test.rs"]
mod ingress_tests;
