//! Isolated v2 physical IR cache namespace and two-lock concurrency contract.
//!
//! All v2 state lives under [`STORE_V2_RELATIVE_ROOT`] (`target/faber/ir/v2`), physically
//! separate from legacy v1 (`target/faber/ir/v1`). Old v1 compilers never read or mutate v2, and
//! v2 operations never mutate v1 — alternating old and new compiler invocations against the same
//! checkout cannot corrupt either store.
//!
//! # On-disk layout (no `pins/` directory)
//!
//! - `lifetime.lock`: stable advisory lockfile, never unlinked or recreated while live.
//! - `commit.lock`: stable advisory lockfile, never unlinked or recreated while live.
//! - `blobs/` and `tmp/`: immutable content-addressed blobs and same-filesystem staging (shared
//!   implementation with [`BlobStore`]).
//! - `generations/<generation_id>.json`: immutable verified [`GenerationManifest`] files.
//! - `head.json`: versioned [`HeadPointerV2`] stamped with [`STORE_V2_SCHEMA_VERSION`] (`2`).
//!
//! Pure v2 reads acquire `lifetime.lock` shared via a read-only file handle and perform **zero
//! disk writes** — no `pins/*.json` creation, no temp files, no `sync_all`, no rename, and no
//! unlink. Crashed readers leave zero stale pin files because the OS kernel releases advisory
//! locks automatically on process exit.
//!
//! # Two-lock ordering contract
//!
//! 1. **Lifetime lock (`lifetime.lock`)** is always acquired **first**:
//!    - Readers and publishers acquire it **shared** ([`LifetimeSharedLease`]) and hold it
//!      through last use.
//!    - Garbage collection and explicit clean acquire it **exclusively**
//!      ([`LifetimeExclusiveLease`]) via non-blocking `try_lock()`.
//!    - A shared lock is **never** upgraded to exclusive.
//! 2. **Commit lock (`commit.lock`)** is always acquired **second** (after `lifetime.lock`),
//!    exclusively ([`CommitLockGuard`]), and held briefly solely for head compare-and-swap and
//!    admission checks.
//!
//! Because publishers keep their shared `lifetime.lock` while briefly acquiring exclusive
//! `commit.lock`, lookup -> lazy-reload -> publish sequences on the same thread or process never
//! self-deadlock.
//!
//! # Platform lock semantics (POSIX vs. Windows)
//!
//! - **POSIX (`flock(2)`):** Advisory locks attach to the open file description (`struct file`),
//!   not the PID or thread. Each lease opens its own dedicated [`File`] handle, so independent
//!   handles in the same process contend accurately (`WouldBlock`). Relocking an open handle
//!   from shared to exclusive is avoided by never exposing the underlying [`File`]. Read-only
//!   (`O_RDONLY`) handles support shared and exclusive `flock(2)` locks, so warm reads and
//!   contention probes work even on read-only directories/files.
//! - **Windows (`LockFileEx`):** Advisory byte-range locks are associated with the file handle
//!   and process, and relocking or overlapping locks on the same handle have platform-specific
//!   behavior (see `std::fs::File::try_lock`). Keeping one immutable lock mode per open [`File`],
//!   never upgrading, and acquiring `lifetime.lock` before `commit.lock` maintains identical
//!   ordering semantics. Shared locks require only `GENERIC_READ` (`OpenOptions::read(true)`);
//!   exclusive locks require `GENERIC_WRITE` (`OpenOptions::read(true).write(true)`).
//!
//! # Contention and fallback semantics
//!
//! - Automatic GC (`collect_garbage`) defers cleanly ([`V2GcOutcome::DeferredContended`]) when
//!   `lifetime.lock` is held.
//! - Explicit clean (`clean`) reports busy ([`V2CleanOutcome::Busy`]) when `lifetime.lock` is
//!   held rather than deleting live data.
//! - When reliable OS locking is unavailable (`ErrorKind::Unsupported` or unexpected locking
//!   failure), operations fail closed with [`V2StoreError::LockUnavailable`] /
//!   [`V2MissReason::LockUnavailable`] so callers bypass caching safely instead of reading or
//!   deleting unlocked.
//! - Shared/exclusive lock probes **cannot** enumerate active reader counts; [`V2Store::probe_locks`]
//!   reports contention status only ([`V2LockContentionStatus`]).

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};

use super::generation_store::{
    ContainerCheck, ManifestState, ManifestTargetState, ReadFileState, StagingGuard,
    check_container_for_read, create_staging_file, ensure_safe_dir, generation_file_name,
    inspect_manifest_target, merge_manifests, parse_versioned_object_for_version,
    read_contained_regular_utf8, same_file_identity, sync_dir_best_effort, validate_manifest_full,
    verify_staged_descriptor,
};
use super::maintenance::{
    BlobFileEntry, FileEntry, GenerationFileEntry, inspect_contained_regular_file,
    is_older_or_equal_age, remove_regular_file_if_present, scan_blobs_dir, scan_generations_dir,
    scan_tmp_dir,
};
use super::{
    ArtifactTier, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, BlobStore, BlobStoreError,
    BlobVerifyOutcome, COMMIT_LOCK_FILE_NAME, CleanReport, CommitOutcome, CommitResult,
    GENERATIONS_DIR_NAME, GenerationId, GenerationManifest, GenerationStore, GenerationStoreError,
    HEAD_FILE_NAME, LogicalModuleId, MaintenanceError, MergeConflictPolicy, ModuleArtifactRecord,
    PayloadDigest, PayloadEncoding, STORE_RELATIVE_ROOT, StorageBudget, StoreContractError,
    TMP_DIR_NAME, clean_store, measure_store_bytes_if_exists,
};

/// Schema version of the v2 IR cache store namespace and head pointer contract.
pub const STORE_V2_SCHEMA_VERSION: u32 = 2;

/// Package-local relative directory for the isolated v2 IR cache store.
///
/// Sits alongside legacy [`STORE_RELATIVE_ROOT`] (`target/faber/ir/v1`) without modifying it.
pub const STORE_V2_RELATIVE_ROOT: &str = "target/faber/ir/v2";

/// Filename of the stable OS advisory lifetime lockfile under the v2 cache root.
///
/// Held shared by readers and publishers through last use; held exclusively only by GC and clean.
/// Never unlinked or recreated while live.
pub const LIFETIME_LOCK_FILE_NAME: &str = "lifetime.lock";

const MAX_COMMIT_RETRIES: usize = 64;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);
const LOCK_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const LOCK_MAX_BACKOFF: Duration = Duration::from_millis(10);
const RETRY_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const RETRY_MAX_BACKOFF: Duration = Duration::from_millis(5);

/// Atomically swapped v2 head pointer stamped with [`STORE_V2_SCHEMA_VERSION`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadPointerV2 {
    /// Store schema version; must equal [`STORE_V2_SCHEMA_VERSION`] (`2`).
    pub schema_version: u32,
    /// Monotonically increasing commit sequence number (starts at 1 for the first commit).
    pub sequence: u64,
    /// Content-addressed identifier of the currently published [`GenerationManifest`].
    pub generation_id: GenerationId,
}

impl HeadPointerV2 {
    /// Validate schema version, sequence number, and generation identifier.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field violates the v2 head contract.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != STORE_V2_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STORE_V2_SCHEMA_VERSION,
            });
        }
        if self.sequence == 0 {
            return Err(StoreContractError::InvalidManifest {
                detail: "v2 head pointer sequence must be >= 1".to_owned(),
            });
        }
        self.generation_id.validate("head_v2.generation_id")
    }

    /// Serialize this v2 head pointer to canonical JSON after validating invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation or serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and validate a canonical JSON [`HeadPointerV2`].
    ///
    /// Rejects v1 head pointers (`schema_version: 1`) with
    /// [`StoreContractError::UnsupportedSchemaVersion`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema version, malformed
    /// JSON, unknown fields, zero sequence, or invalid generation identifier.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value =
            parse_versioned_object_for_version(input, "v2 head pointer", STORE_V2_SCHEMA_VERSION)?;
        let head: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        head.validate()?;
        Ok(head)
    }
}

/// Non-enumerating contention status of one advisory lockfile.
///
/// OS shared/exclusive advisory locks cannot report how many readers hold a lock; this enum
/// intentionally reports only whether an exclusive probe succeeded or observed contention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V2LockContentionStatus {
    /// Store root or lockfile does not exist yet.
    Missing,
    /// Exclusive non-blocking probe succeeded (no active reader, publisher, or maintainer held
    /// the lock at probe time).
    Available,
    /// At least one reader, publisher, or maintainer held the lock at probe time.
    Contended,
    /// Reliable OS advisory locking is unavailable or refused access for this lockfile.
    Unavailable {
        /// Human-readable error detail.
        detail: String,
    },
    /// Symlink, non-regular file, or canonical containment escape was detected at the lockfile.
    Unsafe {
        /// Offending path.
        path: PathBuf,
        /// Explanation of why the path was refused.
        detail: String,
    },
}

/// Snapshot of advisory lock contention across the v2 store locks.
///
/// Produced by [`V2Store::probe_locks`] for diagnostics and status output without creating files
/// or claiming to enumerate active reader counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2LockProbe {
    /// Contention status of `lifetime.lock`.
    pub lifetime: V2LockContentionStatus,
    /// Contention status of `commit.lock`.
    pub commit: V2LockContentionStatus,
}

/// Opaque RAII guard holding a **shared** lock on `<v2_root>/lifetime.lock`.
///
/// Held by readers and publishers through last use. Never exposes its inner [`File`] so callers
/// cannot accidentally relock or upgrade shared -> exclusive. Dropping the guard releases the OS
/// advisory lock with **zero disk writes**.
#[derive(Debug)]
pub struct LifetimeSharedLease {
    _file: File,
    canonical_root: PathBuf,
}

impl LifetimeSharedLease {
    /// Return the canonical v2 store root protected by this shared lease.
    pub fn canonical_root(&self) -> &Path {
        &self.canonical_root
    }
}

/// Opaque RAII guard holding an **exclusive** lock on `<v2_root>/lifetime.lock`.
///
/// Acquired only by garbage collection and explicit clean maintenance via non-blocking
/// `try_lock()`. Never exposes its inner [`File`].
#[derive(Debug)]
pub struct LifetimeExclusiveLease {
    _file: File,
    canonical_root: PathBuf,
}

impl LifetimeExclusiveLease {
    /// Return the canonical v2 store root exclusively owned by this lease.
    pub fn canonical_root(&self) -> &Path {
        &self.canonical_root
    }
}

/// Opaque RAII guard holding an **exclusive** lock on `<v2_root>/commit.lock`.
///
/// Always acquired **second** (after `lifetime.lock`) via [`V2Store::acquire_commit_lock`] or
/// [`V2Store::acquire_commit_lock_exclusive`] solely for brief head compare-and-swap and
/// admission checks.
#[derive(Debug)]
pub struct CommitLockGuard {
    _file: File,
}

/// Reason a v2 snapshot open returned a safe miss without creating or modifying store files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V2MissReason {
    /// Store root, `lifetime.lock`, or `head.json` does not exist yet.
    NoHead,
    /// `head.json` could not be decoded or failed schema/field validation.
    InvalidHead {
        /// Human-readable validation or decoding failure.
        detail: String,
    },
    /// The generation manifest referenced by `head.json` does not exist.
    MissingManifest {
        /// Missing generation identifier.
        generation_id: GenerationId,
    },
    /// The generation manifest failed JSON decoding, validation, or ID verification.
    InvalidManifest {
        /// Offending generation identifier.
        generation_id: GenerationId,
        /// Human-readable validation failure.
        detail: String,
    },
    /// A blob referenced by the manifest was absent, unsafe, truncated, or corrupted.
    InvalidBlob {
        /// Generation identifier whose blob check failed.
        generation_id: GenerationId,
        /// Failing payload digest.
        digest: PayloadDigest,
        /// Rejection reason reported by [`BlobStore`].
        reason: BlobMissReason,
    },
    /// Reliable OS advisory locking is unavailable on this filesystem; read failed closed.
    LockUnavailable {
        /// Path of the lockfile.
        path: PathBuf,
        /// Human-readable OS error detail.
        detail: String,
    },
    /// Timed out waiting for a concurrent exclusive GC/clean to release `lifetime.lock`.
    LockTimeout {
        /// Path of the lockfile that stayed contended.
        path: PathBuf,
    },
    /// A symlink, non-regular file, non-directory container, or containment escape was detected.
    UnsafePath {
        /// Offending filesystem path.
        path: PathBuf,
        /// Reason the path was refused.
        detail: String,
    },
}

impl fmt::Display for V2MissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoHead => f.write_str("no v2 generation head is published"),
            Self::InvalidHead { detail } => write!(f, "v2 generation head is invalid: {detail}"),
            Self::MissingManifest { generation_id } => {
                write!(f, "v2 generation manifest `{generation_id}` is missing")
            }
            Self::InvalidManifest {
                generation_id,
                detail,
            } => write!(
                f,
                "v2 generation manifest `{generation_id}` is invalid: {detail}"
            ),
            Self::InvalidBlob {
                generation_id,
                digest,
                reason,
            } => write!(
                f,
                "v2 generation `{generation_id}` blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::LockUnavailable { path, detail } => write!(
                f,
                "reliable OS locking unavailable for v2 lock `{}`: {detail}",
                path.display()
            ),
            Self::LockTimeout { path } => {
                write!(f, "timed out acquiring shared v2 lock `{}`", path.display())
            }
            Self::UnsafePath { path, detail } => {
                write!(
                    f,
                    "unsafe v2 cache store path `{}`: {detail}",
                    path.display()
                )
            }
        }
    }
}

/// Outcome of opening an owning zero-write v2 snapshot.
#[derive(Debug)]
pub enum V2OpenOutcome {
    /// Complete, verified snapshot protected by an active shared [`LifetimeSharedLease`].
    Hit(V2Snapshot),
    /// Store was absent, uninitialized, corrupt, incompatible, unsafe, or lacked OS locking.
    Miss(V2MissReason),
}

impl V2OpenOutcome {
    /// Return the snapshot on [`Self::Hit`], or `None` on [`Self::Miss`].
    pub fn into_option(self) -> Option<V2Snapshot> {
        match self {
            Self::Hit(snapshot) => Some(snapshot),
            Self::Miss(_) => None,
        }
    }

    /// Return the miss reason if opening did not produce a snapshot.
    pub const fn miss_reason(&self) -> Option<&V2MissReason> {
        match self {
            Self::Hit(_) => None,
            Self::Miss(reason) => Some(reason),
        }
    }
}

/// Outcome of opening a borrowed v2 snapshot view inside an existing [`LifetimeSharedLease`].
#[derive(Debug)]
pub enum V2SnapshotOutcome<'a> {
    /// Complete, verified snapshot borrowing the caller's shared lifetime lease.
    Hit(V2SnapshotView<'a>),
    /// Store had no readable valid generation.
    Miss(V2MissReason),
}

impl<'a> V2SnapshotOutcome<'a> {
    /// Return the snapshot view on [`Self::Hit`], or `None` on [`Self::Miss`].
    pub fn into_option(self) -> Option<V2SnapshotView<'a>> {
        match self {
            Self::Hit(view) => Some(view),
            Self::Miss(_) => None,
        }
    }

    /// Return the miss reason if opening did not produce a snapshot view.
    pub const fn miss_reason(&self) -> Option<&V2MissReason> {
        match self {
            Self::Hit(_) => None,
            Self::Miss(reason) => Some(reason),
        }
    }
}

/// Owning zero-write v2 reader snapshot protected by a shared `lifetime.lock` lease.
///
/// Unlike v1 `PinnedGeneration`, this type creates **no** `pins/*.json` file on open and performs
/// **no** filesystem unlink on drop.
#[derive(Debug)]
pub struct V2Snapshot {
    lifetime_lease: LifetimeSharedLease,
    sequence: u64,
    manifest: GenerationManifest,
    blobs: BlobStore,
}

impl V2Snapshot {
    /// Return the pinned generation identifier.
    pub fn generation_id(&self) -> &GenerationId {
        &self.manifest.generation_id
    }

    /// Return the head sequence number observed when this snapshot was opened.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Borrow the verified immutable [`GenerationManifest`] for this snapshot.
    pub const fn manifest(&self) -> &GenerationManifest {
        &self.manifest
    }

    /// Borrow the underlying shared [`LifetimeSharedLease`].
    ///
    /// Callers performing lookup -> lazy-reload -> publish may pass this lease to
    /// [`V2Store::commit_generation_with_lease`] or [`V2Store::update_generation_with_lease`]
    /// without upgrading the lock or risking self-deadlock.
    pub const fn lifetime_lease(&self) -> &LifetimeSharedLease {
        &self.lifetime_lease
    }

    /// Read and verify one payload blob belonging to this snapshot.
    ///
    /// Performs zero disk writes.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::ArtifactNotInGeneration`] if `record` is not part of the manifest,
    /// or [`V2StoreError::BlobStore`] on invalid digests or unexpected filesystem I/O failures.
    pub fn read_artifact(
        &self,
        record: &ModuleArtifactRecord,
    ) -> Result<BlobReadOutcome, V2StoreError> {
        read_artifact_checked(&self.manifest, &self.blobs, record)
    }
}

/// Borrowed zero-write v2 reader snapshot tied to an existing [`LifetimeSharedLease`].
#[derive(Debug)]
pub struct V2SnapshotView<'a> {
    _lifetime_lease: &'a LifetimeSharedLease,
    sequence: u64,
    manifest: GenerationManifest,
    blobs: BlobStore,
}

impl V2SnapshotView<'_> {
    /// Return the generation identifier.
    pub fn generation_id(&self) -> &GenerationId {
        &self.manifest.generation_id
    }

    /// Return the head sequence number observed when this snapshot was opened.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Borrow the verified immutable [`GenerationManifest`] for this snapshot.
    pub const fn manifest(&self) -> &GenerationManifest {
        &self.manifest
    }

    /// Read and verify one payload blob belonging to this snapshot.
    ///
    /// Performs zero disk writes.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::ArtifactNotInGeneration`] if `record` is not part of the manifest,
    /// or [`V2StoreError::BlobStore`] on invalid digests or unexpected filesystem I/O failures.
    pub fn read_artifact(
        &self,
        record: &ModuleArtifactRecord,
    ) -> Result<BlobReadOutcome, V2StoreError> {
        read_artifact_checked(&self.manifest, &self.blobs, record)
    }
}

/// Summary of a v2 cache-scoped garbage collection pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct V2GcReport {
    /// Measured store bytes across cache-owned files before collection.
    pub bytes_before: u64,
    /// Remaining store bytes across cache-owned files after collection.
    pub bytes_after: u64,
    /// Number of unreferenced generation manifests removed.
    pub generations_removed: usize,
    /// Number of unreferenced payload blobs removed.
    pub blobs_removed: usize,
    /// Number of abandoned staging files removed from `tmp/`.
    pub tmp_files_removed: usize,
    /// Whether `bytes_after` still exceeds [`StorageBudget::max_bytes`] due to the live head.
    pub over_budget_due_to_head: bool,
}

/// Outcome of an automatic non-blocking v2 garbage collection attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V2GcOutcome {
    /// Exclusive lifetime lock was acquired and collection ran to completion.
    Completed(V2GcReport),
    /// Active readers, publishers, or another maintainer held `lifetime.lock`; GC deferred cleanly.
    DeferredContended,
}

/// Summary of an explicit v2 cache clean pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct V2CleanReport {
    /// Measured store bytes across cache-owned files before cleaning.
    pub bytes_before: u64,
    /// Remaining store bytes across cache-owned files after cleaning.
    pub bytes_after: u64,
    /// Whether `head.json` was removed.
    pub head_removed: bool,
    /// Number of generation manifests removed.
    pub generations_removed: usize,
    /// Number of payload blobs removed.
    pub blobs_removed: usize,
    /// Number of abandoned staging files removed from `tmp/`.
    pub tmp_files_removed: usize,
}

/// Outcome of an explicit non-blocking v2 clean attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V2CleanOutcome {
    /// Exclusive lifetime lock was acquired and all removable store entries were cleaned.
    Completed(V2CleanReport),
    /// Active readers, publishers, or another maintainer held `lifetime.lock`; nothing was deleted.
    Busy,
}

/// Read-only inspection result for a legacy v1 store alongside v2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyV1Inspection {
    /// Path of the inspected legacy v1 store (`<package_root>/target/faber/ir/v1`).
    pub path: PathBuf,
    /// Whether the legacy v1 root directory exists on disk.
    pub exists: bool,
    /// Total bytes of cache-owned regular files currently in the legacy v1 store.
    pub bytes: u64,
}

/// Errors returned by [`V2Store`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V2StoreError {
    /// A manifest, head pointer, or digest failed contract validation.
    InvalidContract(StoreContractError),
    /// Underlying [`BlobStore`] error.
    BlobStore(BlobStoreError),
    /// A blob referenced by a manifest being committed was missing, unsafe, or corrupt.
    MissingOrCorruptBlob {
        /// Failing payload digest.
        digest: PayloadDigest,
        /// Rejection reason reported by [`BlobStore`].
        reason: BlobMissReason,
    },
    /// A conflicting slot was encountered under [`MergeConflictPolicy::FailOnConflict`].
    MergeConflict {
        /// Human-readable description of the conflicting artifact or link slot.
        detail: String,
    },
    /// Caller passed an artifact record not belonging to the snapshot generation.
    ArtifactNotInGeneration {
        /// Snapshot generation identifier.
        generation_id: GenerationId,
        /// Logical module of the rejected artifact record.
        module: LogicalModuleId,
        /// Tier of the rejected artifact record.
        tier: ArtifactTier,
    },
    /// A symlink, non-regular file, non-directory container, or containment escape was refused.
    UnsafePath {
        /// Offending filesystem path.
        path: PathBuf,
        /// Explanation of why the path was refused.
        detail: String,
    },
    /// Reliable OS advisory locking is unavailable; callers must bypass caching safely.
    LockUnavailable {
        /// Path of the lockfile.
        path: PathBuf,
        /// OS error detail.
        detail: String,
    },
    /// Timed out waiting to acquire an advisory lock.
    LockTimeout {
        /// Path of the lockfile that stayed contended.
        path: PathBuf,
    },
    /// Optimistic merge retry budget was exhausted due to sustained concurrent commits.
    CommitRetryExhausted {
        /// Number of attempts executed before returning.
        attempts: usize,
    },
    /// Failed to allocate a unique staging filename inside `<v2_root>/tmp/`.
    TempFileAllocationFailed {
        /// Staging directory where allocation failed.
        dir: PathBuf,
    },
    /// Underlying filesystem I/O failure.
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Short operation label.
        operation: &'static str,
        /// OS error description.
        detail: String,
    },
}

impl V2StoreError {
    fn io(path: impl Into<PathBuf>, operation: &'static str, error: &io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }

    fn from_generation_error(error: GenerationStoreError) -> Self {
        match error {
            GenerationStoreError::InvalidContract(err) => Self::InvalidContract(err),
            GenerationStoreError::BlobStore(err) => Self::BlobStore(err),
            GenerationStoreError::MissingOrCorruptBlob { digest, reason } => {
                Self::MissingOrCorruptBlob { digest, reason }
            }
            GenerationStoreError::MergeConflict { detail } => Self::MergeConflict { detail },
            GenerationStoreError::ArtifactNotInGeneration {
                generation_id,
                module,
                tier,
            } => Self::ArtifactNotInGeneration {
                generation_id,
                module,
                tier,
            },
            GenerationStoreError::UnsafePath { path, detail } => Self::UnsafePath { path, detail },
            GenerationStoreError::LockTimeout { path } => Self::LockTimeout { path },
            GenerationStoreError::CommitRetryExhausted { attempts } => {
                Self::CommitRetryExhausted { attempts }
            }
            GenerationStoreError::TempFileAllocationFailed { dir } => {
                Self::TempFileAllocationFailed { dir }
            }
            GenerationStoreError::Io {
                path,
                operation,
                detail,
            } => Self::Io {
                path,
                operation,
                detail,
            },
        }
    }

    fn from_maintenance_error(error: MaintenanceError) -> Self {
        match error {
            MaintenanceError::GenerationStore(err) => Self::from_generation_error(err),
            MaintenanceError::BlobStore(err) => Self::BlobStore(err),
            MaintenanceError::UnsafePath { path, detail } => Self::UnsafePath { path, detail },
            MaintenanceError::BudgetExceeded { .. }
            | MaintenanceError::ReadOnly { .. }
            | MaintenanceError::StorageExhausted { .. } => Self::Io {
                path: PathBuf::new(),
                operation: "v2 maintenance",
                detail: error.to_string(),
            },
            MaintenanceError::Io {
                path,
                operation,
                detail,
            } => Self::Io {
                path,
                operation,
                detail,
            },
        }
    }
}

impl From<StoreContractError> for V2StoreError {
    fn from(error: StoreContractError) -> Self {
        Self::InvalidContract(error)
    }
}

impl From<BlobStoreError> for V2StoreError {
    fn from(error: BlobStoreError) -> Self {
        Self::BlobStore(error)
    }
}

impl fmt::Display for V2StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContract(error) => write!(f, "invalid v2 store contract: {error}"),
            Self::BlobStore(error) => write!(f, "v2 blob store error: {error}"),
            Self::MissingOrCorruptBlob { digest, reason } => write!(
                f,
                "cannot commit v2 generation: blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::MergeConflict { detail } => write!(f, "v2 generation merge conflict: {detail}"),
            Self::ArtifactNotInGeneration {
                generation_id,
                module,
                tier,
            } => write!(
                f,
                "artifact `{}` tier `{}` does not belong to v2 generation `{generation_id}`",
                module.canonical_label(),
                tier.as_str()
            ),
            Self::UnsafePath { path, detail } => {
                write!(
                    f,
                    "unsafe v2 cache store path `{}`: {detail}",
                    path.display()
                )
            }
            Self::LockUnavailable { path, detail } => write!(
                f,
                "reliable OS locking unavailable for v2 lock `{}`: {detail}",
                path.display()
            ),
            Self::LockTimeout { path } => {
                write!(f, "timed out acquiring v2 lock `{}`", path.display())
            }
            Self::CommitRetryExhausted { attempts } => write!(
                f,
                "exhausted {attempts} optimistic retry attempts committing v2 generation"
            ),
            Self::TempFileAllocationFailed { dir } => write!(
                f,
                "failed to allocate unique v2 staging file in `{}`",
                dir.display()
            ),
            Self::Io {
                path,
                operation,
                detail,
            } => write!(
                f,
                "v2 store I/O failure during {operation} on `{}`: {detail}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for V2StoreError {}

/// Isolated v2 IR cache store implementing the two-lock, zero-pin concurrency contract.
#[derive(Debug, Clone)]
pub struct V2Store {
    root: PathBuf,
    blobs: BlobStore,
}

impl V2Store {
    /// Construct a handle for a v2 store rooted at `root`.
    ///
    /// No directories or lockfiles are created until a write or maintenance lock is acquired.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let blobs = BlobStore::new(&root);
        Self { root, blobs }
    }

    /// Construct a handle for `<package_root>/target/faber/ir/v2`.
    pub fn for_package(package_root: &Path) -> Self {
        Self::new(package_root.join(STORE_V2_RELATIVE_ROOT))
    }

    /// Return the configured v2 cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Borrow the underlying content-addressed [`BlobStore`].
    pub const fn blobs(&self) -> &BlobStore {
        &self.blobs
    }

    /// Return the `<v2_root>/generations` directory path.
    pub fn generations_dir(&self) -> PathBuf {
        self.root.join(GENERATIONS_DIR_NAME)
    }

    /// Return the `<v2_root>/head.json` pointer file path.
    pub fn head_path(&self) -> PathBuf {
        self.root.join(HEAD_FILE_NAME)
    }

    /// Return the `<v2_root>/lifetime.lock` advisory lockfile path.
    pub fn lifetime_lock_path(&self) -> PathBuf {
        self.root.join(LIFETIME_LOCK_FILE_NAME)
    }

    /// Return the `<v2_root>/commit.lock` advisory lockfile path.
    pub fn commit_lock_path(&self) -> PathBuf {
        self.root.join(COMMIT_LOCK_FILE_NAME)
    }

    /// Compute the immutable manifest path `<v2_root>/generations/<generation_id>.json`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::InvalidContract`] if `id` is not 64 lowercase hexadecimal chars.
    pub fn generation_path(&self, id: &GenerationId) -> Result<PathBuf, V2StoreError> {
        id.validate("generation.id")?;
        Ok(self.generations_dir().join(generation_file_name(id)))
    }

    /// Probe contention status on `lifetime.lock` and `commit.lock` without creating files.
    ///
    /// This probe cannot enumerate active reader counts; it reports only whether an exclusive
    /// non-blocking `try_lock()` succeeds or contends.
    #[must_use]
    pub fn probe_locks(&self) -> V2LockProbe {
        let canonical_root = match canonical_existing_v2_root(&self.root) {
            Ok(Some(root)) => root,
            Ok(None) => {
                return V2LockProbe {
                    lifetime: V2LockContentionStatus::Missing,
                    commit: V2LockContentionStatus::Missing,
                };
            }
            Err(V2StoreError::UnsafePath { path, detail }) => {
                return V2LockProbe {
                    lifetime: V2LockContentionStatus::Unsafe {
                        path: path.clone(),
                        detail: detail.clone(),
                    },
                    commit: V2LockContentionStatus::Unsafe { path, detail },
                };
            }
            Err(error) => {
                let detail = error.to_string();
                return V2LockProbe {
                    lifetime: V2LockContentionStatus::Unavailable {
                        detail: detail.clone(),
                    },
                    commit: V2LockContentionStatus::Unavailable { detail },
                };
            }
        };

        V2LockProbe {
            lifetime: probe_single_lock(&self.root, &canonical_root, LIFETIME_LOCK_FILE_NAME),
            commit: probe_single_lock(&self.root, &canonical_root, COMMIT_LOCK_FILE_NAME),
        }
    }

    /// Acquire a **shared** `lifetime.lock` lease for reading without creating any files.
    ///
    /// Returns `Ok(None)` when the store root or `lifetime.lock` does not exist yet.
    /// Opens `lifetime.lock` read-only so warm reads perform zero disk writes and succeed on
    /// read-only directories.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::LockUnavailable`] if OS locking is unsupported/fails,
    /// [`V2StoreError::LockTimeout`] if an exclusive maintainer holds the lock past the timeout,
    /// or [`V2StoreError::UnsafePath`] on symlink or containment violations.
    pub fn acquire_lifetime_shared(&self) -> Result<Option<LifetimeSharedLease>, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(None);
        };
        let lock_path = self.lifetime_lock_path();
        let expected_canonical = canonical_root.join(LIFETIME_LOCK_FILE_NAME);
        let Some(file) =
            open_existing_safe_lockfile(&lock_path, &canonical_root, &expected_canonical, false)?
        else {
            return Ok(None);
        };
        acquire_shared_with_retry(&file, &lock_path)?;
        Ok(Some(LifetimeSharedLease {
            _file: file,
            canonical_root,
        }))
    }

    /// Acquire a **shared** `lifetime.lock` lease for publishing, creating the v2 store root and
    /// `lifetime.lock` if absent.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if directory creation, path validation, or OS locking fails.
    pub fn acquire_lifetime_shared_for_write(&self) -> Result<LifetimeSharedLease, V2StoreError> {
        let canonical_root = ensure_v2_root_dir(&self.root)?;
        let lock_path = self.lifetime_lock_path();
        let expected_canonical = canonical_root.join(LIFETIME_LOCK_FILE_NAME);
        let file = open_or_create_safe_lockfile(&lock_path, &canonical_root, &expected_canonical)?;
        acquire_shared_with_retry(&file, &lock_path)?;
        Ok(LifetimeSharedLease {
            _file: file,
            canonical_root,
        })
    }

    /// Attempt to acquire an **exclusive** `lifetime.lock` lease without blocking.
    ///
    /// Returns `Ok(None)` when `lifetime.lock` is contended (`WouldBlock`) or when the store root
    /// does not exist yet (use [`Self::collect_garbage`] / [`Self::clean`] to distinguish absent
    /// stores from busy stores).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::LockUnavailable`] if reliable OS locking is unavailable, or
    /// [`V2StoreError::UnsafePath`] / [`V2StoreError::Io`] on safety or I/O failures.
    pub fn try_acquire_lifetime_exclusive(
        &self,
    ) -> Result<Option<LifetimeExclusiveLease>, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(None);
        };
        let lock_path = self.lifetime_lock_path();
        let expected_canonical = canonical_root.join(LIFETIME_LOCK_FILE_NAME);
        let file = open_or_create_safe_lockfile(&lock_path, &canonical_root, &expected_canonical)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(LifetimeExclusiveLease {
                _file: file,
                canonical_root,
            })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(classify_lock_error(
                &lock_path,
                "exclusive lifetime lock",
                &error,
            )),
        }
    }

    /// Acquire the **exclusive** `commit.lock` while already holding a shared `lifetime.lock`.
    ///
    /// Requiring `&LifetimeSharedLease` enforces the two-lock ordering contract at compile time:
    /// `lifetime.lock` is always acquired before `commit.lock`, never the reverse.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if `commit.lock` fails safety checks, OS locking is unavailable,
    /// or lock acquisition times out.
    pub fn acquire_commit_lock(
        &self,
        lifetime: &LifetimeSharedLease,
    ) -> Result<CommitLockGuard, V2StoreError> {
        self.acquire_commit_lock_inner(lifetime.canonical_root())
    }

    /// Acquire the **exclusive** `commit.lock` while holding an exclusive `lifetime.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if `commit.lock` fails safety checks, OS locking is unavailable,
    /// or lock acquisition times out.
    pub fn acquire_commit_lock_exclusive(
        &self,
        lifetime: &LifetimeExclusiveLease,
    ) -> Result<CommitLockGuard, V2StoreError> {
        self.acquire_commit_lock_inner(lifetime.canonical_root())
    }

    fn acquire_commit_lock_inner(
        &self,
        canonical_root: &Path,
    ) -> Result<CommitLockGuard, V2StoreError> {
        let lock_path = self.commit_lock_path();
        let expected_canonical = canonical_root.join(COMMIT_LOCK_FILE_NAME);
        let file = open_or_create_safe_lockfile(&lock_path, canonical_root, &expected_canonical)?;
        acquire_exclusive_with_retry(&file, &lock_path)?;
        Ok(CommitLockGuard { _file: file })
    }

    /// Verify `bytes` against `expected` and publish them through the underlying [`BlobStore`].
    ///
    /// For concurrent safety against GC/clean, hold a [`LifetimeSharedLease`] and prefer
    /// [`Self::publish_blob_with_lease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BlobStore`] if validation, staging, or publication fails.
    pub fn publish_blob(
        &self,
        expected: &PayloadDigest,
        bytes: &[u8],
    ) -> Result<BlobPublishOutcome, V2StoreError> {
        self.blobs
            .publish(expected, bytes)
            .map_err(V2StoreError::from)
    }

    /// Verify `bytes` against `expected` and publish them while holding a shared lifetime lease.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BlobStore`] if validation, staging, or publication fails.
    pub fn publish_blob_with_lease(
        &self,
        _lease: &LifetimeSharedLease,
        expected: &PayloadDigest,
        bytes: &[u8],
    ) -> Result<BlobPublishOutcome, V2StoreError> {
        self.publish_blob(expected, bytes)
    }

    /// Compute `bytes`'s [`PayloadDigest`] under `encoding` and publish it through [`BlobStore`].
    ///
    /// For concurrent safety against GC/clean, hold a [`LifetimeSharedLease`] and prefer
    /// [`Self::publish_blob_bytes_with_lease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BlobStore`] if staging or publication fails.
    pub fn publish_blob_bytes(
        &self,
        bytes: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<(PayloadDigest, BlobPublishOutcome), V2StoreError> {
        self.blobs
            .publish_bytes(bytes, encoding)
            .map_err(V2StoreError::from)
    }

    /// Compute `bytes`'s [`PayloadDigest`] under `encoding` and publish it while holding a shared
    /// lifetime lease.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BlobStore`] if staging or publication fails.
    pub fn publish_blob_bytes_with_lease(
        &self,
        _lease: &LifetimeSharedLease,
        bytes: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<(PayloadDigest, BlobPublishOutcome), V2StoreError> {
        self.publish_blob_bytes(bytes, encoding)
    }

    /// Read and validate the current [`HeadPointerV2`] if present (zero disk writes).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if `head.json` is unsafe, malformed, uses an unsupported schema
    /// version (including v1), or encounters an unexpected I/O error.
    pub fn read_head(&self) -> Result<Option<HeadPointerV2>, V2StoreError> {
        match self.read_head_state()? {
            HeadV2State::Present(head) => Ok(Some(head)),
            HeadV2State::Missing => Ok(None),
            HeadV2State::Invalid(detail) => Err(V2StoreError::InvalidContract(
                StoreContractError::InvalidManifest { detail },
            )),
            HeadV2State::Unsafe { path, detail } => Err(V2StoreError::UnsafePath { path, detail }),
        }
    }

    /// Load and fully verify an immutable [`GenerationManifest`] by identifier (zero disk writes).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on invalid IDs, unsafe paths, malformed/incompatible JSON,
    /// mismatched `generation_id`, or unexpected I/O failures.
    pub fn load_manifest(
        &self,
        id: &GenerationId,
    ) -> Result<Option<GenerationManifest>, V2StoreError> {
        match self.load_manifest_state(id)? {
            ManifestState::Present(manifest) => Ok(Some(manifest)),
            ManifestState::Missing => Ok(None),
            ManifestState::Invalid(detail) => Err(V2StoreError::InvalidContract(
                StoreContractError::InvalidManifest { detail },
            )),
            ManifestState::Unsafe { path, detail } => {
                Err(V2StoreError::UnsafePath { path, detail })
            }
        }
    }

    /// Open a zero-write v2 snapshot with full blob verification.
    ///
    /// Performs **zero** file creation, writes, `sync_all`, renames, or unlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot(&self) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(true)
    }

    /// Open a zero-write v2 snapshot without streaming and hashing all referenced blobs up front.
    ///
    /// Callers must read needed payloads through [`V2Snapshot::read_artifact`]. Performs **zero**
    /// file creation, writes, `sync_all`, renames, or unlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata(&self) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(false)
    }

    /// Open a zero-write snapshot view borrowing an existing [`LifetimeSharedLease`], with full
    /// blob verification.
    ///
    /// Ideal for session-scoped lookup -> lazy-reload -> publish workflows on the same thread or
    /// process without acquiring additional lifetime locks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, true)
    }

    /// Open a zero-write metadata-first snapshot view borrowing an existing
    /// [`LifetimeSharedLease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, false)
    }

    fn open_snapshot_inner(&self, verify_blobs: bool) -> Result<V2OpenOutcome, V2StoreError> {
        let lease = match self.acquire_lifetime_shared() {
            Ok(Some(lease)) => lease,
            Ok(None) => return Ok(V2OpenOutcome::Miss(V2MissReason::NoHead)),
            Err(V2StoreError::LockUnavailable { path, detail }) => {
                return Ok(V2OpenOutcome::Miss(V2MissReason::LockUnavailable {
                    path,
                    detail,
                }));
            }
            Err(V2StoreError::LockTimeout { path }) => {
                return Ok(V2OpenOutcome::Miss(V2MissReason::LockTimeout { path }));
            }
            Err(V2StoreError::UnsafePath { path, detail }) => {
                return Ok(V2OpenOutcome::Miss(V2MissReason::UnsafePath {
                    path,
                    detail,
                }));
            }
            Err(error) => return Err(error),
        };

        let (sequence, manifest) = match self.read_verified_head_and_manifest(verify_blobs)? {
            HeadManifestLoad::Hit { sequence, manifest } => (sequence, manifest),
            HeadManifestLoad::Miss(reason) => return Ok(V2OpenOutcome::Miss(reason)),
        };

        Ok(V2OpenOutcome::Hit(V2Snapshot {
            lifetime_lease: lease,
            sequence,
            manifest,
            blobs: self.blobs.clone(),
        }))
    }

    fn open_snapshot_with_lease_inner<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
        verify_blobs: bool,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        let (sequence, manifest) = match self.read_verified_head_and_manifest(verify_blobs)? {
            HeadManifestLoad::Hit { sequence, manifest } => (sequence, manifest),
            HeadManifestLoad::Miss(reason) => return Ok(V2SnapshotOutcome::Miss(reason)),
        };

        Ok(V2SnapshotOutcome::Hit(V2SnapshotView {
            _lifetime_lease: lease,
            sequence,
            manifest,
            blobs: self.blobs.clone(),
        }))
    }

    fn read_verified_head_and_manifest(
        &self,
        verify_blobs: bool,
    ) -> Result<HeadManifestLoad, V2StoreError> {
        let head = match self.read_head_state()? {
            HeadV2State::Missing => return Ok(HeadManifestLoad::Miss(V2MissReason::NoHead)),
            HeadV2State::Invalid(detail) => {
                return Ok(HeadManifestLoad::Miss(V2MissReason::InvalidHead { detail }));
            }
            HeadV2State::Unsafe { path, detail } => {
                return Ok(HeadManifestLoad::Miss(V2MissReason::UnsafePath {
                    path,
                    detail,
                }));
            }
            HeadV2State::Present(head) => head,
        };

        let manifest = match self.load_manifest_state(&head.generation_id)? {
            ManifestState::Present(manifest) => manifest,
            ManifestState::Missing => {
                return Ok(HeadManifestLoad::Miss(V2MissReason::MissingManifest {
                    generation_id: head.generation_id,
                }));
            }
            ManifestState::Invalid(detail) => {
                return Ok(HeadManifestLoad::Miss(V2MissReason::InvalidManifest {
                    generation_id: head.generation_id,
                    detail,
                }));
            }
            ManifestState::Unsafe { path, detail } => {
                return Ok(HeadManifestLoad::Miss(V2MissReason::UnsafePath {
                    path,
                    detail,
                }));
            }
        };

        if verify_blobs && let Some((digest, reason)) = self.find_invalid_blob(&manifest)? {
            return Ok(HeadManifestLoad::Miss(V2MissReason::InvalidBlob {
                generation_id: manifest.generation_id,
                digest,
                reason,
            }));
        }

        Ok(HeadManifestLoad::Hit {
            sequence: head.sequence,
            manifest,
        })
    }

    /// Atomically commit a complete [`GenerationManifest`] as the new v2 store head.
    ///
    /// Acquires `lifetime.lock` shared, verifies blobs, writes the immutable generation manifest,
    /// and acquires `commit.lock` exclusively solely for the brief head compare-and-swap. Never
    /// creates `pins/*.json`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if validation, blob verification, manifest persistence, OS
    /// locking, or safety checks fail.
    pub fn commit_generation(
        &self,
        manifest: &GenerationManifest,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(manifest).map_err(V2StoreError::from_generation_error)?;
        if !self.root.exists() {
            self.verify_all_blobs(manifest)?;
        }
        let lease = self.acquire_lifetime_shared_for_write()?;
        self.commit_generation_with_lease(&lease, manifest)
    }

    /// Atomically commit a complete [`GenerationManifest`] while reusing an existing shared
    /// [`LifetimeSharedLease`].
    ///
    /// Safe to call after reading a [`V2SnapshotView`] on the same lease (no lock upgrade, no
    /// self-deadlock).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if validation, blob verification, manifest persistence, OS
    /// locking, or safety checks fail.
    pub fn commit_generation_with_lease(
        &self,
        lease: &LifetimeSharedLease,
        manifest: &GenerationManifest,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(manifest).map_err(V2StoreError::from_generation_error)?;
        let canonical_root = lease.canonical_root();
        let tmp_dir = ensure_safe_dir(&self.root, canonical_root, &[TMP_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        let generations_dir = ensure_safe_dir(&self.root, canonical_root, &[GENERATIONS_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;

        self.verify_all_blobs(manifest)?;
        self.write_verified_manifest(canonical_root, &tmp_dir, &generations_dir, manifest)?;

        let commit_guard = self.acquire_commit_lock(lease)?;
        let result = self.swap_head_under_lock(
            canonical_root,
            &tmp_dir,
            &manifest.generation_id,
            CommitOutcome::Committed,
        );
        drop(commit_guard);
        result
    }

    /// Atomically merge `incoming` with the current v2 head when both share package, entry, and
    /// derivation inputs digest, retrying optimistically on concurrent head advances.
    ///
    /// Acquires `lifetime.lock` shared through the entire retry loop and acquires `commit.lock`
    /// exclusively only for each brief head compare-and-swap. Never creates `pins/*.json`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on validation, blob, conflict, retry exhaustion, locking, or
    /// safety failures.
    pub fn update_generation(
        &self,
        incoming: &GenerationManifest,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(incoming).map_err(V2StoreError::from_generation_error)?;
        if !self.root.exists() {
            self.verify_all_blobs(incoming)?;
        }
        let lease = self.acquire_lifetime_shared_for_write()?;
        self.update_generation_with_lease(&lease, incoming, conflict_policy)
    }

    /// Atomically merge `incoming` into the current v2 head while reusing an existing shared
    /// [`LifetimeSharedLease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on validation, blob, conflict, retry exhaustion, locking, or
    /// safety failures.
    pub fn update_generation_with_lease(
        &self,
        lease: &LifetimeSharedLease,
        incoming: &GenerationManifest,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(incoming).map_err(V2StoreError::from_generation_error)?;
        let canonical_root = lease.canonical_root();
        let tmp_dir = ensure_safe_dir(&self.root, canonical_root, &[TMP_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        let generations_dir = ensure_safe_dir(&self.root, canonical_root, &[GENERATIONS_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;

        self.verify_all_blobs(incoming)?;
        let incoming_digests: BTreeSet<PayloadDigest> = incoming
            .artifacts
            .iter()
            .map(|record| record.payload_digest.clone())
            .collect();

        let mut backoff = RETRY_INITIAL_BACKOFF;
        for _attempt in 0..MAX_COMMIT_RETRIES {
            let observed = self.read_head_state()?;
            if let HeadV2State::Unsafe { path, detail } = observed {
                return Err(V2StoreError::UnsafePath { path, detail });
            }
            let observed_head = observed.as_present().cloned();

            let (candidate, outcome) = self.build_merge_candidate(
                observed_head.as_ref(),
                incoming,
                &incoming_digests,
                conflict_policy,
            )?;

            if let Some(head) = &observed_head
                && head.generation_id == candidate.generation_id
            {
                return Ok(CommitResult {
                    sequence: head.sequence,
                    generation_id: head.generation_id.clone(),
                    outcome: CommitOutcome::Unchanged,
                });
            }

            if candidate.generation_id != incoming.generation_id
                && self
                    .find_invalid_blob_excluding(&candidate, &incoming_digests)?
                    .is_some()
            {
                thread::sleep(backoff);
                backoff = backoff.saturating_mul(2).min(RETRY_MAX_BACKOFF);
                continue;
            }

            self.write_verified_manifest(canonical_root, &tmp_dir, &generations_dir, &candidate)?;

            let commit_guard = self.acquire_commit_lock(lease)?;
            let current = self.read_head_state()?;
            if let HeadV2State::Unsafe { path, detail } = current {
                drop(commit_guard);
                return Err(V2StoreError::UnsafePath { path, detail });
            }

            if current.matches_observed(&observed) {
                let next_seq = observed_head
                    .as_ref()
                    .map_or(1, |head| head.sequence.saturating_add(1));
                let new_head = HeadPointerV2 {
                    schema_version: STORE_V2_SCHEMA_VERSION,
                    sequence: next_seq,
                    generation_id: candidate.generation_id.clone(),
                };
                write_head_v2_file(&self.root, canonical_root, &tmp_dir, &new_head)?;
                drop(commit_guard);
                return Ok(CommitResult {
                    sequence: next_seq,
                    generation_id: candidate.generation_id,
                    outcome,
                });
            }

            drop(commit_guard);
            thread::sleep(backoff);
            backoff = backoff.saturating_mul(2).min(RETRY_MAX_BACKOFF);
        }

        Err(V2StoreError::CommitRetryExhausted {
            attempts: MAX_COMMIT_RETRIES,
        })
    }

    /// Run non-blocking cache-scoped garbage collection against this v2 store.
    ///
    /// Returns [`V2GcOutcome::DeferredContended`] cleanly without deleting anything if any reader,
    /// publisher, or other maintainer holds `lifetime.lock`. Never unlinks `lifetime.lock` or
    /// `commit.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn collect_garbage(&self, budget: StorageBudget) -> Result<V2GcOutcome, V2StoreError> {
        self.collect_garbage_at(budget, SystemTime::now())
    }

    /// Variant of [`Self::collect_garbage`] accepting an explicit reference timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn collect_garbage_at(
        &self,
        budget: StorageBudget,
        now: SystemTime,
    ) -> Result<V2GcOutcome, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(V2GcOutcome::Completed(V2GcReport::default()));
        };
        let Some(lease) = self.try_acquire_lifetime_exclusive()? else {
            return Ok(V2GcOutcome::DeferredContended);
        };
        let _commit_guard = self.acquire_commit_lock_exclusive(&lease)?;

        let mut live_generations = BTreeSet::new();
        let mut live_blobs = BTreeSet::new();
        if let Ok(Some(head)) = self.read_head() {
            live_generations.insert(head.generation_id.clone());
            if let Ok(Some(manifest)) = self.load_manifest(&head.generation_id) {
                for record in &manifest.artifacts {
                    live_blobs.insert(record.payload_digest.sha256.clone());
                }
            }
        }

        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        let bytes_before = snapshot.total_bytes;
        let mut bytes_after = bytes_before;

        let mut tmp_files_removed = 0usize;
        for entry in &snapshot.tmp_files {
            if is_older_or_equal_age(entry.modified, now, budget.stale_tmp_age)
                && remove_regular_file_if_present(&entry.path)
                    .map_err(V2StoreError::from_maintenance_error)?
            {
                tmp_files_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut generations_removed = 0usize;
        if bytes_after > budget.max_bytes {
            let mut removable: Vec<&GenerationFileEntry> = snapshot
                .generations
                .iter()
                .filter(|entry| !live_generations.contains(&entry.id))
                .collect();
            removable.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in removable {
                if bytes_after <= budget.max_bytes {
                    break;
                }
                if remove_regular_file_if_present(&entry.path)
                    .map_err(V2StoreError::from_maintenance_error)?
                {
                    generations_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                }
            }
        }

        let mut blobs_removed = 0usize;
        if bytes_after > budget.max_bytes {
            let mut removable: Vec<&BlobFileEntry> = snapshot
                .blobs
                .iter()
                .filter(|entry| !live_blobs.contains(&entry.digest))
                .collect();
            removable.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in removable {
                if bytes_after <= budget.max_bytes {
                    break;
                }
                if remove_regular_file_if_present(&entry.path)
                    .map_err(V2StoreError::from_maintenance_error)?
                {
                    blobs_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                }
            }
        }

        Ok(V2GcOutcome::Completed(V2GcReport {
            bytes_before,
            bytes_after,
            generations_removed,
            blobs_removed,
            tmp_files_removed,
            over_budget_due_to_head: bytes_after > budget.max_bytes,
        }))
    }

    /// Run explicit non-blocking clean against this v2 store.
    ///
    /// Returns [`V2CleanOutcome::Busy`] cleanly without deleting any live data when any reader,
    /// publisher, or other maintainer holds `lifetime.lock`. Never unlinks `lifetime.lock` or
    /// `commit.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn clean(&self, stale_tmp_age: Duration) -> Result<V2CleanOutcome, V2StoreError> {
        self.clean_at(stale_tmp_age, SystemTime::now())
    }

    /// Variant of [`Self::clean`] accepting an explicit reference timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn clean_at(
        &self,
        stale_tmp_age: Duration,
        now: SystemTime,
    ) -> Result<V2CleanOutcome, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(V2CleanOutcome::Completed(V2CleanReport::default()));
        };
        let Some(lease) = self.try_acquire_lifetime_exclusive()? else {
            return Ok(V2CleanOutcome::Busy);
        };
        let _commit_guard = self.acquire_commit_lock_exclusive(&lease)?;

        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        let bytes_before = snapshot.total_bytes;
        let mut bytes_after = bytes_before;

        let mut head_removed = false;
        if let Some(head_len) = snapshot.head_bytes
            && remove_regular_file_if_present(&self.head_path())
                .map_err(V2StoreError::from_maintenance_error)?
        {
            head_removed = true;
            bytes_after = bytes_after.saturating_sub(head_len);
        }

        let mut generations_removed = 0usize;
        for entry in &snapshot.generations {
            if remove_regular_file_if_present(&entry.path)
                .map_err(V2StoreError::from_maintenance_error)?
            {
                generations_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut blobs_removed = 0usize;
        for entry in &snapshot.blobs {
            if remove_regular_file_if_present(&entry.path)
                .map_err(V2StoreError::from_maintenance_error)?
            {
                blobs_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut tmp_files_removed = 0usize;
        for entry in &snapshot.tmp_files {
            if is_older_or_equal_age(entry.modified, now, stale_tmp_age)
                && remove_regular_file_if_present(&entry.path)
                    .map_err(V2StoreError::from_maintenance_error)?
            {
                tmp_files_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        Ok(V2CleanOutcome::Completed(V2CleanReport {
            bytes_before,
            bytes_after,
            head_removed,
            generations_removed,
            blobs_removed,
            tmp_files_removed,
        }))
    }

    /// Measure total byte size of regular files currently owned by this v2 store without creating
    /// any directories or following symlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on unsafe container paths or unexpected filesystem I/O failures.
    pub fn measure_bytes_if_exists(&self) -> Result<u64, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(0);
        };
        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        Ok(snapshot.total_bytes)
    }

    fn build_merge_candidate(
        &self,
        observed_head: Option<&HeadPointerV2>,
        incoming: &GenerationManifest,
        incoming_digests: &BTreeSet<PayloadDigest>,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<(GenerationManifest, CommitOutcome), V2StoreError> {
        let Some(head) = observed_head else {
            return Ok((incoming.clone(), CommitOutcome::Committed));
        };
        if head.generation_id == incoming.generation_id {
            return Ok((incoming.clone(), CommitOutcome::Unchanged));
        }
        let current = match self.load_manifest_state(&head.generation_id)? {
            ManifestState::Present(manifest) => manifest,
            ManifestState::Missing | ManifestState::Invalid(_) => {
                return Ok((incoming.clone(), CommitOutcome::Committed));
            }
            ManifestState::Unsafe { path, detail } => {
                return Err(V2StoreError::UnsafePath { path, detail });
            }
        };

        let same_inputs = current.package == incoming.package
            && current.entry == incoming.entry
            && current.derivation_inputs_digest == incoming.derivation_inputs_digest;
        if !same_inputs {
            return Ok((incoming.clone(), CommitOutcome::Committed));
        }

        for record in &current.artifacts {
            if !incoming_digests.contains(&record.payload_digest)
                && !self.blobs.verify_blob(&record.payload_digest)?.is_valid()
            {
                return Ok((incoming.clone(), CommitOutcome::Committed));
            }
        }

        let merged = merge_manifests(&current, incoming, conflict_policy)
            .map_err(V2StoreError::from_generation_error)?;
        let outcome = if merged.generation_id == incoming.generation_id {
            CommitOutcome::Committed
        } else {
            CommitOutcome::Merged
        };
        Ok((merged, outcome))
    }

    fn verify_all_blobs(&self, manifest: &GenerationManifest) -> Result<(), V2StoreError> {
        if let Some((digest, reason)) = self.find_invalid_blob(manifest)? {
            return Err(V2StoreError::MissingOrCorruptBlob { digest, reason });
        }
        Ok(())
    }

    fn find_invalid_blob(
        &self,
        manifest: &GenerationManifest,
    ) -> Result<Option<(PayloadDigest, BlobMissReason)>, V2StoreError> {
        let empty = BTreeSet::new();
        self.find_invalid_blob_excluding(manifest, &empty)
    }

    fn find_invalid_blob_excluding(
        &self,
        manifest: &GenerationManifest,
        already_verified: &BTreeSet<PayloadDigest>,
    ) -> Result<Option<(PayloadDigest, BlobMissReason)>, V2StoreError> {
        let mut seen = BTreeSet::new();
        for record in &manifest.artifacts {
            if already_verified.contains(&record.payload_digest)
                || !seen.insert(record.payload_digest.clone())
            {
                continue;
            }
            match self.blobs.verify_blob(&record.payload_digest)? {
                BlobVerifyOutcome::Valid => {}
                BlobVerifyOutcome::Miss(reason) => {
                    return Ok(Some((record.payload_digest.clone(), reason)));
                }
            }
        }
        Ok(None)
    }

    fn swap_head_under_lock(
        &self,
        canonical_root: &Path,
        tmp_dir: &Path,
        generation_id: &GenerationId,
        outcome: CommitOutcome,
    ) -> Result<CommitResult, V2StoreError> {
        let current = self.read_head_state()?;
        let next_seq = match current {
            HeadV2State::Present(head) => {
                if &head.generation_id == generation_id {
                    return Ok(CommitResult {
                        sequence: head.sequence,
                        generation_id: head.generation_id,
                        outcome: CommitOutcome::Unchanged,
                    });
                }
                head.sequence.saturating_add(1)
            }
            HeadV2State::Missing | HeadV2State::Invalid(_) => 1,
            HeadV2State::Unsafe { path, detail } => {
                return Err(V2StoreError::UnsafePath { path, detail });
            }
        };

        let new_head = HeadPointerV2 {
            schema_version: STORE_V2_SCHEMA_VERSION,
            sequence: next_seq,
            generation_id: generation_id.clone(),
        };
        write_head_v2_file(&self.root, canonical_root, tmp_dir, &new_head)?;
        Ok(CommitResult {
            sequence: next_seq,
            generation_id: generation_id.clone(),
            outcome,
        })
    }

    fn read_head_state(&self) -> Result<HeadV2State, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(HeadV2State::Missing);
        };
        let head_path = self.head_path();
        let expected_canonical = canonical_root.join(HEAD_FILE_NAME);
        let text =
            match read_contained_regular_utf8(&head_path, &canonical_root, &expected_canonical)
                .map_err(V2StoreError::from_generation_error)?
            {
                ReadFileState::Missing => return Ok(HeadV2State::Missing),
                ReadFileState::Unsafe(detail) => {
                    return Ok(HeadV2State::Unsafe {
                        path: head_path,
                        detail,
                    });
                }
                ReadFileState::Content(text) => text,
            };

        match HeadPointerV2::from_canonical_json(&text) {
            Ok(head) => Ok(HeadV2State::Present(head)),
            Err(error) => Ok(HeadV2State::Invalid(error.to_string())),
        }
    }

    fn load_manifest_state(&self, id: &GenerationId) -> Result<ManifestState, V2StoreError> {
        id.validate("generation.id")?;
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(ManifestState::Missing);
        };

        let generations_dir = self.generations_dir();
        let expected_dir = canonical_root.join(GENERATIONS_DIR_NAME);
        if let Some(detail) =
            check_container_for_read(&generations_dir, &canonical_root, &expected_dir)
                .map_err(V2StoreError::from_generation_error)?
        {
            return match detail {
                ContainerCheck::Missing => Ok(ManifestState::Missing),
                ContainerCheck::Unsafe(msg) => Ok(ManifestState::Unsafe {
                    path: generations_dir,
                    detail: msg,
                }),
            };
        }

        let filename = generation_file_name(id);
        let manifest_path = generations_dir.join(&filename);
        let expected_canonical = expected_dir.join(&filename);
        let text =
            match read_contained_regular_utf8(&manifest_path, &canonical_root, &expected_canonical)
                .map_err(V2StoreError::from_generation_error)?
            {
                ReadFileState::Missing => return Ok(ManifestState::Missing),
                ReadFileState::Unsafe(detail) => {
                    return Ok(ManifestState::Unsafe {
                        path: manifest_path,
                        detail,
                    });
                }
                ReadFileState::Content(text) => text,
            };

        let manifest = match GenerationManifest::from_canonical_json(&text) {
            Ok(manifest) => manifest,
            Err(error) => return Ok(ManifestState::Invalid(error.to_string())),
        };
        if let Err(error) = manifest.verify_generation_id() {
            return Ok(ManifestState::Invalid(error.to_string()));
        }
        if &manifest.generation_id != id {
            return Ok(ManifestState::Invalid(format!(
                "manifest filename id `{id}` does not match contents id `{}`",
                manifest.generation_id
            )));
        }
        Ok(ManifestState::Present(manifest))
    }

    fn write_verified_manifest(
        &self,
        canonical_root: &Path,
        tmp_dir: &Path,
        generations_dir: &Path,
        manifest: &GenerationManifest,
    ) -> Result<PathBuf, V2StoreError> {
        let json = manifest.to_canonical_json()?;
        let bytes = json.as_bytes();
        let expected_digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
        let filename = generation_file_name(&manifest.generation_id);
        let manifest_path = generations_dir.join(&filename);
        let expected_canonical = canonical_root.join(GENERATIONS_DIR_NAME).join(&filename);

        if inspect_manifest_target(
            &manifest_path,
            canonical_root,
            &expected_canonical,
            &manifest.generation_id,
        )
        .map_err(V2StoreError::from_generation_error)?
            == ManifestTargetState::Valid
        {
            return Ok(manifest_path);
        }

        let (tmp_path, mut tmp_file) =
            create_staging_file(tmp_dir, "gen", &manifest.generation_id.as_str()[..12])
                .map_err(V2StoreError::from_generation_error)?;
        let mut guard = StagingGuard::new(tmp_path.clone());

        tmp_file
            .write_all(bytes)
            .map_err(|error| V2StoreError::io(&tmp_path, "write staging manifest", &error))?;
        tmp_file
            .flush()
            .map_err(|error| V2StoreError::io(&tmp_path, "flush staging manifest", &error))?;
        tmp_file
            .sync_all()
            .map_err(|error| V2StoreError::io(&tmp_path, "sync staging manifest", &error))?;
        verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)
            .map_err(V2StoreError::from_generation_error)?;
        drop(tmp_file);

        let generations_dir = ensure_safe_dir(&self.root, canonical_root, &[GENERATIONS_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        match fs::hard_link(&tmp_path, &manifest_path) {
            Ok(()) => {
                sync_dir_best_effort(&generations_dir);
                Ok(manifest_path)
            }
            Err(_) => {
                for _ in 0..3 {
                    match inspect_manifest_target(
                        &manifest_path,
                        canonical_root,
                        &expected_canonical,
                        &manifest.generation_id,
                    )
                    .map_err(V2StoreError::from_generation_error)?
                    {
                        ManifestTargetState::Valid => return Ok(manifest_path),
                        ManifestTargetState::Missing | ManifestTargetState::Corrupt => {
                            fs::rename(&tmp_path, &manifest_path).map_err(|error| {
                                V2StoreError::io(&manifest_path, "rename staging manifest", &error)
                            })?;
                            guard.disarm();
                            sync_dir_best_effort(&generations_dir);
                            return Ok(manifest_path);
                        }
                        ManifestTargetState::Unsafe(detail) => {
                            return Err(V2StoreError::UnsafePath {
                                path: manifest_path,
                                detail,
                            });
                        }
                    }
                }
                Err(V2StoreError::UnsafePath {
                    path: manifest_path,
                    detail: "v2 generation manifest destination changed repeatedly during publish"
                        .to_owned(),
                })
            }
        }
    }
}

/// Inspect the legacy v1 store under `<package_root>/target/faber/ir/v1` without mutating it.
///
/// # Errors
///
/// Returns [`MaintenanceError`] on unsafe paths or unexpected filesystem I/O errors.
pub fn inspect_legacy_v1_store(
    package_root: &Path,
) -> Result<LegacyV1Inspection, MaintenanceError> {
    let path = package_root.join(STORE_RELATIVE_ROOT);
    let exists = match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(MaintenanceError::UnsafePath {
                    path,
                    detail: "refusing symlink at legacy v1 store root".to_owned(),
                });
            }
            meta.file_type().is_dir()
        }
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => {
            return Err(MaintenanceError::Io {
                path,
                operation: "lstat legacy v1 store root",
                detail: error.to_string(),
            });
        }
    };
    let bytes = if exists {
        measure_store_bytes_if_exists(&path)?
    } else {
        0
    };
    Ok(LegacyV1Inspection {
        path,
        exists,
        bytes,
    })
}

/// Explicitly clean the legacy v1 store under `<package_root>/target/faber/ir/v1`, strictly
/// respecting v1's `commit.lock` and active `pins/*.json` reader leases.
///
/// Never touches the v2 store under [`STORE_V2_RELATIVE_ROOT`].
///
/// # Errors
///
/// Returns [`MaintenanceError`] if v1 safety checks, lock acquisition, or filesystem operations
/// fail.
pub fn clean_legacy_v1_store(
    package_root: &Path,
    stale_tmp_age: Duration,
) -> Result<CleanReport, MaintenanceError> {
    let legacy_store = GenerationStore::new(package_root.join(STORE_RELATIVE_ROOT));
    clean_store(&legacy_store, stale_tmp_age)
}

enum HeadV2State {
    Missing,
    Present(HeadPointerV2),
    Invalid(String),
    Unsafe { path: PathBuf, detail: String },
}

impl HeadV2State {
    const fn as_present(&self) -> Option<&HeadPointerV2> {
        match self {
            Self::Present(head) => Some(head),
            Self::Missing | Self::Invalid(_) | Self::Unsafe { .. } => None,
        }
    }

    fn matches_observed(&self, observed: &Self) -> bool {
        match (self, observed) {
            (Self::Missing, Self::Missing) => true,
            (Self::Present(left), Self::Present(right)) => left == right,
            (Self::Invalid(left), Self::Invalid(right)) => left == right,
            _ => false,
        }
    }
}

enum HeadManifestLoad {
    Hit {
        sequence: u64,
        manifest: GenerationManifest,
    },
    Miss(V2MissReason),
}

struct V2StoreSnapshot {
    head_bytes: Option<u64>,
    generations: Vec<GenerationFileEntry>,
    blobs: Vec<BlobFileEntry>,
    tmp_files: Vec<FileEntry>,
    total_bytes: u64,
}

fn read_artifact_checked(
    manifest: &GenerationManifest,
    blobs: &BlobStore,
    record: &ModuleArtifactRecord,
) -> Result<BlobReadOutcome, V2StoreError> {
    if !manifest.artifacts.contains(record) {
        return Err(V2StoreError::ArtifactNotInGeneration {
            generation_id: manifest.generation_id.clone(),
            module: record.module.clone(),
            tier: record.tier,
        });
    }
    blobs
        .read_verified(&record.payload_digest)
        .map_err(V2StoreError::from)
}

fn canonical_existing_v2_root(root: &Path) -> Result<Option<PathBuf>, V2StoreError> {
    let meta = match fs::symlink_metadata(root) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(V2StoreError::io(root, "lstat v2 store root", &error)),
    };
    if meta.file_type().is_symlink() {
        return Err(V2StoreError::UnsafePath {
            path: root.to_path_buf(),
            detail: "refusing symlink at v2 store root".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(V2StoreError::UnsafePath {
            path: root.to_path_buf(),
            detail: "v2 store root is not a directory".to_owned(),
        });
    }
    match fs::canonicalize(root) {
        Ok(canonical) => Ok(Some(canonical)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(V2StoreError::io(root, "canonicalize v2 store root", &error)),
    }
}

fn ensure_v2_root_dir(root: &Path) -> Result<PathBuf, V2StoreError> {
    if let Ok(meta) = fs::symlink_metadata(root) {
        if meta.file_type().is_symlink() {
            return Err(V2StoreError::UnsafePath {
                path: root.to_path_buf(),
                detail: "refusing symlink at v2 store root".to_owned(),
            });
        }
        if !meta.file_type().is_dir() {
            return Err(V2StoreError::UnsafePath {
                path: root.to_path_buf(),
                detail: "v2 store root is not a directory".to_owned(),
            });
        }
    }
    fs::create_dir_all(root)
        .map_err(|error| V2StoreError::io(root, "create v2 store root", &error))?;
    let meta = fs::symlink_metadata(root)
        .map_err(|error| V2StoreError::io(root, "lstat v2 store root", &error))?;
    if meta.file_type().is_symlink() {
        return Err(V2StoreError::UnsafePath {
            path: root.to_path_buf(),
            detail: "refusing symlink at v2 store root".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(V2StoreError::UnsafePath {
            path: root.to_path_buf(),
            detail: "v2 store root is not a directory".to_owned(),
        });
    }
    fs::canonicalize(root)
        .map_err(|error| V2StoreError::io(root, "canonicalize v2 store root", &error))
}

fn open_existing_safe_lockfile(
    lock_path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    writable: bool,
) -> Result<Option<File>, V2StoreError> {
    let prior_meta = match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            validate_lock_metadata(lock_path, &meta)?;
            meta
        }
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(V2StoreError::io(lock_path, "lstat v2 lock", &error)),
    };

    let mut options = OpenOptions::new();
    options.read(true).write(writable).create(false);
    let file = match options.open(lock_path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(V2StoreError::io(lock_path, "open v2 lock", &error)),
    };

    verify_open_lockfile(
        &file,
        lock_path,
        Some(&prior_meta),
        canonical_root,
        expected_canonical,
    )?;
    Ok(Some(file))
}

fn open_or_create_safe_lockfile(
    lock_path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<File, V2StoreError> {
    let prior_meta = match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            validate_lock_metadata(lock_path, &meta)?;
            Some(meta)
        }
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(V2StoreError::io(lock_path, "lstat v2 lock", &error)),
    };

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(|error| V2StoreError::io(lock_path, "open v2 lock", &error))?;

    verify_open_lockfile(
        &file,
        lock_path,
        prior_meta.as_ref(),
        canonical_root,
        expected_canonical,
    )?;
    Ok(file)
}

fn validate_lock_metadata(lock_path: &Path, meta: &fs::Metadata) -> Result<(), V2StoreError> {
    if meta.file_type().is_symlink() {
        return Err(V2StoreError::UnsafePath {
            path: lock_path.to_path_buf(),
            detail: "refusing symlink at v2 lockfile".to_owned(),
        });
    }
    if !meta.file_type().is_file() {
        return Err(V2StoreError::UnsafePath {
            path: lock_path.to_path_buf(),
            detail: "v2 lockfile is not a regular file".to_owned(),
        });
    }
    Ok(())
}

fn verify_open_lockfile(
    file: &File,
    lock_path: &Path,
    prior_meta: Option<&fs::Metadata>,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<(), V2StoreError> {
    let open_meta = file
        .metadata()
        .map_err(|error| V2StoreError::io(lock_path, "stat v2 lock", &error))?;
    if !open_meta.file_type().is_file() {
        return Err(V2StoreError::UnsafePath {
            path: lock_path.to_path_buf(),
            detail: "v2 lockfile is not a regular file".to_owned(),
        });
    }
    if let Some(meta) = prior_meta
        && !same_file_identity(meta, &open_meta)
    {
        return Err(V2StoreError::UnsafePath {
            path: lock_path.to_path_buf(),
            detail: "v2 lockfile changed identity during open".to_owned(),
        });
    }
    let canonical_lock = fs::canonicalize(lock_path)
        .map_err(|error| V2StoreError::io(lock_path, "canonicalize v2 lock", &error))?;
    if !canonical_lock.starts_with(canonical_root) || canonical_lock != expected_canonical {
        return Err(V2StoreError::UnsafePath {
            path: lock_path.to_path_buf(),
            detail: "v2 lockfile escapes canonical store root".to_owned(),
        });
    }
    Ok(())
}

fn probe_single_lock(
    root: &Path,
    canonical_root: &Path,
    file_name: &str,
) -> V2LockContentionStatus {
    let lock_path = root.join(file_name);
    let expected_canonical = canonical_root.join(file_name);
    // On POSIX, flock(2) supports exclusive probes on O_RDONLY handles so probes work even on
    // read-only stores. On Windows, LockFileEx exclusive probes require GENERIC_WRITE.
    let writable = !cfg!(unix);
    let file = match open_existing_safe_lockfile(
        &lock_path,
        canonical_root,
        &expected_canonical,
        writable,
    ) {
        Ok(Some(file)) => file,
        Ok(None) => return V2LockContentionStatus::Missing,
        Err(V2StoreError::UnsafePath { path, detail }) => {
            return V2LockContentionStatus::Unsafe { path, detail };
        }
        Err(error) => {
            return V2LockContentionStatus::Unavailable {
                detail: error.to_string(),
            };
        }
    };

    match file.try_lock() {
        Ok(()) => V2LockContentionStatus::Available,
        Err(TryLockError::WouldBlock) => V2LockContentionStatus::Contended,
        Err(TryLockError::Error(error)) => V2LockContentionStatus::Unavailable {
            detail: error.to_string(),
        },
    }
}

fn acquire_shared_with_retry(file: &File, lock_path: &Path) -> Result<(), V2StoreError> {
    let start = Instant::now();
    let mut backoff = LOCK_INITIAL_BACKOFF;
    loop {
        match file.try_lock_shared() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) if error.kind() == ErrorKind::Interrupted => {}
            Err(TryLockError::Error(error)) => {
                return Err(classify_lock_error(
                    lock_path,
                    "shared lifetime lock",
                    &error,
                ));
            }
        }
        if start.elapsed() >= LOCK_ACQUIRE_TIMEOUT {
            return Err(V2StoreError::LockTimeout {
                path: lock_path.to_path_buf(),
            });
        }
        thread::sleep(backoff);
        backoff = backoff.saturating_mul(2).min(LOCK_MAX_BACKOFF);
    }
}

fn acquire_exclusive_with_retry(file: &File, lock_path: &Path) -> Result<(), V2StoreError> {
    let start = Instant::now();
    let mut backoff = LOCK_INITIAL_BACKOFF;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) if error.kind() == ErrorKind::Interrupted => {}
            Err(TryLockError::Error(error)) => {
                return Err(classify_lock_error(
                    lock_path,
                    "exclusive commit lock",
                    &error,
                ));
            }
        }
        if start.elapsed() >= LOCK_ACQUIRE_TIMEOUT {
            return Err(V2StoreError::LockTimeout {
                path: lock_path.to_path_buf(),
            });
        }
        thread::sleep(backoff);
        backoff = backoff.saturating_mul(2).min(LOCK_MAX_BACKOFF);
    }
}

/// Classify a non-contention OS advisory locking error so callers fail closed and bypass caching
/// when reliable OS locking is unavailable.
pub(super) fn classify_lock_error(
    lock_path: &Path,
    label: &'static str,
    error: &io::Error,
) -> V2StoreError {
    if error.kind() == ErrorKind::Unsupported {
        return V2StoreError::LockUnavailable {
            path: lock_path.to_path_buf(),
            detail: format!("{label} unsupported on this filesystem: {error}"),
        };
    }
    V2StoreError::LockUnavailable {
        path: lock_path.to_path_buf(),
        detail: format!("failed to acquire {label}: {error}"),
    }
}

fn write_head_v2_file(
    root: &Path,
    canonical_root: &Path,
    tmp_dir: &Path,
    head: &HeadPointerV2,
) -> Result<(), V2StoreError> {
    let head_path = root.join(HEAD_FILE_NAME);
    let expected_canonical = canonical_root.join(HEAD_FILE_NAME);
    if let Ok(meta) = fs::symlink_metadata(&head_path) {
        if meta.file_type().is_symlink() {
            return Err(V2StoreError::UnsafePath {
                path: head_path,
                detail: "refusing symlink at v2 head pointer".to_owned(),
            });
        }
        if !meta.file_type().is_file() {
            return Err(V2StoreError::UnsafePath {
                path: head_path,
                detail: "v2 head pointer is not a regular file".to_owned(),
            });
        }
        let canonical = fs::canonicalize(&head_path).map_err(|error| {
            V2StoreError::io(&head_path, "canonicalize v2 head pointer", &error)
        })?;
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(V2StoreError::UnsafePath {
                path: head_path,
                detail: "v2 head pointer escapes canonical store root".to_owned(),
            });
        }
    }

    let json = head.to_canonical_json()?;
    let bytes = json.as_bytes();
    let expected_digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
    let (tmp_path, mut tmp_file) =
        create_staging_file(tmp_dir, "head-v2", &head.generation_id.as_str()[..12])
            .map_err(V2StoreError::from_generation_error)?;
    let mut guard = StagingGuard::new(tmp_path.clone());

    tmp_file
        .write_all(bytes)
        .map_err(|error| V2StoreError::io(&tmp_path, "write staging v2 head", &error))?;
    tmp_file
        .flush()
        .map_err(|error| V2StoreError::io(&tmp_path, "flush staging v2 head", &error))?;
    tmp_file
        .sync_all()
        .map_err(|error| V2StoreError::io(&tmp_path, "sync staging v2 head", &error))?;
    verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)
        .map_err(V2StoreError::from_generation_error)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &head_path)
        .map_err(|error| V2StoreError::io(&head_path, "rename staging v2 head", &error))?;
    guard.disarm();
    sync_dir_best_effort(root);
    Ok(())
}

fn scan_v2_store_entries(
    root: &Path,
    canonical_root: &Path,
) -> Result<V2StoreSnapshot, V2StoreError> {
    let mut total_bytes: u64 = 0;

    let head_path = root.join(HEAD_FILE_NAME);
    let head_bytes = inspect_contained_regular_file(
        &head_path,
        canonical_root,
        &canonical_root.join(HEAD_FILE_NAME),
    )
    .map_err(V2StoreError::from_maintenance_error)?
    .map(|meta| meta.len());
    if let Some(len) = head_bytes {
        total_bytes = total_bytes.saturating_add(len);
    }

    for lock_name in [LIFETIME_LOCK_FILE_NAME, COMMIT_LOCK_FILE_NAME] {
        let lock_path = root.join(lock_name);
        if let Some(meta) = inspect_contained_regular_file(
            &lock_path,
            canonical_root,
            &canonical_root.join(lock_name),
        )
        .map_err(V2StoreError::from_maintenance_error)?
        {
            total_bytes = total_bytes.saturating_add(meta.len());
        }
    }

    let generations =
        scan_generations_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    for entry in &generations {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    let blobs =
        scan_blobs_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    for entry in &blobs {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    let tmp_files =
        scan_tmp_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    for entry in &tmp_files {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    Ok(V2StoreSnapshot {
        head_bytes,
        generations,
        blobs,
        tmp_files,
        total_bytes,
    })
}

#[cfg(test)]
#[path = "store_v2_test.rs"]
mod store_v2_test;
