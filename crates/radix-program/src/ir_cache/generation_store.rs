//! Atomic generation commits and reader-pinned snapshots for the v1 IR cache store.
//!
//! Coexists with [`BlobStore`] under a single package-local cache root (`target/faber/ir/v1`):
//!
//! - `blobs/` and `tmp/` are shared with [`BlobStore`] (same-filesystem atomic staging).
//! - `generations/<generation_id>.json` stores immutable, verified [`GenerationManifest`] files.
//! - `head.json` holds the current [`HeadPointer`] (monotonic sequence + `generation_id`),
//!   swapped atomically under the short advisory lockfile `commit.lock`.
//! - `pins/<pin_id>.json` records active [`ReaderPin`] leases created by
//!   [`GenerationStore::open_pinned_generation`] and removed on [`Drop`], allowing future garbage
//!   collection to preserve every generation and blob referenced by an in-flight reader.
//!
//! Writers publish and verify all referenced blobs and write the immutable generation manifest
//! *before* acquiring `commit.lock`. The lock is held only to compare and atomically replace
//! `head.json`. Disjoint same-input updates retry optimistically and preserve every product;
//! conflicting revisions settle atomically on one complete generation so no reader ever observes
//! a partial or mixed snapshot.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::store_v2::{
    V2HeadRoute, V2MissReason, V2OpenOutcome, V2Snapshot, V2Store, V2StoreError,
};
use super::{
    ArtifactTier, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, BlobStore, BlobStoreError,
    BlobVerifyOutcome, GenerationId, GenerationManifest, LogicalModuleId, ModuleArtifactRecord,
    PackageLinkRecord, PayloadDigest, PayloadEncoding, STORE_SCHEMA_VERSION, Sha256Hex,
    StoreContractError, TierProfile,
};

/// Directory inside the cache root holding immutable verified generation manifests.
pub const GENERATIONS_DIR_NAME: &str = "generations";

/// Directory inside the cache root holding active reader pin/lease records.
pub const PINS_DIR_NAME: &str = "pins";

/// Filename of the atomically swapped head pointer under the cache root.
pub const HEAD_FILE_NAME: &str = "head.json";

/// Filename of the short-lived OS advisory commit lockfile under the cache root.
pub const COMMIT_LOCK_FILE_NAME: &str = "commit.lock";

/// Filename extension appended to generation manifest files.
pub const GENERATION_EXTENSION: &str = "json";

/// Filename extension appended to active reader pin files.
pub const PIN_EXTENSION: &str = "json";

const TMP_DIR_NAME: &str = "tmp";
const MAX_TEMP_CREATE_ATTEMPTS: usize = 1024;
const MAX_COMMIT_RETRIES: usize = 64;
const MAX_OPEN_RETRIES: usize = 16;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);
const LOCK_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const LOCK_MAX_BACKOFF: Duration = Duration::from_millis(10);
const RETRY_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const RETRY_MAX_BACKOFF: Duration = Duration::from_millis(5);
const HASH_READ_BUFFER_LEN: usize = 16 * 1024;

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
static PIN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically swapped pointer to the current published generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadPointer {
    /// Store schema version; must equal [`STORE_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Monotonically increasing commit sequence number (starts at 1 for the first commit).
    pub sequence: u64,
    /// Content-addressed identifier of the currently published [`GenerationManifest`].
    pub generation_id: GenerationId,
}

impl HeadPointer {
    /// Validate schema version, sequence number, and generation identifier.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field violates the v1 store contract.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        if self.sequence == 0 {
            return Err(StoreContractError::InvalidManifest {
                detail: "head pointer sequence must be >= 1".to_owned(),
            });
        }
        self.generation_id.validate("head.generation_id")
    }

    /// Serialize this head pointer to canonical JSON after validating invariants.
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

    /// Deserialize and validate a canonical JSON [`HeadPointer`].
    ///
    /// Schema version is checked before full struct decoding so older or future versions always
    /// report [`StoreContractError::UnsupportedSchemaVersion`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema version, malformed
    /// JSON, unknown fields, zero sequence, or invalid generation identifier.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value = parse_versioned_object(input, "head pointer")?;
        let head: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        head.validate()?;
        Ok(head)
    }
}

/// Active reader lease written under `<root>/pins/<pin_id>.json`.
///
/// Future garbage collection inspects these files to avoid deleting any generation manifest or
/// payload blob still pinned by a live reader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReaderPin {
    /// Store schema version; must equal [`STORE_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Unique identifier for this reader lease (matches filename stem).
    pub pin_id: String,
    /// Pinned immutable generation identifier.
    pub generation_id: GenerationId,
    /// OS process identifier of the reader holding this pin.
    pub pid: u32,
    /// Pin creation time in milliseconds since the Unix epoch.
    pub created_at_unix_ms: u64,
    /// Sorted, deduplicated SHA-256 digests of all payload blobs referenced by the generation.
    pub blob_digests: Vec<Sha256Hex>,
}

impl ReaderPin {
    /// Validate schema version, pin identifier, generation identifier, and blob digest list.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field is invalid.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        validate_pin_id(&self.pin_id)?;
        self.generation_id.validate("pin.generation_id")?;
        for digest in &self.blob_digests {
            digest.validate("pin.blob_digests")?;
        }
        Ok(())
    }

    /// Serialize this pin record to canonical JSON after validating invariants.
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

    /// Deserialize and validate a canonical JSON [`ReaderPin`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema version, malformed
    /// JSON, or invalid pin fields.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value = parse_versioned_object(input, "reader pin")?;
        let pin: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        pin.validate()?;
        Ok(pin)
    }
}

/// Conflict resolution policy for [`GenerationStore::update_generation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeConflictPolicy {
    /// Overwrite conflicting `(module, tier, profile)` or `(from_module, binding)` slots with the
    /// incoming record while preserving all disjoint entries from the current head.
    PreferIncoming,
    /// Preserve the current head's record on conflict and only add disjoint incoming slots.
    KeepExisting,
    /// Abort with [`GenerationStoreError::MergeConflict`] if any slot differs between head and
    /// incoming.
    FailOnConflict,
}

/// Outcome of advancing or merging the generation store head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitOutcome {
    /// Head atomically advanced to the exact manifest supplied by the caller.
    Committed,
    /// Head atomically advanced to a manifest merging the previous head and the incoming update.
    Merged,
    /// Head already pointed to the exact resulting generation; sequence was not incremented.
    Unchanged,
}

/// Result returned by [`GenerationStore::commit_generation`] and
/// [`GenerationStore::update_generation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitResult {
    /// Sequence number of the resulting head pointer.
    pub sequence: u64,
    /// Generation identifier now pointed to by head.
    pub generation_id: GenerationId,
    /// Whether head changed, merged, or was already identical.
    pub outcome: CommitOutcome,
}

/// Reason [`GenerationStore::open_pinned_generation_outcome`] returned a safe miss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationMissReason {
    /// Store root or `head.json` does not exist yet.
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
    /// Head changed repeatedly while trying to stabilize a pinned snapshot.
    HeadChangedDuringOpen {
        /// Number of open retries attempted.
        attempts: usize,
    },
    /// A symlink, non-regular file, non-directory container, or containment escape was detected.
    UnsafePath {
        /// Offending filesystem path.
        path: PathBuf,
        /// Reason the path was refused.
        detail: String,
    },
}

impl fmt::Display for GenerationMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoHead => f.write_str("no generation head is published"),
            Self::InvalidHead { detail } => write!(f, "generation head is invalid: {detail}"),
            Self::MissingManifest { generation_id } => {
                write!(f, "generation manifest `{generation_id}` is missing")
            }
            Self::InvalidManifest {
                generation_id,
                detail,
            } => write!(
                f,
                "generation manifest `{generation_id}` is invalid: {detail}"
            ),
            Self::InvalidBlob {
                generation_id,
                digest,
                reason,
            } => write!(
                f,
                "generation `{generation_id}` blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::HeadChangedDuringOpen { attempts } => write!(
                f,
                "generation head changed repeatedly during pinned open ({attempts} attempts)"
            ),
            Self::UnsafePath { path, detail } => {
                write!(
                    f,
                    "unsafe generation store path `{}`: {detail}",
                    path.display()
                )
            }
        }
    }
}

/// Outcome of opening a pinned reader snapshot.
#[derive(Debug)]
pub enum GenerationOpenOutcome {
    /// Complete, verified generation snapshot held open by an RAII pin guard.
    Pinned(PinnedGeneration),
    /// Store was absent, uninitialized, corrupt, incompatible, or unstable; no pin is retained.
    Miss(GenerationMissReason),
}

impl GenerationOpenOutcome {
    /// Return the pinned snapshot on [`Self::Pinned`], or `None` on [`Self::Miss`].
    pub fn into_option(self) -> Option<PinnedGeneration> {
        match self {
            Self::Pinned(pinned) => Some(pinned),
            Self::Miss(_) => None,
        }
    }

    /// Return the miss reason if opening did not produce a pinned snapshot.
    pub const fn miss_reason(&self) -> Option<&GenerationMissReason> {
        match self {
            Self::Pinned(_) => None,
            Self::Miss(reason) => Some(reason),
        }
    }
}

/// Errors returned by [`GenerationStore`] and [`PinnedGeneration`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationStoreError {
    /// A manifest, head pointer, pin record, or digest failed contract validation.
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
    /// Caller passed an artifact record not belonging to the pinned generation.
    ArtifactNotInGeneration {
        /// Pinned generation identifier.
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
    /// Timed out waiting to acquire the short commit advisory lock.
    LockTimeout {
        /// Path of the lockfile that stayed contended.
        path: PathBuf,
    },
    /// Optimistic merge retry budget was exhausted due to sustained concurrent commits.
    CommitRetryExhausted {
        /// Number of attempts executed before returning.
        attempts: usize,
    },
    /// Failed to allocate a unique staging filename inside `<root>/tmp/`.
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

impl GenerationStoreError {
    fn io(path: impl Into<PathBuf>, operation: &'static str, error: &io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }
}

impl From<StoreContractError> for GenerationStoreError {
    fn from(error: StoreContractError) -> Self {
        Self::InvalidContract(error)
    }
}

impl From<BlobStoreError> for GenerationStoreError {
    fn from(error: BlobStoreError) -> Self {
        Self::BlobStore(error)
    }
}

impl fmt::Display for GenerationStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContract(error) => write!(f, "invalid generation contract: {error}"),
            Self::BlobStore(error) => write!(f, "generation blob store error: {error}"),
            Self::MissingOrCorruptBlob { digest, reason } => write!(
                f,
                "cannot commit generation: blob `{}` failed verification: {reason}",
                digest.sha256
            ),
            Self::MergeConflict { detail } => {
                write!(f, "generation merge conflict: {detail}")
            }
            Self::ArtifactNotInGeneration {
                generation_id,
                module,
                tier,
            } => write!(
                f,
                "artifact `{}` tier `{}` does not belong to pinned generation `{generation_id}`",
                module.canonical_label(),
                tier.as_str()
            ),
            Self::UnsafePath { path, detail } => {
                write!(
                    f,
                    "unsafe generation store path `{}`: {detail}",
                    path.display()
                )
            }
            Self::LockTimeout { path } => {
                write!(f, "timed out acquiring commit lock `{}`", path.display())
            }
            Self::CommitRetryExhausted { attempts } => write!(
                f,
                "exhausted {attempts} optimistic retry attempts committing generation"
            ),
            Self::TempFileAllocationFailed { dir } => write!(
                f,
                "failed to allocate unique staging file in `{}`",
                dir.display()
            ),
            Self::Io {
                path,
                operation,
                detail,
            } => write!(
                f,
                "generation store I/O failure during {operation} on `{}`: {detail}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for GenerationStoreError {}

/// RAII handle keeping one verified generation snapshot protected for the lifetime of a reader.
///
/// For v1 stores, the backing lease file under `<root>/pins/<pin_id>.json` is removed on [`Drop`].
/// For v2 stores, an OS shared advisory lock on `<v2_root>/lifetime.lock` is held with zero disk
/// writes and released automatically on [`Drop`].
#[derive(Debug)]
pub struct PinnedGeneration {
    inner: PinnedBackend,
}

#[derive(Debug)]
enum PinnedBackend {
    V1 {
        pin_id: String,
        pin_path: PathBuf,
        sequence: u64,
        manifest: GenerationManifest,
        blobs: BlobStore,
    },
    V2(V2Snapshot),
}

impl PinnedGeneration {
    /// Wrap a zero-write v2 snapshot as a [`PinnedGeneration`].
    #[must_use]
    pub const fn from_v2(snapshot: V2Snapshot) -> Self {
        Self {
            inner: PinnedBackend::V2(snapshot),
        }
    }

    /// Return `true` when backed by a zero-write v2 snapshot (`lifetime.lock` shared lease).
    #[must_use]
    pub const fn is_v2(&self) -> bool {
        matches!(self.inner, PinnedBackend::V2(_))
    }

    /// Return the pinned generation identifier.
    pub fn generation_id(&self) -> &GenerationId {
        match &self.inner {
            PinnedBackend::V1 { manifest, .. } => &manifest.generation_id,
            PinnedBackend::V2(snapshot) => snapshot.generation_id(),
        }
    }

    /// Return the head sequence number observed when this snapshot was pinned.
    pub const fn sequence(&self) -> u64 {
        match &self.inner {
            PinnedBackend::V1 { sequence, .. } => *sequence,
            PinnedBackend::V2(snapshot) => snapshot.sequence(),
        }
    }

    /// Return the unique reader pin identifier (empty string for zero-pin v2 snapshots).
    pub fn pin_id(&self) -> &str {
        match &self.inner {
            PinnedBackend::V1 { pin_id, .. } => pin_id,
            PinnedBackend::V2(_) => "",
        }
    }

    /// Return the path of the active reader pin file on disk (empty path for v2 snapshots).
    pub fn pin_path(&self) -> &Path {
        match &self.inner {
            PinnedBackend::V1 { pin_path, .. } => pin_path,
            PinnedBackend::V2(_) => Path::new(""),
        }
    }

    /// Borrow the verified immutable [`GenerationManifest`] for this snapshot.
    pub const fn manifest(&self) -> &GenerationManifest {
        match &self.inner {
            PinnedBackend::V1 { manifest, .. } => manifest,
            PinnedBackend::V2(snapshot) => snapshot.manifest(),
        }
    }

    /// Read and verify one payload blob belonging to this pinned generation.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError::ArtifactNotInGeneration`] if `record` is not part of the
    /// pinned manifest, or [`GenerationStoreError::BlobStore`] on invalid digests or unexpected
    /// filesystem I/O failures.
    pub fn read_artifact(
        &self,
        record: &ModuleArtifactRecord,
    ) -> Result<BlobReadOutcome, GenerationStoreError> {
        match &self.inner {
            PinnedBackend::V1 {
                manifest, blobs, ..
            } => {
                if !manifest.artifacts.contains(record) {
                    return Err(GenerationStoreError::ArtifactNotInGeneration {
                        generation_id: manifest.generation_id.clone(),
                        module: record.module.clone(),
                        tier: record.tier,
                    });
                }
                blobs
                    .read_verified(&record.payload_digest)
                    .map_err(GenerationStoreError::from)
            }
            PinnedBackend::V2(snapshot) => snapshot
                .read_artifact(record)
                .map_err(v2_store_error_to_generation),
        }
    }
}

impl Drop for PinnedGeneration {
    fn drop(&mut self) {
        if let PinnedBackend::V1 { pin_path, .. } = &self.inner {
            drop(fs::remove_file(pin_path));
        }
    }
}

#[derive(Debug, Clone)]
enum StoreBackend {
    V1,
    V2 { store: V2Store, route: V2HeadRoute },
}

/// Local atomic generation store rooted alongside a [`BlobStore`].
#[derive(Debug, Clone)]
pub struct GenerationStore {
    root: PathBuf,
    blobs: BlobStore,
    backend: StoreBackend,
}

impl GenerationStore {
    /// Construct a handle for a legacy v1 generation store rooted at `root`.
    ///
    /// No directories are created until a blob, generation, or head commit is written.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let blobs = BlobStore::new(&root);
        Self {
            root,
            blobs,
            backend: StoreBackend::V1,
        }
    }

    /// Construct a handle backed by a v2 store (`target/faber/ir/v2`) targeting the named
    /// per-route head `heads/<route>.json` with zero-write warm reads and two-lock safety.
    pub fn for_v2_route(root: impl Into<PathBuf>, route: V2HeadRoute) -> Self {
        let root = root.into();
        let store = V2Store::new(&root);
        let blobs = store.blobs().clone();
        Self {
            root,
            blobs,
            backend: StoreBackend::V2 { store, route },
        }
    }

    /// Return `true` when this store handle targets the v2 namespace and named-head contract.
    #[must_use]
    pub const fn is_v2(&self) -> bool {
        matches!(self.backend, StoreBackend::V2 { .. })
    }

    /// Borrow the backing [`V2Store`] and [`V2HeadRoute`] when this handle targets v2.
    #[must_use]
    pub const fn v2_parts(&self) -> Option<(&V2Store, &V2HeadRoute)> {
        match &self.backend {
            StoreBackend::V1 => None,
            StoreBackend::V2 { store, route } => Some((store, route)),
        }
    }

    /// Return the configured cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Borrow the underlying content-addressed [`BlobStore`].
    pub const fn blobs(&self) -> &BlobStore {
        &self.blobs
    }

    /// Return the `<root>/generations` directory path.
    pub fn generations_dir(&self) -> PathBuf {
        self.root.join(GENERATIONS_DIR_NAME)
    }

    /// Return the `<root>/pins` directory path (unused for v2 stores).
    pub fn pins_dir(&self) -> PathBuf {
        self.root.join(PINS_DIR_NAME)
    }

    /// Return the active head pointer file path (`<root>/head.json` for v1, or
    /// `<v2_root>/heads/<route>.json` for v2).
    pub fn head_path(&self) -> PathBuf {
        match &self.backend {
            StoreBackend::V1 => self.root.join(HEAD_FILE_NAME),
            StoreBackend::V2 { store, route } => store.head_path_for(route),
        }
    }

    /// Return the `<root>/commit.lock` advisory lockfile path.
    pub fn commit_lock_path(&self) -> PathBuf {
        self.root.join(COMMIT_LOCK_FILE_NAME)
    }

    /// Compute the immutable manifest path `<root>/generations/<generation_id>.json`.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError::InvalidContract`] if `generation_id` is not 64 lowercase
    /// hexadecimal characters.
    pub fn generation_path(&self, id: &GenerationId) -> Result<PathBuf, GenerationStoreError> {
        id.validate("generation.id")?;
        Ok(self.generations_dir().join(generation_file_name(id)))
    }

    /// Verify `bytes` against `expected` and publish them through the underlying [`BlobStore`].
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError::BlobStore`] if validation, staging, or publication fails.
    pub fn publish_blob(
        &self,
        expected: &PayloadDigest,
        bytes: &[u8],
    ) -> Result<BlobPublishOutcome, GenerationStoreError> {
        self.blobs
            .publish(expected, bytes)
            .map_err(GenerationStoreError::from)
    }

    /// Compute `bytes`'s [`PayloadDigest`] under `encoding` and publish it through [`BlobStore`].
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError::BlobStore`] if staging or publication fails.
    pub fn publish_blob_bytes(
        &self,
        bytes: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<(PayloadDigest, BlobPublishOutcome), GenerationStoreError> {
        self.blobs
            .publish_bytes(bytes, encoding)
            .map_err(GenerationStoreError::from)
    }

    /// Read and validate the current [`HeadPointer`] if present.
    ///
    /// Returns `Ok(None)` when the store root or `head.json` does not exist yet.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] if `head.json` is unsafe, malformed, uses an unsupported
    /// schema version, or encounters an unexpected I/O error.
    pub fn read_head(&self) -> Result<Option<HeadPointer>, GenerationStoreError> {
        match self.read_head_state()? {
            HeadState::Present(head) => Ok(Some(head)),
            HeadState::Missing => Ok(None),
            HeadState::Invalid(detail) => Err(GenerationStoreError::InvalidContract(
                StoreContractError::InvalidManifest { detail },
            )),
            HeadState::Unsafe { path, detail } => {
                Err(GenerationStoreError::UnsafePath { path, detail })
            }
        }
    }

    /// Load and fully verify an immutable [`GenerationManifest`] by identifier.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] on invalid IDs, unsafe paths, malformed/incompatible JSON,
    /// mismatched `generation_id`, or unexpected I/O failures.
    pub fn load_manifest(
        &self,
        id: &GenerationId,
    ) -> Result<Option<GenerationManifest>, GenerationStoreError> {
        match self.load_manifest_state(id)? {
            ManifestState::Present(manifest) => Ok(Some(manifest)),
            ManifestState::Missing => Ok(None),
            ManifestState::Invalid(detail) => Err(GenerationStoreError::InvalidContract(
                StoreContractError::InvalidManifest { detail },
            )),
            ManifestState::Unsafe { path, detail } => {
                Err(GenerationStoreError::UnsafePath { path, detail })
            }
        }
    }

    /// Atomically commit a complete [`GenerationManifest`] as the new store head.
    ///
    /// A protective writer pin is persisted and fenced against concurrent maintenance before
    /// verifying referenced blobs and writing the immutable manifest file, preventing concurrent
    /// `collect_garbage_at` / `clean_store_at` sweeps from reclaiming incoming blobs or manifests in
    /// flight. `commit.lock` is released during blob verification and manifest persistence, then
    /// re-acquired only to atomically replace `head.json`.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] if manifest validation fails, any referenced blob is
    /// missing or corrupt, manifest persistence fails, the lock times out, or an unsafe path is
    /// detected.
    pub fn commit_generation(
        &self,
        manifest: &GenerationManifest,
    ) -> Result<CommitResult, GenerationStoreError> {
        if let StoreBackend::V2 { store, route } = &self.backend {
            return store
                .commit_generation_for(route, manifest)
                .map_err(v2_store_error_to_generation);
        }
        validate_manifest_full(manifest)?;
        if !self.root.exists() {
            self.verify_all_blobs(manifest)?;
        }

        let canonical_root = self.ensure_root_dir()?;
        let tmp_dir = ensure_safe_dir(&self.root, &canonical_root, &[TMP_DIR_NAME])?;
        let generations_dir =
            ensure_safe_dir(&self.root, &canonical_root, &[GENERATIONS_DIR_NAME])?;
        let pins_dir = ensure_safe_dir(&self.root, &canonical_root, &[PINS_DIR_NAME])?;

        // WHY: Publish the writer pin and fence against `commit.lock` before verifying blobs or
        // writing the manifest so no in-flight GC/clean can delete them before `head.json` swaps.
        let temp_pin = write_pin_guard(&canonical_root, &tmp_dir, &pins_dir, manifest)?;
        {
            let _fence = self.acquire_commit_lock(&canonical_root)?;
        }

        self.verify_all_blobs(manifest)?;
        self.write_verified_manifest(&canonical_root, &tmp_dir, &generations_dir, manifest)?;

        let lock = self.acquire_commit_lock(&canonical_root)?;
        let result = self.swap_head_under_lock(
            &canonical_root,
            &tmp_dir,
            &manifest.generation_id,
            CommitOutcome::Committed,
        );
        drop(lock);
        drop(temp_pin);
        result
    }

    /// Atomically merge `incoming` with the current head when both share the same package, entry,
    /// and derivation inputs digest, retrying optimistically on concurrent head advances.
    ///
    /// Disjoint `(module, tier, profile)` artifacts and `(from_module, binding)` links from both
    /// writers are preserved. If the current head is missing, corrupt, incomplete, or describes
    /// different package/entry/derivation inputs, `incoming` is committed directly as a fresh
    /// complete generation.
    ///
    /// Protective writer pins are persisted and fenced against `commit.lock` before verifying
    /// blobs and writing manifests. All blob verification and manifest writes happen *outside*
    /// `commit.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] if `incoming` is invalid, any of `incoming`'s blobs are
    /// missing or corrupt, `conflict_policy` is [`MergeConflictPolicy::FailOnConflict`] and a slot
    /// disagrees, retries are exhausted, or a filesystem/safety error occurs.
    pub fn update_generation(
        &self,
        incoming: &GenerationManifest,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<CommitResult, GenerationStoreError> {
        if let StoreBackend::V2 { store, route } = &self.backend {
            return store
                .update_generation_for(route, incoming, conflict_policy)
                .map_err(v2_store_error_to_generation);
        }
        validate_manifest_full(incoming)?;
        if !self.root.exists() {
            self.verify_all_blobs(incoming)?;
        }

        let canonical_root = self.ensure_root_dir()?;
        let tmp_dir = ensure_safe_dir(&self.root, &canonical_root, &[TMP_DIR_NAME])?;
        let generations_dir =
            ensure_safe_dir(&self.root, &canonical_root, &[GENERATIONS_DIR_NAME])?;
        let pins_dir = ensure_safe_dir(&self.root, &canonical_root, &[PINS_DIR_NAME])?;

        // WHY: Pin incoming blobs and fence against `commit.lock` before verification so
        // concurrent GC/clean cannot reclaim incoming blobs during optimistic merge retries.
        let incoming_pin = write_pin_guard(&canonical_root, &tmp_dir, &pins_dir, incoming)?;
        {
            let _fence = self.acquire_commit_lock(&canonical_root)?;
        }
        self.verify_all_blobs(incoming)?;

        let incoming_digests: BTreeSet<PayloadDigest> = incoming
            .artifacts
            .iter()
            .map(|record| record.payload_digest.clone())
            .collect();

        let mut backoff = RETRY_INITIAL_BACKOFF;
        for _attempt in 0..MAX_COMMIT_RETRIES {
            let observed = self.read_head_state()?;
            if let HeadState::Unsafe { path, detail } = observed {
                return Err(GenerationStoreError::UnsafePath { path, detail });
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

            let candidate_pin = if candidate.generation_id == incoming.generation_id {
                None
            } else {
                let pin = write_pin_guard(&canonical_root, &tmp_dir, &pins_dir, &candidate)?;
                {
                    let _fence = self.acquire_commit_lock(&canonical_root)?;
                }
                if self
                    .find_invalid_blob_excluding(&candidate, &incoming_digests)?
                    .is_some()
                {
                    drop(pin);
                    thread::sleep(backoff);
                    backoff = backoff.saturating_mul(2).min(RETRY_MAX_BACKOFF);
                    continue;
                }
                Some(pin)
            };

            self.write_verified_manifest(&canonical_root, &tmp_dir, &generations_dir, &candidate)?;

            let lock = self.acquire_commit_lock(&canonical_root)?;
            let current = self.read_head_state()?;
            if let HeadState::Unsafe { path, detail } = current {
                drop(lock);
                drop(candidate_pin);
                return Err(GenerationStoreError::UnsafePath { path, detail });
            }

            if current.matches_observed(&observed) {
                let next_seq = observed_head
                    .as_ref()
                    .map_or(1, |head| head.sequence.saturating_add(1));
                let new_head = HeadPointer {
                    schema_version: STORE_SCHEMA_VERSION,
                    sequence: next_seq,
                    generation_id: candidate.generation_id.clone(),
                };
                write_head_file(&self.root, &canonical_root, &tmp_dir, &new_head)?;
                drop(lock);
                drop(candidate_pin);
                drop(incoming_pin);
                return Ok(CommitResult {
                    sequence: next_seq,
                    generation_id: candidate.generation_id,
                    outcome,
                });
            }

            drop(lock);
            drop(candidate_pin);
            thread::sleep(backoff);
            backoff = backoff.saturating_mul(2).min(RETRY_MAX_BACKOFF);
        }

        Err(GenerationStoreError::CommitRetryExhausted {
            attempts: MAX_COMMIT_RETRIES,
        })
    }

    /// Open a reader-pinned snapshot of the current complete generation.
    ///
    /// Returns `Ok(None)` if the store is missing, uninitialized, corrupt, incompatible, or fails
    /// full blob verification. Never creates directories on a miss and never returns a partial or
    /// mixed generation.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] only for unexpected filesystem I/O failures.
    pub fn open_pinned_generation(&self) -> Result<Option<PinnedGeneration>, GenerationStoreError> {
        self.open_pinned_generation_outcome()
            .map(GenerationOpenOutcome::into_option)
    }

    /// Open a reader-pinned snapshot of the current generation without streaming and hashing all
    /// referenced blobs up front.
    ///
    /// Callers must read every needed payload through [`PinnedGeneration::read_artifact`], which
    /// enforces path safety, symlink refusal, identity agreement, length, and SHA-256 verification.
    /// Intended for metadata-first exact-hit checks so misses perform zero full-blob reads and
    /// hits verify each module blob once while staging.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] only for unexpected filesystem I/O failures.
    pub fn open_pinned_generation_metadata(
        &self,
    ) -> Result<Option<PinnedGeneration>, GenerationStoreError> {
        self.open_pinned_generation_metadata_outcome()
            .map(GenerationOpenOutcome::into_option)
    }

    /// Variant of [`Self::open_pinned_generation_metadata`] preserving the typed miss reason.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] only for unexpected filesystem I/O failures.
    pub fn open_pinned_generation_metadata_outcome(
        &self,
    ) -> Result<GenerationOpenOutcome, GenerationStoreError> {
        self.open_pinned_generation_inner(false)
    }

    /// Open a reader-pinned snapshot of the current complete generation, preserving the miss
    /// reason when no valid generation can be served.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStoreError`] only for unexpected filesystem I/O failures.
    pub fn open_pinned_generation_outcome(
        &self,
    ) -> Result<GenerationOpenOutcome, GenerationStoreError> {
        self.open_pinned_generation_inner(true)
    }

    fn open_pinned_generation_inner(
        &self,
        verify_blobs: bool,
    ) -> Result<GenerationOpenOutcome, GenerationStoreError> {
        if let StoreBackend::V2 { store, route } = &self.backend {
            let outcome = if verify_blobs {
                store.open_snapshot_for(route)
            } else {
                store.open_snapshot_metadata_for(route)
            }
            .map_err(v2_store_error_to_generation)?;
            return Ok(match outcome {
                V2OpenOutcome::Hit(snapshot) => {
                    GenerationOpenOutcome::Pinned(PinnedGeneration::from_v2(snapshot))
                }
                V2OpenOutcome::Miss(reason) => {
                    GenerationOpenOutcome::Miss(v2_miss_to_generation_miss(reason))
                }
            });
        }
        for _attempt in 0..MAX_OPEN_RETRIES {
            let head = match self.read_head_state()? {
                HeadState::Missing => {
                    return Ok(GenerationOpenOutcome::Miss(GenerationMissReason::NoHead));
                }
                HeadState::Invalid(detail) => {
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::InvalidHead { detail },
                    ));
                }
                HeadState::Unsafe { path, detail } => {
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::UnsafePath { path, detail },
                    ));
                }
                HeadState::Present(head) => head,
            };

            let manifest = match self.load_manifest_state(&head.generation_id)? {
                ManifestState::Present(manifest) => manifest,
                ManifestState::Missing => {
                    // Check if head advanced concurrently (for example after a GC sweep).
                    if let HeadState::Present(rechecked) = self.read_head_state()?
                        && rechecked.generation_id != head.generation_id
                    {
                        continue;
                    }
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::MissingManifest {
                            generation_id: head.generation_id,
                        },
                    ));
                }
                ManifestState::Invalid(detail) => {
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::InvalidManifest {
                            generation_id: head.generation_id,
                            detail,
                        },
                    ));
                }
                ManifestState::Unsafe { path, detail } => {
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::UnsafePath { path, detail },
                    ));
                }
            };

            let canonical_root = match fs::canonicalize(&self.root) {
                Ok(root) => root,
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    return Ok(GenerationOpenOutcome::Miss(GenerationMissReason::NoHead));
                }
                Err(error) => {
                    return Err(GenerationStoreError::io(
                        &self.root,
                        "canonicalize store root",
                        &error,
                    ));
                }
            };

            let tmp_dir = ensure_safe_dir(&self.root, &canonical_root, &[TMP_DIR_NAME])?;
            let pins_dir = ensure_safe_dir(&self.root, &canonical_root, &[PINS_DIR_NAME])?;
            let pin_guard = write_pin_guard(&canonical_root, &tmp_dir, &pins_dir, &manifest)?;

            // Re-check head *after* persisting the pin so a GC racing before our pin landed
            // cannot invalidate the generation we intend to read.
            match self.read_head_state()? {
                HeadState::Present(rechecked) if rechecked.generation_id == head.generation_id => {}
                HeadState::Present(_) => {
                    drop(pin_guard);
                    continue;
                }
                HeadState::Missing => {
                    drop(pin_guard);
                    return Ok(GenerationOpenOutcome::Miss(GenerationMissReason::NoHead));
                }
                HeadState::Invalid(detail) => {
                    drop(pin_guard);
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::InvalidHead { detail },
                    ));
                }
                HeadState::Unsafe { path, detail } => {
                    drop(pin_guard);
                    return Ok(GenerationOpenOutcome::Miss(
                        GenerationMissReason::UnsafePath { path, detail },
                    ));
                }
            }

            if verify_blobs && let Some((digest, reason)) = self.find_invalid_blob(&manifest)? {
                drop(pin_guard);
                return Ok(GenerationOpenOutcome::Miss(
                    GenerationMissReason::InvalidBlob {
                        generation_id: manifest.generation_id,
                        digest,
                        reason,
                    },
                ));
            }

            let (pin_id, pin_path) = pin_guard.into_parts();
            return Ok(GenerationOpenOutcome::Pinned(PinnedGeneration {
                inner: PinnedBackend::V1 {
                    pin_id,
                    pin_path,
                    sequence: head.sequence,
                    manifest,
                    blobs: self.blobs.clone(),
                },
            }));
        }

        Ok(GenerationOpenOutcome::Miss(
            GenerationMissReason::HeadChangedDuringOpen {
                attempts: MAX_OPEN_RETRIES,
            },
        ))
    }

    fn build_merge_candidate(
        &self,
        observed_head: Option<&HeadPointer>,
        incoming: &GenerationManifest,
        incoming_digests: &BTreeSet<PayloadDigest>,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<(GenerationManifest, CommitOutcome), GenerationStoreError> {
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
                return Err(GenerationStoreError::UnsafePath { path, detail });
            }
        };

        let same_inputs = current.package == incoming.package
            && current.entry == incoming.entry
            && current.derivation_inputs_digest == incoming.derivation_inputs_digest;
        if !same_inputs {
            return Ok((incoming.clone(), CommitOutcome::Committed));
        }

        // Only carry forward a prior head whose blobs are all still complete and verified.
        for record in &current.artifacts {
            if !incoming_digests.contains(&record.payload_digest)
                && !self.blobs.verify_blob(&record.payload_digest)?.is_valid()
            {
                return Ok((incoming.clone(), CommitOutcome::Committed));
            }
        }

        let merged = merge_manifests(&current, incoming, conflict_policy)?;
        let outcome = if merged.generation_id == incoming.generation_id {
            CommitOutcome::Committed
        } else {
            CommitOutcome::Merged
        };
        Ok((merged, outcome))
    }

    fn verify_all_blobs(&self, manifest: &GenerationManifest) -> Result<(), GenerationStoreError> {
        if let Some((digest, reason)) = self.find_invalid_blob(manifest)? {
            return Err(GenerationStoreError::MissingOrCorruptBlob { digest, reason });
        }
        Ok(())
    }

    fn find_invalid_blob(
        &self,
        manifest: &GenerationManifest,
    ) -> Result<Option<(PayloadDigest, BlobMissReason)>, GenerationStoreError> {
        let empty = BTreeSet::new();
        self.find_invalid_blob_excluding(manifest, &empty)
    }

    fn find_invalid_blob_excluding(
        &self,
        manifest: &GenerationManifest,
        already_verified: &BTreeSet<PayloadDigest>,
    ) -> Result<Option<(PayloadDigest, BlobMissReason)>, GenerationStoreError> {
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
    ) -> Result<CommitResult, GenerationStoreError> {
        let current = self.read_head_state()?;
        let next_seq = match current {
            HeadState::Present(head) => {
                if &head.generation_id == generation_id {
                    return Ok(CommitResult {
                        sequence: head.sequence,
                        generation_id: head.generation_id,
                        outcome: CommitOutcome::Unchanged,
                    });
                }
                head.sequence.saturating_add(1)
            }
            HeadState::Missing | HeadState::Invalid(_) => 1,
            HeadState::Unsafe { path, detail } => {
                return Err(GenerationStoreError::UnsafePath { path, detail });
            }
        };

        let new_head = HeadPointer {
            schema_version: STORE_SCHEMA_VERSION,
            sequence: next_seq,
            generation_id: generation_id.clone(),
        };
        write_head_file(&self.root, canonical_root, tmp_dir, &new_head)?;
        Ok(CommitResult {
            sequence: next_seq,
            generation_id: generation_id.clone(),
            outcome,
        })
    }

    fn read_head_state(&self) -> Result<HeadState, GenerationStoreError> {
        let canonical_root = match fs::canonicalize(&self.root) {
            Ok(root) => root,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(HeadState::Missing),
            Err(error) => {
                return Err(GenerationStoreError::io(
                    &self.root,
                    "canonicalize store root",
                    &error,
                ));
            }
        };

        let head_path = self.head_path();
        let expected_canonical = canonical_root.join(HEAD_FILE_NAME);
        let text =
            match read_contained_regular_utf8(&head_path, &canonical_root, &expected_canonical)? {
                ReadFileState::Missing => return Ok(HeadState::Missing),
                ReadFileState::Unsafe(detail) => {
                    return Ok(HeadState::Unsafe {
                        path: head_path,
                        detail,
                    });
                }
                ReadFileState::Content(text) => text,
            };

        match HeadPointer::from_canonical_json(&text) {
            Ok(head) => Ok(HeadState::Present(head)),
            Err(error) => Ok(HeadState::Invalid(error.to_string())),
        }
    }

    fn load_manifest_state(
        &self,
        id: &GenerationId,
    ) -> Result<ManifestState, GenerationStoreError> {
        id.validate("generation.id")?;
        let canonical_root = match fs::canonicalize(&self.root) {
            Ok(root) => root,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(ManifestState::Missing);
            }
            Err(error) => {
                return Err(GenerationStoreError::io(
                    &self.root,
                    "canonicalize store root",
                    &error,
                ));
            }
        };

        let generations_dir = self.generations_dir();
        let expected_dir = canonical_root.join(GENERATIONS_DIR_NAME);
        if let Some(detail) =
            check_container_for_read(&generations_dir, &canonical_root, &expected_dir)?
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
        let text = match read_contained_regular_utf8(
            &manifest_path,
            &canonical_root,
            &expected_canonical,
        )? {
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
    ) -> Result<PathBuf, GenerationStoreError> {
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
        )? == ManifestTargetState::Valid
        {
            return Ok(manifest_path);
        }

        let (tmp_path, mut tmp_file) =
            create_staging_file(tmp_dir, "gen", &manifest.generation_id.as_str()[..12])?;
        let mut guard = StagingGuard::new(tmp_path.clone());

        tmp_file.write_all(bytes).map_err(|error| {
            GenerationStoreError::io(&tmp_path, "write staging manifest", &error)
        })?;
        tmp_file.flush().map_err(|error| {
            GenerationStoreError::io(&tmp_path, "flush staging manifest", &error)
        })?;
        tmp_file.sync_all().map_err(|error| {
            GenerationStoreError::io(&tmp_path, "sync staging manifest", &error)
        })?;
        verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)?;
        drop(tmp_file);

        let generations_dir = ensure_safe_dir(&self.root, canonical_root, &[GENERATIONS_DIR_NAME])?;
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
                    )? {
                        ManifestTargetState::Valid => return Ok(manifest_path),
                        ManifestTargetState::Missing | ManifestTargetState::Corrupt => {
                            fs::rename(&tmp_path, &manifest_path).map_err(|error| {
                                GenerationStoreError::io(
                                    &manifest_path,
                                    "rename staging manifest",
                                    &error,
                                )
                            })?;
                            guard.disarm();
                            sync_dir_best_effort(&generations_dir);
                            return Ok(manifest_path);
                        }
                        ManifestTargetState::Unsafe(detail) => {
                            return Err(GenerationStoreError::UnsafePath {
                                path: manifest_path,
                                detail,
                            });
                        }
                    }
                }
                Err(GenerationStoreError::UnsafePath {
                    path: manifest_path,
                    detail: "generation manifest destination changed repeatedly during publish"
                        .to_owned(),
                })
            }
        }
    }

    pub(crate) fn acquire_commit_lock(
        &self,
        canonical_root: &Path,
    ) -> Result<File, GenerationStoreError> {
        let lock_path = self.commit_lock_path();
        let expected_canonical = canonical_root.join(COMMIT_LOCK_FILE_NAME);
        let prior_meta = match fs::symlink_metadata(&lock_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(GenerationStoreError::UnsafePath {
                        path: lock_path,
                        detail: "refusing symlink at commit lockfile".to_owned(),
                    });
                }
                if !meta.file_type().is_file() {
                    return Err(GenerationStoreError::UnsafePath {
                        path: lock_path,
                        detail: "commit lockfile is not a regular file".to_owned(),
                    });
                }
                Some(meta)
            }
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => {
                return Err(GenerationStoreError::io(
                    &lock_path,
                    "lstat commit lock",
                    &error,
                ));
            }
        };

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|error| GenerationStoreError::io(&lock_path, "open commit lock", &error))?;

        let open_meta = file
            .metadata()
            .map_err(|error| GenerationStoreError::io(&lock_path, "stat commit lock", &error))?;
        if !open_meta.file_type().is_file() {
            return Err(GenerationStoreError::UnsafePath {
                path: lock_path,
                detail: "commit lockfile is not a regular file".to_owned(),
            });
        }
        if let Some(meta) = &prior_meta
            && !same_file_identity(meta, &open_meta)
        {
            return Err(GenerationStoreError::UnsafePath {
                path: lock_path,
                detail: "commit lockfile changed identity during open".to_owned(),
            });
        }

        let canonical_lock = fs::canonicalize(&lock_path).map_err(|error| {
            GenerationStoreError::io(&lock_path, "canonicalize commit lock", &error)
        })?;
        if !canonical_lock.starts_with(canonical_root) || canonical_lock != expected_canonical {
            return Err(GenerationStoreError::UnsafePath {
                path: lock_path,
                detail: "commit lockfile escapes canonical store root".to_owned(),
            });
        }

        let start = Instant::now();
        let mut backoff = LOCK_INITIAL_BACKOFF;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(error)) if error.kind() == ErrorKind::Interrupted => {}
                Err(TryLockError::Error(error)) => {
                    return Err(GenerationStoreError::io(
                        &lock_path,
                        "acquire commit lock",
                        &error,
                    ));
                }
            }
            if start.elapsed() >= LOCK_ACQUIRE_TIMEOUT {
                return Err(GenerationStoreError::LockTimeout { path: lock_path });
            }
            thread::sleep(backoff);
            backoff = backoff.saturating_mul(2).min(LOCK_MAX_BACKOFF);
        }
    }

    fn ensure_root_dir(&self) -> Result<PathBuf, GenerationStoreError> {
        fs::create_dir_all(&self.root)
            .map_err(|error| GenerationStoreError::io(&self.root, "create store root", &error))?;
        let meta = fs::symlink_metadata(&self.root)
            .map_err(|error| GenerationStoreError::io(&self.root, "lstat store root", &error))?;
        if !meta.file_type().is_dir() && !meta.file_type().is_symlink() {
            return Err(GenerationStoreError::UnsafePath {
                path: self.root.clone(),
                detail: "store root is not a directory".to_owned(),
            });
        }
        fs::canonicalize(&self.root).map_err(|error| {
            GenerationStoreError::io(&self.root, "canonicalize store root", &error)
        })
    }
}

enum HeadState {
    Missing,
    Present(HeadPointer),
    Invalid(String),
    Unsafe { path: PathBuf, detail: String },
}

impl HeadState {
    const fn as_present(&self) -> Option<&HeadPointer> {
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

pub(super) enum ManifestState {
    Missing,
    Present(GenerationManifest),
    Invalid(String),
    Unsafe { path: PathBuf, detail: String },
}

#[derive(PartialEq, Eq)]
pub(super) enum ManifestTargetState {
    Missing,
    Valid,
    Corrupt,
    Unsafe(String),
}

pub(super) enum ContainerCheck {
    Missing,
    Unsafe(String),
}

pub(super) enum ReadFileState {
    Missing,
    Unsafe(String),
    Content(String),
}

pub(super) struct StagingGuard {
    path: PathBuf,
    active: bool,
}

impl StagingGuard {
    pub(super) const fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    pub(super) const fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.active {
            drop(fs::remove_file(&self.path));
        }
    }
}

struct PinGuard {
    pin_id: String,
    pin_path: PathBuf,
    active: bool,
}

impl PinGuard {
    const fn new(pin_id: String, pin_path: PathBuf) -> Self {
        Self {
            pin_id,
            pin_path,
            active: true,
        }
    }

    fn into_parts(mut self) -> (String, PathBuf) {
        self.active = false;
        (
            std::mem::take(&mut self.pin_id),
            std::mem::take(&mut self.pin_path),
        )
    }
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        if self.active {
            drop(fs::remove_file(&self.pin_path));
        }
    }
}

pub(super) fn validate_manifest_full(
    manifest: &GenerationManifest,
) -> Result<(), GenerationStoreError> {
    manifest.validate()?;
    manifest.verify_generation_id()?;
    Ok(())
}

pub(super) fn merge_manifests(
    current: &GenerationManifest,
    incoming: &GenerationManifest,
    conflict_policy: MergeConflictPolicy,
) -> Result<GenerationManifest, GenerationStoreError> {
    let mut artifacts: BTreeMap<
        (LogicalModuleId, ArtifactTier, TierProfile),
        ModuleArtifactRecord,
    > = BTreeMap::new();
    for record in &current.artifacts {
        artifacts.insert(
            (record.module.clone(), record.tier, record.profile.clone()),
            record.clone(),
        );
    }
    for record in &incoming.artifacts {
        let key = (record.module.clone(), record.tier, record.profile.clone());
        match artifacts.get(&key) {
            None => {
                artifacts.insert(key, record.clone());
            }
            Some(existing) if existing == record => {}
            Some(_) => match conflict_policy {
                MergeConflictPolicy::PreferIncoming => {
                    artifacts.insert(key, record.clone());
                }
                MergeConflictPolicy::KeepExisting => {}
                MergeConflictPolicy::FailOnConflict => {
                    return Err(GenerationStoreError::MergeConflict {
                        detail: format!(
                            "conflicting artifact slot for module `{}` tier `{}`",
                            record.module.canonical_label(),
                            record.tier.as_str()
                        ),
                    });
                }
            },
        }
    }

    let mut links: BTreeMap<(LogicalModuleId, String), PackageLinkRecord> = BTreeMap::new();
    for link in &current.links {
        links.insert(
            (link.from_module.clone(), link.binding.clone()),
            link.clone(),
        );
    }
    for link in &incoming.links {
        let key = (link.from_module.clone(), link.binding.clone());
        match links.get(&key) {
            None => {
                links.insert(key, link.clone());
            }
            Some(existing) if existing == link => {}
            Some(_) => match conflict_policy {
                MergeConflictPolicy::PreferIncoming => {
                    links.insert(key, link.clone());
                }
                MergeConflictPolicy::KeepExisting => {}
                MergeConflictPolicy::FailOnConflict => {
                    return Err(GenerationStoreError::MergeConflict {
                        detail: format!(
                            "conflicting link slot for module `{}` binding `{}`",
                            link.from_module.canonical_label(),
                            link.binding
                        ),
                    });
                }
            },
        }
    }

    GenerationManifest::build(
        current.package.clone(),
        current.entry.clone(),
        current.derivation_inputs_digest.clone(),
        artifacts.into_values().collect(),
        links.into_values().collect(),
    )
    .map_err(GenerationStoreError::from)
}

fn write_head_file(
    root: &Path,
    canonical_root: &Path,
    tmp_dir: &Path,
    head: &HeadPointer,
) -> Result<(), GenerationStoreError> {
    let head_path = root.join(HEAD_FILE_NAME);
    let expected_canonical = canonical_root.join(HEAD_FILE_NAME);
    if let Ok(meta) = fs::symlink_metadata(&head_path) {
        if meta.file_type().is_symlink() {
            return Err(GenerationStoreError::UnsafePath {
                path: head_path,
                detail: "refusing symlink at head pointer".to_owned(),
            });
        }
        if !meta.file_type().is_file() {
            return Err(GenerationStoreError::UnsafePath {
                path: head_path,
                detail: "head pointer is not a regular file".to_owned(),
            });
        }
        let canonical = fs::canonicalize(&head_path).map_err(|error| {
            GenerationStoreError::io(&head_path, "canonicalize head pointer", &error)
        })?;
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(GenerationStoreError::UnsafePath {
                path: head_path,
                detail: "head pointer escapes canonical store root".to_owned(),
            });
        }
    }

    let json = head.to_canonical_json()?;
    let bytes = json.as_bytes();
    let expected_digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
    let (tmp_path, mut tmp_file) =
        create_staging_file(tmp_dir, "head", &head.generation_id.as_str()[..12])?;
    let mut guard = StagingGuard::new(tmp_path.clone());

    tmp_file
        .write_all(bytes)
        .map_err(|error| GenerationStoreError::io(&tmp_path, "write staging head", &error))?;
    tmp_file
        .flush()
        .map_err(|error| GenerationStoreError::io(&tmp_path, "flush staging head", &error))?;
    tmp_file
        .sync_all()
        .map_err(|error| GenerationStoreError::io(&tmp_path, "sync staging head", &error))?;
    verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &head_path)
        .map_err(|error| GenerationStoreError::io(&head_path, "rename staging head", &error))?;
    guard.disarm();
    sync_dir_best_effort(root);
    Ok(())
}

fn write_pin_guard(
    canonical_root: &Path,
    tmp_dir: &Path,
    pins_dir: &Path,
    manifest: &GenerationManifest,
) -> Result<PinGuard, GenerationStoreError> {
    let pid = std::process::id();
    let now_ms = current_unix_ms();
    let seq = PIN_SEQ.fetch_add(1, Ordering::Relaxed);
    let pin_id = format!("pin-{pid}-{now_ms}-{seq}");
    validate_pin_id(&pin_id)?;

    let blob_digests: BTreeSet<Sha256Hex> = manifest
        .artifacts
        .iter()
        .map(|record| record.payload_digest.sha256.clone())
        .collect();
    let pin = ReaderPin {
        schema_version: STORE_SCHEMA_VERSION,
        pin_id: pin_id.clone(),
        generation_id: manifest.generation_id.clone(),
        pid,
        created_at_unix_ms: now_ms,
        blob_digests: blob_digests.into_iter().collect(),
    };
    let json = pin.to_canonical_json()?;
    let bytes = json.as_bytes();
    let expected_digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);

    let filename = format!("{pin_id}.{PIN_EXTENSION}");
    let pin_path = pins_dir.join(&filename);
    let expected_canonical = canonical_root.join(PINS_DIR_NAME).join(&filename);
    if fs::symlink_metadata(&pin_path).is_ok() {
        return Err(GenerationStoreError::UnsafePath {
            path: pin_path,
            detail: "reader pin filename already exists".to_owned(),
        });
    }

    let (tmp_path, mut tmp_file) = create_staging_file(tmp_dir, "pin", &pin_id)?;
    let mut staging_guard = StagingGuard::new(tmp_path.clone());
    tmp_file
        .write_all(bytes)
        .map_err(|error| GenerationStoreError::io(&tmp_path, "write staging pin", &error))?;
    tmp_file
        .flush()
        .map_err(|error| GenerationStoreError::io(&tmp_path, "flush staging pin", &error))?;
    tmp_file
        .sync_all()
        .map_err(|error| GenerationStoreError::io(&tmp_path, "sync staging pin", &error))?;
    verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &pin_path)
        .map_err(|error| GenerationStoreError::io(&pin_path, "rename staging pin", &error))?;
    staging_guard.disarm();
    sync_dir_best_effort(pins_dir);

    let canonical_pin = fs::canonicalize(&pin_path)
        .map_err(|error| GenerationStoreError::io(&pin_path, "canonicalize pin", &error))?;
    if !canonical_pin.starts_with(canonical_root) || canonical_pin != expected_canonical {
        drop(fs::remove_file(&pin_path));
        return Err(GenerationStoreError::UnsafePath {
            path: pin_path,
            detail: "reader pin escapes canonical store root".to_owned(),
        });
    }

    Ok(PinGuard::new(pin_id, pin_path))
}

pub(super) fn inspect_manifest_target(
    manifest_path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    expected_id: &GenerationId,
) -> Result<ManifestTargetState, GenerationStoreError> {
    match read_contained_regular_utf8(manifest_path, canonical_root, expected_canonical)? {
        ReadFileState::Missing => Ok(ManifestTargetState::Missing),
        ReadFileState::Unsafe(detail) => Ok(ManifestTargetState::Unsafe(detail)),
        ReadFileState::Content(text) => {
            let Ok(manifest) = GenerationManifest::from_canonical_json(&text) else {
                return Ok(ManifestTargetState::Corrupt);
            };
            if manifest.verify_generation_id().is_ok() && &manifest.generation_id == expected_id {
                Ok(ManifestTargetState::Valid)
            } else {
                Ok(ManifestTargetState::Corrupt)
            }
        }
    }
}

pub(super) fn read_contained_regular_utf8(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<ReadFileState, GenerationStoreError> {
    let link_meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(ReadFileState::Missing),
        Err(error) => return Err(GenerationStoreError::io(path, "lstat cache file", &error)),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(ReadFileState::Unsafe(
            "refusing symlink inside generation store".to_owned(),
        ));
    }
    if !link_meta.file_type().is_file() {
        return Ok(ReadFileState::Unsafe(
            "expected regular file inside generation store".to_owned(),
        ));
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(ReadFileState::Missing),
        Err(error) => {
            return Err(GenerationStoreError::io(
                path,
                "canonicalize cache file",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(ReadFileState::Unsafe(
            "cache file escapes canonical store root".to_owned(),
        ));
    }

    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(ReadFileState::Missing),
        Err(error) => return Err(GenerationStoreError::io(path, "open cache file", &error)),
    };
    let open_meta = file
        .metadata()
        .map_err(|error| GenerationStoreError::io(path, "stat open cache file", &error))?;
    if !open_meta.file_type().is_file() {
        return Ok(ReadFileState::Unsafe(
            "open cache entry is not a regular file".to_owned(),
        ));
    }
    if !same_file_identity(&link_meta, &open_meta) {
        return Ok(ReadFileState::Missing);
    }

    let mut text = String::new();
    match file.read_to_string(&mut text) {
        Ok(_) => Ok(ReadFileState::Content(text)),
        Err(error) if error.kind() == ErrorKind::InvalidData => Ok(ReadFileState::Unsafe(
            "cache file is not valid UTF-8".to_owned(),
        )),
        Err(error) => Err(GenerationStoreError::io(path, "read cache file", &error)),
    }
}

pub(super) fn check_container_for_read(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<Option<ContainerCheck>, GenerationStoreError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some(ContainerCheck::Missing));
        }
        Err(error) => {
            return Err(GenerationStoreError::io(
                path,
                "lstat cache directory",
                &error,
            ));
        }
    };
    if meta.file_type().is_symlink() {
        return Ok(Some(ContainerCheck::Unsafe(
            "refusing symlink directory inside generation store".to_owned(),
        )));
    }
    if !meta.file_type().is_dir() {
        return Ok(Some(ContainerCheck::Unsafe(
            "expected directory inside generation store".to_owned(),
        )));
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(Some(ContainerCheck::Missing));
        }
        Err(error) => {
            return Err(GenerationStoreError::io(
                path,
                "canonicalize cache directory",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(Some(ContainerCheck::Unsafe(
            "cache directory escapes canonical store root".to_owned(),
        )));
    }
    Ok(None)
}

pub(super) fn ensure_safe_dir(
    root: &Path,
    canonical_root: &Path,
    components: &[&str],
) -> Result<PathBuf, GenerationStoreError> {
    let mut current = root.to_path_buf();
    let mut expected_canonical = canonical_root.to_path_buf();

    for component in components {
        current.push(component);
        expected_canonical.push(component);

        match fs::symlink_metadata(&current) {
            Ok(meta) => validate_dir_metadata(&current, &meta)?,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match fs::create_dir(&current) {
                    Ok(()) => {}
                    Err(create_error) if create_error.kind() == ErrorKind::AlreadyExists => {}
                    Err(create_error) => {
                        return Err(GenerationStoreError::io(
                            &current,
                            "create cache directory",
                            &create_error,
                        ));
                    }
                }
                let meta = fs::symlink_metadata(&current).map_err(|err| {
                    GenerationStoreError::io(&current, "lstat cache directory", &err)
                })?;
                validate_dir_metadata(&current, &meta)?;
            }
            Err(error) => {
                return Err(GenerationStoreError::io(
                    &current,
                    "lstat cache directory",
                    &error,
                ));
            }
        }

        let canonical = fs::canonicalize(&current).map_err(|error| {
            GenerationStoreError::io(&current, "canonicalize cache directory", &error)
        })?;
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(GenerationStoreError::UnsafePath {
                path: current,
                detail: "cache directory escapes canonical store root".to_owned(),
            });
        }
    }

    Ok(current)
}

fn validate_dir_metadata(path: &Path, meta: &fs::Metadata) -> Result<(), GenerationStoreError> {
    if meta.file_type().is_symlink() {
        return Err(GenerationStoreError::UnsafePath {
            path: path.to_path_buf(),
            detail: "refusing symlink directory inside generation store".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(GenerationStoreError::UnsafePath {
            path: path.to_path_buf(),
            detail: "expected directory inside generation store".to_owned(),
        });
    }
    Ok(())
}

pub(super) fn create_staging_file(
    tmp_dir: &Path,
    kind: &str,
    tag: &str,
) -> Result<(PathBuf, File), GenerationStoreError> {
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = tmp_dir.join(format!("{kind}-stage-{pid}-{seq}-{tag}.tmp"));
        match OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(GenerationStoreError::io(
                    &candidate,
                    "create staging file",
                    &error,
                ));
            }
        }
    }
    Err(GenerationStoreError::TempFileAllocationFailed {
        dir: tmp_dir.to_path_buf(),
    })
}

pub(super) fn verify_staged_descriptor(
    file: &mut File,
    tmp_path: &Path,
    expected: &PayloadDigest,
) -> Result<(), GenerationStoreError> {
    let meta = file
        .metadata()
        .map_err(|error| GenerationStoreError::io(tmp_path, "stat staging file", &error))?;
    if !meta.file_type().is_file() {
        return Err(GenerationStoreError::UnsafePath {
            path: tmp_path.to_path_buf(),
            detail: "staging file is not a regular file".to_owned(),
        });
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| GenerationStoreError::io(tmp_path, "rewind staging file", &error))?;

    let mut hasher = handroll::Sha256::new();
    let mut buffer = [0_u8; HASH_READ_BUFFER_LEN];
    let mut total_bytes: u64 = 0;
    loop {
        let read_len = file
            .read(&mut buffer)
            .map_err(|error| GenerationStoreError::io(tmp_path, "read staging file", &error))?;
        if read_len == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(read_len as u64);
        hasher.update(&buffer[..read_len]);
        if total_bytes > expected.byte_len {
            return Err(GenerationStoreError::BlobStore(
                BlobStoreError::LengthMismatch {
                    expected: expected.byte_len,
                    actual: total_bytes,
                },
            ));
        }
    }
    if total_bytes != expected.byte_len {
        return Err(GenerationStoreError::BlobStore(
            BlobStoreError::LengthMismatch {
                expected: expected.byte_len,
                actual: total_bytes,
            },
        ));
    }
    let actual_sha256 = Sha256Hex::from_hasher(hasher);
    if actual_sha256 != expected.sha256 {
        return Err(GenerationStoreError::BlobStore(
            BlobStoreError::DigestMismatch {
                expected: expected.sha256.clone(),
                actual: actual_sha256,
            },
        ));
    }
    Ok(())
}

fn parse_versioned_object(
    input: &str,
    label: &'static str,
) -> Result<serde_json::Value, StoreContractError> {
    parse_versioned_object_for_version(input, label, STORE_SCHEMA_VERSION)
}

pub(super) fn parse_versioned_object_for_version(
    input: &str,
    label: &'static str,
    expected_version: u32,
) -> Result<serde_json::Value, StoreContractError> {
    let value: serde_json::Value =
        serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })?;
    let object = value
        .as_object()
        .ok_or_else(|| StoreContractError::InvalidEncoding {
            detail: format!("{label} root must be a JSON object"),
        })?;
    let raw_version = object
        .get("schema_version")
        .ok_or(StoreContractError::MissingSchemaVersion)?;
    let version_u64 =
        raw_version
            .as_u64()
            .ok_or_else(|| StoreContractError::InvalidSchemaVersion {
                detail: format!("expected unsigned integer, found {raw_version}"),
            })?;
    let found =
        u32::try_from(version_u64).map_err(|_| StoreContractError::InvalidSchemaVersion {
            detail: format!("schema_version {version_u64} exceeds u32::MAX"),
        })?;
    if found != expected_version {
        return Err(StoreContractError::UnsupportedSchemaVersion {
            found,
            expected: expected_version,
        });
    }
    Ok(value)
}

pub(super) fn generation_file_name(id: &GenerationId) -> String {
    format!("{}.{GENERATION_EXTENSION}", id.as_str())
}

fn validate_pin_id(pin_id: &str) -> Result<(), StoreContractError> {
    if pin_id.is_empty()
        || !pin_id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(StoreContractError::InvalidIdentity {
            field: "pin.pin_id",
            detail: "must be non-empty lowercase ASCII alphanumeric or '-'".to_owned(),
        });
    }
    Ok(())
}

fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(unix)]
pub(super) fn same_file_identity(first: &fs::Metadata, second: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    first.dev() == second.dev() && first.ino() == second.ino()
}

#[cfg(not(unix))]
pub(super) fn same_file_identity(_first: &fs::Metadata, _second: &fs::Metadata) -> bool {
    true
}

#[cfg(unix)]
pub(super) fn sync_dir_best_effort(dir: &Path) {
    if let Ok(handle) = File::open(dir) {
        drop(handle.sync_all());
    }
}

#[cfg(not(unix))]
pub(super) fn sync_dir_best_effort(_dir: &Path) {}

fn v2_miss_to_generation_miss(reason: V2MissReason) -> GenerationMissReason {
    match reason {
        V2MissReason::NoHead => GenerationMissReason::NoHead,
        V2MissReason::InvalidHead { detail } => GenerationMissReason::InvalidHead { detail },
        V2MissReason::MissingManifest { generation_id } => {
            GenerationMissReason::MissingManifest { generation_id }
        }
        V2MissReason::InvalidManifest {
            generation_id,
            detail,
        } => GenerationMissReason::InvalidManifest {
            generation_id,
            detail,
        },
        V2MissReason::InvalidBlob {
            generation_id,
            digest,
            reason,
        } => GenerationMissReason::InvalidBlob {
            generation_id,
            digest,
            reason,
        },
        V2MissReason::UnsafePath { path, detail } => {
            GenerationMissReason::UnsafePath { path, detail }
        }
        V2MissReason::LockUnavailable { detail, .. } => {
            GenerationMissReason::InvalidHead { detail }
        }
        V2MissReason::LockTimeout { path } => GenerationMissReason::InvalidHead {
            detail: format!("timed out acquiring v2 lifetime lock `{}`", path.display()),
        },
    }
}

fn v2_store_error_to_generation(error: V2StoreError) -> GenerationStoreError {
    match error {
        V2StoreError::InvalidContract(err) => GenerationStoreError::InvalidContract(err),
        V2StoreError::BlobStore(err) => GenerationStoreError::BlobStore(err),
        V2StoreError::MissingOrCorruptBlob { digest, reason } => {
            GenerationStoreError::MissingOrCorruptBlob { digest, reason }
        }
        V2StoreError::MergeConflict { detail } => GenerationStoreError::MergeConflict { detail },
        V2StoreError::ArtifactNotInGeneration {
            generation_id,
            module,
            tier,
        } => GenerationStoreError::ArtifactNotInGeneration {
            generation_id,
            module,
            tier,
        },
        V2StoreError::UnsafePath { path, detail } => {
            GenerationStoreError::UnsafePath { path, detail }
        }
        V2StoreError::LockTimeout { path } => GenerationStoreError::LockTimeout { path },
        V2StoreError::CommitRetryExhausted { attempts } => {
            GenerationStoreError::CommitRetryExhausted { attempts }
        }
        V2StoreError::TempFileAllocationFailed { dir } => {
            GenerationStoreError::TempFileAllocationFailed { dir }
        }
        V2StoreError::LockUnavailable { path, detail } => GenerationStoreError::Io {
            path,
            operation: "v2 advisory lock",
            detail,
        },
        V2StoreError::BudgetExceeded {
            current_bytes,
            incoming_bytes,
            max_bytes,
        } => GenerationStoreError::Io {
            path: PathBuf::new(),
            operation: "v2 budget admission",
            detail: format!(
                "v2 cache budget exceeded: {current_bytes} + {incoming_bytes} > {max_bytes} bytes"
            ),
        },
        V2StoreError::ReadOnly { operation, detail }
        | V2StoreError::StorageExhausted { operation, detail } => GenerationStoreError::Io {
            path: PathBuf::new(),
            operation,
            detail,
        },
        V2StoreError::Io {
            path,
            operation,
            detail,
        } => GenerationStoreError::Io {
            path,
            operation,
            detail,
        },
    }
}

#[cfg(test)]
#[path = "generation_store_test.rs"]
mod generation_store_test;
