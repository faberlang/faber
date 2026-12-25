//! Isolated v2 physical IR cache namespace and two-lock concurrency contract.
//!
//! All v2 state lives under [`STORE_V2_RELATIVE_ROOT`] (`target/faber/ir/v2`), physically
//! separate from legacy v1 (`target/faber/ir/v1`). Old v1 compilers never read or mutate v2, and
//! v2 operations never mutate v1 — alternating old and new compiler invocations against the same
//! checkout cannot corrupt either store.
//!
//! # On-disk layout (no `pins/` directory, no nested `check/` or `test/` stores)
//!
//! - `lifetime.lock`: stable advisory lockfile, never unlinked or recreated while live.
//! - `commit.lock`: stable advisory lockfile, never unlinked or recreated while live.
//! - `blobs/` and `tmp/`: immutable content-addressed blobs and same-filesystem staging (shared
//!   implementation with [`BlobStore`]).
//! - `generations/<generation_id>.json`: immutable verified [`GenerationManifest`] files.
//! - `heads/<route>.json`: versioned per-route [`HeadPointerV2`] files stamped with
//!   [`STORE_V2_SCHEMA_VERSION`] (`2`). Every CLI consumer (`wasm-build`, `wasm-emit`, `check`,
//!   `test`, `run`, `clif-build`, `clif-mir`, `air`, `lir`, `kir`) owns one named head while sharing `blobs/`,
//!   `generations/`, locks, and unified budget accounting.
//! - `outputs/`: emitted artifact blobs, index pointers, and staging (covered by unified GC).
//! - `wasm-fragments/`: emitter-scoped Wasm L3 fragments (covered by unified GC).
//! - `budget-state.json`: lightweight cached byte accounting, active reservations, and route LRU
//!   timestamps (updated only on writes/reservations/GC — never read or written on warm reads).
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
//!
//! # Durability and local checkout trust boundary
//!
//! Disposable v2 cache writes skip `sync_all` / `sync_data` and parent directory `fsync` to avoid
//! per-artifact write amplification on APFS/NVMe. Publication strictly preserves ordering:
//! immutable blobs -> verified generation manifest -> named head pointer via atomic `rename`.
//! Every read path revalidates live inputs and verifies consumed dependencies (SHA-256 + byte
//! length for blobs; canonical schema and digest checks for manifests and heads), so missing,
//! zero-byte, torn, stale, or reordered-persistence entries fail closed to a clean miss.
//!
//! **Trust boundary:** Integrity digests protect against accidental corruption, truncation, and
//! crash reordering inside a trusted local checkout. They are **not** a cryptographic signature
//! against an adversary with write access to the checkout or cache directory (keep this boundary
//! explicit before enabling any native-code cache reuse).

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
    read_contained_regular_utf8, same_file_identity, validate_manifest_full,
    verify_staged_descriptor,
};
use super::maintenance::{BlobFileEntry, is_older_or_equal_age};
use super::store_v2_budget::{
    V2BudgetReservation, V2BudgetState, V2PendingReservation, collect_head_manifest_map,
    head_route_sort_key, read_budget_state_file, remove_dir_if_empty, remove_file_checked,
    remove_stage_dir_safe, scan_heads_dir, scan_other_regular_files, scan_v2_store_entries,
    sweep_unexpected_entries, system_time_to_ms, write_budget_state_file,
};
use super::{
    ArtifactTier, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, BlobStore, BlobStoreError,
    BlobVerifyOutcome, COMMIT_LOCK_FILE_NAME, CleanReport, CommitOutcome, CommitResult,
    GENERATIONS_DIR_NAME, GenerationId, GenerationManifest, GenerationStore, GenerationStoreError,
    LogicalModuleId, MaintenanceError, MergeConflictPolicy, ModuleArtifactRecord, PayloadDigest,
    PayloadEncoding, STORE_RELATIVE_ROOT, StorageBudget, StoreContractError, TMP_DIR_NAME,
    clean_store, measure_store_bytes_if_exists,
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

/// Directory under the v2 cache root holding named per-route head pointers (`heads/<route>.json`).
pub const HEADS_DIR_NAME: &str = "heads";

/// Filename extension appended to named per-route head pointer files.
pub const HEAD_EXTENSION: &str = "json";

/// Directory under the v2 cache root holding emitted artifact blobs, index entries, and staging.
pub const OUTPUTS_DIR_NAME: &str = "outputs";

/// Directory under the v2 cache root holding emitter-scoped Wasm L3 fragments.
pub const WASM_FRAGMENTS_DIR_NAME: &str = "wasm-fragments";

/// Filename prefix for private per-invocation Wasm L3 fragment staging directories under `tmp/`.
pub const WASM_FRAG_STAGE_DIR_PREFIX: &str = "wasm-frag-stage-";

/// Directory under the v2 cache root holding emitter-scoped LLVM CGU bitcode fragments.
pub const LLVM_FRAGMENTS_DIR_NAME: &str = "llvm-fragments";

/// Filename prefix for private per-invocation LLVM CGU fragment staging directories under `tmp/`.
pub const LLVM_FRAG_STAGE_DIR_PREFIX: &str = "llvm-frag-stage-";

/// Directory under the v2 cache root holding managed local `lld`/ThinLTO linker cache entries.
pub const LLVM_THINLTO_CACHE_DIR_NAME: &str = "llvm-thinlto-cache";

/// Filename of the lightweight cached byte-accounting and reservation ledger under the v2 root.
pub const BUDGET_STATE_FILE_NAME: &str = "budget-state.json";

/// Default route slug used by unparameterized [`V2Store`] methods (`heads/default.json`).
pub const ROUTE_DEFAULT: &str = "default";
/// Route slug for `faber build -t wasm` (`heads/wasm-build.json`).
pub const ROUTE_WASM_BUILD: &str = "wasm-build";
/// Route slug for `faber emit -t wasm` (`heads/wasm-emit.json`).
pub const ROUTE_WASM_EMIT: &str = "wasm-emit";
/// Route slug for `faber build -t llvm` (`heads/llvm-build.json`).
pub const ROUTE_LLVM_BUILD: &str = "llvm-build";
/// Route slug for `faber emit -t llvm` (`heads/llvm-emit.json`).
pub const ROUTE_LLVM_EMIT: &str = "llvm-emit";
/// Route slug for `faber check` (`heads/check.json`).
pub const ROUTE_CHECK: &str = "check";
/// Route slug for `faber test` (`heads/test.json`).
pub const ROUTE_TEST: &str = "test";
/// Route slug for `faber run` (`heads/run.json`).
pub const ROUTE_RUN: &str = "run";
/// Route slug for `faber build -t clif` L1 executable output cache (`heads/clif-build.json`).
pub const ROUTE_CLIF_BUILD: &str = "clif-build";
/// Route slug for `faber build -t clif` (`heads/clif-mir.json`).
pub const ROUTE_CLIF_MIR: &str = "clif-mir";
/// Route slug for `faber emit -t air` (`heads/air.json`).
pub const ROUTE_AIR: &str = "air";
/// Route slug for `faber emit -t lir` (`heads/lir.json`).
pub const ROUTE_LIR: &str = "lir";
/// Route slug for `faber emit -t kir` (`heads/kir.json`).
pub const ROUTE_KIR: &str = "kir";

const MAX_ROUTE_SLUG_LEN: usize = 64;
const MAX_COMMIT_RETRIES: usize = 64;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);
const LOCK_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const LOCK_MAX_BACKOFF: Duration = Duration::from_millis(10);
const RETRY_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const RETRY_MAX_BACKOFF: Duration = Duration::from_millis(5);

/// Validated route identifier naming one per-route head pointer under `<v2_root>/heads/<route>.json`.
///
/// A named head only locates a candidate generation for a consumer route; callers must still
/// revalidate full route, target, policy, producer, and input identities before accepting a hit.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct V2HeadRoute(String);

impl V2HeadRoute {
    /// Validate and construct a [`V2HeadRoute`] slug.
    ///
    /// Allowed characters: ASCII lowercase letters, digits, `-`, and `_` (length `1..=64`).
    /// Must start and end with an ASCII lowercase letter or digit.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidIdentity`] if `slug` violates route naming rules.
    pub fn new(slug: &str) -> Result<Self, StoreContractError> {
        validate_route_slug(slug)?;
        Ok(Self(slug.to_owned()))
    }

    /// Return the default route (`"default"`).
    #[must_use]
    pub fn default_route() -> Self {
        Self(ROUTE_DEFAULT.to_owned())
    }

    /// Return the route for `faber build -t wasm` (`"wasm-build"`).
    #[must_use]
    pub fn wasm_build() -> Self {
        Self(ROUTE_WASM_BUILD.to_owned())
    }

    /// Return the route for `faber emit -t wasm` (`"wasm-emit"`).
    #[must_use]
    pub fn wasm_emit() -> Self {
        Self(ROUTE_WASM_EMIT.to_owned())
    }

    /// Return the route for `faber build -t llvm` (`"llvm-build"`).
    #[must_use]
    pub fn llvm_build() -> Self {
        Self(ROUTE_LLVM_BUILD.to_owned())
    }

    /// Return the route for `faber emit -t llvm` (`"llvm-emit"`).
    #[must_use]
    pub fn llvm_emit() -> Self {
        Self(ROUTE_LLVM_EMIT.to_owned())
    }

    /// Return the route for `faber check` (`"check"`).
    #[must_use]
    pub fn check() -> Self {
        Self(ROUTE_CHECK.to_owned())
    }

    /// Return the route for `faber test` (`"test"`).
    #[must_use]
    pub fn test() -> Self {
        Self(ROUTE_TEST.to_owned())
    }

    /// Return the route for `faber run` (`"run"`).
    #[must_use]
    pub fn run() -> Self {
        Self(ROUTE_RUN.to_owned())
    }

    /// Return the route for `faber build -t clif` L1 executable output cache (`"clif-build"`).
    #[must_use]
    pub fn clif_build() -> Self {
        Self(ROUTE_CLIF_BUILD.to_owned())
    }

    /// Return the route for `faber build -t clif` (`"clif-mir"`).
    #[must_use]
    pub fn clif_mir() -> Self {
        Self(ROUTE_CLIF_MIR.to_owned())
    }

    /// Return the route for `faber emit -t air` (`"air"`).
    #[must_use]
    pub fn air() -> Self {
        Self(ROUTE_AIR.to_owned())
    }

    /// Return the route for `faber emit -t lir` (`"lir"`).
    #[must_use]
    pub fn lir() -> Self {
        Self(ROUTE_LIR.to_owned())
    }

    /// Return the route for `faber emit -t kir` (`"kir"`).
    #[must_use]
    pub fn kir() -> Self {
        Self(ROUTE_KIR.to_owned())
    }

    /// Borrow the validated route slug.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Return the head pointer filename (`<route>.json`).
    #[must_use]
    pub fn file_name(&self) -> String {
        format!("{}.{HEAD_EXTENSION}", self.0)
    }
}

impl fmt::Display for V2HeadRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn validate_route_slug(slug: &str) -> Result<(), StoreContractError> {
    if slug.is_empty() || slug.len() > MAX_ROUTE_SLUG_LEN {
        return Err(StoreContractError::InvalidIdentity {
            field: "head_v2.route",
            detail: format!("route slug length must be in 1..={MAX_ROUTE_SLUG_LEN}"),
        });
    }
    let bytes = slug.as_bytes();
    let is_alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let is_body = |b: u8| is_alnum(b) || b == b'-' || b == b'_';
    if !is_alnum(bytes[0])
        || !is_alnum(bytes[bytes.len() - 1])
        || !bytes.iter().copied().all(is_body)
    {
        return Err(StoreContractError::InvalidIdentity {
            field: "head_v2.route",
            detail: format!(
                "route slug `{slug}` must use lowercase ASCII [a-z0-9_-] and start/end with [a-z0-9]"
            ),
        });
    }
    Ok(())
}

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
    /// Optional validated route slug verifying the head file matches its `heads/<route>.json`
    /// location. When absent (for compatibility with v2.0 head JSON), location alone is checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
}

impl HeadPointerV2 {
    /// Validate schema version, sequence number, generation identifier, and optional route slug.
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
        if let Some(route) = self.route.as_deref() {
            validate_route_slug(route)?;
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
    route: V2HeadRoute,
    sequence: u64,
    manifest: GenerationManifest,
    blobs: BlobStore,
}

impl V2Snapshot {
    /// Return the named route head from which this snapshot was opened.
    pub fn route(&self) -> &V2HeadRoute {
        &self.route
    }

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
    route: V2HeadRoute,
    sequence: u64,
    manifest: GenerationManifest,
    blobs: BlobStore,
}

impl V2SnapshotView<'_> {
    /// Return the named route head from which this snapshot view was opened.
    pub fn route(&self) -> &V2HeadRoute {
        &self.route
    }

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
    /// Number of inactive named route heads evicted as atomic units.
    pub heads_evicted: usize,
    /// Number of unreferenced generation manifests removed.
    pub generations_removed: usize,
    /// Number of unreferenced payload blobs removed.
    pub blobs_removed: usize,
    /// Number of emitted output files (index pointers or blobs) removed.
    pub outputs_removed: usize,
    /// Number of Wasm L3 fragment files removed.
    pub fragments_removed: usize,
    /// Number of abandoned staging files removed from `tmp/` and `outputs/tmp/`.
    pub tmp_files_removed: usize,
    /// Active uncommitted reserved bytes counted toward the budget during this pass.
    pub pending_reserved_bytes: u64,
    /// Whether `bytes_after + pending_reserved_bytes` still exceeds [`StorageBudget::max_bytes`]
    /// due to protected head(s) or reservations.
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
    /// Whether at least one head pointer file was removed.
    pub head_removed: bool,
    /// Number of named per-route head pointer files removed.
    pub heads_removed: usize,
    /// Number of generation manifests removed.
    pub generations_removed: usize,
    /// Number of payload blobs removed.
    pub blobs_removed: usize,
    /// Number of emitted output files (index pointers or blobs) removed.
    pub outputs_removed: usize,
    /// Number of Wasm L3 fragment files removed.
    pub fragments_removed: usize,
    /// Number of abandoned staging files removed from `tmp/` and `outputs/tmp/`.
    pub tmp_files_removed: usize,
    /// Number of unexpected disposable regular files removed during full clean (`clean_all`).
    pub other_removed: usize,
}

/// Read-only status snapshot of a v2 IR cache store (`target/faber/ir/v2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2StoreStatus {
    /// Store root path (`<package_root>/target/faber/ir/v2`).
    pub root: PathBuf,
    /// Whether the v2 store root directory currently exists.
    pub exists: bool,
    /// Total bytes across all regular non-symlink files inside the v2 store.
    pub total_bytes: u64,
    /// Bytes used by named per-route head pointers under `heads/`.
    pub heads_bytes: u64,
    /// Number of valid named per-route head pointer files.
    pub heads_count: usize,
    /// Sorted list of present route head slugs.
    pub heads: Vec<V2HeadRoute>,
    /// Bytes used by generation manifests under `generations/`.
    pub generations_bytes: u64,
    /// Number of generation manifest files.
    pub generations_count: usize,
    /// Bytes used by shared content-addressed IR blobs under `blobs/`.
    pub blobs_bytes: u64,
    /// Number of unique shared IR blob files.
    pub blobs_count: usize,
    /// Bytes used by emitted output cache files under `outputs/`.
    pub outputs_bytes: u64,
    /// Number of output index pointer files under `outputs/index/`.
    pub outputs_index_count: usize,
    /// Number of output blob files under `outputs/blobs/`.
    pub outputs_blob_count: usize,
    /// Number of staging files under `outputs/tmp/`.
    pub outputs_tmp_count: usize,
    /// Bytes used by Wasm L3 fragments under `wasm-fragments/`.
    pub wasm_fragments_bytes: u64,
    /// Number of Wasm L3 fragment files under `wasm-fragments/`.
    pub wasm_fragments_count: usize,
    /// Bytes used by LLVM CGU bitcode fragments under `llvm-fragments/`.
    pub llvm_fragments_bytes: u64,
    /// Number of LLVM CGU bitcode fragment files under `llvm-fragments/`.
    pub llvm_fragments_count: usize,
    /// Bytes used by managed ThinLTO linker cache files under `llvm-thinlto-cache/`.
    pub llvm_thinlto_cache_bytes: u64,
    /// Number of managed ThinLTO linker cache files under `llvm-thinlto-cache/`.
    pub llvm_thinlto_cache_count: usize,
    /// Bytes used by staging files and orphaned fragment stage dirs under `tmp/`.
    pub tmp_bytes: u64,
    /// Number of staging files directly under `tmp/`.
    pub tmp_files_count: usize,
    /// Number of orphaned `tmp/wasm-frag-stage-*` directories.
    pub stage_dirs_count: usize,
    /// Bytes used by `budget-state.json`.
    pub budget_state_bytes: u64,
    /// Bytes used by `lifetime.lock` and `commit.lock`.
    pub lock_files_bytes: u64,
    /// Bytes used by unexpected regular non-symlink files inside the store.
    pub other_bytes: u64,
    /// Count of unexpected regular non-symlink files inside the store.
    pub other_entries_count: usize,
    /// Advisory lock contention probe (`lifetime.lock` and `commit.lock`).
    pub locks: V2LockProbe,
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
    /// Writing or admitting a payload would exceed [`StorageBudget::max_bytes`].
    BudgetExceeded {
        /// Effective used bytes (measured + active reservations) before admission.
        current_bytes: u64,
        /// Incoming payload byte estimate.
        incoming_bytes: u64,
        /// Configured byte ceiling.
        max_bytes: u64,
    },
    /// Store root or injected fault reported a read-only filesystem or denied write access.
    ReadOnly {
        /// Short operation label.
        operation: &'static str,
        /// Error detail.
        detail: String,
    },
    /// Store root or injected fault reported exhausted storage capacity.
    StorageExhausted {
        /// Short operation label.
        operation: &'static str,
        /// Error detail.
        detail: String,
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
    pub(super) fn io(path: impl Into<PathBuf>, operation: &'static str, error: &io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }

    pub(super) fn from_generation_error(error: GenerationStoreError) -> Self {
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

    pub(super) fn from_maintenance_error(error: MaintenanceError) -> Self {
        match error {
            MaintenanceError::GenerationStore(err) => Self::from_generation_error(err),
            MaintenanceError::BlobStore(err) => Self::BlobStore(err),
            MaintenanceError::UnsafePath { path, detail } => Self::UnsafePath { path, detail },
            MaintenanceError::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes,
            } => Self::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes,
            },
            MaintenanceError::ReadOnly { operation, detail } => {
                Self::ReadOnly { operation, detail }
            }
            MaintenanceError::StorageExhausted { operation, detail } => {
                Self::StorageExhausted { operation, detail }
            }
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
            Self::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes,
            } => write!(
                f,
                "v2 cache budget exceeded: {current_bytes} + {incoming_bytes} > {max_bytes} bytes"
            ),
            Self::ReadOnly { operation, detail } => {
                write!(f, "v2 cache read-only during {operation}: {detail}")
            }
            Self::StorageExhausted { operation, detail } => {
                write!(f, "v2 cache storage exhausted during {operation}: {detail}")
            }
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
        let blobs = BlobStore::new_v2(&root);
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

    /// Return the `<v2_root>/heads` directory path holding named per-route head pointers.
    pub fn heads_dir(&self) -> PathBuf {
        self.root.join(HEADS_DIR_NAME)
    }

    /// Return the `<v2_root>/heads/<route>.json` pointer file path for `route`.
    pub fn head_path_for(&self, route: &V2HeadRoute) -> PathBuf {
        self.heads_dir().join(route.file_name())
    }

    /// Return the default route head pointer path (`<v2_root>/heads/default.json`).
    pub fn head_path(&self) -> PathBuf {
        self.head_path_for(&V2HeadRoute::default_route())
    }

    /// Return the `<v2_root>/outputs` directory path.
    pub fn outputs_dir(&self) -> PathBuf {
        self.root.join(OUTPUTS_DIR_NAME)
    }

    /// Return the `<v2_root>/wasm-fragments` directory path.
    pub fn wasm_fragments_dir(&self) -> PathBuf {
        self.root.join(WASM_FRAGMENTS_DIR_NAME)
    }

    /// Return the `<v2_root>/llvm-fragments` directory path.
    pub fn llvm_fragments_dir(&self) -> PathBuf {
        self.root.join(LLVM_FRAGMENTS_DIR_NAME)
    }

    /// Return the `<v2_root>/llvm-thinlto-cache` directory path.
    pub fn llvm_thinlto_cache_dir(&self) -> PathBuf {
        self.root.join(LLVM_THINLTO_CACHE_DIR_NAME)
    }

    /// Return the `<v2_root>/budget-state.json` cached accounting ledger path.
    pub fn budget_state_path(&self) -> PathBuf {
        self.root.join(BUDGET_STATE_FILE_NAME)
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

    /// Read and validate the current [`HeadPointerV2`] for the default route (`heads/default.json`)
    /// with zero disk writes.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if the head pointer is unsafe, malformed, uses an unsupported
    /// schema version (including v1), or encounters an unexpected I/O error.
    pub fn read_head(&self) -> Result<Option<HeadPointerV2>, V2StoreError> {
        self.read_head_for(&V2HeadRoute::default_route())
    }

    /// Read and validate the current [`HeadPointerV2`] for `route` (`heads/<route>.json`) with
    /// zero disk writes.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if the head pointer is unsafe, malformed, mismatches `route`, uses
    /// an unsupported schema version (including v1), or encounters an unexpected I/O error.
    pub fn read_head_for(
        &self,
        route: &V2HeadRoute,
    ) -> Result<Option<HeadPointerV2>, V2StoreError> {
        match self.read_head_state_for(route)? {
            HeadV2State::Present(head) => Ok(Some(head)),
            HeadV2State::Missing => Ok(None),
            HeadV2State::Invalid(detail) => Err(V2StoreError::InvalidContract(
                StoreContractError::InvalidManifest { detail },
            )),
            HeadV2State::Unsafe { path, detail } => Err(V2StoreError::UnsafePath { path, detail }),
        }
    }

    /// List all valid named route heads currently present under `<v2_root>/heads/`.
    ///
    /// Performs zero disk writes. Invalid or corrupted head files are skipped so diagnostics and
    /// GC remain resilient.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on unsafe container paths or unexpected filesystem I/O errors.
    pub fn list_heads(&self) -> Result<Vec<(V2HeadRoute, HeadPointerV2)>, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(Vec::new());
        };
        let entries = scan_heads_dir(&self.root, &canonical_root)?;
        let mut heads = Vec::with_capacity(entries.len());
        for entry in entries {
            if let Ok(Some(head)) = self.read_head_for(&entry.route) {
                heads.push((entry.route, head));
            }
        }
        Ok(heads)
    }

    /// Read the lightweight cached [`V2BudgetState`] if present (zero disk writes).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if `budget-state.json` is unsafe or fails I/O.
    pub fn read_budget_state(&self) -> Result<Option<V2BudgetState>, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(None);
        };
        read_budget_state_file(&self.root, &canonical_root)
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

    /// Open a zero-write v2 snapshot for the default route with full blob verification.
    ///
    /// Performs **zero** file creation, writes, `sync_all`, renames, or unlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot(&self) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(&V2HeadRoute::default_route(), true)
    }

    /// Open a zero-write v2 snapshot for `route` with full blob verification.
    ///
    /// Performs **zero** file creation, writes, `sync_all`, renames, or unlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_for(&self, route: &V2HeadRoute) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(route, true)
    }

    /// Open a zero-write v2 snapshot for the default route without streaming and hashing all
    /// referenced blobs up front.
    ///
    /// Callers must read needed payloads through [`V2Snapshot::read_artifact`]. Performs **zero**
    /// file creation, writes, `sync_all`, renames, or unlinks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata(&self) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(&V2HeadRoute::default_route(), false)
    }

    /// Open a zero-write v2 snapshot for `route` without streaming and hashing all referenced
    /// blobs up front.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata_for(
        &self,
        route: &V2HeadRoute,
    ) -> Result<V2OpenOutcome, V2StoreError> {
        self.open_snapshot_inner(route, false)
    }

    /// Open a zero-write snapshot view for the default route borrowing an existing
    /// [`LifetimeSharedLease`], with full blob verification.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, &V2HeadRoute::default_route(), true)
    }

    /// Open a zero-write snapshot view for `route` borrowing an existing [`LifetimeSharedLease`],
    /// with full blob verification.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_for_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
        route: &V2HeadRoute,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, route, true)
    }

    /// Open a zero-write metadata-first snapshot view for the default route borrowing an existing
    /// [`LifetimeSharedLease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, &V2HeadRoute::default_route(), false)
    }

    /// Open a zero-write metadata-first snapshot view for `route` borrowing an existing
    /// [`LifetimeSharedLease`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] only for unexpected filesystem I/O failures.
    pub fn open_snapshot_metadata_for_with_lease<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
        route: &V2HeadRoute,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        self.open_snapshot_with_lease_inner(lease, route, false)
    }

    fn open_snapshot_inner(
        &self,
        route: &V2HeadRoute,
        verify_blobs: bool,
    ) -> Result<V2OpenOutcome, V2StoreError> {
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

        let (sequence, manifest) =
            match self.read_verified_head_and_manifest(route, verify_blobs)? {
                HeadManifestLoad::Hit { sequence, manifest } => (sequence, manifest),
                HeadManifestLoad::Miss(reason) => return Ok(V2OpenOutcome::Miss(reason)),
            };

        Ok(V2OpenOutcome::Hit(V2Snapshot {
            lifetime_lease: lease,
            route: route.clone(),
            sequence,
            manifest,
            blobs: self.blobs.clone(),
        }))
    }

    fn open_snapshot_with_lease_inner<'a>(
        &self,
        lease: &'a LifetimeSharedLease,
        route: &V2HeadRoute,
        verify_blobs: bool,
    ) -> Result<V2SnapshotOutcome<'a>, V2StoreError> {
        let (sequence, manifest) =
            match self.read_verified_head_and_manifest(route, verify_blobs)? {
                HeadManifestLoad::Hit { sequence, manifest } => (sequence, manifest),
                HeadManifestLoad::Miss(reason) => return Ok(V2SnapshotOutcome::Miss(reason)),
            };

        Ok(V2SnapshotOutcome::Hit(V2SnapshotView {
            _lifetime_lease: lease,
            route: route.clone(),
            sequence,
            manifest,
            blobs: self.blobs.clone(),
        }))
    }

    fn read_verified_head_and_manifest(
        &self,
        route: &V2HeadRoute,
        verify_blobs: bool,
    ) -> Result<HeadManifestLoad, V2StoreError> {
        let head = match self.read_head_state_for(route)? {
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

    /// Atomically commit a complete [`GenerationManifest`] to the default route head
    /// (`heads/default.json`).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if validation, blob verification, manifest persistence, OS
    /// locking, or safety checks fail.
    pub fn commit_generation(
        &self,
        manifest: &GenerationManifest,
    ) -> Result<CommitResult, V2StoreError> {
        self.commit_generation_for(&V2HeadRoute::default_route(), manifest)
    }

    /// Atomically commit a complete [`GenerationManifest`] to the named route head
    /// (`heads/<route>.json`).
    ///
    /// Acquires `lifetime.lock` shared, verifies blobs, writes the immutable generation manifest,
    /// and acquires `commit.lock` exclusively solely for the brief head compare-and-swap. Never
    /// creates `pins/*.json`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if validation, blob verification, manifest persistence, OS
    /// locking, or safety checks fail.
    pub fn commit_generation_for(
        &self,
        route: &V2HeadRoute,
        manifest: &GenerationManifest,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(manifest).map_err(V2StoreError::from_generation_error)?;
        if !self.root.exists() {
            self.verify_all_blobs(manifest)?;
        }
        let lease = self.acquire_lifetime_shared_for_write()?;
        self.commit_generation_for_with_lease(&lease, route, manifest)
    }

    /// Atomically commit a complete [`GenerationManifest`] to the default route while reusing an
    /// existing shared [`LifetimeSharedLease`].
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
        self.commit_generation_for_with_lease(lease, &V2HeadRoute::default_route(), manifest)
    }

    /// Atomically commit a complete [`GenerationManifest`] to `route` while reusing an existing
    /// shared [`LifetimeSharedLease`].
    ///
    /// Safe to call after reading a [`V2SnapshotView`] on the same lease (no lock upgrade, no
    /// self-deadlock).
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if validation, blob verification, manifest persistence, OS
    /// locking, or safety checks fail.
    pub fn commit_generation_for_with_lease(
        &self,
        lease: &LifetimeSharedLease,
        route: &V2HeadRoute,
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
            route,
            &manifest.generation_id,
            CommitOutcome::Committed,
        );
        if result.is_ok() {
            self.record_route_usage_if_budget_state_exists(canonical_root, &tmp_dir, route);
        }
        drop(commit_guard);
        result
    }

    /// Atomically merge `incoming` with the default route head (`heads/default.json`) when both
    /// share package, entry, and derivation inputs digest, retrying optimistically on concurrent
    /// head advances.
    ///
    /// # Missing or invalid head manifest behavior
    ///
    /// When the current head pointer is missing, fails validation/decoding, references a missing
    /// or corrupt manifest, has a different `(package, entry, derivation_inputs_digest)`, or
    /// references missing/corrupt non-incoming blobs, this method fails closed against the stale
    /// state and replaces the head with `incoming` as [`CommitOutcome::Committed`]. Unsafe
    /// filesystem paths (symlinks or containment escapes) always fail with
    /// [`V2StoreError::UnsafePath`].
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
        self.update_generation_for(&V2HeadRoute::default_route(), incoming, conflict_policy)
    }

    /// Atomically merge `incoming` with the named route head (`heads/<route>.json`) when both
    /// share package, entry, and derivation inputs digest, retrying optimistically on concurrent
    /// head advances.
    ///
    /// See [`Self::update_generation`] for explicit missing/invalid head manifest merge behavior.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on validation, blob, conflict, retry exhaustion, locking, or
    /// safety failures.
    pub fn update_generation_for(
        &self,
        route: &V2HeadRoute,
        incoming: &GenerationManifest,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<CommitResult, V2StoreError> {
        validate_manifest_full(incoming).map_err(V2StoreError::from_generation_error)?;
        if !self.root.exists() {
            self.verify_all_blobs(incoming)?;
        }
        let lease = self.acquire_lifetime_shared_for_write()?;
        self.update_generation_for_with_lease(&lease, route, incoming, conflict_policy)
    }

    /// Atomically merge `incoming` into the default route head while reusing an existing shared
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
        self.update_generation_for_with_lease(
            lease,
            &V2HeadRoute::default_route(),
            incoming,
            conflict_policy,
        )
    }

    /// Atomically merge `incoming` into the named route head while reusing an existing shared
    /// [`LifetimeSharedLease`].
    ///
    /// # Missing or invalid head manifest behavior
    ///
    /// If the observed head is missing, invalid, references a missing or corrupt manifest, or
    /// references missing/corrupt non-incoming blobs, the head is replaced with `incoming`
    /// ([`CommitOutcome::Committed`]) rather than merging corrupt state. Symlinks and containment
    /// escapes always fail with [`V2StoreError::UnsafePath`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on validation, blob, conflict, retry exhaustion, locking, or
    /// safety failures.
    pub fn update_generation_for_with_lease(
        &self,
        lease: &LifetimeSharedLease,
        route: &V2HeadRoute,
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
            let observed = self.read_head_state_for(route)?;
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
            let current = self.read_head_state_for(route)?;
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
                    route: Some(route.as_str().to_owned()),
                };
                write_head_v2_file(&self.root, canonical_root, &tmp_dir, route, &new_head)?;
                self.record_route_usage_if_budget_state_exists(canonical_root, &tmp_dir, route);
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

    /// Remove one named route head file under exclusive lifetime + commit locks.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if path safety checks or file removal fail.
    pub fn remove_head_for(
        &self,
        _lease: &LifetimeExclusiveLease,
        _commit: &CommitLockGuard,
        route: &V2HeadRoute,
    ) -> Result<bool, V2StoreError> {
        remove_file_checked(&self.head_path_for(route))
    }

    /// Atomically reserve `incoming_bytes` under the unified v2 budget across IR blobs,
    /// `outputs/`, and `wasm-fragments/`.
    ///
    /// Oversize requests (`incoming_bytes > budget.max_bytes`) fail open immediately with
    /// [`V2StoreError::BudgetExceeded`] without evicting live cache entries. When current usage
    /// plus active reservations plus `incoming_bytes` would exceed `budget.max_bytes`, runs one
    /// non-blocking unified GC pass (evicting inactive route heads outside `protected_routes` as
    /// atomic units if needed) before re-checking admission under `commit.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BudgetExceeded`] when space cannot be admitted, or another
    /// [`V2StoreError`] on locking, safety, or I/O failures.
    pub fn reserve_budget(
        &self,
        budget: StorageBudget,
        incoming_bytes: u64,
        protected_routes: &[V2HeadRoute],
    ) -> Result<V2BudgetReservation, V2StoreError> {
        self.reserve_budget_at(budget, incoming_bytes, protected_routes, SystemTime::now())
    }

    /// Variant of [`Self::reserve_budget`] accepting an explicit reference timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError::BudgetExceeded`] when space cannot be admitted, or another
    /// [`V2StoreError`] on locking, safety, or I/O failures.
    pub fn reserve_budget_at(
        &self,
        budget: StorageBudget,
        incoming_bytes: u64,
        protected_routes: &[V2HeadRoute],
        now: SystemTime,
    ) -> Result<V2BudgetReservation, V2StoreError> {
        if incoming_bytes > budget.max_bytes {
            return Err(V2StoreError::BudgetExceeded {
                current_bytes: 0,
                incoming_bytes,
                max_bytes: budget.max_bytes,
            });
        }

        // Fast attempt under shared lifetime.lock + exclusive commit.lock using cached state.
        let fast = self.try_admit_reservation(budget, incoming_bytes, now, false)?;
        if let Some(reservation) = fast {
            return Ok(reservation);
        }

        // Over budget: release shared lease, attempt non-blocking exclusive GC targeting headroom
        // for `incoming_bytes`, then re-try admission once.
        let gc_budget = StorageBudget::new(
            budget.max_bytes.saturating_sub(incoming_bytes),
            budget.stale_tmp_age,
        );
        drop(self.collect_garbage_with_policy(gc_budget, protected_routes, now)?);

        let now_after = SystemTime::now().max(now);
        if let Some(reservation) =
            self.try_admit_reservation(budget, incoming_bytes, now_after, true)?
        {
            return Ok(reservation);
        }

        let current_bytes = self.effective_used_bytes_best_effort(now_after);
        Err(V2StoreError::BudgetExceeded {
            current_bytes,
            incoming_bytes,
            max_bytes: budget.max_bytes,
        })
    }

    fn try_admit_reservation(
        &self,
        budget: StorageBudget,
        incoming_bytes: u64,
        now: SystemTime,
        force_rescan_if_missing: bool,
    ) -> Result<Option<V2BudgetReservation>, V2StoreError> {
        let lease = self.acquire_lifetime_shared_for_write()?;
        let canonical_root = lease.canonical_root();
        let tmp_dir = ensure_safe_dir(&self.root, canonical_root, &[TMP_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        let commit_guard = self.acquire_commit_lock(&lease)?;

        let now_ms = system_time_to_ms(now);
        let mut state = read_budget_state_file(&self.root, canonical_root)?.unwrap_or_default();
        let _pruned = state.prune_stale_reservations(now_ms);

        // Avoid full tree rescans on every tiny write: rescan only when missing, stale, or when
        // cached accounting indicates we would exceed budget (to avoid false eviction).
        let needs_rescan = !state.is_fresh(now_ms)
            || force_rescan_if_missing
                && state
                    .measured_bytes
                    .saturating_add(state.pending_reserved_bytes())
                    .saturating_add(incoming_bytes)
                    > budget.max_bytes;
        let mut refreshed = false;
        if needs_rescan {
            let snapshot = scan_v2_store_entries(&self.root, canonical_root)?;
            state.measured_bytes = snapshot.total_bytes;
            state.measured_at_ms = now_ms.max(1);
            refreshed = true;
        }

        let mut effective_used = state
            .measured_bytes
            .saturating_add(state.pending_reserved_bytes());
        if effective_used.saturating_add(incoming_bytes) > budget.max_bytes && !refreshed {
            let snapshot = scan_v2_store_entries(&self.root, canonical_root)?;
            state.measured_bytes = snapshot.total_bytes;
            state.measured_at_ms = now_ms.max(1);
            effective_used = state
                .measured_bytes
                .saturating_add(state.pending_reserved_bytes());
        }

        if effective_used.saturating_add(incoming_bytes) > budget.max_bytes {
            if refreshed {
                state.generation = state.generation.saturating_add(1);
                drop(write_budget_state_file(
                    &self.root,
                    canonical_root,
                    &tmp_dir,
                    &state,
                ));
            }
            drop(commit_guard);
            drop(lease);
            return Ok(None);
        }

        let id = state.next_reservation_id.max(1);
        state.next_reservation_id = id.saturating_add(1);
        state.reservations.push(V2PendingReservation {
            id,
            bytes: incoming_bytes,
            owner_pid: std::process::id(),
            created_ms: now_ms,
        });
        state.generation = state.generation.saturating_add(1);
        write_budget_state_file(&self.root, canonical_root, &tmp_dir, &state)?;
        drop(commit_guard);
        drop(lease);

        Ok(Some(V2BudgetReservation::new(
            self.clone(),
            id,
            incoming_bytes,
            budget.max_bytes,
        )))
    }

    pub(super) fn finish_reservation(
        &self,
        id: u64,
        actual_bytes_delta: Option<u64>,
    ) -> Result<(), V2StoreError> {
        let Some(lease) = self.acquire_lifetime_shared()? else {
            return Ok(());
        };
        let canonical_root = lease.canonical_root();
        let tmp_dir = ensure_safe_dir(&self.root, canonical_root, &[TMP_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        let _commit_guard = self.acquire_commit_lock(&lease)?;
        let Some(mut state) = read_budget_state_file(&self.root, canonical_root)? else {
            return Ok(());
        };
        let before_len = state.reservations.len();
        state.reservations.retain(|entry| entry.id != id);
        if let Some(delta) = actual_bytes_delta {
            state.measured_bytes = state.measured_bytes.saturating_add(delta);
        } else {
            state.measured_at_ms = 0;
        }
        if state.reservations.len() != before_len || actual_bytes_delta.is_none() {
            state.generation = state.generation.saturating_add(1);
            write_budget_state_file(&self.root, canonical_root, &tmp_dir, &state)?;
        }
        Ok(())
    }

    pub(super) fn release_reservation_best_effort(&self, id: u64) -> Result<(), V2StoreError> {
        self.finish_reservation(id, Some(0))
    }

    fn effective_used_bytes_best_effort(&self, now: SystemTime) -> u64 {
        let Ok(Some(canonical_root)) = canonical_existing_v2_root(&self.root) else {
            return 0;
        };
        let Ok(Some(mut state)) = read_budget_state_file(&self.root, &canonical_root) else {
            return 0;
        };
        state.prune_stale_reservations(system_time_to_ms(now));
        state
            .measured_bytes
            .saturating_add(state.pending_reserved_bytes())
    }

    fn record_route_usage_if_budget_state_exists(
        &self,
        canonical_root: &Path,
        tmp_dir: &Path,
        route: &V2HeadRoute,
    ) {
        let Ok(Some(mut state)) = read_budget_state_file(&self.root, canonical_root) else {
            return;
        };
        state.touch_route(route, system_time_to_ms(SystemTime::now()));
        state.generation = state.generation.saturating_add(1);
        drop(write_budget_state_file(
            &self.root,
            canonical_root,
            tmp_dir,
            &state,
        ));
    }

    /// Run non-blocking cache-scoped garbage collection against this v2 store.
    ///
    /// Preserves the default route head (`heads/default.json`) and evicts any other inactive
    /// route heads, unreferenced generations/blobs, `outputs/`, and `wasm-fragments/` needed to
    /// meet `budget`. Returns [`V2GcOutcome::DeferredContended`] cleanly without deleting anything
    /// if any reader, publisher, or other maintainer holds `lifetime.lock`.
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
        let protected = [V2HeadRoute::default_route()];
        self.collect_garbage_with_policy(budget, &protected, now)
    }

    /// Unified non-blocking garbage collection across all v2 subtrees (`heads/`, `generations/`,
    /// `blobs/`, `outputs/`, `wasm-fragments/`, `tmp/`) honoring active reservations in
    /// `budget-state.json`.
    ///
    /// Named route heads not listed in `protected_routes` may be evicted as atomic units
    /// (head pointer + manifest + newly orphaned blobs) when needed to satisfy `budget`, ordered
    /// oldest-first by recorded last-use timestamp then mtime. Shared blobs referenced by any
    /// surviving head are preserved and counted once.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn collect_garbage_with_policy(
        &self,
        budget: StorageBudget,
        protected_routes: &[V2HeadRoute],
        now: SystemTime,
    ) -> Result<V2GcOutcome, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(V2GcOutcome::Completed(V2GcReport::default()));
        };
        let Some(lease) = self.try_acquire_lifetime_exclusive()? else {
            return Ok(V2GcOutcome::DeferredContended);
        };
        let _commit_guard = self.acquire_commit_lock_exclusive(&lease)?;

        let now_ms = system_time_to_ms(now);
        let mut budget_state =
            read_budget_state_file(&self.root, &canonical_root)?.unwrap_or_default();
        let had_budget_state = self.budget_state_path().exists();
        let _pruned = budget_state.prune_stale_reservations(now_ms);
        let pending_reserved_bytes = budget_state.pending_reserved_bytes();

        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        let bytes_before = snapshot.total_bytes;
        let mut bytes_after = bytes_before;
        let over_target =
            |bytes: u64| bytes.saturating_add(pending_reserved_bytes) > budget.max_bytes;

        let mut head_map = collect_head_manifest_map(self, &snapshot.heads);
        let mut live_generations: BTreeSet<GenerationId> = head_map
            .values()
            .map(|(head, _)| head.generation_id.clone())
            .collect();
        let mut live_blobs: BTreeSet<String> = head_map
            .values()
            .flat_map(|(_, digests)| digests.iter().cloned())
            .collect();

        // 1. Remove stale staging files in tmp/ and outputs/tmp/, plus orphaned
        //    wasm-frag-stage-* directories (safe unconditionally while holding exclusive
        //    lifetime.lock because live parents hold a shared lease).
        let mut tmp_files_removed = 0usize;
        for entry in snapshot.tmp_files.iter().chain(&snapshot.output_tmp_files) {
            if is_older_or_equal_age(entry.modified, now, budget.stale_tmp_age)
                && remove_file_checked(&entry.path)?
            {
                tmp_files_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
        for stage_dir in &snapshot.stage_dirs {
            let (removed_count, removed_bytes) =
                remove_stage_dir_safe(&stage_dir.path, &canonical_root)?;
            tmp_files_removed = tmp_files_removed.saturating_add(removed_count);
            bytes_after = bytes_after.saturating_sub(removed_bytes);
        }

        // 2. Remove unreferenced generation manifests oldest-first.
        let mut generations_removed = 0usize;
        let mut surviving_generations = Vec::new();
        if over_target(bytes_after) {
            let mut gen_entries = snapshot.generations;
            gen_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in gen_entries {
                if over_target(bytes_after)
                    && !live_generations.contains(&entry.id)
                    && remove_file_checked(&entry.path)?
                {
                    generations_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                } else {
                    surviving_generations.push(entry);
                }
            }
        } else {
            surviving_generations = snapshot.generations;
        }

        // 3. Remove unreferenced shared IR/sidecar blobs oldest-first.
        let mut blobs_removed = 0usize;
        let mut surviving_blobs = Vec::new();
        if over_target(bytes_after) {
            let mut blob_entries = snapshot.blobs;
            blob_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in blob_entries {
                if over_target(bytes_after)
                    && !live_blobs.contains(entry.digest.as_str())
                    && remove_file_checked(&entry.path)?
                {
                    blobs_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                } else {
                    surviving_blobs.push(entry);
                }
            }
        } else {
            surviving_blobs = snapshot.blobs;
        }

        // 4. Remove unreferenced emitted-output blobs oldest-first.
        let mut outputs_removed = 0usize;
        let mut live_output_blobs: BTreeSet<String> = snapshot
            .output_indexes
            .iter()
            .flat_map(|entry| entry.referenced_digests.iter().cloned())
            .collect();
        let mut surviving_output_blobs: Vec<BlobFileEntry> = Vec::new();
        if over_target(bytes_after) {
            let mut out_blob_entries = snapshot.output_blobs;
            out_blob_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in out_blob_entries {
                if over_target(bytes_after)
                    && !live_output_blobs.contains(entry.digest.as_str())
                    && remove_file_checked(&entry.path)?
                {
                    outputs_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                } else {
                    surviving_output_blobs.push(entry);
                }
            }
        } else {
            surviving_output_blobs = snapshot.output_blobs;
        }

        // 5. Evict oldest Wasm L3 and LLVM CGU fragments, then ThinLTO linker cache files.
        let mut fragments_removed = 0usize;
        if over_target(bytes_after) {
            let mut frag_entries = snapshot.fragments;
            frag_entries.extend(snapshot.llvm_fragments);
            frag_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in frag_entries {
                if !over_target(bytes_after) {
                    break;
                }
                if remove_file_checked(&entry.path)? {
                    fragments_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                }
            }
        }
        if over_target(bytes_after) {
            let mut lto_entries = snapshot.llvm_thinlto_cache_files;
            lto_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            for entry in lto_entries {
                if !over_target(bytes_after) {
                    break;
                }
                if remove_file_checked(&entry.path)? {
                    fragments_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                }
            }
        }

        // 6. Evict oldest emitted-output index pointers and any newly orphaned output blobs.
        if over_target(bytes_after) {
            let mut idx_entries = snapshot.output_indexes;
            idx_entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.path.cmp(&right.path))
            });
            let mut dropped_index = false;
            let mut next_live_output_blobs = BTreeSet::new();
            for entry in idx_entries {
                if over_target(bytes_after) && remove_file_checked(&entry.path)? {
                    outputs_removed += 1;
                    bytes_after = bytes_after.saturating_sub(entry.byte_len);
                    dropped_index = true;
                } else {
                    next_live_output_blobs.extend(entry.referenced_digests);
                }
            }
            if dropped_index {
                live_output_blobs = next_live_output_blobs;
                for entry in surviving_output_blobs {
                    if !over_target(bytes_after) {
                        break;
                    }
                    if !live_output_blobs.contains(entry.digest.as_str())
                        && remove_file_checked(&entry.path)?
                    {
                        outputs_removed += 1;
                        bytes_after = bytes_after.saturating_sub(entry.byte_len);
                    }
                }
            }
        }

        // 7. Evict inactive named route heads as atomic units (oldest last-use/mtime first).
        let mut heads_evicted = 0usize;
        if over_target(bytes_after) {
            let protected_set: BTreeSet<&str> =
                protected_routes.iter().map(V2HeadRoute::as_str).collect();
            let mut candidates = snapshot
                .heads
                .into_iter()
                .filter(|entry| !protected_set.contains(entry.route.as_str()))
                .collect::<Vec<_>>();
            candidates.sort_by(|left, right| {
                head_route_sort_key(left, &budget_state)
                    .cmp(&head_route_sort_key(right, &budget_state))
            });

            for head_entry in candidates {
                if !over_target(bytes_after) {
                    break;
                }
                if !remove_file_checked(&head_entry.path)? {
                    continue;
                }
                heads_evicted += 1;
                bytes_after = bytes_after.saturating_sub(head_entry.byte_len);
                head_map.remove(&head_entry.route);
                budget_state
                    .route_last_used
                    .retain(|item| item.route != head_entry.route.as_str());

                // Recompute live generation & blob sets across remaining heads (shared blobs
                // referenced by any surviving head stay pinned and counted once).
                live_generations = head_map
                    .values()
                    .map(|(head, _)| head.generation_id.clone())
                    .collect();
                live_blobs = head_map
                    .values()
                    .flat_map(|(_, digests)| digests.iter().cloned())
                    .collect();

                let mut next_gens = Vec::with_capacity(surviving_generations.len());
                for gen_entry in surviving_generations {
                    if !live_generations.contains(&gen_entry.id)
                        && remove_file_checked(&gen_entry.path)?
                    {
                        generations_removed += 1;
                        bytes_after = bytes_after.saturating_sub(gen_entry.byte_len);
                    } else {
                        next_gens.push(gen_entry);
                    }
                }
                surviving_generations = next_gens;

                let mut next_blobs = Vec::with_capacity(surviving_blobs.len());
                for blob_entry in surviving_blobs {
                    if !live_blobs.contains(blob_entry.digest.as_str())
                        && remove_file_checked(&blob_entry.path)?
                    {
                        blobs_removed += 1;
                        bytes_after = bytes_after.saturating_sub(blob_entry.byte_len);
                    } else {
                        next_blobs.push(blob_entry);
                    }
                }
                surviving_blobs = next_blobs;
            }
        }

        for dir in &snapshot.output_shard_dirs {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.output_dirs {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.fragment_emitter_dirs {
            remove_dir_if_empty(dir);
        }
        if let Some(dir) = &snapshot.fragments_root_dir {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.llvm_fragment_emitter_dirs {
            remove_dir_if_empty(dir);
        }
        if let Some(dir) = &snapshot.llvm_fragments_root_dir {
            remove_dir_if_empty(dir);
        }
        for dir in snapshot.llvm_thinlto_cache_dirs.iter().rev() {
            remove_dir_if_empty(dir);
        }

        if had_budget_state || pending_reserved_bytes > 0 {
            let tmp_dir = ensure_safe_dir(&self.root, &canonical_root, &[TMP_DIR_NAME])
                .map_err(V2StoreError::from_generation_error)?;
            let new_state_bytes = snapshot.budget_state_bytes;
            let content_bytes = bytes_after.saturating_sub(new_state_bytes);
            budget_state.measured_bytes = content_bytes;
            budget_state.measured_at_ms = now_ms.max(1);
            budget_state.generation = budget_state.generation.saturating_add(1);
            if let Ok(()) =
                write_budget_state_file(&self.root, &canonical_root, &tmp_dir, &budget_state)
            {
                let written_len = fs::symlink_metadata(self.budget_state_path())
                    .map_or(new_state_bytes, |meta| meta.len());
                budget_state.measured_bytes = content_bytes.saturating_add(written_len);
                bytes_after = budget_state.measured_bytes;
            }
        }

        Ok(V2GcOutcome::Completed(V2GcReport {
            bytes_before,
            bytes_after,
            heads_evicted,
            generations_removed,
            blobs_removed,
            outputs_removed,
            fragments_removed,
            tmp_files_removed,
            pending_reserved_bytes,
            over_budget_due_to_head: over_target(bytes_after),
        }))
    }

    /// Run explicit non-blocking clean against this v2 store.
    ///
    /// Removes all named heads, generations, blobs, `outputs/`, `wasm-fragments/`, stale `tmp/`
    /// entries, and `budget-state.json` while never unlinking `lifetime.lock` or `commit.lock`.
    /// Returns [`V2CleanOutcome::Busy`] cleanly without deleting any live data when any reader,
    /// publisher, or other maintainer holds `lifetime.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn clean(&self, stale_tmp_age: Duration) -> Result<V2CleanOutcome, V2StoreError> {
        self.clean_at(stale_tmp_age, SystemTime::now())
    }

    /// Explicitly clean **all** disposable contents under the v2 store while holding exclusive
    /// `lifetime.lock` and `commit.lock`, including fresh `tmp/` entries, orphaned staging dirs,
    /// and unexpected regular files/directories.
    ///
    /// Never unlinks live `lifetime.lock`/`commit.lock`, never follows or unlinks symlinks, and
    /// refuses symlinked container directories with [`V2StoreError::UnsafePath`].
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if OS locking is unavailable, a symlink/containment escape is
    /// detected, or an unexpected filesystem I/O error occurs.
    pub fn clean_all(&self) -> Result<V2CleanOutcome, V2StoreError> {
        self.clean_inner(Duration::ZERO, SystemTime::now(), true)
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
        self.clean_inner(stale_tmp_age, now, false)
    }

    fn clean_inner(
        &self,
        stale_tmp_age: Duration,
        now: SystemTime,
        sweep_unexpected: bool,
    ) -> Result<V2CleanOutcome, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(V2CleanOutcome::Completed(V2CleanReport::default()));
        };
        let Some(lease) = self.try_acquire_lifetime_exclusive()? else {
            return Ok(V2CleanOutcome::Busy);
        };
        let _commit_guard = self.acquire_commit_lock_exclusive(&lease)?;

        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        let (other_bytes_before, _other_count) = if sweep_unexpected {
            scan_other_regular_files(&self.root, &canonical_root, &snapshot)?
        } else {
            (0, 0)
        };
        let bytes_before = snapshot.total_bytes.saturating_add(other_bytes_before);
        let mut bytes_after = bytes_before;

        let mut heads_removed = 0usize;
        for entry in &snapshot.heads {
            if remove_file_checked(&entry.path)? {
                heads_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
        remove_dir_if_empty(&self.heads_dir());

        let mut generations_removed = 0usize;
        for entry in &snapshot.generations {
            if remove_file_checked(&entry.path)? {
                generations_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut blobs_removed = 0usize;
        for entry in &snapshot.blobs {
            if remove_file_checked(&entry.path)? {
                blobs_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut outputs_removed = 0usize;
        for entry in &snapshot.output_indexes {
            if remove_file_checked(&entry.path)? {
                outputs_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
        for entry in &snapshot.output_blobs {
            if remove_file_checked(&entry.path)? {
                outputs_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut fragments_removed = 0usize;
        for entry in snapshot
            .fragments
            .iter()
            .chain(&snapshot.llvm_fragments)
            .chain(&snapshot.llvm_thinlto_cache_files)
        {
            if remove_file_checked(&entry.path)? {
                fragments_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }

        let mut tmp_files_removed = 0usize;
        for entry in snapshot.tmp_files.iter().chain(&snapshot.output_tmp_files) {
            if is_older_or_equal_age(entry.modified, now, stale_tmp_age)
                && remove_file_checked(&entry.path)?
            {
                tmp_files_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
        for stage_dir in &snapshot.stage_dirs {
            let (removed_count, removed_bytes) =
                remove_stage_dir_safe(&stage_dir.path, &canonical_root)?;
            tmp_files_removed = tmp_files_removed.saturating_add(removed_count);
            bytes_after = bytes_after.saturating_sub(removed_bytes);
        }

        if snapshot.budget_state_bytes > 0 && remove_file_checked(&self.budget_state_path())? {
            bytes_after = bytes_after.saturating_sub(snapshot.budget_state_bytes);
        }

        for dir in &snapshot.output_shard_dirs {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.output_dirs {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.fragment_emitter_dirs {
            remove_dir_if_empty(dir);
        }
        if let Some(dir) = &snapshot.fragments_root_dir {
            remove_dir_if_empty(dir);
        }
        for dir in &snapshot.llvm_fragment_emitter_dirs {
            remove_dir_if_empty(dir);
        }
        if let Some(dir) = &snapshot.llvm_fragments_root_dir {
            remove_dir_if_empty(dir);
        }
        for dir in snapshot.llvm_thinlto_cache_dirs.iter().rev() {
            remove_dir_if_empty(dir);
        }

        let mut other_removed = 0usize;
        if sweep_unexpected {
            let (swept_count, swept_bytes) = sweep_unexpected_entries(&self.root, &canonical_root)?;
            other_removed = swept_count;
            bytes_after = bytes_after.saturating_sub(swept_bytes);
        }

        Ok(V2CleanOutcome::Completed(V2CleanReport {
            bytes_before,
            bytes_after,
            head_removed: heads_removed > 0,
            heads_removed,
            generations_removed,
            blobs_removed,
            outputs_removed,
            fragments_removed,
            tmp_files_removed,
            other_removed,
        }))
    }

    /// Inspect store usage, route heads, and advisory lock contention without creating or
    /// modifying any directory or file.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] on unsafe container paths or unexpected filesystem I/O failures.
    pub fn status(&self) -> Result<V2StoreStatus, V2StoreError> {
        let locks = self.probe_locks();
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(V2StoreStatus {
                root: self.root.clone(),
                exists: false,
                total_bytes: 0,
                heads_bytes: 0,
                heads_count: 0,
                heads: Vec::new(),
                generations_bytes: 0,
                generations_count: 0,
                blobs_bytes: 0,
                blobs_count: 0,
                outputs_bytes: 0,
                outputs_index_count: 0,
                outputs_blob_count: 0,
                outputs_tmp_count: 0,
                wasm_fragments_bytes: 0,
                wasm_fragments_count: 0,
                llvm_fragments_bytes: 0,
                llvm_fragments_count: 0,
                llvm_thinlto_cache_bytes: 0,
                llvm_thinlto_cache_count: 0,
                tmp_bytes: 0,
                tmp_files_count: 0,
                stage_dirs_count: 0,
                budget_state_bytes: 0,
                lock_files_bytes: 0,
                other_bytes: 0,
                other_entries_count: 0,
                locks,
            });
        };
        let snapshot = scan_v2_store_entries(&self.root, &canonical_root)?;
        let (other_bytes, other_entries_count) =
            scan_other_regular_files(&self.root, &canonical_root, &snapshot)?;
        let sum_bytes = |it: &mut dyn Iterator<Item = u64>| it.fold(0u64, u64::saturating_add);
        let heads_bytes = sum_bytes(&mut snapshot.heads.iter().map(|e| e.byte_len));
        let generations_bytes = sum_bytes(&mut snapshot.generations.iter().map(|e| e.byte_len));
        let blobs_bytes = sum_bytes(&mut snapshot.blobs.iter().map(|e| e.byte_len));
        let outputs_bytes = sum_bytes(
            &mut snapshot
                .output_indexes
                .iter()
                .map(|e| e.byte_len)
                .chain(snapshot.output_blobs.iter().map(|e| e.byte_len))
                .chain(snapshot.output_tmp_files.iter().map(|e| e.byte_len)),
        );
        let wasm_fragments_bytes = sum_bytes(&mut snapshot.fragments.iter().map(|e| e.byte_len));
        let llvm_fragments_bytes =
            sum_bytes(&mut snapshot.llvm_fragments.iter().map(|e| e.byte_len));
        let llvm_thinlto_cache_bytes =
            sum_bytes(&mut snapshot.llvm_thinlto_cache_files.iter().map(|e| e.byte_len));
        let tmp_bytes = sum_bytes(
            &mut snapshot
                .tmp_files
                .iter()
                .map(|e| e.byte_len)
                .chain(snapshot.stage_dirs.iter().map(|e| e.byte_len)),
        );
        let total_bytes = snapshot.total_bytes.saturating_add(other_bytes);

        Ok(V2StoreStatus {
            root: self.root.clone(),
            exists: true,
            total_bytes,
            heads_bytes,
            heads_count: snapshot.heads.len(),
            heads: snapshot
                .heads
                .into_iter()
                .map(|entry| entry.route)
                .collect(),
            generations_bytes,
            generations_count: snapshot.generations.len(),
            blobs_bytes,
            blobs_count: snapshot.blobs.len(),
            outputs_bytes,
            outputs_index_count: snapshot.output_indexes.len(),
            outputs_blob_count: snapshot.output_blobs.len(),
            outputs_tmp_count: snapshot.output_tmp_files.len(),
            wasm_fragments_bytes,
            wasm_fragments_count: snapshot.fragments.len(),
            llvm_fragments_bytes,
            llvm_fragments_count: snapshot.llvm_fragments.len(),
            llvm_thinlto_cache_bytes,
            llvm_thinlto_cache_count: snapshot.llvm_thinlto_cache_files.len(),
            tmp_bytes,
            tmp_files_count: snapshot.tmp_files.len(),
            stage_dirs_count: snapshot.stage_dirs.len(),
            budget_state_bytes: snapshot.budget_state_bytes,
            lock_files_bytes: snapshot.lock_files_bytes,
            other_bytes,
            other_entries_count,
            locks,
        })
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
        route: &V2HeadRoute,
        generation_id: &GenerationId,
        outcome: CommitOutcome,
    ) -> Result<CommitResult, V2StoreError> {
        let current = self.read_head_state_for(route)?;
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
            route: Some(route.as_str().to_owned()),
        };
        write_head_v2_file(&self.root, canonical_root, tmp_dir, route, &new_head)?;
        Ok(CommitResult {
            sequence: next_seq,
            generation_id: generation_id.clone(),
            outcome,
        })
    }

    fn read_head_state_for(&self, route: &V2HeadRoute) -> Result<HeadV2State, V2StoreError> {
        let Some(canonical_root) = canonical_existing_v2_root(&self.root)? else {
            return Ok(HeadV2State::Missing);
        };
        let heads_dir = self.heads_dir();
        let expected_heads_dir = canonical_root.join(HEADS_DIR_NAME);
        if let Some(check) =
            check_container_for_read(&heads_dir, &canonical_root, &expected_heads_dir)
                .map_err(V2StoreError::from_generation_error)?
        {
            return match check {
                ContainerCheck::Missing => Ok(HeadV2State::Missing),
                ContainerCheck::Unsafe(detail) => Ok(HeadV2State::Unsafe {
                    path: heads_dir,
                    detail,
                }),
            };
        }
        let file_name = route.file_name();
        let head_path = heads_dir.join(&file_name);
        let expected_canonical = expected_heads_dir.join(&file_name);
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
            Ok(head) => {
                if let Some(declared_route) = head.route.as_deref()
                    && declared_route != route.as_str()
                {
                    return Ok(HeadV2State::Invalid(format!(
                        "v2 head file route `{}` does not match declared route `{declared_route}`",
                        route.as_str()
                    )));
                }
                Ok(HeadV2State::Present(head))
            }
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
        verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)
            .map_err(V2StoreError::from_generation_error)?;
        drop(tmp_file);

        ensure_safe_dir(&self.root, canonical_root, &[GENERATIONS_DIR_NAME])
            .map_err(V2StoreError::from_generation_error)?;
        match fs::hard_link(&tmp_path, &manifest_path) {
            Ok(()) => Ok(manifest_path),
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
    route: &V2HeadRoute,
    head: &HeadPointerV2,
) -> Result<(), V2StoreError> {
    let heads_dir = ensure_safe_dir(root, canonical_root, &[HEADS_DIR_NAME])
        .map_err(V2StoreError::from_generation_error)?;
    let file_name = route.file_name();
    let head_path = heads_dir.join(&file_name);
    let expected_canonical = canonical_root.join(HEADS_DIR_NAME).join(&file_name);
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
    verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)
        .map_err(V2StoreError::from_generation_error)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &head_path)
        .map_err(|error| V2StoreError::io(&head_path, "rename staging v2 head", &error))?;
    guard.disarm();
    Ok(())
}

#[cfg(test)]
#[path = "store_v2_test.rs"]
mod store_v2_test;
