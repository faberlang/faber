//! Cache-scoped storage bounding, garbage collection, operator clean, and degraded-storage
//! controls for the v1 IR cache store.
//!
//! All maintenance operations are strictly scoped to the cache root (`target/faber/ir/v1`):
//!
//! - Sibling build outputs (`target/faber-hir`, `target/debug`, `src/`, etc.) are never inspected
//!   or modified.
//! - Symlinks inside the cache store are never followed and never unlinked; symlinked container
//!   directories abort maintenance with [`MaintenanceError::UnsafePath`].
//! - Active reader and writer leases under `pins/*.json` are parsed with
//!   [`ReaderPin::from_canonical_json`]. Pinned generations and every blob they reference (from
//!   both the pin record and the generation manifest when readable) are never evicted by either
//!   [`collect_garbage`] or [`clean_store`].
//! - The advisory lockfile `commit.lock` is never unlinked.
//!
//! Operator bypass and degraded-storage resilience are provided through [`CacheControlMode`]
//! (configured via [`IR_CACHE_BYPASS_ENV_VAR`], `FABER_IR_CACHE_BYPASS=1`), [`StoreFaultPolicy`],
//! [`FaultInjection`], and [`ManagedCache`]. Under [`StoreFaultPolicy::FailOpen`], read-only
//! directories, budget exhaustion, and simulated or real write failures degrade cleanly to
//! uncached execution without aborting compilation or corrupting existing store entries.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, BlobPublishOutcome, BlobStoreError, COMMIT_LOCK_FILE_NAME,
    CommitResult, GENERATION_EXTENSION, GENERATIONS_DIR_NAME, GenerationId, GenerationStore,
    GenerationStoreError, HEAD_FILE_NAME, MergeConflictPolicy, PIN_EXTENSION, PINS_DIR_NAME,
    PayloadDigest, PayloadEncoding, PinnedGeneration, ReaderPin, Sha256Hex, TMP_DIR_NAME,
};

/// Environment variable that disables IR cache reads and writes for one invocation.
///
/// Accepted truthy bypass values (trimmed, ASCII case-insensitive): `"1"`, `"true"`, `"yes"`,
/// `"on"`. Empty, unset, `"0"`, `"false"`, `"no"`, and `"off"` keep caching enabled.
pub const IR_CACHE_BYPASS_ENV_VAR: &str = "FABER_IR_CACHE_BYPASS";

/// Default maximum target byte size for [`StorageBudget`] (256 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Default grace age for abandoned staging files under `<root>/tmp/` (1 hour).
pub const DEFAULT_STALE_TMP_AGE: Duration = Duration::from_secs(60 * 60);

const SHARD_PREFIX_LEN: usize = 2;

/// Disk-usage budget and staging-file grace age for v1 IR cache maintenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageBudget {
    /// Maximum target byte size of retained store files under `<root>`.
    ///
    /// Reachable entries referenced by `head.json` or active `pins/*.json` leases are never
    /// evicted, even when they alone exceed this limit; in that case
    /// [`GcReport::over_budget_due_to_pins`] is set to `true`.
    pub max_bytes: u64,
    /// Minimum age a staging file under `<root>/tmp/` must reach before maintenance removes it as
    /// abandoned.
    pub stale_tmp_age: Duration,
}

impl StorageBudget {
    /// Construct a storage budget with an explicit byte ceiling and stale staging grace age.
    pub const fn new(max_bytes: u64, stale_tmp_age: Duration) -> Self {
        Self {
            max_bytes,
            stale_tmp_age,
        }
    }

    /// Return the opportunistic GC trigger threshold (80% of [`Self::max_bytes`]).
    ///
    /// Computed without overflow so callers may pass `u64::MAX`.
    #[must_use]
    pub const fn gc_high_water_bytes(self) -> u64 {
        self.max_bytes - (self.max_bytes / 5)
    }
}

impl Default for StorageBudget {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            stale_tmp_age: DEFAULT_STALE_TMP_AGE,
        }
    }
}

/// Summary of a cache-scoped garbage collection pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcReport {
    /// Measured store bytes across cache-owned files before collection.
    pub bytes_before: u64,
    /// Remaining store bytes across cache-owned files after collection.
    pub bytes_after: u64,
    /// Number of unreferenced, unpinned generation manifests removed.
    pub generations_removed: usize,
    /// Number of unreferenced, unpinned payload blobs removed.
    pub blobs_removed: usize,
    /// Number of abandoned staging files removed from `tmp/`.
    pub tmp_files_removed: usize,
    /// Number of distinct generations preserved due to active reader/writer pins.
    pub pinned_generations_preserved: usize,
    /// Whether `bytes_after` still exceeds [`StorageBudget::max_bytes`] after evicting all
    /// removable unreferenced, unpinned entries.
    pub over_budget_due_to_pins: bool,
    /// Number of pin files under `pins/` that could not be parsed as valid v1 [`ReaderPin`]s
    /// (retained without deletion).
    pub unreadable_pins: usize,
}

/// Summary of an optional cache-scoped cleanup hook executed under `commit.lock`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CleanHookReport {
    /// Bytes removed by the hook from cache-owned subdirectories.
    pub bytes_removed: u64,
    /// Remaining bytes in cache-owned subdirectories managed by the hook.
    pub bytes_remaining: u64,
}

/// Summary of an operator cache clean pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanReport {
    /// Measured store bytes across cache-owned files before cleaning.
    pub bytes_before: u64,
    /// Remaining store bytes across cache-owned files after cleaning.
    pub bytes_after: u64,
    /// Whether `head.json` was removed (`false` when absent or still pinned).
    pub head_removed: bool,
    /// Number of unpinned generation manifests removed.
    pub generations_removed: usize,
    /// Number of unpinned payload blobs removed.
    pub blobs_removed: usize,
    /// Number of abandoned staging files removed from `tmp/`.
    pub tmp_files_removed: usize,
    /// Number of distinct generations preserved due to active reader/writer pins.
    pub pinned_generations_preserved: usize,
    /// Number of pin files under `pins/` that could not be parsed as valid v1 [`ReaderPin`]s
    /// (retained without deletion).
    pub unreadable_pins: usize,
}

/// Operator control mode for reusable local IR cache reads and writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CacheControlMode {
    /// Normal cache behavior: read verified entries and write new entries subject to budget and
    /// fault policy.
    #[default]
    Enabled,
    /// Forced bypass (`FABER_IR_CACHE_BYPASS=1` or explicit no-cache flag): neither reads nor
    /// writes reusable cache state.
    Bypass,
}

impl CacheControlMode {
    /// Resolve cache mode from [`IR_CACHE_BYPASS_ENV_VAR`] in the current process environment.
    pub fn from_env() -> Self {
        let value = std::env::var(IR_CACHE_BYPASS_ENV_VAR).ok();
        Self::from_env_value(value.as_deref())
    }

    /// Resolve cache mode from an optional raw environment variable value.
    ///
    /// Recognized truthy bypass values (trimmed, ASCII case-insensitive): `"1"`, `"true"`,
    /// `"yes"`, `"on"`. All other values leave caching enabled.
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(|raw| raw.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "true" | "yes" | "on") => Self::Bypass,
            _ => Self::Enabled,
        }
    }

    /// Return `true` when cache reads are permitted.
    pub const fn allows_read(self) -> bool {
        matches!(self, Self::Enabled)
    }

    /// Return `true` when cache writes are permitted.
    pub const fn allows_write(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Policy governing how recoverable storage failures affect callers of [`ManagedCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StoreFaultPolicy {
    /// Fail open on recoverable storage failures (read-only directories, byte-budget exhaustion,
    /// `ENOSPC`/write failures) so compilation proceeds uncached without corrupting existing store
    /// entries.
    #[default]
    FailOpen,
    /// Surface storage failures as [`MaintenanceError`].
    Strict,
}

/// Optional fault injection hook for exercising degraded-storage resilience without filling a
/// real disk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FaultInjection {
    /// Execute real filesystem operations with no injected fault.
    #[default]
    None,
    /// Simulate disk exhaustion (`ENOSPC` / storage full) before writing.
    StorageFull,
    /// Simulate a read-only filesystem (`EROFS` / permission denied) before writing.
    ReadOnly,
}

/// Reason a [`ManagedCache`] operation bypassed or failed open to uncached execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheDegradationReason {
    /// Caller or [`IR_CACHE_BYPASS_ENV_VAR`] selected [`CacheControlMode::Bypass`].
    Bypassed,
    /// Persisting a payload would exceed [`StorageBudget::max_bytes`].
    BudgetExceeded {
        /// Current measured store bytes before the attempted write.
        current_bytes: u64,
        /// Byte length of the incoming payload.
        incoming_bytes: u64,
        /// Configured byte ceiling.
        max_bytes: u64,
    },
    /// Underlying store root is read-only or denied access.
    ReadOnly {
        /// Short operation label.
        operation: &'static str,
        /// Store or injected fault detail.
        detail: String,
    },
    /// Real or simulated storage exhaustion (`ENOSPC` / quota exhausted).
    StorageExhausted {
        /// Short operation label.
        operation: &'static str,
        /// Store or injected fault detail.
        detail: String,
    },
    /// Other recoverable store I/O or lock failure while running under
    /// [`StoreFaultPolicy::FailOpen`].
    IoFailure {
        /// Short operation label.
        operation: &'static str,
        /// Store error detail.
        detail: String,
    },
}

impl fmt::Display for CacheDegradationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bypassed => f.write_str("IR cache bypassed by operator control"),
            Self::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes,
            } => write!(
                f,
                "IR cache budget exceeded ({current_bytes} + {incoming_bytes} > {max_bytes} bytes)"
            ),
            Self::ReadOnly { operation, detail } => {
                write!(f, "IR cache read-only during {operation}: {detail}")
            }
            Self::StorageExhausted { operation, detail } => {
                write!(f, "IR cache storage exhausted during {operation}: {detail}")
            }
            Self::IoFailure { operation, detail } => {
                write!(f, "IR cache I/O failure during {operation}: {detail}")
            }
        }
    }
}

/// Outcome of a cache operation executed through [`ManagedCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheOpOutcome<T> {
    /// Operation executed normally against the backing store.
    Completed(T),
    /// Operation bypassed the cache or failed open to uncached execution.
    Degraded(CacheDegradationReason),
}

impl<T> CacheOpOutcome<T> {
    /// Return the completed result, or `None` when bypassed or degraded.
    pub fn into_option(self) -> Option<T> {
        match self {
            Self::Completed(value) => Some(value),
            Self::Degraded(_) => None,
        }
    }

    /// Return the degradation reason when the operation did not complete normally.
    pub const fn degradation_reason(&self) -> Option<&CacheDegradationReason> {
        match self {
            Self::Completed(_) => None,
            Self::Degraded(reason) => Some(reason),
        }
    }
}

/// Errors returned by cache maintenance operations or [`ManagedCache`] under
/// [`StoreFaultPolicy::Strict`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaintenanceError {
    /// Underlying [`GenerationStore`] error.
    GenerationStore(GenerationStoreError),
    /// Underlying [`BlobStoreError`] error.
    BlobStore(BlobStoreError),
    /// A symlink, non-regular file, non-directory container, or containment escape was refused.
    UnsafePath {
        /// Offending filesystem path.
        path: PathBuf,
        /// Explanation of why the path was refused.
        detail: String,
    },
    /// Writing a payload would exceed [`StorageBudget::max_bytes`].
    BudgetExceeded {
        /// Current measured store bytes.
        current_bytes: u64,
        /// Incoming payload byte length.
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

impl MaintenanceError {
    fn io(path: impl Into<PathBuf>, operation: &'static str, error: &io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }
}

impl From<GenerationStoreError> for MaintenanceError {
    fn from(error: GenerationStoreError) -> Self {
        Self::GenerationStore(error)
    }
}

impl From<BlobStoreError> for MaintenanceError {
    fn from(error: BlobStoreError) -> Self {
        Self::BlobStore(error)
    }
}

impl fmt::Display for MaintenanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GenerationStore(error) => write!(f, "cache maintenance store error: {error}"),
            Self::BlobStore(error) => write!(f, "cache maintenance blob store error: {error}"),
            Self::UnsafePath { path, detail } => {
                write!(
                    f,
                    "unsafe IR cache maintenance path `{}`: {detail}",
                    path.display()
                )
            }
            Self::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes,
            } => write!(
                f,
                "IR cache budget exceeded: {current_bytes} + {incoming_bytes} > {max_bytes} bytes"
            ),
            Self::ReadOnly { operation, detail } => {
                write!(f, "IR cache read-only during {operation}: {detail}")
            }
            Self::StorageExhausted { operation, detail } => {
                write!(f, "IR cache storage exhausted during {operation}: {detail}")
            }
            Self::Io {
                path,
                operation,
                detail,
            } => write!(
                f,
                "IR cache maintenance I/O failure during {operation} on `{}`: {detail}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for MaintenanceError {}

/// Policy-aware wrapper around [`GenerationStore`] enforcing bypass mode, byte budgeting, and
/// fail-open degradation on read-only or exhausted storage.
#[derive(Debug, Clone)]
pub struct ManagedCache {
    store: GenerationStore,
    mode: CacheControlMode,
    budget: StorageBudget,
    fault_policy: StoreFaultPolicy,
    fault_injection: FaultInjection,
}

impl ManagedCache {
    /// Construct a managed cache handle with explicit control mode, budget, and fault policy.
    pub const fn new(
        store: GenerationStore,
        mode: CacheControlMode,
        budget: StorageBudget,
        fault_policy: StoreFaultPolicy,
    ) -> Self {
        Self {
            store,
            mode,
            budget,
            fault_policy,
            fault_injection: FaultInjection::None,
        }
    }

    /// Configure an injectable storage fault for testing degraded-storage paths without filling a
    /// real disk.
    #[must_use]
    pub const fn with_fault_injection(mut self, fault_injection: FaultInjection) -> Self {
        self.fault_injection = fault_injection;
        self
    }

    /// Borrow the underlying [`GenerationStore`].
    pub const fn store(&self) -> &GenerationStore {
        &self.store
    }

    /// Return the configured [`CacheControlMode`].
    pub const fn mode(&self) -> CacheControlMode {
        self.mode
    }

    /// Return the configured [`StorageBudget`].
    pub const fn budget(&self) -> StorageBudget {
        self.budget
    }

    /// Return the configured [`StoreFaultPolicy`].
    pub const fn fault_policy(&self) -> StoreFaultPolicy {
        self.fault_policy
    }

    /// Open a reader-pinned snapshot of the current generation, honoring bypass and fault policy.
    ///
    /// Under [`CacheControlMode::Bypass`], returns
    /// `Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed))` without touching disk.
    /// Under [`StoreFaultPolicy::FailOpen`], read-only cache directories (where pin creation is
    /// denied) and recoverable store I/O failures degrade to uncached execution instead of
    /// aborting compilation.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] for unrecoverable errors or recoverable failures when
    /// [`StoreFaultPolicy::Strict`] is active.
    pub fn open_pinned_generation(
        &self,
    ) -> Result<CacheOpOutcome<Option<PinnedGeneration>>, MaintenanceError> {
        if !self.mode.allows_read() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        match self.store.open_pinned_generation() {
            Ok(pinned) => Ok(CacheOpOutcome::Completed(pinned)),
            Err(error) => self.handle_generation_error("open pinned generation", error),
        }
    }

    /// Open a reader-pinned snapshot of the current generation without streaming and hashing all
    /// referenced blobs up front, honoring bypass and fault policy.
    ///
    /// Callers must verify any blobs they read through [`PinnedGeneration::read_artifact`].
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] for unrecoverable errors or recoverable failures when
    /// [`StoreFaultPolicy::Strict`] is active.
    pub fn open_pinned_generation_metadata(
        &self,
    ) -> Result<CacheOpOutcome<Option<PinnedGeneration>>, MaintenanceError> {
        if !self.mode.allows_read() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        match self.store.open_pinned_generation_metadata() {
            Ok(pinned) => Ok(CacheOpOutcome::Completed(pinned)),
            Err(error) => self.handle_generation_error("open pinned generation metadata", error),
        }
    }

    /// Open a reader-pinned snapshot of the current generation without up-front blob verification,
    /// preserving typed [`super::GenerationMissReason`] details on miss.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] for unrecoverable errors or recoverable failures when
    /// [`StoreFaultPolicy::Strict`] is active.
    pub fn open_pinned_generation_metadata_outcome(
        &self,
    ) -> Result<CacheOpOutcome<super::GenerationOpenOutcome>, MaintenanceError> {
        if !self.mode.allows_read() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        match self.store.open_pinned_generation_metadata_outcome() {
            Ok(outcome) => Ok(CacheOpOutcome::Completed(outcome)),
            Err(error) => self.handle_generation_error("open pinned generation metadata", error),
        }
    }

    /// Open a reader-pinned snapshot of the current generation, preserving typed
    /// [`super::GenerationMissReason`] details on miss while honoring bypass and fault policy.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] for unrecoverable errors or recoverable failures when
    /// [`StoreFaultPolicy::Strict`] is active.
    pub fn open_pinned_generation_outcome(
        &self,
    ) -> Result<CacheOpOutcome<super::GenerationOpenOutcome>, MaintenanceError> {
        if !self.mode.allows_read() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        match self.store.open_pinned_generation_outcome() {
            Ok(outcome) => Ok(CacheOpOutcome::Completed(outcome)),
            Err(error) => self.handle_generation_error("open pinned generation", error),
        }
    }

    /// Compute `bytes`'s [`PayloadDigest`] and publish it subject to bypass, fault injection,
    /// byte budget, and fault policy.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] on strict-mode faults or non-recoverable errors.
    pub fn publish_blob_bytes(
        &self,
        bytes: &[u8],
        encoding: PayloadEncoding,
    ) -> Result<CacheOpOutcome<(PayloadDigest, BlobPublishOutcome)>, MaintenanceError> {
        if !self.mode.allows_write() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        if let Some(outcome) = self.check_injected_write_fault("publish blob")? {
            return Ok(CacheOpOutcome::Degraded(outcome));
        }
        let digest = PayloadDigest::compute(bytes, encoding);
        if let Some(reason) = self.check_write_budget(&digest, bytes.len() as u64)? {
            return Ok(CacheOpOutcome::Degraded(reason));
        }
        match self.store.blobs().publish(&digest, bytes) {
            Ok(outcome) => Ok(CacheOpOutcome::Completed((digest, outcome))),
            Err(error) => self.handle_blob_error("publish blob", error),
        }
    }

    /// Verify `bytes` against `expected` and publish it subject to bypass, fault injection, byte
    /// budget, and fault policy.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] on strict-mode faults or non-recoverable errors.
    pub fn publish_blob(
        &self,
        expected: &PayloadDigest,
        bytes: &[u8],
    ) -> Result<CacheOpOutcome<BlobPublishOutcome>, MaintenanceError> {
        if !self.mode.allows_write() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        if let Some(outcome) = self.check_injected_write_fault("publish blob")? {
            return Ok(CacheOpOutcome::Degraded(outcome));
        }
        if let Some(reason) = self.check_write_budget(expected, bytes.len() as u64)? {
            return Ok(CacheOpOutcome::Degraded(reason));
        }
        match self.store.blobs().publish(expected, bytes) {
            Ok(outcome) => Ok(CacheOpOutcome::Completed(outcome)),
            Err(error) => self.handle_blob_error("publish blob", error),
        }
    }

    /// Atomically commit a complete generation manifest subject to bypass, fault injection, and
    /// fault policy.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] on strict-mode faults or non-recoverable errors.
    pub fn commit_generation(
        &self,
        manifest: &super::GenerationManifest,
    ) -> Result<CacheOpOutcome<CommitResult>, MaintenanceError> {
        if !self.mode.allows_write() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        if let Some(reason) = self.check_injected_write_fault("commit generation")? {
            return Ok(CacheOpOutcome::Degraded(reason));
        }
        match self.store.commit_generation(manifest) {
            Ok(result) => Ok(CacheOpOutcome::Completed(result)),
            Err(error) => self.handle_generation_error("commit generation", error),
        }
    }

    /// Atomically merge `incoming` into the store head subject to bypass, fault injection, and
    /// fault policy.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] on strict-mode faults or non-recoverable errors.
    pub fn update_generation(
        &self,
        incoming: &super::GenerationManifest,
        conflict_policy: MergeConflictPolicy,
    ) -> Result<CacheOpOutcome<CommitResult>, MaintenanceError> {
        if !self.mode.allows_write() {
            return Ok(CacheOpOutcome::Degraded(CacheDegradationReason::Bypassed));
        }
        if let Some(reason) = self.check_injected_write_fault("update generation")? {
            return Ok(CacheOpOutcome::Degraded(reason));
        }
        match self.store.update_generation(incoming, conflict_policy) {
            Ok(result) => Ok(CacheOpOutcome::Completed(result)),
            Err(error) => self.handle_generation_error("update generation", error),
        }
    }

    /// Run cache-scoped garbage collection using this handle's [`StorageBudget`].
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] if safety checks or filesystem operations fail.
    pub fn collect_garbage(&self) -> Result<GcReport, MaintenanceError> {
        if let Some((v2, route)) = self.store.v2_parts() {
            let protected = [route.clone()];
            return match v2.collect_garbage_with_policy(self.budget, &protected, SystemTime::now())
            {
                Ok(super::V2GcOutcome::Completed(report)) => Ok(GcReport {
                    bytes_before: report.bytes_before,
                    bytes_after: report.bytes_after,
                    generations_removed: report.generations_removed,
                    blobs_removed: report.blobs_removed,
                    tmp_files_removed: report.tmp_files_removed,
                    pinned_generations_preserved: usize::from(report.over_budget_due_to_head),
                    over_budget_due_to_pins: report.over_budget_due_to_head,
                    unreadable_pins: 0,
                }),
                Ok(super::V2GcOutcome::DeferredContended) => Ok(GcReport::default()),
                Err(error) => Err(v2_error_to_maintenance(error)),
            };
        }
        collect_garbage(&self.store, self.budget)
    }

    /// Run operator clean using this handle's [`StorageBudget::stale_tmp_age`].
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] if safety checks or filesystem operations fail.
    pub fn clean(&self) -> Result<CleanReport, MaintenanceError> {
        if let Some((v2, _route)) = self.store.v2_parts() {
            return match v2.clean(self.budget.stale_tmp_age) {
                Ok(super::V2CleanOutcome::Completed(report)) => Ok(CleanReport {
                    bytes_before: report.bytes_before,
                    bytes_after: report.bytes_after,
                    head_removed: report.head_removed,
                    generations_removed: report.generations_removed,
                    blobs_removed: report.blobs_removed,
                    tmp_files_removed: report.tmp_files_removed,
                    pinned_generations_preserved: 0,
                    unreadable_pins: 0,
                }),
                Ok(super::V2CleanOutcome::Busy) => Ok(CleanReport::default()),
                Err(error) => Err(v2_error_to_maintenance(error)),
            };
        }
        clean_store(&self.store, self.budget.stale_tmp_age)
    }

    fn check_injected_write_fault(
        &self,
        operation: &'static str,
    ) -> Result<Option<CacheDegradationReason>, MaintenanceError> {
        match self.fault_injection {
            FaultInjection::None => Ok(None),
            FaultInjection::StorageFull => match self.fault_policy {
                StoreFaultPolicy::FailOpen => Ok(Some(CacheDegradationReason::StorageExhausted {
                    operation,
                    detail: "simulated storage exhaustion (ENOSPC)".to_owned(),
                })),
                StoreFaultPolicy::Strict => Err(MaintenanceError::StorageExhausted {
                    operation,
                    detail: "simulated storage exhaustion (ENOSPC)".to_owned(),
                }),
            },
            FaultInjection::ReadOnly => match self.fault_policy {
                StoreFaultPolicy::FailOpen => Ok(Some(CacheDegradationReason::ReadOnly {
                    operation,
                    detail: "simulated read-only cache storage (EROFS)".to_owned(),
                })),
                StoreFaultPolicy::Strict => Err(MaintenanceError::ReadOnly {
                    operation,
                    detail: "simulated read-only cache storage (EROFS)".to_owned(),
                }),
            },
        }
    }

    fn check_write_budget(
        &self,
        expected: &PayloadDigest,
        incoming_bytes: u64,
    ) -> Result<Option<CacheDegradationReason>, MaintenanceError> {
        // An already-present verified blob consumes zero additional disk space.
        if let Ok(true) = self.store.blobs().has_verified(expected) {
            return Ok(None);
        }
        if let Some((v2, route)) = self.store.v2_parts() {
            let protected = [route.clone()];
            return match v2.reserve_budget(self.budget, incoming_bytes, &protected) {
                Ok(reservation) => {
                    // Mark cached accounting for refresh on the next admission check so repeated
                    // writes never drift, while keeping the admission decision atomic under
                    // `commit.lock`.
                    drop(reservation.commit(incoming_bytes));
                    Ok(None)
                }
                Err(super::V2StoreError::BudgetExceeded {
                    current_bytes,
                    incoming_bytes,
                    max_bytes,
                }) => match self.fault_policy {
                    StoreFaultPolicy::FailOpen => {
                        Ok(Some(CacheDegradationReason::BudgetExceeded {
                            current_bytes,
                            incoming_bytes,
                            max_bytes,
                        }))
                    }
                    StoreFaultPolicy::Strict => Err(MaintenanceError::BudgetExceeded {
                        current_bytes,
                        incoming_bytes,
                        max_bytes,
                    }),
                },
                Err(error) => {
                    let maint = v2_error_to_maintenance(error);
                    match self.fault_policy {
                        StoreFaultPolicy::FailOpen => Ok(Some(CacheDegradationReason::IoFailure {
                            operation: "v2 budget admission",
                            detail: maint.to_string(),
                        })),
                        StoreFaultPolicy::Strict => Err(maint),
                    }
                }
            };
        }
        let current_bytes = match measure_store_bytes_if_exists(self.store.root()) {
            Ok(bytes) => bytes,
            Err(error) => match self.fault_policy {
                StoreFaultPolicy::FailOpen => {
                    return Ok(Some(CacheDegradationReason::IoFailure {
                        operation: "measure store bytes",
                        detail: error.to_string(),
                    }));
                }
                StoreFaultPolicy::Strict => return Err(error),
            },
        };
        if current_bytes.saturating_add(incoming_bytes) <= self.budget.max_bytes {
            return Ok(None);
        }
        match self.fault_policy {
            StoreFaultPolicy::FailOpen => Ok(Some(CacheDegradationReason::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes: self.budget.max_bytes,
            })),
            StoreFaultPolicy::Strict => Err(MaintenanceError::BudgetExceeded {
                current_bytes,
                incoming_bytes,
                max_bytes: self.budget.max_bytes,
            }),
        }
    }

    fn handle_blob_error<T>(
        &self,
        operation: &'static str,
        error: BlobStoreError,
    ) -> Result<CacheOpOutcome<T>, MaintenanceError> {
        if self.fault_policy == StoreFaultPolicy::Strict {
            return Err(MaintenanceError::BlobStore(error));
        }
        match &error {
            BlobStoreError::Io { detail, .. } => Ok(CacheOpOutcome::Degraded(classify_io_detail(
                operation, detail,
            ))),
            BlobStoreError::TempFileAllocationFailed { .. } => Ok(CacheOpOutcome::Degraded(
                CacheDegradationReason::IoFailure {
                    operation,
                    detail: error.to_string(),
                },
            )),
            BlobStoreError::InvalidDigest(_)
            | BlobStoreError::LengthMismatch { .. }
            | BlobStoreError::DigestMismatch { .. }
            | BlobStoreError::UnsafePath { .. }
            | BlobStoreError::Envelope(_) => Err(MaintenanceError::BlobStore(error)),
        }
    }

    fn handle_generation_error<T>(
        &self,
        operation: &'static str,
        error: GenerationStoreError,
    ) -> Result<CacheOpOutcome<T>, MaintenanceError> {
        if self.fault_policy == StoreFaultPolicy::Strict {
            return Err(MaintenanceError::GenerationStore(error));
        }
        match &error {
            GenerationStoreError::Io { detail, .. } => Ok(CacheOpOutcome::Degraded(
                classify_io_detail(operation, detail),
            )),
            GenerationStoreError::BlobStore(BlobStoreError::Io { detail, .. }) => Ok(
                CacheOpOutcome::Degraded(classify_io_detail(operation, detail)),
            ),
            GenerationStoreError::LockTimeout { .. }
            | GenerationStoreError::CommitRetryExhausted { .. }
            | GenerationStoreError::TempFileAllocationFailed { .. }
            | GenerationStoreError::BlobStore(BlobStoreError::TempFileAllocationFailed {
                ..
            }) => Ok(CacheOpOutcome::Degraded(
                CacheDegradationReason::IoFailure {
                    operation,
                    detail: error.to_string(),
                },
            )),
            GenerationStoreError::InvalidContract(_)
            | GenerationStoreError::BlobStore(_)
            | GenerationStoreError::MissingOrCorruptBlob { .. }
            | GenerationStoreError::MergeConflict { .. }
            | GenerationStoreError::ArtifactNotInGeneration { .. }
            | GenerationStoreError::UnsafePath { .. } => {
                Err(MaintenanceError::GenerationStore(error))
            }
        }
    }
}

/// Perform cache-scoped garbage collection against `store` under `budget`.
///
/// Always preserves:
/// - The active `head.json` generation and all blobs it references
/// - Every generation and blob referenced by any valid lease in `pins/*.json`
/// - `commit.lock` and unreadable pin files (reported via [`GcReport::unreadable_pins`])
/// - Staging files under `tmp/` newer than [`StorageBudget::stale_tmp_age`]
/// - Everything outside `store.root()` (sibling build outputs are never touched)
///
/// Abandoned staging files under `tmp/` older than [`StorageBudget::stale_tmp_age`] are always
/// removed. If total store bytes still exceed [`StorageBudget::max_bytes`], the oldest
/// unreferenced, unpinned generation manifests are evicted first, followed by the oldest
/// unreferenced, unpinned blobs, until total bytes fit within the budget or no removable entries
/// remain.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, or an unexpected filesystem I/O error occurs.
pub fn collect_garbage(
    store: &GenerationStore,
    budget: StorageBudget,
) -> Result<GcReport, MaintenanceError> {
    collect_garbage_at(store, budget, SystemTime::now())
}

/// Variant of [`collect_garbage`] accepting an explicit reference timestamp for deterministic
/// staleness checks.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, or an unexpected filesystem I/O error occurs.
pub fn collect_garbage_at(
    store: &GenerationStore,
    budget: StorageBudget,
    now: SystemTime,
) -> Result<GcReport, MaintenanceError> {
    if let Some((v2, route)) = store.v2_parts() {
        let protected = [route.clone()];
        return match v2.collect_garbage_with_policy(budget, &protected, now) {
            Ok(super::V2GcOutcome::Completed(report)) => Ok(GcReport {
                bytes_before: report.bytes_before,
                bytes_after: report.bytes_after,
                generations_removed: report.generations_removed,
                blobs_removed: report.blobs_removed,
                tmp_files_removed: report.tmp_files_removed,
                pinned_generations_preserved: usize::from(report.over_budget_due_to_head),
                over_budget_due_to_pins: report.over_budget_due_to_head,
                unreadable_pins: 0,
            }),
            Ok(super::V2GcOutcome::DeferredContended) => Ok(GcReport::default()),
            Err(error) => Err(v2_error_to_maintenance(error)),
        };
    }
    let Some(canonical_root) = canonical_existing_root(store.root())? else {
        return Ok(GcReport::default());
    };
    let _lock = store.acquire_commit_lock(&canonical_root)?;

    let pins = collect_active_pins(store, &canonical_root)?;
    let mut live_generations = pins.generation_ids.clone();
    let mut live_blobs = pins.blob_digests.clone();

    if let Some(head) = store.read_head()? {
        live_generations.insert(head.generation_id.clone());
        if let Ok(Some(manifest)) = store.load_manifest(&head.generation_id) {
            for record in &manifest.artifacts {
                live_blobs.insert(record.payload_digest.sha256.clone());
            }
        }
    }

    let snapshot = scan_store_entries(store.root(), &canonical_root)?;
    let bytes_before = snapshot.total_bytes;
    let mut bytes_after = bytes_before;

    let mut tmp_files_removed = 0usize;
    for entry in &snapshot.tmp_files {
        if is_older_or_equal_age(entry.modified, now, budget.stale_tmp_age)
            && remove_regular_file_if_present(&entry.path)?
        {
            tmp_files_removed += 1;
            bytes_after = bytes_after.saturating_sub(entry.byte_len);
        }
    }

    let mut generations_removed = 0usize;
    let mut blobs_removed = 0usize;

    if bytes_after > budget.max_bytes {
        let mut removable_generations: Vec<&GenerationFileEntry> = snapshot
            .generations
            .iter()
            .filter(|entry| !live_generations.contains(&entry.id))
            .collect();
        removable_generations.sort_by(|left, right| {
            left.modified
                .cmp(&right.modified)
                .then_with(|| left.path.cmp(&right.path))
        });

        for entry in removable_generations {
            if bytes_after <= budget.max_bytes {
                break;
            }
            if remove_regular_file_if_present(&entry.path)? {
                generations_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
    }

    if bytes_after > budget.max_bytes {
        let mut removable_blobs: Vec<&BlobFileEntry> = snapshot
            .blobs
            .iter()
            .filter(|entry| !live_blobs.contains(&entry.digest))
            .collect();
        removable_blobs.sort_by(|left, right| {
            left.modified
                .cmp(&right.modified)
                .then_with(|| left.path.cmp(&right.path))
        });

        for entry in removable_blobs {
            if bytes_after <= budget.max_bytes {
                break;
            }
            if remove_regular_file_if_present(&entry.path)? {
                blobs_removed += 1;
                bytes_after = bytes_after.saturating_sub(entry.byte_len);
            }
        }
    }

    let over_budget_due_to_pins = bytes_after > budget.max_bytes;
    Ok(GcReport {
        bytes_before,
        bytes_after,
        generations_removed,
        blobs_removed,
        tmp_files_removed,
        pinned_generations_preserved: pins.generation_ids.len(),
        over_budget_due_to_pins,
        unreadable_pins: pins.unreadable_pins,
    })
}

/// Variant of [`collect_garbage`] that triggers collection opportunistically only when total
/// store bytes (including `extra_bytes` from sibling cache subtrees such as `outputs/`) reach or
/// exceed [`StorageBudget::gc_high_water_bytes`].
///
/// Strictly fail-open: returns `None` when the store is below the high-water mark, does not exist,
/// or if measurement or collection fails.
#[must_use]
pub fn maybe_collect_garbage(
    store: &GenerationStore,
    budget: StorageBudget,
    extra_bytes: u64,
) -> Option<GcReport> {
    let current_bytes = if let Some((v2, _)) = store.v2_parts() {
        v2.measure_bytes_if_exists().ok()?
    } else {
        measure_store_bytes_if_exists(store.root()).ok()?
    };
    let high_water = budget.gc_high_water_bytes();
    if current_bytes.saturating_add(extra_bytes) < high_water {
        return None;
    }
    let target_bytes = high_water.saturating_sub(extra_bytes);
    collect_garbage(
        store,
        StorageBudget::new(target_bytes, budget.stale_tmp_age),
    )
    .ok()
}

/// Safely clean all unpinned entries inside `store` without disturbing active readers or sibling
/// build products outside `store.root()`.
///
/// Behavior:
/// - Acquires `commit.lock` and never unlinks it.
/// - Preserves every generation and blob referenced by active `pins/*.json` leases.
/// - Removes `head.json` only if it is absent from active pins (or unreadable/corrupt).
/// - Removes all unpinned generation manifests under `generations/` and all unpinned blobs under
///   `blobs/`.
/// - Removes staging files under `tmp/` at least `stale_tmp_age` old, leaving fresh staging files
///   intact.
/// - Once active readers release their pins, a subsequent `clean_store` call reclaims the rest.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, or an unexpected filesystem I/O error occurs.
pub fn clean_store(
    store: &GenerationStore,
    stale_tmp_age: Duration,
) -> Result<CleanReport, MaintenanceError> {
    clean_store_at(store, stale_tmp_age, SystemTime::now())
}

/// Variant of [`clean_store`] that runs `hook(canonical_root, all_unpinned)` while holding
/// `commit.lock`.
///
/// `all_unpinned` is `true` only when zero active pins and zero unreadable pins are present under
/// `pins/`. The hook is skipped when `store.root()` does not exist (no directories are created).
/// Hooks must remain strictly scoped to `canonical_root`, refuse symlinks, and never unlink
/// `commit.lock`.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, the hook returns an error, or an unexpected filesystem I/O error occurs.
pub fn clean_store_with_hook<F>(
    store: &GenerationStore,
    stale_tmp_age: Duration,
    hook: F,
) -> Result<CleanReport, MaintenanceError>
where
    F: FnOnce(&Path, bool) -> Result<CleanHookReport, MaintenanceError>,
{
    clean_store_at_with_hook(store, stale_tmp_age, SystemTime::now(), hook)
}

/// Variant of [`clean_store`] accepting an explicit reference timestamp for deterministic
/// staleness checks.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, or an unexpected filesystem I/O error occurs.
pub fn clean_store_at(
    store: &GenerationStore,
    stale_tmp_age: Duration,
    now: SystemTime,
) -> Result<CleanReport, MaintenanceError> {
    clean_store_at_with_hook(store, stale_tmp_age, now, |_, _| {
        Ok(CleanHookReport::default())
    })
}

/// Variant of [`clean_store_with_hook`] accepting an explicit reference timestamp for
/// deterministic staleness checks.
///
/// # Errors
///
/// Returns [`MaintenanceError`] if a symlinked container or containment escape is detected, the
/// commit lock times out, the hook returns an error, or an unexpected filesystem I/O error occurs.
pub fn clean_store_at_with_hook<F>(
    store: &GenerationStore,
    stale_tmp_age: Duration,
    now: SystemTime,
    hook: F,
) -> Result<CleanReport, MaintenanceError>
where
    F: FnOnce(&Path, bool) -> Result<CleanHookReport, MaintenanceError>,
{
    let Some(canonical_root) = canonical_existing_root(store.root())? else {
        return Ok(CleanReport::default());
    };
    let _lock = store.acquire_commit_lock(&canonical_root)?;

    let pins = collect_active_pins(store, &canonical_root)?;
    let snapshot = scan_store_entries(store.root(), &canonical_root)?;
    let mut bytes_before = snapshot.total_bytes;
    let mut bytes_after = bytes_before;

    let head_is_pinned = match store.read_head() {
        Ok(Some(head)) => pins.generation_ids.contains(&head.generation_id),
        Ok(None) => false,
        Err(GenerationStoreError::UnsafePath { path, detail }) => {
            return Err(MaintenanceError::UnsafePath { path, detail });
        }
        Err(_) => false,
    };

    let mut head_removed = false;
    if !head_is_pinned && let Some(head_len) = snapshot.head_bytes {
        let head_path = store.head_path();
        if remove_regular_file_if_present(&head_path)? {
            head_removed = true;
            bytes_after = bytes_after.saturating_sub(head_len);
        }
    }

    let mut generations_removed = 0usize;
    for entry in &snapshot.generations {
        if !pins.generation_ids.contains(&entry.id) && remove_regular_file_if_present(&entry.path)?
        {
            generations_removed += 1;
            bytes_after = bytes_after.saturating_sub(entry.byte_len);
        }
    }

    let mut blobs_removed = 0usize;
    for entry in &snapshot.blobs {
        if !pins.blob_digests.contains(&entry.digest)
            && remove_regular_file_if_present(&entry.path)?
        {
            blobs_removed += 1;
            bytes_after = bytes_after.saturating_sub(entry.byte_len);
        }
    }

    let mut tmp_files_removed = 0usize;
    for entry in &snapshot.tmp_files {
        if is_older_or_equal_age(entry.modified, now, stale_tmp_age)
            && remove_regular_file_if_present(&entry.path)?
        {
            tmp_files_removed += 1;
            bytes_after = bytes_after.saturating_sub(entry.byte_len);
        }
    }

    let all_unpinned = pins.generation_ids.is_empty() && pins.unreadable_pins == 0;
    let hook_report = hook(&canonical_root, all_unpinned)?;
    bytes_before = bytes_before
        .saturating_add(hook_report.bytes_removed)
        .saturating_add(hook_report.bytes_remaining);
    bytes_after = bytes_after.saturating_add(hook_report.bytes_remaining);

    Ok(CleanReport {
        bytes_before,
        bytes_after,
        head_removed,
        generations_removed,
        blobs_removed,
        tmp_files_removed,
        pinned_generations_preserved: pins.generation_ids.len(),
        unreadable_pins: pins.unreadable_pins,
    })
}

/// Measure total byte size of cache-owned regular files currently under `root` without creating
/// any directories or following symlinks.
///
/// # Errors
///
/// Returns [`MaintenanceError`] on unsafe container paths or unexpected filesystem I/O failures.
pub fn measure_store_bytes_if_exists(root: &Path) -> Result<u64, MaintenanceError> {
    let Some(canonical_root) = canonical_existing_root(root)? else {
        return Ok(0);
    };
    let snapshot = scan_store_entries(root, &canonical_root)?;
    Ok(snapshot.total_bytes)
}

struct ActivePins {
    generation_ids: BTreeSet<GenerationId>,
    blob_digests: BTreeSet<Sha256Hex>,
    unreadable_pins: usize,
}

pub(super) struct FileEntry {
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
    pub(super) modified: SystemTime,
}

pub(super) struct GenerationFileEntry {
    pub(super) id: GenerationId,
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
    pub(super) modified: SystemTime,
}

pub(super) struct BlobFileEntry {
    pub(super) digest: Sha256Hex,
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
    pub(super) modified: SystemTime,
}

struct StoreSnapshot {
    head_bytes: Option<u64>,
    generations: Vec<GenerationFileEntry>,
    blobs: Vec<BlobFileEntry>,
    tmp_files: Vec<FileEntry>,
    total_bytes: u64,
}

fn canonical_existing_root(root: &Path) -> Result<Option<PathBuf>, MaintenanceError> {
    let meta = match fs::symlink_metadata(root) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(MaintenanceError::io(root, "lstat store root", &error)),
    };
    if !meta.file_type().is_dir() && !meta.file_type().is_symlink() {
        return Err(MaintenanceError::UnsafePath {
            path: root.to_path_buf(),
            detail: "store root is not a directory".to_owned(),
        });
    }
    match fs::canonicalize(root) {
        Ok(canonical) => Ok(Some(canonical)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(MaintenanceError::io(
            root,
            "canonicalize store root",
            &error,
        )),
    }
}

pub(super) fn check_contained_dir(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<bool, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(MaintenanceError::io(path, "lstat cache directory", &error)),
    };
    if meta.file_type().is_symlink() {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "refusing symlink directory inside IR cache store".to_owned(),
        });
    }
    if !meta.file_type().is_dir() {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "expected directory inside IR cache store".to_owned(),
        });
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(MaintenanceError::io(
                path,
                "canonicalize cache directory",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Err(MaintenanceError::UnsafePath {
            path: path.to_path_buf(),
            detail: "cache directory escapes canonical store root".to_owned(),
        });
    }
    Ok(true)
}

pub(super) fn inspect_contained_regular_file(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<Option<fs::Metadata>, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(MaintenanceError::io(path, "lstat cache file", &error)),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(None);
    }
    let canonical = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(MaintenanceError::io(
                path,
                "canonicalize cache file",
                &error,
            ));
        }
    };
    if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
        return Ok(None);
    }
    Ok(Some(meta))
}

fn collect_active_pins(
    store: &GenerationStore,
    canonical_root: &Path,
) -> Result<ActivePins, MaintenanceError> {
    let pins_dir = store.pins_dir();
    let expected_pins = canonical_root.join(PINS_DIR_NAME);
    let mut generation_ids = BTreeSet::new();
    let mut blob_digests = BTreeSet::new();
    let mut unreadable_pins = 0usize;

    if !check_contained_dir(&pins_dir, canonical_root, &expected_pins)? {
        return Ok(ActivePins {
            generation_ids,
            blob_digests,
            unreadable_pins,
        });
    }

    let entries = fs::read_dir(&pins_dir)
        .map_err(|error| MaintenanceError::io(&pins_dir, "read pins directory", &error))?;
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(MaintenanceError::io(
                    &pins_dir,
                    "iterate pins directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !has_extension(name_str, PIN_EXTENSION) {
            continue;
        }
        let path = pins_dir.join(&file_name);
        let expected_canonical = expected_pins.join(&file_name);
        let Some(_meta) =
            inspect_contained_regular_file(&path, canonical_root, &expected_canonical)?
        else {
            continue;
        };
        let mut text = String::new();
        let read_result = File::open(&path).and_then(|mut file| file.read_to_string(&mut text));
        match read_result {
            Ok(_) => match ReaderPin::from_canonical_json(&text) {
                Ok(pin) => {
                    for digest in pin.blob_digests {
                        blob_digests.insert(digest);
                    }
                    // Belt-and-suspenders: also include digests from the manifest if readable.
                    if let Ok(Some(manifest)) = store.load_manifest(&pin.generation_id) {
                        for record in &manifest.artifacts {
                            blob_digests.insert(record.payload_digest.sha256.clone());
                        }
                    }
                    generation_ids.insert(pin.generation_id);
                }
                Err(_) => {
                    unreadable_pins += 1;
                }
            },
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(_) => {
                unreadable_pins += 1;
            }
        }
    }

    Ok(ActivePins {
        generation_ids,
        blob_digests,
        unreadable_pins,
    })
}

fn scan_store_entries(
    root: &Path,
    canonical_root: &Path,
) -> Result<StoreSnapshot, MaintenanceError> {
    let mut total_bytes: u64 = 0;

    let head_path = root.join(HEAD_FILE_NAME);
    let head_bytes = inspect_contained_regular_file(
        &head_path,
        canonical_root,
        &canonical_root.join(HEAD_FILE_NAME),
    )?
    .map(|meta| meta.len());
    if let Some(len) = head_bytes {
        total_bytes = total_bytes.saturating_add(len);
    }

    let lock_path = root.join(COMMIT_LOCK_FILE_NAME);
    if let Some(meta) = inspect_contained_regular_file(
        &lock_path,
        canonical_root,
        &canonical_root.join(COMMIT_LOCK_FILE_NAME),
    )? {
        total_bytes = total_bytes.saturating_add(meta.len());
    }

    total_bytes = total_bytes.saturating_add(measure_pins_dir(root, canonical_root)?);
    let generations = scan_generations_dir(root, canonical_root)?;
    for entry in &generations {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    let blobs = scan_blobs_dir(root, canonical_root)?;
    for entry in &blobs {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    let tmp_files = scan_tmp_dir(root, canonical_root)?;
    for entry in &tmp_files {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    Ok(StoreSnapshot {
        head_bytes,
        generations,
        blobs,
        tmp_files,
        total_bytes,
    })
}

fn measure_pins_dir(root: &Path, canonical_root: &Path) -> Result<u64, MaintenanceError> {
    let pins_dir = root.join(PINS_DIR_NAME);
    let expected_pins = canonical_root.join(PINS_DIR_NAME);
    if !check_contained_dir(&pins_dir, canonical_root, &expected_pins)? {
        return Ok(0);
    }
    let mut total: u64 = 0;
    let entries = fs::read_dir(&pins_dir)
        .map_err(|error| MaintenanceError::io(&pins_dir, "read pins directory", &error))?;
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(MaintenanceError::io(
                    &pins_dir,
                    "iterate pins directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !has_extension(name_str, PIN_EXTENSION) {
            continue;
        }
        let path = pins_dir.join(&file_name);
        if let Some(meta) =
            inspect_contained_regular_file(&path, canonical_root, &expected_pins.join(&file_name))?
        {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

pub(super) fn scan_generations_dir(
    root: &Path,
    canonical_root: &Path,
) -> Result<Vec<GenerationFileEntry>, MaintenanceError> {
    let generations_dir = root.join(GENERATIONS_DIR_NAME);
    let expected_dir = canonical_root.join(GENERATIONS_DIR_NAME);
    if !check_contained_dir(&generations_dir, canonical_root, &expected_dir)? {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let entries = fs::read_dir(&generations_dir).map_err(|error| {
        MaintenanceError::io(&generations_dir, "read generations directory", &error)
    })?;
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(MaintenanceError::io(
                    &generations_dir,
                    "iterate generations directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let Some(stem) = strip_extension(name_str, GENERATION_EXTENSION) else {
            continue;
        };
        let Ok(id) = GenerationId::parse("generation.id", stem) else {
            continue;
        };
        let path = generations_dir.join(&file_name);
        if let Some(meta) =
            inspect_contained_regular_file(&path, canonical_root, &expected_dir.join(&file_name))?
        {
            result.push(GenerationFileEntry {
                id,
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
            });
        }
    }
    Ok(result)
}

pub(super) fn scan_blobs_dir(
    root: &Path,
    canonical_root: &Path,
) -> Result<Vec<BlobFileEntry>, MaintenanceError> {
    let blobs_dir = root.join(BLOBS_DIR_NAME);
    let expected_blobs = canonical_root.join(BLOBS_DIR_NAME);
    if !check_contained_dir(&blobs_dir, canonical_root, &expected_blobs)? {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let shards = fs::read_dir(&blobs_dir)
        .map_err(|error| MaintenanceError::io(&blobs_dir, "read blobs directory", &error))?;
    for shard_result in shards {
        let shard_entry = match shard_result {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(MaintenanceError::io(
                    &blobs_dir,
                    "iterate blobs directory",
                    &error,
                ));
            }
        };
        let shard_name = shard_entry.file_name();
        let Some(shard_str) = shard_name.to_str() else {
            continue;
        };
        if !is_valid_shard_name(shard_str) {
            continue;
        }
        let shard_dir = blobs_dir.join(&shard_name);
        let expected_shard = expected_blobs.join(&shard_name);
        if !check_contained_dir(&shard_dir, canonical_root, &expected_shard)? {
            continue;
        }
        let files = fs::read_dir(&shard_dir)
            .map_err(|error| MaintenanceError::io(&shard_dir, "read blob shard", &error))?;
        for file_result in files {
            let file_entry = match file_result {
                Ok(entry) => entry,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(MaintenanceError::io(
                        &shard_dir,
                        "iterate blob shard",
                        &error,
                    ));
                }
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(stem) = strip_extension(name_str, BLOB_EXTENSION) else {
                continue;
            };
            if !stem.starts_with(shard_str) {
                continue;
            }
            let Ok(digest) = Sha256Hex::parse("blob.sha256", stem) else {
                continue;
            };
            let path = shard_dir.join(&file_name);
            if let Some(meta) = inspect_contained_regular_file(
                &path,
                canonical_root,
                &expected_shard.join(&file_name),
            )? {
                result.push(BlobFileEntry {
                    digest,
                    path,
                    byte_len: meta.len(),
                    modified: meta.modified().unwrap_or(UNIX_EPOCH),
                });
            }
        }
    }
    Ok(result)
}

pub(super) fn scan_tmp_dir(
    root: &Path,
    canonical_root: &Path,
) -> Result<Vec<FileEntry>, MaintenanceError> {
    let tmp_dir = root.join(TMP_DIR_NAME);
    let expected_tmp = canonical_root.join(TMP_DIR_NAME);
    if !check_contained_dir(&tmp_dir, canonical_root, &expected_tmp)? {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let entries = fs::read_dir(&tmp_dir)
        .map_err(|error| MaintenanceError::io(&tmp_dir, "read tmp directory", &error))?;
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(MaintenanceError::io(
                    &tmp_dir,
                    "iterate tmp directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let path = tmp_dir.join(&file_name);
        if let Some(meta) =
            inspect_contained_regular_file(&path, canonical_root, &expected_tmp.join(&file_name))?
        {
            result.push(FileEntry {
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
            });
        }
    }
    Ok(result)
}

pub(super) fn remove_regular_file_if_present(path: &Path) -> Result<bool, MaintenanceError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(MaintenanceError::io(path, "lstat cache file", &error)),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(MaintenanceError::io(path, "remove cache file", &error)),
    }
}

pub(super) fn is_older_or_equal_age(
    modified: SystemTime,
    now: SystemTime,
    min_age: Duration,
) -> bool {
    now.duration_since(modified).is_ok_and(|age| age >= min_age)
}

pub(super) fn is_valid_shard_name(name: &str) -> bool {
    name.len() == SHARD_PREFIX_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn has_extension(name: &str, ext: &str) -> bool {
    strip_extension(name, ext).is_some()
}

pub(super) fn strip_extension<'a>(name: &'a str, ext: &str) -> Option<&'a str> {
    let stem = name.strip_suffix(ext)?;
    stem.strip_suffix('.')
}

fn classify_io_detail(operation: &'static str, detail: &str) -> CacheDegradationReason {
    let lower = detail.to_ascii_lowercase();
    if lower.contains("no space left")
        || lower.contains("disk quota")
        || lower.contains("storage full")
        || lower.contains("enospc")
        || lower.contains("edquot")
    {
        CacheDegradationReason::StorageExhausted {
            operation,
            detail: detail.to_owned(),
        }
    } else if lower.contains("permission denied")
        || lower.contains("read-only file system")
        || lower.contains("read-only filesystem")
        || lower.contains("operation not permitted")
        || lower.contains("erofs")
        || lower.contains("eacces")
    {
        CacheDegradationReason::ReadOnly {
            operation,
            detail: detail.to_owned(),
        }
    } else {
        CacheDegradationReason::IoFailure {
            operation,
            detail: detail.to_owned(),
        }
    }
}

fn v2_error_to_maintenance(error: super::V2StoreError) -> MaintenanceError {
    match error {
        super::V2StoreError::UnsafePath { path, detail } => {
            MaintenanceError::UnsafePath { path, detail }
        }
        super::V2StoreError::BlobStore(err) => MaintenanceError::BlobStore(err),
        super::V2StoreError::BudgetExceeded {
            current_bytes,
            incoming_bytes,
            max_bytes,
        } => MaintenanceError::BudgetExceeded {
            current_bytes,
            incoming_bytes,
            max_bytes,
        },
        super::V2StoreError::ReadOnly { operation, detail } => {
            MaintenanceError::ReadOnly { operation, detail }
        }
        super::V2StoreError::StorageExhausted { operation, detail } => {
            MaintenanceError::StorageExhausted { operation, detail }
        }
        super::V2StoreError::Io {
            path,
            operation,
            detail,
        } => MaintenanceError::Io {
            path,
            operation,
            detail,
        },
        other => MaintenanceError::Io {
            path: PathBuf::new(),
            operation: "v2 store",
            detail: other.to_string(),
        },
    }
}

#[cfg(test)]
#[path = "maintenance_test.rs"]
mod maintenance_test;
