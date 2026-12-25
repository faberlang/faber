//! Unified v2 budget accounting, atomic reservation/admission, and GC scanning helpers.
//!
//! Covers all cache-owned state under `target/faber/ir/v2`:
//! - `heads/<route>.json` (named per-route head pointers)
//! - `generations/<generation_id>.json` (immutable verified manifests)
//! - `blobs/<shard>/<sha>.blob` (shared content-addressed IR and sidecar blobs, counted once)
//! - `outputs/{index,blobs,tmp}/` (emitted output index entries, record/artifact blobs, staging)
//! - `wasm-fragments/<emitter_sha256>/*.fwlf` (and `.fwlf.tmp-*` staging)
//! - `tmp/` (staging files)
//! - `budget-state.json` (cached byte accounting, active reservations, route LRU timestamps)
//! - `lifetime.lock` and `commit.lock` (stable advisory lockfiles, never unlinked)

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::blob_envelope::{BlobEnvelopeLimits, decode_v2_to_vec};
use super::generation_store::{
    ReadFileState, StagingGuard, create_staging_file, read_contained_regular_utf8,
    verify_staged_descriptor,
};
use super::maintenance::{
    BlobFileEntry, FileEntry, GenerationFileEntry, check_contained_dir,
    inspect_contained_regular_file, is_valid_shard_name, remove_regular_file_if_present,
    scan_blobs_dir, scan_generations_dir, scan_tmp_dir, strip_extension,
};
use super::store_v2::{
    BUDGET_STATE_FILE_NAME, HEAD_EXTENSION, HEADS_DIR_NAME, HeadPointerV2, LIFETIME_LOCK_FILE_NAME,
    LLVM_FRAG_STAGE_DIR_PREFIX, LLVM_FRAGMENTS_DIR_NAME, LLVM_THINLTO_CACHE_DIR_NAME,
    OUTPUTS_DIR_NAME, STORE_V2_SCHEMA_VERSION, V2HeadRoute, V2Store, V2StoreError,
    WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME,
};
use super::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, COMMIT_LOCK_FILE_NAME, PayloadDigest, PayloadEncoding,
    TMP_DIR_NAME,
};

const OUTPUT_INDEX_DIR_NAME: &str = "index";
const OUTPUT_INDEX_EXTENSION: &str = "json";
const WASM_FRAGMENT_EXTENSION: &str = "fwlf";
const WASM_FRAGMENT_TMP_MARKER: &str = ".fwlf.tmp-";
const LLVM_FRAGMENT_EXTENSION: &str = "bc";
const LLVM_FRAGMENT_TMP_MARKER: &str = ".bc.tmp-";
const SHA256_HEX_LEN: usize = 64;

/// Maximum age of an uncommitted budget reservation before admission/GC treats it as abandoned
/// (for example after a hard process crash).
pub const RESERVATION_STALE_AGE: Duration = Duration::from_secs(5 * 60);

/// Maximum age of cached byte accounting before admission refreshes it with a full scan.
pub const ACCOUNTING_REFRESH_INTERVAL: Duration = Duration::from_secs(30);

/// Denominator of the bounded temporary overshoot fraction (`max_bytes / 16`, i.e. 6.25%).
pub const MAX_TEMP_OVERSHOOT_FRACTION_DENOM: u64 = 16;

/// Absolute upper cap on bounded temporary overshoot (16 MiB).
pub const MAX_TEMP_OVERSHOOT_BYTES_CAP: u64 = 16 * 1024 * 1024;

/// Compute the bounded temporary overshoot allowance for a given `max_bytes` ceiling.
///
/// Concurrent admissions are serialized under `commit.lock` against `max_bytes`; this allowance
/// bounds only transient metadata/manifest/index overhead beyond the reserved payload bytes.
#[must_use]
pub const fn budget_overshoot_limit(max_bytes: u64) -> u64 {
    let fraction = max_bytes / MAX_TEMP_OVERSHOOT_FRACTION_DENOM;
    if fraction > MAX_TEMP_OVERSHOOT_BYTES_CAP {
        MAX_TEMP_OVERSHOOT_BYTES_CAP
    } else {
        fraction
    }
}

/// One in-flight space reservation recorded under `commit.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2PendingReservation {
    /// Monotonic reservation identifier assigned under `commit.lock`.
    pub id: u64,
    /// Reserved byte count charged against [`super::StorageBudget::max_bytes`].
    pub bytes: u64,
    /// Process ID that created this reservation (diagnostic only).
    pub owner_pid: u32,
    /// Unix epoch timestamp in milliseconds when the reservation was created.
    pub created_ms: u64,
}

/// Last-used timestamp for one named route head (drives oldest-first inactive head eviction).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2RouteUsage {
    /// Validated route slug matching `heads/<route>.json`.
    pub route: String,
    /// Unix epoch timestamp in milliseconds of the route's latest recorded publish/use.
    pub last_used_ms: u64,
}

/// Lightweight cached budget accounting persisted at `<v2_root>/budget-state.json`.
///
/// Updated only on writes, reservations, and GC passes — never read or written on warm reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2BudgetState {
    /// Store schema version; must equal [`STORE_V2_SCHEMA_VERSION`] (`2`).
    pub schema_version: u32,
    /// Cached total bytes across all cache-owned files at the latest scan or incremental update.
    pub measured_bytes: u64,
    /// Unix epoch timestamp in milliseconds when `measured_bytes` was last confirmed by a scan
    /// (`0` forces a refresh scan on the next admission check).
    pub measured_at_ms: u64,
    /// Monotonically increasing revision counter bumped on every accounting update.
    pub generation: u64,
    /// Next reservation identifier to allocate.
    pub next_reservation_id: u64,
    /// Active uncommitted reservations holding space against the unified budget.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reservations: Vec<V2PendingReservation>,
    /// Per-route last-used timestamps for deterministic oldest-first inactive head eviction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub route_last_used: Vec<V2RouteUsage>,
}

impl Default for V2BudgetState {
    fn default() -> Self {
        Self {
            schema_version: STORE_V2_SCHEMA_VERSION,
            measured_bytes: 0,
            measured_at_ms: 0,
            generation: 0,
            next_reservation_id: 1,
            reservations: Vec::new(),
            route_last_used: Vec::new(),
        }
    }
}

impl V2BudgetState {
    /// Sum of reserved bytes across all currently tracked reservations.
    #[must_use]
    pub fn pending_reserved_bytes(&self) -> u64 {
        self.reservations
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.bytes))
    }

    /// Remove reservations older than [`RESERVATION_STALE_AGE`] relative to `now_ms`.
    pub(super) fn prune_stale_reservations(&mut self, now_ms: u64) -> bool {
        let stale_ms = u64::try_from(RESERVATION_STALE_AGE.as_millis()).unwrap_or(u64::MAX);
        let before = self.reservations.len();
        self.reservations
            .retain(|entry| now_ms.saturating_sub(entry.created_ms) < stale_ms);
        self.reservations.len() != before
    }

    /// Update the recorded last-used timestamp for `route`.
    pub(super) fn touch_route(&mut self, route: &V2HeadRoute, now_ms: u64) {
        if let Some(entry) = self
            .route_last_used
            .iter_mut()
            .find(|item| item.route == route.as_str())
        {
            entry.last_used_ms = entry.last_used_ms.max(now_ms);
        } else {
            self.route_last_used.push(V2RouteUsage {
                route: route.as_str().to_owned(),
                last_used_ms: now_ms,
            });
        }
    }

    /// Look up the recorded last-used timestamp for `route`.
    pub(super) fn route_last_used_ms(&self, route: &V2HeadRoute) -> Option<u64> {
        self.route_last_used
            .iter()
            .find(|item| item.route == route.as_str())
            .map(|item| item.last_used_ms)
    }

    /// Check whether `measured_bytes` is fresh relative to `now_ms`.
    pub(super) fn is_fresh(&self, now_ms: u64) -> bool {
        if self.measured_at_ms == 0 {
            return false;
        }
        let max_age_ms = u64::try_from(ACCOUNTING_REFRESH_INTERVAL.as_millis()).unwrap_or(u64::MAX);
        now_ms.saturating_sub(self.measured_at_ms) < max_age_ms
    }

    /// Serialize this state to canonical JSON after verifying schema version.
    pub(super) fn to_canonical_json(&self) -> Result<String, V2StoreError> {
        if self.schema_version != STORE_V2_SCHEMA_VERSION {
            return Err(V2StoreError::InvalidContract(
                super::StoreContractError::UnsupportedSchemaVersion {
                    found: self.schema_version,
                    expected: STORE_V2_SCHEMA_VERSION,
                },
            ));
        }
        serde_json::to_string(self).map_err(|error| {
            V2StoreError::InvalidContract(super::StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })
    }

    /// Deserialize and validate a [`V2BudgetState`] JSON payload.
    pub(super) fn from_canonical_json(input: &str) -> Result<Self, String> {
        let state: Self = serde_json::from_str(input).map_err(|error| error.to_string())?;
        if state.schema_version != STORE_V2_SCHEMA_VERSION {
            return Err(format!(
                "unsupported v2 budget state schema version {} (expected {STORE_V2_SCHEMA_VERSION})",
                state.schema_version
            ));
        }
        Ok(state)
    }
}

/// RAII handle representing an atomic byte reservation in `<v2_root>/budget-state.json`.
///
/// Released automatically on [`Drop`] if not explicitly committed via [`Self::commit`] or
/// [`Self::commit_rescan`]. Holds **no** OS file locks across its lifetime, so callers may freely
/// stage blobs, write outputs, and commit generations without risk of deadlock.
#[derive(Debug)]
pub struct V2BudgetReservation {
    store: V2Store,
    id: u64,
    reserved_bytes: u64,
    max_bytes: u64,
    released: bool,
}

impl V2BudgetReservation {
    pub(super) fn new(store: V2Store, id: u64, reserved_bytes: u64, max_bytes: u64) -> Self {
        Self {
            store,
            id,
            reserved_bytes,
            max_bytes,
            released: false,
        }
    }

    /// Return the unique reservation identifier.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Return the byte count reserved against the store budget.
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Return the budget ceiling that admitted this reservation.
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Finalize this reservation, adding `actual_bytes_delta` to cached `measured_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if locking or writing `budget-state.json` fails.
    pub fn commit(mut self, actual_bytes_delta: u64) -> Result<(), V2StoreError> {
        self.released = true;
        self.store
            .finish_reservation(self.id, Some(actual_bytes_delta))
    }

    /// Finalize this reservation and mark cached accounting for refresh on the next admission.
    ///
    /// # Errors
    ///
    /// Returns [`V2StoreError`] if locking or writing `budget-state.json` fails.
    pub fn commit_rescan(mut self) -> Result<(), V2StoreError> {
        self.released = true;
        self.store.finish_reservation(self.id, None)
    }

    /// Explicitly release this reservation without advancing cached `measured_bytes`.
    pub fn release(mut self) {
        self.released = true;
        drop(self.store.release_reservation_best_effort(self.id));
    }
}

impl Drop for V2BudgetReservation {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            drop(self.store.release_reservation_best_effort(self.id));
        }
    }
}

pub(super) struct HeadFileEntry {
    pub(super) route: V2HeadRoute,
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
    pub(super) modified: SystemTime,
}

pub(super) struct OutputIndexFileEntry {
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
    pub(super) modified: SystemTime,
    pub(super) referenced_digests: BTreeSet<String>,
}

pub(super) struct StageDirEntry {
    pub(super) path: PathBuf,
    pub(super) byte_len: u64,
}

pub(super) struct V2StoreSnapshot {
    pub(super) heads: Vec<HeadFileEntry>,
    pub(super) generations: Vec<GenerationFileEntry>,
    pub(super) blobs: Vec<BlobFileEntry>,
    pub(super) tmp_files: Vec<FileEntry>,
    pub(super) stage_dirs: Vec<StageDirEntry>,
    pub(super) output_indexes: Vec<OutputIndexFileEntry>,
    pub(super) output_blobs: Vec<BlobFileEntry>,
    pub(super) output_tmp_files: Vec<FileEntry>,
    pub(super) output_shard_dirs: Vec<PathBuf>,
    pub(super) output_dirs: Vec<PathBuf>,
    pub(super) fragments: Vec<FileEntry>,
    pub(super) fragment_emitter_dirs: Vec<PathBuf>,
    pub(super) fragments_root_dir: Option<PathBuf>,
    pub(super) llvm_fragments: Vec<FileEntry>,
    pub(super) llvm_fragment_emitter_dirs: Vec<PathBuf>,
    pub(super) llvm_fragments_root_dir: Option<PathBuf>,
    pub(super) llvm_thinlto_cache_files: Vec<FileEntry>,
    pub(super) llvm_thinlto_cache_dirs: Vec<PathBuf>,
    pub(super) budget_state_bytes: u64,
    pub(super) lock_files_bytes: u64,
    pub(super) total_bytes: u64,
}

pub(super) fn system_time_to_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|dur| u64::try_from(dur.as_millis()).ok())
        .unwrap_or(0)
}

pub(super) fn read_budget_state_file(
    root: &Path,
    canonical_root: &Path,
) -> Result<Option<V2BudgetState>, V2StoreError> {
    let path = root.join(BUDGET_STATE_FILE_NAME);
    let expected = canonical_root.join(BUDGET_STATE_FILE_NAME);
    let text = match read_contained_regular_utf8(&path, canonical_root, &expected)
        .map_err(V2StoreError::from_generation_error)?
    {
        ReadFileState::Missing => return Ok(None),
        ReadFileState::Unsafe(detail) => {
            return Err(V2StoreError::UnsafePath { path, detail });
        }
        ReadFileState::Content(text) => text,
    };
    match V2BudgetState::from_canonical_json(&text) {
        Ok(state) => Ok(Some(state)),
        Err(_) => Ok(None),
    }
}

pub(super) fn write_budget_state_file(
    root: &Path,
    canonical_root: &Path,
    tmp_dir: &Path,
    state: &V2BudgetState,
) -> Result<(), V2StoreError> {
    let target_path = root.join(BUDGET_STATE_FILE_NAME);
    let expected_canonical = canonical_root.join(BUDGET_STATE_FILE_NAME);
    if let Ok(meta) = fs::symlink_metadata(&target_path) {
        if meta.file_type().is_symlink() {
            return Err(V2StoreError::UnsafePath {
                path: target_path,
                detail: "refusing symlink at v2 budget state".to_owned(),
            });
        }
        if !meta.file_type().is_file() {
            return Err(V2StoreError::UnsafePath {
                path: target_path,
                detail: "v2 budget state is not a regular file".to_owned(),
            });
        }
        let canonical = fs::canonicalize(&target_path)
            .map_err(|error| V2StoreError::io(&target_path, "canonicalize budget state", &error))?;
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(V2StoreError::UnsafePath {
                path: target_path,
                detail: "v2 budget state escapes canonical store root".to_owned(),
            });
        }
    }

    let json = state.to_canonical_json()?;
    let bytes = json.as_bytes();
    let expected_digest = PayloadDigest::compute(bytes, PayloadEncoding::Text);
    let (tmp_path, mut tmp_file) = create_staging_file(tmp_dir, "budget-v2", "state")
        .map_err(V2StoreError::from_generation_error)?;
    let mut guard = StagingGuard::new(tmp_path.clone());

    tmp_file
        .write_all(bytes)
        .map_err(|error| V2StoreError::io(&tmp_path, "write staging budget state", &error))?;
    tmp_file
        .flush()
        .map_err(|error| V2StoreError::io(&tmp_path, "flush staging budget state", &error))?;
    verify_staged_descriptor(&mut tmp_file, &tmp_path, &expected_digest)
        .map_err(V2StoreError::from_generation_error)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &target_path)
        .map_err(|error| V2StoreError::io(&target_path, "rename staging budget state", &error))?;
    guard.disarm();
    Ok(())
}

pub(super) fn scan_v2_store_entries(
    root: &Path,
    canonical_root: &Path,
) -> Result<V2StoreSnapshot, V2StoreError> {
    let mut total_bytes: u64 = 0;

    let budget_state_path = root.join(BUDGET_STATE_FILE_NAME);
    let budget_state_bytes = inspect_contained_regular_file(
        &budget_state_path,
        canonical_root,
        &canonical_root.join(BUDGET_STATE_FILE_NAME),
    )
    .map_err(V2StoreError::from_maintenance_error)?
    .map_or(0, |meta| meta.len());
    total_bytes = total_bytes.saturating_add(budget_state_bytes);

    let mut lock_files_bytes: u64 = 0;
    for lock_name in [LIFETIME_LOCK_FILE_NAME, COMMIT_LOCK_FILE_NAME] {
        let lock_path = root.join(lock_name);
        if let Some(meta) = inspect_contained_regular_file(
            &lock_path,
            canonical_root,
            &canonical_root.join(lock_name),
        )
        .map_err(V2StoreError::from_maintenance_error)?
        {
            lock_files_bytes = lock_files_bytes.saturating_add(meta.len());
            total_bytes = total_bytes.saturating_add(meta.len());
        }
    }

    let heads = scan_heads_dir(root, canonical_root)?;
    for entry in &heads {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let generations =
        scan_generations_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    for entry in &generations {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    // Deduplicate blob entries by digest so shared blobs are always counted exactly once.
    let raw_blobs =
        scan_blobs_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    let mut seen_blobs = BTreeSet::new();
    let mut blobs = Vec::with_capacity(raw_blobs.len());
    for entry in raw_blobs {
        if seen_blobs.insert(entry.digest.clone()) {
            total_bytes = total_bytes.saturating_add(entry.byte_len);
            blobs.push(entry);
        }
    }

    let tmp_files =
        scan_tmp_dir(root, canonical_root).map_err(V2StoreError::from_maintenance_error)?;
    for entry in &tmp_files {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let stage_dirs = scan_wasm_frag_stage_dirs(root, canonical_root)?;
    for entry in &stage_dirs {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let (output_indexes, output_blobs, output_tmp_files, output_shard_dirs, output_dirs) =
        scan_outputs_subtree(root, canonical_root)?;
    for entry in &output_indexes {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    for entry in &output_blobs {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }
    for entry in &output_tmp_files {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let (fragments, fragment_emitter_dirs, fragments_root_dir) =
        scan_wasm_fragments_subtree(root, canonical_root)?;
    for entry in &fragments {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let (llvm_fragments, llvm_fragment_emitter_dirs, llvm_fragments_root_dir) =
        scan_llvm_fragments_subtree(root, canonical_root)?;
    for entry in &llvm_fragments {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    let (llvm_thinlto_cache_files, llvm_thinlto_cache_dirs) =
        scan_llvm_thinlto_cache_subtree(root, canonical_root)?;
    for entry in &llvm_thinlto_cache_files {
        total_bytes = total_bytes.saturating_add(entry.byte_len);
    }

    Ok(V2StoreSnapshot {
        heads,
        generations,
        blobs,
        tmp_files,
        stage_dirs,
        output_indexes,
        output_blobs,
        output_tmp_files,
        output_shard_dirs,
        output_dirs,
        fragments,
        fragment_emitter_dirs,
        fragments_root_dir,
        llvm_fragments,
        llvm_fragment_emitter_dirs,
        llvm_fragments_root_dir,
        llvm_thinlto_cache_files,
        llvm_thinlto_cache_dirs,
        budget_state_bytes,
        lock_files_bytes,
        total_bytes,
    })
}

pub(super) fn scan_heads_dir(
    root: &Path,
    canonical_root: &Path,
) -> Result<Vec<HeadFileEntry>, V2StoreError> {
    let heads_dir = root.join(HEADS_DIR_NAME);
    let expected_dir = canonical_root.join(HEADS_DIR_NAME);
    if !check_contained_dir(&heads_dir, canonical_root, &expected_dir)
        .map_err(V2StoreError::from_maintenance_error)?
    {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let entries = fs::read_dir(&heads_dir)
        .map_err(|error| V2StoreError::io(&heads_dir, "read v2 heads directory", &error))?;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &heads_dir,
                    "iterate v2 heads directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let Some(stem) = strip_extension(name_str, HEAD_EXTENSION) else {
            continue;
        };
        let Ok(route) = V2HeadRoute::new(stem) else {
            continue;
        };
        let path = heads_dir.join(&file_name);
        if let Some(meta) =
            inspect_contained_regular_file(&path, canonical_root, &expected_dir.join(&file_name))
                .map_err(V2StoreError::from_maintenance_error)?
        {
            result.push(HeadFileEntry {
                route,
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
            });
        }
    }
    result.sort_by(|left, right| left.route.cmp(&right.route));
    Ok(result)
}

fn scan_outputs_subtree(
    root: &Path,
    canonical_root: &Path,
) -> Result<
    (
        Vec<OutputIndexFileEntry>,
        Vec<BlobFileEntry>,
        Vec<FileEntry>,
        Vec<PathBuf>,
        Vec<PathBuf>,
    ),
    V2StoreError,
> {
    let outputs_dir = root.join(OUTPUTS_DIR_NAME);
    let expected_outputs = canonical_root.join(OUTPUTS_DIR_NAME);
    if !check_contained_dir(&outputs_dir, canonical_root, &expected_outputs)
        .map_err(V2StoreError::from_maintenance_error)?
    {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }

    let mut dirs_to_prune = Vec::new();
    let index_dir = outputs_dir.join(OUTPUT_INDEX_DIR_NAME);
    let expected_index = expected_outputs.join(OUTPUT_INDEX_DIR_NAME);
    let has_index = check_contained_dir(&index_dir, canonical_root, &expected_index)
        .map_err(V2StoreError::from_maintenance_error)?;
    if has_index {
        dirs_to_prune.push(index_dir.clone());
    }

    let blobs_dir = outputs_dir.join(BLOBS_DIR_NAME);
    let expected_blobs = expected_outputs.join(BLOBS_DIR_NAME);
    let has_blobs = check_contained_dir(&blobs_dir, canonical_root, &expected_blobs)
        .map_err(V2StoreError::from_maintenance_error)?;
    if has_blobs {
        dirs_to_prune.push(blobs_dir.clone());
    }

    let tmp_dir = outputs_dir.join(TMP_DIR_NAME);
    let expected_tmp = expected_outputs.join(TMP_DIR_NAME);
    let has_tmp = check_contained_dir(&tmp_dir, canonical_root, &expected_tmp)
        .map_err(V2StoreError::from_maintenance_error)?;
    if has_tmp {
        dirs_to_prune.push(tmp_dir.clone());
    }
    dirs_to_prune.push(outputs_dir.clone());

    let mut indexes = Vec::new();
    if has_index {
        let entries = fs::read_dir(&index_dir)
            .map_err(|error| V2StoreError::io(&index_dir, "read outputs index", &error))?;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(V2StoreError::io(
                        &index_dir,
                        "iterate outputs index",
                        &error,
                    ));
                }
            };
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if strip_extension(name_str, OUTPUT_INDEX_EXTENSION).is_none() {
                continue;
            }
            let path = index_dir.join(&file_name);
            let expected_path = expected_index.join(&file_name);
            let Some(meta) = inspect_contained_regular_file(&path, canonical_root, &expected_path)
                .map_err(V2StoreError::from_maintenance_error)?
            else {
                continue;
            };
            let referenced_digests =
                collect_output_index_references(&path, &blobs_dir, canonical_root, &expected_blobs);
            indexes.push(OutputIndexFileEntry {
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
                referenced_digests,
            });
        }
    }

    let mut seen_blobs = BTreeSet::new();
    let mut output_blobs = Vec::new();
    let mut shard_dirs = Vec::new();
    if has_blobs {
        let raw_blobs = scan_blobs_dir(&outputs_dir, &expected_outputs)
            .map_err(V2StoreError::from_maintenance_error)?;
        for entry in raw_blobs {
            if seen_blobs.insert(entry.digest.clone()) {
                output_blobs.push(entry);
            }
        }
        let shards = fs::read_dir(&blobs_dir)
            .map_err(|error| V2StoreError::io(&blobs_dir, "read outputs blobs", &error))?;
        for shard_res in shards {
            let Ok(shard_entry) = shard_res else {
                continue;
            };
            let shard_name = shard_entry.file_name();
            let Some(shard_str) = shard_name.to_str() else {
                continue;
            };
            if !is_valid_shard_name(shard_str) {
                continue;
            }
            let shard_path = blobs_dir.join(&shard_name);
            if matches!(
                check_contained_dir(
                    &shard_path,
                    canonical_root,
                    &expected_blobs.join(&shard_name)
                ),
                Ok(true)
            ) {
                shard_dirs.push(shard_path);
            }
        }
    }

    let output_tmp_files = if has_tmp {
        scan_tmp_dir(&outputs_dir, &expected_outputs)
            .map_err(V2StoreError::from_maintenance_error)?
    } else {
        Vec::new()
    };

    Ok((
        indexes,
        output_blobs,
        output_tmp_files,
        shard_dirs,
        dirs_to_prune,
    ))
}

fn collect_output_index_references(
    index_path: &Path,
    blobs_dir: &Path,
    canonical_root: &Path,
    expected_blobs_dir: &Path,
) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    let Ok(raw) = fs::read(index_path) else {
        return refs;
    };
    let Ok(index_val) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return refs;
    };
    let Some(record_sha) = index_val
        .get("record_blob_digest")
        .and_then(|d| d.get("sha256"))
        .and_then(serde_json::Value::as_str)
    else {
        return refs;
    };
    if !is_sha256_hex_name(record_sha) {
        return refs;
    }
    refs.insert(record_sha.to_owned());

    let shard = &record_sha[..2];
    let file_name = format!("{record_sha}.{BLOB_EXTENSION}");
    let record_blob_path = blobs_dir.join(shard).join(&file_name);
    let expected_record_blob = expected_blobs_dir.join(shard).join(&file_name);
    let Ok(Some(_meta)) =
        inspect_contained_regular_file(&record_blob_path, canonical_root, &expected_record_blob)
    else {
        return refs;
    };
    let Ok(mut record_file) = fs::File::open(&record_blob_path) else {
        return refs;
    };
    let Ok(record_meta) = record_file.metadata() else {
        return refs;
    };
    let Ok((_header, record_raw)) = decode_v2_to_vec(
        &mut record_file,
        record_meta.len(),
        BlobEnvelopeLimits::default(),
        None,
    ) else {
        return refs;
    };
    let Ok(record_val) = serde_json::from_slice::<serde_json::Value>(&record_raw) else {
        return refs;
    };
    if let Some(files) = record_val
        .get("files")
        .and_then(serde_json::Value::as_array)
    {
        for file_entry in files {
            if let Some(sha) = file_entry
                .get("digest")
                .and_then(|d| d.get("sha256"))
                .and_then(serde_json::Value::as_str)
                && is_sha256_hex_name(sha)
            {
                refs.insert(sha.to_owned());
            }
        }
    }
    if let Some(bundle_sha) = record_val
        .get("bundle_stdout")
        .and_then(|d| d.get("sha256"))
        .and_then(serde_json::Value::as_str)
        && is_sha256_hex_name(bundle_sha)
    {
        refs.insert(bundle_sha.to_owned());
    }
    if let Some(replay_sha) = record_val
        .get("diagnostic_replay_stderr")
        .and_then(|d| d.get("sha256"))
        .and_then(serde_json::Value::as_str)
        && is_sha256_hex_name(replay_sha)
    {
        refs.insert(replay_sha.to_owned());
    }
    refs
}

fn scan_wasm_fragments_subtree(
    root: &Path,
    canonical_root: &Path,
) -> Result<(Vec<FileEntry>, Vec<PathBuf>, Option<PathBuf>), V2StoreError> {
    scan_emitter_fragments_subtree(
        root,
        canonical_root,
        WASM_FRAGMENTS_DIR_NAME,
        is_wasm_fragment_file_name,
    )
}

fn scan_llvm_fragments_subtree(
    root: &Path,
    canonical_root: &Path,
) -> Result<(Vec<FileEntry>, Vec<PathBuf>, Option<PathBuf>), V2StoreError> {
    scan_emitter_fragments_subtree(
        root,
        canonical_root,
        LLVM_FRAGMENTS_DIR_NAME,
        is_llvm_fragment_file_name,
    )
}

fn scan_emitter_fragments_subtree(
    root: &Path,
    canonical_root: &Path,
    dir_name: &str,
    accept_file: fn(&str) -> bool,
) -> Result<(Vec<FileEntry>, Vec<PathBuf>, Option<PathBuf>), V2StoreError> {
    let frags_dir = root.join(dir_name);
    let expected_frags = canonical_root.join(dir_name);
    if !check_contained_dir(&frags_dir, canonical_root, &expected_frags)
        .map_err(V2StoreError::from_maintenance_error)?
    {
        return Ok((Vec::new(), Vec::new(), None));
    }

    let mut files = Vec::new();
    let mut emitter_dirs = Vec::new();
    let entries = fs::read_dir(&frags_dir)
        .map_err(|error| V2StoreError::io(&frags_dir, "read fragments", &error))?;
    for emitter_res in entries {
        let emitter_entry = match emitter_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(&frags_dir, "iterate fragments", &error));
            }
        };
        let emitter_name = emitter_entry.file_name();
        let Some(emitter_str) = emitter_name.to_str() else {
            continue;
        };
        if !is_sha256_hex_name(emitter_str) {
            continue;
        }
        let emitter_dir = frags_dir.join(&emitter_name);
        let expected_emitter = expected_frags.join(&emitter_name);
        if !check_contained_dir(&emitter_dir, canonical_root, &expected_emitter)
            .map_err(V2StoreError::from_maintenance_error)?
        {
            continue;
        }
        emitter_dirs.push(emitter_dir.clone());
        let frag_entries = fs::read_dir(&emitter_dir).map_err(|error| {
            V2StoreError::io(&emitter_dir, "read fragments emitter dir", &error)
        })?;
        for frag_res in frag_entries {
            let frag_entry = match frag_res {
                Ok(entry) => entry,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => {
                    return Err(V2StoreError::io(
                        &emitter_dir,
                        "iterate fragments emitter dir",
                        &error,
                    ));
                }
            };
            let file_name = frag_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if !accept_file(name_str) {
                continue;
            }
            let path = emitter_dir.join(&file_name);
            let expected_path = expected_emitter.join(&file_name);
            if let Some(meta) =
                inspect_contained_regular_file(&path, canonical_root, &expected_path)
                    .map_err(V2StoreError::from_maintenance_error)?
            {
                files.push(FileEntry {
                    path,
                    byte_len: meta.len(),
                    modified: meta.modified().unwrap_or(UNIX_EPOCH),
                });
            }
        }
    }
    Ok((files, emitter_dirs, Some(frags_dir)))
}

fn scan_llvm_thinlto_cache_subtree(
    root: &Path,
    canonical_root: &Path,
) -> Result<(Vec<FileEntry>, Vec<PathBuf>), V2StoreError> {
    let cache_dir = root.join(LLVM_THINLTO_CACHE_DIR_NAME);
    let expected_cache = canonical_root.join(LLVM_THINLTO_CACHE_DIR_NAME);
    if !check_contained_dir(&cache_dir, canonical_root, &expected_cache)
        .map_err(V2StoreError::from_maintenance_error)?
    {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    collect_contained_tree(
        &cache_dir,
        canonical_root,
        &expected_cache,
        &mut files,
        &mut dirs,
    )?;
    Ok((files, dirs))
}

fn collect_contained_tree(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
    files: &mut Vec<FileEntry>,
    dirs: &mut Vec<PathBuf>,
) -> Result<(), V2StoreError> {
    dirs.push(dir.to_path_buf());
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(V2StoreError::io(dir, "read llvm-thinlto-cache", &error));
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(dir, "iterate llvm-thinlto-cache", &error));
            }
        };
        let file_name = entry.file_name();
        let path = dir.join(&file_name);
        let expected_path = expected_dir.join(&file_name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &path,
                    "lstat llvm-thinlto-cache entry",
                    &error,
                ));
            }
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let canonical = match fs::canonicalize(&path) {
            Ok(canonical) => canonical,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &path,
                    "canonicalize llvm-thinlto-cache entry",
                    &error,
                ));
            }
        };
        if canonical != expected_path || !canonical.starts_with(canonical_root) {
            continue;
        }
        if meta.file_type().is_file() {
            files.push(FileEntry {
                path,
                byte_len: meta.len(),
                modified: meta.modified().unwrap_or(UNIX_EPOCH),
            });
        } else if meta.file_type().is_dir() {
            collect_contained_tree(&path, canonical_root, &expected_path, files, dirs)?;
        }
    }
    Ok(())
}

pub(super) fn remove_dir_if_empty(dir: &Path) {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return;
    }
    drop(fs::remove_dir(dir));
}

pub(super) fn remove_file_checked(path: &Path) -> Result<bool, V2StoreError> {
    remove_regular_file_if_present(path).map_err(V2StoreError::from_maintenance_error)
}

fn scan_wasm_frag_stage_dirs(
    root: &Path,
    canonical_root: &Path,
) -> Result<Vec<StageDirEntry>, V2StoreError> {
    let tmp_dir = root.join(TMP_DIR_NAME);
    let expected_tmp = canonical_root.join(TMP_DIR_NAME);
    if !check_contained_dir(&tmp_dir, canonical_root, &expected_tmp)
        .map_err(V2StoreError::from_maintenance_error)?
    {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let entries = fs::read_dir(&tmp_dir)
        .map_err(|error| V2StoreError::io(&tmp_dir, "read v2 tmp directory", &error))?;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &tmp_dir,
                    "iterate v2 tmp directory",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !name_str.starts_with(WASM_FRAG_STAGE_DIR_PREFIX)
            && !name_str.starts_with(LLVM_FRAG_STAGE_DIR_PREFIX)
        {
            continue;
        }
        let path = tmp_dir.join(&file_name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            continue;
        }
        let expected_path = expected_tmp.join(&file_name);
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if canonical != expected_path || !canonical.starts_with(canonical_root) {
            continue;
        }
        let byte_len = measure_stage_dir_bytes(&path, canonical_root, &expected_path);
        result.push(StageDirEntry { path, byte_len });
    }
    result.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(result)
}

fn measure_stage_dir_bytes(dir: &Path, canonical_root: &Path, expected_dir: &Path) -> u64 {
    let mut total: u64 = 0;
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let path = dir.join(&file_name);
        let expected_path = expected_dir.join(&file_name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_file() {
            let Ok(canonical) = fs::canonicalize(&path) else {
                continue;
            };
            if canonical == expected_path && canonical.starts_with(canonical_root) {
                total = total.saturating_add(meta.len());
            }
        } else if meta.file_type().is_dir() {
            let Ok(canonical) = fs::canonicalize(&path) else {
                continue;
            };
            if canonical == expected_path && canonical.starts_with(canonical_root) {
                total = total.saturating_add(measure_stage_dir_bytes(
                    &path,
                    canonical_root,
                    &expected_path,
                ));
            }
        }
    }
    total
}

/// Safely remove an orphaned `tmp/wasm-frag-stage-*` directory without following or unlinking
/// symlinks. Returns `(removed_entries, removed_bytes)` where `removed_entries` includes the
/// removed stage directory itself when empty.
pub(super) fn remove_stage_dir_safe(
    stage_dir: &Path,
    canonical_root: &Path,
) -> Result<(usize, u64), V2StoreError> {
    let Ok(meta) = fs::symlink_metadata(stage_dir) else {
        return Ok((0, 0));
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Ok((0, 0));
    }
    let Some(name) = stage_dir.file_name() else {
        return Ok((0, 0));
    };
    let expected_stage = canonical_root.join(TMP_DIR_NAME).join(name);
    let canonical = match fs::canonicalize(stage_dir) {
        Ok(path) => path,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok((0, 0)),
        Err(error) => {
            return Err(V2StoreError::io(
                stage_dir,
                "canonicalize wasm fragment stage dir",
                &error,
            ));
        }
    };
    if canonical != expected_stage || !canonical.starts_with(canonical_root) {
        return Err(V2StoreError::UnsafePath {
            path: stage_dir.to_path_buf(),
            detail: "wasm fragment stage dir escapes canonical store root".to_owned(),
        });
    }
    let (mut files_removed, bytes_removed) =
        remove_stage_dir_contents(stage_dir, canonical_root, &expected_stage)?;
    remove_dir_if_empty(stage_dir);
    if !stage_dir.exists() && files_removed == 0 {
        files_removed = 1;
    }
    Ok((files_removed, bytes_removed))
}

fn remove_stage_dir_contents(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
) -> Result<(usize, u64), V2StoreError> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok((0, 0)),
        Err(error) => {
            return Err(V2StoreError::io(
                dir,
                "read wasm fragment stage dir",
                &error,
            ));
        }
    };
    let mut removed_count = 0usize;
    let mut removed_bytes = 0u64;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    dir,
                    "iterate wasm fragment stage dir",
                    &error,
                ));
            }
        };
        let file_name = entry.file_name();
        let path = dir.join(&file_name);
        let expected_path = expected_dir.join(&file_name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if canonical != expected_path || !canonical.starts_with(canonical_root) {
            continue;
        }
        if meta.file_type().is_file() {
            let len = meta.len();
            if remove_file_checked(&path)? {
                removed_count = removed_count.saturating_add(1);
                removed_bytes = removed_bytes.saturating_add(len);
            }
        } else if meta.file_type().is_dir() {
            let (sub_count, sub_bytes) =
                remove_stage_dir_contents(&path, canonical_root, &expected_path)?;
            removed_count = removed_count.saturating_add(sub_count);
            removed_bytes = removed_bytes.saturating_add(sub_bytes);
            remove_dir_if_empty(&path);
        }
    }
    Ok((removed_count, removed_bytes))
}

pub(super) fn head_route_sort_key(
    entry: &HeadFileEntry,
    budget_state: &V2BudgetState,
) -> (u64, SystemTime, String) {
    let last_used = budget_state
        .route_last_used_ms(&entry.route)
        .unwrap_or_else(|| system_time_to_ms(entry.modified));
    (last_used, entry.modified, entry.route.as_str().to_owned())
}

pub(super) fn collect_head_manifest_map(
    store: &V2Store,
    heads: &[HeadFileEntry],
) -> BTreeMap<V2HeadRoute, (HeadPointerV2, BTreeSet<String>)> {
    let mut map = BTreeMap::new();
    for entry in heads {
        let Ok(Some(head)) = store.read_head_for(&entry.route) else {
            continue;
        };
        let mut blob_digests = BTreeSet::new();
        if let Ok(Some(manifest)) = store.load_manifest(&head.generation_id) {
            for record in &manifest.artifacts {
                blob_digests.insert(record.payload_digest.sha256.as_str().to_owned());
            }
        }
        map.insert(entry.route.clone(), (head, blob_digests));
    }
    map
}

fn is_sha256_hex_name(name: &str) -> bool {
    name.len() == SHA256_HEX_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_wasm_fragment_file_name(name: &str) -> bool {
    strip_extension(name, WASM_FRAGMENT_EXTENSION).is_some()
        || name.contains(WASM_FRAGMENT_TMP_MARKER)
}

fn is_llvm_fragment_file_name(name: &str) -> bool {
    strip_extension(name, LLVM_FRAGMENT_EXTENSION).is_some()
        || name.contains(LLVM_FRAGMENT_TMP_MARKER)
}

/// Measure regular non-symlink files inside `root` that are not accounted for in `snapshot`
/// (excluding the stable lockfiles `lifetime.lock` and `commit.lock`). Never follows symlinks.
pub(super) fn scan_other_regular_files(
    root: &Path,
    canonical_root: &Path,
    snapshot: &V2StoreSnapshot,
) -> Result<(u64, usize), V2StoreError> {
    let mut total_regular_bytes = 0u64;
    let mut total_regular_count = 0usize;
    walk_regular_files(
        root,
        canonical_root,
        canonical_root,
        &mut total_regular_bytes,
        &mut total_regular_count,
    )?;

    let mut accounted_count = snapshot.heads.len()
        + snapshot.generations.len()
        + snapshot.blobs.len()
        + snapshot.tmp_files.len()
        + snapshot.output_indexes.len()
        + snapshot.output_blobs.len()
        + snapshot.output_tmp_files.len()
        + snapshot.fragments.len()
        + snapshot.llvm_fragments.len()
        + snapshot.llvm_thinlto_cache_files.len();
    for stage in &snapshot.stage_dirs {
        let mut stage_bytes = 0u64;
        let mut stage_count = 0usize;
        if let Ok(canonical_stage) = fs::canonicalize(&stage.path)
            && canonical_stage.starts_with(canonical_root)
        {
            drop(walk_regular_files(
                &stage.path,
                canonical_root,
                &canonical_stage,
                &mut stage_bytes,
                &mut stage_count,
            ));
        }
        accounted_count = accounted_count.saturating_add(stage_count);
    }
    if fs::symlink_metadata(root.join(BUDGET_STATE_FILE_NAME))
        .is_ok_and(|meta| !meta.file_type().is_symlink() && meta.file_type().is_file())
    {
        accounted_count = accounted_count.saturating_add(1);
    }
    for lock_name in [LIFETIME_LOCK_FILE_NAME, COMMIT_LOCK_FILE_NAME] {
        let lock_path = root.join(lock_name);
        if fs::symlink_metadata(&lock_path)
            .is_ok_and(|meta| !meta.file_type().is_symlink() && meta.file_type().is_file())
        {
            accounted_count = accounted_count.saturating_add(1);
        }
    }

    let other_bytes = total_regular_bytes.saturating_sub(snapshot.total_bytes);
    let other_count = total_regular_count.saturating_sub(accounted_count);
    Ok((other_bytes, other_count))
}

fn walk_regular_files(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
    bytes: &mut u64,
    count: &mut usize,
) -> Result<(), V2StoreError> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(V2StoreError::io(dir, "read v2 cache directory", &error)),
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(V2StoreError::io(dir, "iterate v2 cache directory", &error)),
        };
        let file_name = entry.file_name();
        let path = dir.join(&file_name);
        let expected_path = expected_dir.join(&file_name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(V2StoreError::io(&path, "lstat v2 cache entry", &error)),
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let canonical = match fs::canonicalize(&path) {
            Ok(canonical) => canonical,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &path,
                    "canonicalize v2 cache entry",
                    &error,
                ));
            }
        };
        if canonical != expected_path || !canonical.starts_with(canonical_root) {
            continue;
        }
        if meta.file_type().is_file() {
            *bytes = bytes.saturating_add(meta.len());
            *count = count.saturating_add(1);
        } else if meta.file_type().is_dir() {
            walk_regular_files(&path, canonical_root, &expected_path, bytes, count)?;
        }
    }
    Ok(())
}

/// Recursively remove all remaining disposable non-symlink regular files and empty non-symlink
/// subdirectories under `root`, preserving root-level `lifetime.lock` and `commit.lock` and
/// never following or unlinking symlinks.
pub(super) fn sweep_unexpected_entries(
    root: &Path,
    canonical_root: &Path,
) -> Result<(usize, u64), V2StoreError> {
    sweep_dir_recursive(root, canonical_root, canonical_root, true)
}

fn sweep_dir_recursive(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
    is_store_root: bool,
) -> Result<(usize, u64), V2StoreError> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok((0, 0)),
        Err(error) => return Err(V2StoreError::io(dir, "read v2 cache directory", &error)),
    };
    let mut removed_count = 0usize;
    let mut removed_bytes = 0u64;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(V2StoreError::io(dir, "iterate v2 cache directory", &error)),
        };
        let file_name = entry.file_name();
        if is_store_root
            && (file_name == LIFETIME_LOCK_FILE_NAME || file_name == COMMIT_LOCK_FILE_NAME)
        {
            continue;
        }
        let path = dir.join(&file_name);
        let expected_path = expected_dir.join(&file_name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(V2StoreError::io(&path, "lstat v2 cache entry", &error)),
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let canonical = match fs::canonicalize(&path) {
            Ok(canonical) => canonical,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(V2StoreError::io(
                    &path,
                    "canonicalize v2 cache entry",
                    &error,
                ));
            }
        };
        if canonical != expected_path || !canonical.starts_with(canonical_root) {
            continue;
        }
        if meta.file_type().is_file() {
            let len = meta.len();
            if remove_file_checked(&path)? {
                removed_count = removed_count.saturating_add(1);
                removed_bytes = removed_bytes.saturating_add(len);
            }
        } else if meta.file_type().is_dir() {
            let (sub_count, sub_bytes) =
                sweep_dir_recursive(&path, canonical_root, &expected_path, false)?;
            removed_count = removed_count.saturating_add(sub_count);
            removed_bytes = removed_bytes.saturating_add(sub_bytes);
            remove_dir_if_empty(&path);
        }
    }
    Ok((removed_count, removed_bytes))
}
