//! Parent-owned private staging, validation, and atomic publication for LLVM CGU bitcode
//! fragments (`#2446`).
//!
//! Child `faber-emit-llvm` processes never write directly into shared
//! `target/faber/ir/v2/llvm-fragments/<emitter_sha256>/`. Instead, the parent:
//!
//! 1. Acquires a shared [`LifetimeSharedLease`] on `<v2_root>/lifetime.lock`.
//! 2. Creates a private per-invocation staging directory under
//!    `<v2_root>/tmp/llvm-frag-stage-<pid>-<seq>/` guarded by an RAII cleanup guard.
//! 3. Passes the child `FABER_LLVM_FRAGMENT_CACHE_DIR` (read-only lookup dir),
//!    `FABER_LLVM_FRAGMENT_STAGE_DIR` (private staging dir),
//!    `FABER_LLVM_FRAGMENT_MAX_STAGE_BYTES` (bounded staging cap), and
//!    `FABER_LLVM_PRODUCER_ID` (the parent-computed emitter SHA-256).
//! 4. After clean child exit, re-verifies the emitter binary SHA-256, validates every staged
//!    `.bc` file in Rust (regular non-symlink file, contained path, exact lowercase 64-hex
//!    filename, bounded size, non-empty, and raw or wrapped LLVM bitcode magic), removes the
//!    private staging directory while still holding the shared lease, releases the shared lease
//!    before calling [`V2Store::reserve_budget`], and publishes valid fragments atomically into
//!    `llvm-fragments/<emitter_sha256>/` under a fresh shared [`LifetimeSharedLease`].
//!
//! If the parent is killed mid-emission, the OS immediately releases `lifetime.lock`, the live
//! child only holds a path to its private staging dir (never shared `llvm-fragments/`), and
//! subsequent GC or `clean` runs safely reap any orphaned `tmp/llvm-frag-stage-*` directories.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use radix::program::ir_cache::{
    LLVM_FRAG_STAGE_DIR_PREFIX, LLVM_FRAGMENTS_DIR_NAME, LifetimeSharedLease, StorageBudget,
    TMP_DIR_NAME, V2HeadRoute, V2Store, V2StoreError,
};

/// Environment variable naming the child's read-only LLVM CGU fragment lookup directory.
pub(super) const LLVM_FRAGMENT_CACHE_DIR_ENV: &str = "FABER_LLVM_FRAGMENT_CACHE_DIR";

/// Environment variable naming the child's private per-invocation LLVM fragment staging dir.
pub(super) const LLVM_FRAGMENT_STAGE_DIR_ENV: &str = "FABER_LLVM_FRAGMENT_STAGE_DIR";

/// Environment variable capping total staged bytes written by the child in one invocation.
pub(super) const LLVM_FRAGMENT_MAX_STAGE_BYTES_ENV: &str = "FABER_LLVM_FRAGMENT_MAX_STAGE_BYTES";

/// Environment variable carrying the parent-computed emitter SHA-256 producer identity.
pub(super) const LLVM_PRODUCER_ID_ENV: &str = "FABER_LLVM_PRODUCER_ID";

/// Hard upper bound on per-invocation LLVM CGU fragment staging bytes (64 MiB).
pub(super) const MAX_LLVM_FRAG_STAGE_BYTES: u64 = 64 * 1024 * 1024;

/// Raw LLVM bitcode stream magic (`"BC\xC0\xDE"`).
pub(super) const LLVM_BITCODE_RAW_MAGIC: [u8; 4] = [b'B', b'C', 0xC0, 0xDE];

/// Little-endian LLVM bitcode wrapper magic (`0x0B17C0DE`).
pub(super) const LLVM_BITCODE_WRAPPER_MAGIC: [u8; 4] = [0xDE, 0xC0, 0x17, 0x0B];

const LLVM_FRAGMENT_EXTENSION: &str = "bc";
const SHA256_HEX_LEN: usize = 64;
const HASH_READ_BUFFER_LEN: usize = 64 * 1024;
const MAX_STAGE_DIR_ATTEMPTS: usize = 1024;
const MAX_PUBLISH_TMP_ATTEMPTS: usize = 1024;

static STAGE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
static PUBLISH_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Summary of validating and publishing staged LLVM CGU bitcode fragments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct LlvmFragmentPublishReport {
    /// Number of valid staged fragments newly published or replacing a corrupt destination.
    pub(super) published: usize,
    /// Number of valid staged fragments skipped because a valid destination already existed.
    pub(super) skipped_existing: usize,
    /// Number of staged or destination entries rejected fail-closed.
    pub(super) rejected: usize,
    /// Whether publication was skipped fail-open because the unified v2 budget refused admission.
    pub(super) budget_skipped: bool,
    /// Whether staging exceeded `max_stage_bytes` and was rejected fail-closed.
    pub(super) oversize_skipped: bool,
    /// Whether the emitter binary SHA-256 changed during child execution.
    pub(super) emitter_mismatch: bool,
}

/// Validated in-memory LLVM CGU bitcode fragment ready for atomic publication.
#[derive(Debug, Clone)]
struct ValidatedFragment {
    cache_key: String,
    bytes: Vec<u8>,
}

/// RAII guard cleaning up a private `tmp/llvm-frag-stage-*` directory on drop without following
/// or unlinking symlinks.
#[derive(Debug)]
struct StageDirGuard {
    path: Option<PathBuf>,
    canonical_root: PathBuf,
}

impl StageDirGuard {
    fn new(path: PathBuf, canonical_root: PathBuf) -> Self {
        Self {
            path: Some(path),
            canonical_root,
        }
    }

    fn take_path(&mut self) -> Option<PathBuf> {
        self.path.take()
    }
}

impl Drop for StageDirGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            remove_stage_dir_best_effort(&path, &self.canonical_root);
        }
    }
}

/// RAII guard removing a temporary publication file under `tmp/` if not disarmed or linked.
struct PublishTmpGuard {
    path: Option<PathBuf>,
}

impl PublishTmpGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for PublishTmpGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let Ok(meta) = fs::symlink_metadata(&path) else {
                return;
            };
            if !meta.file_type().is_symlink() && meta.file_type().is_file() {
                drop(fs::remove_file(&path));
            }
        }
    }
}

/// Parent-owned session protecting shared `llvm-fragments/` reads and private staging writes for
/// one child `faber-emit-llvm` invocation.
///
/// Field drop order matters: `stage_guard` is declared **before** `lifetime_lease` so the private
/// staging directory is always removed while the shared `lifetime.lock` lease is still held.
#[derive(Debug)]
pub(super) struct LlvmFragmentSession {
    store: V2Store,
    emitter_sha256: String,
    read_dir: PathBuf,
    stage_dir: PathBuf,
    budget: StorageBudget,
    protected_route: V2HeadRoute,
    max_stage_bytes: u64,
    stage_guard: StageDirGuard,
    lifetime_lease: Option<LifetimeSharedLease>,
}

impl LlvmFragmentSession {
    /// Open a parent-owned LLVM fragment session for one child emitter invocation.
    ///
    /// Returns `None` fail-open if `emitter_sha256` is invalid, the v2 store cannot be locked, or
    /// the private staging directory cannot be safely created.
    pub(super) fn open(
        cache_root: &Path,
        emitter_sha256: &str,
        budget: StorageBudget,
        protected_route: V2HeadRoute,
    ) -> Option<Self> {
        if !is_sha256_hex(emitter_sha256) {
            return None;
        }
        let store = V2Store::new(cache_root);
        let lifetime_lease = store.acquire_lifetime_shared_for_write().ok()?;
        let canonical_root = lifetime_lease.canonical_root().to_path_buf();
        let tmp_dir = ensure_contained_dir(
            &cache_root.join(TMP_DIR_NAME),
            &canonical_root,
            &canonical_root.join(TMP_DIR_NAME),
        )
        .ok()?;
        let stage_dir = create_unique_stage_dir(&tmp_dir, &canonical_root).ok()?;
        let read_dir = store.llvm_fragments_dir().join(emitter_sha256);
        let max_stage_bytes = effective_max_stage_bytes(budget);
        let stage_guard = StageDirGuard::new(stage_dir.clone(), canonical_root);

        Some(Self {
            store,
            emitter_sha256: emitter_sha256.to_owned(),
            read_dir,
            stage_dir,
            budget,
            protected_route,
            max_stage_bytes,
            stage_guard,
            lifetime_lease: Some(lifetime_lease),
        })
    }

    /// Return the verified emitter binary SHA-256 digest used for `FABER_LLVM_PRODUCER_ID`.
    pub(super) fn emitter_sha256(&self) -> &str {
        &self.emitter_sha256
    }

    /// Return the read-only shared fragment lookup directory path to pass to the child.
    pub(super) fn read_dir(&self) -> &Path {
        &self.read_dir
    }

    /// Return the private per-invocation staging directory path to pass to the child.
    pub(super) fn stage_dir(&self) -> &Path {
        &self.stage_dir
    }

    /// Return the managed ThinLTO linker cache directory path under the v2 store root.
    pub(super) fn thinlto_cache_dir(&self) -> PathBuf {
        self.store.llvm_thinlto_cache_dir()
    }

    /// Return the bounded staging byte cap for this invocation.
    pub(super) const fn max_stage_bytes(&self) -> u64 {
        self.max_stage_bytes
    }

    /// Re-verify emitter identity, validate staged `.bc` fragments, clean up the private staging
    /// directory while holding the shared lease, release the read lease, and atomically publish
    /// valid fragments into `llvm-fragments/<emitter_sha256>/` under [`V2Store::reserve_budget`]
    /// and a fresh shared [`LifetimeSharedLease`].
    pub(super) fn finish_and_publish(
        mut self,
        current_emitter_sha256: Option<&str>,
    ) -> LlvmFragmentPublishReport {
        let Some(stage_dir) = self.stage_guard.take_path() else {
            return LlvmFragmentPublishReport::default();
        };
        let canonical_root = self
            .lifetime_lease
            .as_ref()
            .map(|lease| lease.canonical_root().to_path_buf());
        let Some(canonical_root) = canonical_root else {
            return LlvmFragmentPublishReport::default();
        };

        if current_emitter_sha256 != Some(self.emitter_sha256.as_str()) {
            remove_stage_dir_best_effort(&stage_dir, &canonical_root);
            drop(self.lifetime_lease.take());
            return LlvmFragmentPublishReport {
                emitter_mismatch: true,
                ..LlvmFragmentPublishReport::default()
            };
        }

        let (valid_fragments, mut report) = collect_and_validate_staged_fragments(
            &stage_dir,
            &canonical_root,
            self.max_stage_bytes,
        );
        // Clean up private staging directory while still holding the shared lifetime lease.
        remove_stage_dir_best_effort(&stage_dir, &canonical_root);
        // Release the child-lifetime shared lease before reserve_budget so GC can run if needed.
        drop(self.lifetime_lease.take());

        if valid_fragments.is_empty() || report.oversize_skipped {
            return report;
        }

        let pub_report = publish_validated_fragments(
            &self.store,
            &self.emitter_sha256,
            &valid_fragments,
            self.budget,
            std::slice::from_ref(&self.protected_route),
        );
        report.published = pub_report.published;
        report.skipped_existing = pub_report.skipped_existing;
        report.budget_skipped = pub_report.budget_skipped;
        report.rejected = report.rejected.saturating_add(pub_report.rejected);
        report
    }
}

/// Compute the effective per-invocation staging cap bounded by both `budget.max_bytes` and
/// [`MAX_LLVM_FRAG_STAGE_BYTES`].
#[must_use]
pub(super) fn effective_max_stage_bytes(budget: StorageBudget) -> u64 {
    budget.max_bytes.min(MAX_LLVM_FRAG_STAGE_BYTES)
}

/// Stream `path` and compute its lowercase 64-hex SHA-256 digest.
///
/// Follows executable symlinks intentionally so replacing a symlink target changes the producer
/// identity and invalidates cached CGU fragments.
pub(super) fn compute_file_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|err| format!("cannot open `{}` for hashing: {err}", path.display()))?;
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; HASH_READ_BUFFER_LEN];
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|err| format!("cannot read `{}` for hashing: {err}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let hex = hasher.finalize_hex();
    if !is_sha256_hex(&hex) {
        return Err(format!(
            "invalid SHA-256 digest computed for `{}`",
            path.display()
        ));
    }
    Ok(hex)
}

/// Validate and publish staged `.bc` files from `stage_dir` into
/// `<store>/llvm-fragments/<emitter_sha256>/` under unified budget admission and shared lifetime
/// locking.
#[cfg(test)]
pub(super) fn publish_staged_llvm_fragments(
    store: &V2Store,
    emitter_sha256: &str,
    stage_dir: &Path,
    canonical_stage_root: &Path,
    budget: StorageBudget,
    protected_routes: &[V2HeadRoute],
    max_stage_bytes: u64,
) -> LlvmFragmentPublishReport {
    if !is_sha256_hex(emitter_sha256) {
        return LlvmFragmentPublishReport::default();
    }
    let (valid_fragments, mut report) =
        collect_and_validate_staged_fragments(stage_dir, canonical_stage_root, max_stage_bytes);
    if valid_fragments.is_empty() || report.oversize_skipped {
        return report;
    }
    let pub_report = publish_validated_fragments(
        store,
        emitter_sha256,
        &valid_fragments,
        budget,
        protected_routes,
    );
    report.published = pub_report.published;
    report.skipped_existing = pub_report.skipped_existing;
    report.budget_skipped = pub_report.budget_skipped;
    report.rejected = report.rejected.saturating_add(pub_report.rejected);
    report
}

/// Return `true` when `bytes` begins with raw LLVM bitcode magic (`BC\xC0\xDE`) or little-endian
/// bitcode wrapper magic (`0x0B17C0DE`).
#[must_use]
pub(super) fn has_llvm_bitcode_magic(bytes: &[u8]) -> bool {
    let Some(prefix) = bytes.get(..4) else {
        return false;
    };
    prefix == LLVM_BITCODE_RAW_MAGIC || prefix == LLVM_BITCODE_WRAPPER_MAGIC
}

/// Strictly validate one staged `.bc` buffer: valid lowercase 64-hex `expected_key`, non-empty,
/// and raw or wrapped LLVM bitcode magic.
pub(super) fn validate_llvm_bc_bytes(raw: &[u8], expected_key: &str) -> Result<(), String> {
    if !is_sha256_hex(expected_key) {
        return Err("expected CGU cache key is not 64-char lowercase hex".to_owned());
    }
    if raw.is_empty() {
        return Err("LLVM bitcode fragment is empty".to_owned());
    }
    if !has_llvm_bitcode_magic(raw) {
        return Err("missing LLVM bitcode magic (expected BC\\xC0\\xDE or 0x0B17C0DE)".to_owned());
    }
    Ok(())
}

fn collect_and_validate_staged_fragments(
    stage_dir: &Path,
    canonical_root: &Path,
    max_stage_bytes: u64,
) -> (Vec<ValidatedFragment>, LlvmFragmentPublishReport) {
    let mut report = LlvmFragmentPublishReport::default();
    let Ok(meta) = fs::symlink_metadata(stage_dir) else {
        return (Vec::new(), report);
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        report.rejected = report.rejected.saturating_add(1);
        return (Vec::new(), report);
    }
    let Ok(canonical_stage) = fs::canonicalize(stage_dir) else {
        report.rejected = report.rejected.saturating_add(1);
        return (Vec::new(), report);
    };
    if !canonical_stage.starts_with(canonical_root) {
        report.rejected = report.rejected.saturating_add(1);
        return (Vec::new(), report);
    }

    let Ok(entries) = fs::read_dir(stage_dir) else {
        return (Vec::new(), report);
    };

    let mut valid = Vec::new();
    let mut total_bytes: u64 = 0;

    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        };
        let Some(stem) = name_str.strip_suffix(&format!(".{LLVM_FRAGMENT_EXTENSION}")) else {
            // Ignore leftover .tmp-* partial writes from a child, never publish them.
            continue;
        };
        let entry_path = stage_dir.join(&file_name);
        let Ok(entry_meta) = fs::symlink_metadata(&entry_path) else {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        };
        if entry_meta.file_type().is_symlink() || !entry_meta.file_type().is_file() {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        }
        let Ok(canonical_entry) = fs::canonicalize(&entry_path) else {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        };
        if canonical_entry != canonical_stage.join(&file_name)
            || !canonical_entry.starts_with(&canonical_stage)
        {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        }
        if !is_sha256_hex(stem) {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        }

        let file_len = entry_meta.len();
        if file_len > max_stage_bytes || total_bytes.saturating_add(file_len) > max_stage_bytes {
            report.oversize_skipped = true;
            return (Vec::new(), report);
        }

        let Ok(bytes) = fs::read(&entry_path) else {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        };
        let actual_len = bytes.len() as u64;
        if actual_len > max_stage_bytes || total_bytes.saturating_add(actual_len) > max_stage_bytes
        {
            report.oversize_skipped = true;
            return (Vec::new(), report);
        }
        if validate_llvm_bc_bytes(&bytes, stem).is_err() {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        }
        total_bytes = total_bytes.saturating_add(actual_len);
        valid.push(ValidatedFragment {
            cache_key: stem.to_owned(),
            bytes,
        });
    }

    valid.sort_by(|left, right| left.cache_key.cmp(&right.cache_key));
    (valid, report)
}

fn publish_validated_fragments(
    store: &V2Store,
    emitter_sha256: &str,
    fragments: &[ValidatedFragment],
    budget: StorageBudget,
    protected_routes: &[V2HeadRoute],
) -> LlvmFragmentPublishReport {
    let mut report = LlvmFragmentPublishReport::default();
    let incoming_bytes = fragments.iter().fold(0u64, |acc, frag| {
        acc.saturating_add(frag.bytes.len() as u64)
    });
    if incoming_bytes == 0 {
        return report;
    }

    let reservation = match store.reserve_budget(budget, incoming_bytes, protected_routes) {
        Ok(res) => res,
        Err(V2StoreError::BudgetExceeded { .. }) => {
            report.budget_skipped = true;
            return report;
        }
        Err(_) => {
            report.budget_skipped = true;
            return report;
        }
    };

    let Ok(lease) = store.acquire_lifetime_shared_for_write() else {
        reservation.release();
        report.budget_skipped = true;
        return report;
    };
    let canonical_root = lease.canonical_root();

    let Ok(tmp_dir) = ensure_contained_dir(
        &store.root().join(TMP_DIR_NAME),
        canonical_root,
        &canonical_root.join(TMP_DIR_NAME),
    ) else {
        reservation.release();
        report.rejected = report.rejected.saturating_add(fragments.len());
        return report;
    };
    let frags_root = store.llvm_fragments_dir();
    let expected_frags_root = canonical_root.join(LLVM_FRAGMENTS_DIR_NAME);
    let Ok(_frags_dir) = ensure_contained_dir(&frags_root, canonical_root, &expected_frags_root)
    else {
        reservation.release();
        report.rejected = report.rejected.saturating_add(fragments.len());
        return report;
    };
    let emitter_dir_path = frags_root.join(emitter_sha256);
    let expected_emitter_dir = expected_frags_root.join(emitter_sha256);
    let Ok(emitter_dir) =
        ensure_contained_dir(&emitter_dir_path, canonical_root, &expected_emitter_dir)
    else {
        reservation.release();
        report.rejected = report.rejected.saturating_add(fragments.len());
        return report;
    };

    for frag in fragments {
        let file_name = format!("{}.{LLVM_FRAGMENT_EXTENSION}", frag.cache_key);
        let dst = emitter_dir.join(&file_name);
        let expected_dst = expected_emitter_dir.join(&file_name);
        match inspect_destination(&dst, canonical_root, &expected_dst, &frag.cache_key) {
            DestinationState::Valid => {
                report.skipped_existing = report.skipped_existing.saturating_add(1);
                continue;
            }
            DestinationState::Unsafe => {
                report.rejected = report.rejected.saturating_add(1);
                continue;
            }
            DestinationState::Missing => {
                if publish_one_atomic(
                    &tmp_dir,
                    &dst,
                    &frag.bytes,
                    false,
                    canonical_root,
                    &expected_dst,
                    &frag.cache_key,
                ) {
                    report.published = report.published.saturating_add(1);
                } else {
                    report.rejected = report.rejected.saturating_add(1);
                }
            }
            DestinationState::Corrupt => {
                if publish_one_atomic(
                    &tmp_dir,
                    &dst,
                    &frag.bytes,
                    true,
                    canonical_root,
                    &expected_dst,
                    &frag.cache_key,
                ) {
                    report.published = report.published.saturating_add(1);
                } else {
                    report.rejected = report.rejected.saturating_add(1);
                }
            }
        }
    }

    drop(lease);
    drop(reservation.commit_rescan());
    report
}

enum DestinationState {
    Missing,
    Valid,
    Corrupt,
    Unsafe,
}

fn inspect_destination(
    dst: &Path,
    canonical_root: &Path,
    expected_dst: &Path,
    cache_key: &str,
) -> DestinationState {
    let meta = match fs::symlink_metadata(dst) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return DestinationState::Missing,
        Err(_) => return DestinationState::Unsafe,
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return DestinationState::Unsafe;
    }
    let Ok(canonical) = fs::canonicalize(dst) else {
        return DestinationState::Unsafe;
    };
    if canonical != expected_dst || !canonical.starts_with(canonical_root) {
        return DestinationState::Unsafe;
    }
    match fs::read(dst) {
        Ok(existing) if validate_llvm_bc_bytes(&existing, cache_key).is_ok() => {
            DestinationState::Valid
        }
        Ok(_) => DestinationState::Corrupt,
        Err(_) => DestinationState::Unsafe,
    }
}

fn publish_one_atomic(
    tmp_dir: &Path,
    dst: &Path,
    bytes: &[u8],
    replace_existing: bool,
    canonical_root: &Path,
    expected_dst: &Path,
    cache_key: &str,
) -> bool {
    let Ok((tmp_path, mut tmp_file)) = create_unique_publish_tmp(tmp_dir) else {
        return false;
    };
    let mut guard = PublishTmpGuard::new(tmp_path.clone());
    if tmp_file.write_all(bytes).is_err() || tmp_file.flush().is_err() {
        return false;
    }
    drop(tmp_file);

    if replace_existing {
        if fs::rename(&tmp_path, dst).is_ok() {
            guard.disarm();
            return true;
        }
        return false;
    }

    if fs::hard_link(&tmp_path, dst).is_ok() {
        // Leave `guard` armed so the staging link in tmp/ is removed cleanly.
        return true;
    }
    // Race recovery: another publisher may have created dst simultaneously.
    match inspect_destination(dst, canonical_root, expected_dst, cache_key) {
        DestinationState::Valid => true,
        DestinationState::Missing | DestinationState::Corrupt => {
            if fs::rename(&tmp_path, dst).is_ok() {
                guard.disarm();
                true
            } else {
                false
            }
        }
        DestinationState::Unsafe => false,
    }
}

fn create_unique_stage_dir(tmp_dir: &Path, canonical_root: &Path) -> Result<PathBuf, String> {
    let pid = std::process::id();
    for _ in 0..MAX_STAGE_DIR_ATTEMPTS {
        let seq = STAGE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("{LLVM_FRAG_STAGE_DIR_PREFIX}{pid}-{seq}");
        let candidate = tmp_dir.join(&name);
        match fs::create_dir(&candidate) {
            Ok(()) => {
                let canonical = fs::canonicalize(&candidate)
                    .map_err(|err| format!("canonicalize stage dir: {err}"))?;
                let expected = canonical_root.join(TMP_DIR_NAME).join(&name);
                if canonical != expected || !canonical.starts_with(canonical_root) {
                    remove_stage_dir_best_effort(&candidate, canonical_root);
                    return Err("stage dir escapes canonical store root".to_owned());
                }
                return Ok(candidate);
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("create stage dir: {err}")),
        }
    }
    Err("exhausted unique stage dir attempts".to_owned())
}

fn create_unique_publish_tmp(tmp_dir: &Path) -> Result<(PathBuf, File), String> {
    let pid = std::process::id();
    for _ in 0..MAX_PUBLISH_TMP_ATTEMPTS {
        let seq = PUBLISH_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = tmp_dir.join(format!("llvm-frag-pub-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("create publish temp file: {err}")),
        }
    }
    Err("exhausted unique publish temp file attempts".to_owned())
}

fn ensure_contained_dir(
    dir: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
) -> Result<PathBuf, String> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(format!(
                    "unsafe non-directory or symlink at {}",
                    dir.display()
                ));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            fs::create_dir_all(dir)
                .map_err(|create_err| format!("create dir {}: {create_err}", dir.display()))?;
        }
        Err(err) => return Err(format!("lstat dir {}: {err}", dir.display())),
    }
    let canonical =
        fs::canonicalize(dir).map_err(|err| format!("canonicalize {}: {err}", dir.display()))?;
    if canonical != expected_canonical || !canonical.starts_with(canonical_root) {
        return Err(format!(
            "directory {} escapes canonical store root",
            dir.display()
        ));
    }
    Ok(dir.to_path_buf())
}

fn remove_stage_dir_best_effort(stage_dir: &Path, canonical_root: &Path) {
    let Ok(meta) = fs::symlink_metadata(stage_dir) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return;
    }
    let Ok(canonical) = fs::canonicalize(stage_dir) else {
        return;
    };
    if !canonical.starts_with(canonical_root) {
        return;
    }
    remove_stage_contents_best_effort(stage_dir, &canonical);
    drop(fs::remove_dir(stage_dir));
}

fn remove_stage_contents_best_effort(dir: &Path, canonical_stage: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&path) else {
            continue;
        };
        if !canonical.starts_with(canonical_stage) {
            continue;
        }
        if meta.file_type().is_file() {
            drop(fs::remove_file(&path));
        } else if meta.file_type().is_dir() {
            remove_stage_contents_best_effort(&path, canonical_stage);
            drop(fs::remove_dir(&path));
        }
    }
}

fn is_lower_hex_len(value: &str, expected_len: usize) -> bool {
    value.len() == expected_len
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(super) fn is_sha256_hex(value: &str) -> bool {
    is_lower_hex_len(value, SHA256_HEX_LEN)
}
