//! Parent-owned private staging, validation, and atomic publication for Wasm L3 fragments (`#730`).
//!
//! Child `faber-emit-wasm` processes never write directly into shared
//! `target/faber/ir/v2/wasm-fragments/<emitter_sha256>/`. Instead, the parent:
//!
//! 1. Acquires a shared [`LifetimeSharedLease`] on `<v2_root>/lifetime.lock`.
//! 2. Creates a private per-invocation staging directory under
//!    `<v2_root>/tmp/wasm-frag-stage-<pid>-<seq>/` guarded by an RAII cleanup guard.
//! 3. Passes the child `FABER_WASM_FRAGMENT_CACHE_DIR` (read-only lookup dir),
//!    `FABER_WASM_FRAGMENT_STAGE_DIR` (private staging dir), and
//!    `FABER_WASM_FRAGMENT_MAX_STAGE_BYTES` (bounded staging cap).
//! 4. After clean child exit and emitter digest re-verification, validates every staged `.fwlf`
//!    file in Rust (regular non-symlink file, contained path, exact filename-to-digest match,
//!    header magic/format/HIR schema version, structural bounds, exact EOF, and 128-bit trailer
//!    checksum), cleans up the private staging directory while still holding the shared lease,
//!    reserves unified v2 budget via [`V2Store::reserve_budget`], and publishes valid fragments
//!    atomically into `wasm-fragments/<emitter_sha256>/` under a shared [`LifetimeSharedLease`].
//!
//! If the parent is killed mid-emission, the OS immediately releases `lifetime.lock`, the live
//! child only holds a path to its private staging dir (never shared `wasm-fragments/`), and
//! subsequent GC or `clean` runs safely reap any orphaned `tmp/wasm-frag-stage-*` directories.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use radix::program::ir_cache::{
    LifetimeSharedLease, StorageBudget, TMP_DIR_NAME, V2HeadRoute, V2Store, V2StoreError,
    WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME,
};

/// Environment variable naming the child's read-only L3 fragment lookup directory.
pub(super) const WASM_FRAGMENT_CACHE_DIR_ENV: &str = "FABER_WASM_FRAGMENT_CACHE_DIR";

/// Environment variable naming the child's private per-invocation L3 fragment staging directory.
pub(super) const WASM_FRAGMENT_STAGE_DIR_ENV: &str = "FABER_WASM_FRAGMENT_STAGE_DIR";

/// Environment variable capping total staged bytes written by the child in one invocation.
pub(super) const WASM_FRAGMENT_MAX_STAGE_BYTES_ENV: &str = "FABER_WASM_FRAGMENT_MAX_STAGE_BYTES";

/// Hard upper bound on per-invocation Wasm L3 fragment staging bytes (64 MiB).
pub(super) const MAX_WASM_FRAG_STAGE_BYTES: u64 = 64 * 1024 * 1024;

const FRAG_MAGIC: [u8; 4] = *b"FWLF";
const FRAG_FORMAT_VERSION: u32 = 1;
const FRAG_TRAILER_BYTES: usize = 16;
const FRAG_HEADER_BYTES: usize = 4 + 4 + 4;
const FRAG_MAX_LEB_LEN: u32 = 10;
const OP_I32_CONST: u8 = 0x41;
const WASM_FRAGMENT_EXTENSION: &str = "fwlf";
const SHA256_HEX_LEN: usize = 64;
const SYM_CTX_HEX_LEN: usize = 32;
const MAX_STAGE_DIR_ATTEMPTS: usize = 1024;
const MAX_PUBLISH_TMP_ATTEMPTS: usize = 1024;

static STAGE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
static PUBLISH_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Summary of validating and publishing staged Wasm L3 fragments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct WasmFragmentPublishReport {
    /// Number of valid staged fragments newly published or replacing a corrupt destination.
    pub(super) published: usize,
    /// Number of valid staged fragments skipped because a valid destination already existed.
    pub(super) skipped_existing: usize,
    /// Number of staged or destination entries rejected fail-closed.
    pub(super) rejected: usize,
    /// Whether publication was skipped fail-open because the unified v2 budget refused admission.
    pub(super) budget_skipped: bool,
    /// Whether staging exceeded `max_stage_bytes` and was skipped fail-open.
    pub(super) oversize_skipped: bool,
}

/// Validated in-memory Wasm L3 fragment ready for atomic publication.
#[derive(Debug, Clone)]
pub(super) struct ValidatedFragment {
    module_digest: String,
    bytes: Vec<u8>,
}

/// RAII guard cleaning up a private `tmp/wasm-frag-stage-*` directory on drop without following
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

/// Parent-owned session protecting shared `wasm-fragments/` reads and private staging writes for
/// one child `faber-emit-wasm` invocation.
///
/// Field drop order matters: `stage_guard` is declared **before** `lifetime_lease` so the private
/// staging directory is always removed while the shared `lifetime.lock` lease is still held.
#[derive(Debug)]
pub(super) struct WasmFragmentSession {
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

impl WasmFragmentSession {
    /// Open a parent-owned fragment session for one child emitter invocation.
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
        let read_dir = store.wasm_fragments_dir().join(emitter_sha256);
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

    /// Return the read-only shared fragment lookup directory path to pass to the child.
    pub(super) fn read_dir(&self) -> &Path {
        &self.read_dir
    }

    /// Return the private per-invocation staging directory path to pass to the child.
    pub(super) fn stage_dir(&self) -> &Path {
        &self.stage_dir
    }

    /// Return the bounded staging byte cap for this invocation.
    pub(super) const fn max_stage_bytes(&self) -> u64 {
        self.max_stage_bytes
    }

    /// Validate staged fragments, clean up the private staging directory, release the read lease,
    /// and atomically publish valid fragments into `wasm-fragments/<emitter_sha256>/` under
    /// [`V2Store::reserve_budget`] and a fresh shared [`LifetimeSharedLease`].
    pub(super) fn finish_and_publish(mut self) -> WasmFragmentPublishReport {
        let Some(stage_dir) = self.stage_guard.take_path() else {
            return WasmFragmentPublishReport::default();
        };
        let canonical_root = self
            .lifetime_lease
            .as_ref()
            .map(|lease| lease.canonical_root().to_path_buf());
        let Some(canonical_root) = canonical_root else {
            return WasmFragmentPublishReport::default();
        };

        let (valid_fragments, mut report) = collect_and_validate_staged_fragments(
            &stage_dir,
            &canonical_root,
            self.max_stage_bytes,
            radix_hir_fhir::SCHEMA_VERSION,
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
            radix_hir_fhir::SCHEMA_VERSION,
        );
        report.published = pub_report.published;
        report.skipped_existing = pub_report.skipped_existing;
        report.budget_skipped = pub_report.budget_skipped;
        report.rejected = report.rejected.saturating_add(pub_report.rejected);
        report
    }
}

/// Compute the effective per-invocation staging cap bounded by both `budget.max_bytes` and
/// [`MAX_WASM_FRAG_STAGE_BYTES`].
#[must_use]
pub(super) fn effective_max_stage_bytes(budget: StorageBudget) -> u64 {
    budget.max_bytes.min(MAX_WASM_FRAG_STAGE_BYTES)
}

/// Validate and publish staged `.fwlf` files from `stage_dir` into
/// `<store>/wasm-fragments/<emitter_sha256>/` under unified budget admission and shared lifetime
/// locking.
#[cfg(test)]
pub(super) fn publish_staged_wasm_fragments(
    store: &V2Store,
    emitter_sha256: &str,
    stage_dir: &Path,
    canonical_stage_root: &Path,
    budget: StorageBudget,
    protected_routes: &[V2HeadRoute],
    max_stage_bytes: u64,
    expected_hir_schema: u32,
) -> WasmFragmentPublishReport {
    if !is_sha256_hex(emitter_sha256) {
        return WasmFragmentPublishReport::default();
    }
    let (valid_fragments, mut report) = collect_and_validate_staged_fragments(
        stage_dir,
        canonical_stage_root,
        max_stage_bytes,
        expected_hir_schema,
    );
    if valid_fragments.is_empty() || report.oversize_skipped {
        return report;
    }
    let pub_report = publish_validated_fragments(
        store,
        emitter_sha256,
        &valid_fragments,
        budget,
        protected_routes,
        expected_hir_schema,
    );
    report.published = pub_report.published;
    report.skipped_existing = pub_report.skipped_existing;
    report.budget_skipped = pub_report.budget_skipped;
    report.rejected = report.rejected.saturating_add(pub_report.rejected);
    report
}

/// Compute the 128-bit `.fwlf` trailer checksum matching `emitters/wasm/src/fragment_cache.fab`.
#[must_use]
pub(super) fn compute_fwlf_trailer(payload: &[u8]) -> [u8; FRAG_TRAILER_BYTES] {
    let mut h0: u32 = 2_166_136_261;
    let mut h1: u32 = 2_654_435_761;
    let mut h2: u32 = 3_266_489_917;
    let mut h3: u32 = 374_761_393;

    for &byte in payload {
        let v = u32::from(byte);
        h0 = (h0 ^ v).wrapping_mul(16_777_619);
        h1 = h1.wrapping_add(v).wrapping_mul(2_246_822_519);
        h1 ^= h1 >> 13;
        h2 = (h2 ^ v.wrapping_add(17)).wrapping_mul(668_265_263);
        h2 ^= h2 >> 11;
        h3 = h3.wrapping_add(v ^ 0x5A).wrapping_mul(1_274_126_177);
        h3 ^= h3 >> 15;
    }

    let finish = |mut x: u32| -> u32 {
        x = (x ^ (x >> 16)).wrapping_mul(2_246_822_507);
        x = (x ^ (x >> 13)).wrapping_mul(3_266_489_909);
        x ^ (x >> 16)
    };

    let mut out = [0u8; FRAG_TRAILER_BYTES];
    out[0..4].copy_from_slice(&finish(h0).to_le_bytes());
    out[4..8].copy_from_slice(&finish(h1).to_le_bytes());
    out[8..12].copy_from_slice(&finish(h2).to_le_bytes());
    out[12..16].copy_from_slice(&finish(h3).to_le_bytes());
    out
}

/// Strictly validate one raw `.fwlf` fragment buffer against header magic/version, expected HIR
/// schema version, filename `module_digest`, structural/relocation bounds, exact EOF, and 128-bit
/// trailer checksum.
pub(super) fn validate_fwlf_bytes(
    raw: &[u8],
    expected_module_digest: &str,
    expected_hir_schema: u32,
) -> Result<(), String> {
    if !is_sha256_hex(expected_module_digest) {
        return Err("expected module digest is not 64-char lowercase hex".to_owned());
    }
    let min_len = FRAG_HEADER_BYTES + FRAG_TRAILER_BYTES;
    if raw.len() < min_len {
        return Err("fragment shorter than header + trailer".to_owned());
    }
    let payload_len = raw.len() - FRAG_TRAILER_BYTES;
    let payload = &raw[..payload_len];
    let trailer = &raw[payload_len..];
    let expected_trailer = compute_fwlf_trailer(payload);
    if trailer != expected_trailer {
        return Err("fragment trailer checksum mismatch".to_owned());
    }

    let mut reader = FwlfReader::new(payload);
    let magic = reader.read_bytes(4)?;
    if magic != FRAG_MAGIC {
        return Err("invalid fragment magic bytes".to_owned());
    }
    let fmt_ver = reader.read_u32_le()?;
    if fmt_ver != FRAG_FORMAT_VERSION {
        return Err(format!("unsupported fragment format version {fmt_ver}"));
    }
    let hir_ver = reader.read_u32_le()?;
    if hir_ver != expected_hir_schema {
        return Err(format!(
            "fragment HIR schema version {hir_ver} != expected {expected_hir_schema}"
        ));
    }

    let module_digest = reader.read_str()?;
    if module_digest != expected_module_digest {
        return Err("fragment module_digest does not match filename".to_owned());
    }
    let _unit_key = reader.read_str()?;
    let sym_ctx_digest = reader.read_str()?;
    if !is_lower_hex_len(sym_ctx_digest, SYM_CTX_HEX_LEN) {
        return Err("fragment sym_ctx_digest is not 32-char lowercase hex".to_owned());
    }

    let fn_count = reader.read_u32_le()?;
    for _ in 0..fn_count {
        let _decl_idx = reader.read_u32_le()?;
        let _def_id = reader.read_i64_le()?;
        let _policy_key = reader.read_str()?;
        let _type_idx = reader.read_u32_le()?;
        let locals_len = reader.read_u32_le()?;
        let _extra_locals = reader.read_bytes(locals_len as usize)?;
        let code_len = reader.read_u32_le()?;
        let code = reader.read_bytes(code_len as usize)?;
        let reloc_count = reader.read_u32_le()?;
        let mut min_next_pos: u32 = 1;
        for _ in 0..reloc_count {
            let code_pos = reader.read_u32_le()?;
            let old_leb_len = reader.read_u32_le()?;
            let _text = reader.read_str()?;
            if code_pos < min_next_pos
                || !(1..=FRAG_MAX_LEB_LEN).contains(&old_leb_len)
                || code_pos
                    .checked_add(old_leb_len)
                    .is_none_or(|end| end > code_len)
            {
                return Err("fragment string relocation out of bounds".to_owned());
            }
            let op_idx = (code_pos - 1) as usize;
            if code[op_idx] != OP_I32_CONST {
                return Err("fragment string relocation does not follow OP_I32_CONST".to_owned());
            }
            min_next_pos = code_pos
                .checked_add(old_leb_len)
                .and_then(|end| end.checked_add(1))
                .ok_or_else(|| "fragment string relocation offset overflow".to_owned())?;
        }
    }

    if reader.pos != payload_len {
        return Err("trailing bytes before fragment trailer".to_owned());
    }
    Ok(())
}

struct FwlfReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> FwlfReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| "fragment offset overflow".to_owned())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF in fragment".to_owned())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_i64_le(&mut self) -> Result<i64, String> {
        let bytes = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_str(&mut self) -> Result<&'a str, String> {
        let len = usize::try_from(self.read_u32_le()?)
            .map_err(|_| "fragment string length exceeds usize".to_owned())?;
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw).map_err(|_| "fragment string is not valid UTF-8".to_owned())
    }
}

fn collect_and_validate_staged_fragments(
    stage_dir: &Path,
    canonical_root: &Path,
    max_stage_bytes: u64,
    expected_hir_schema: u32,
) -> (Vec<ValidatedFragment>, WasmFragmentPublishReport) {
    let mut report = WasmFragmentPublishReport::default();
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
        let Some(stem) = name_str.strip_suffix(&format!(".{WASM_FRAGMENT_EXTENSION}")) else {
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
        if validate_fwlf_bytes(&bytes, stem, expected_hir_schema).is_err() {
            report.rejected = report.rejected.saturating_add(1);
            continue;
        }
        total_bytes = total_bytes.saturating_add(actual_len);
        valid.push(ValidatedFragment {
            module_digest: stem.to_owned(),
            bytes,
        });
    }

    valid.sort_by(|left, right| left.module_digest.cmp(&right.module_digest));
    (valid, report)
}

fn publish_validated_fragments(
    store: &V2Store,
    emitter_sha256: &str,
    fragments: &[ValidatedFragment],
    budget: StorageBudget,
    protected_routes: &[V2HeadRoute],
    expected_hir_schema: u32,
) -> WasmFragmentPublishReport {
    let mut report = WasmFragmentPublishReport::default();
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
    let frags_root = store.wasm_fragments_dir();
    let expected_frags_root = canonical_root.join(WASM_FRAGMENTS_DIR_NAME);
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

    let mut did_write = false;
    for frag in fragments {
        let file_name = format!("{}.{WASM_FRAGMENT_EXTENSION}", frag.module_digest);
        let dst = emitter_dir.join(&file_name);
        let expected_dst = expected_emitter_dir.join(&file_name);
        match inspect_destination(
            &dst,
            canonical_root,
            &expected_dst,
            &frag.module_digest,
            expected_hir_schema,
        ) {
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
                    &frag.module_digest,
                    expected_hir_schema,
                ) {
                    report.published = report.published.saturating_add(1);
                    did_write = true;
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
                    &frag.module_digest,
                    expected_hir_schema,
                ) {
                    report.published = report.published.saturating_add(1);
                    did_write = true;
                } else {
                    report.rejected = report.rejected.saturating_add(1);
                }
            }
        }
    }

    if did_write {
        sync_dir_best_effort(&emitter_dir);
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
    module_digest: &str,
    expected_hir_schema: u32,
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
        Ok(existing)
            if validate_fwlf_bytes(&existing, module_digest, expected_hir_schema).is_ok() =>
        {
            DestinationState::Valid
        }
        Ok(_) => DestinationState::Corrupt,
        Err(_) => DestinationState::Unsafe,
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_one_atomic(
    tmp_dir: &Path,
    dst: &Path,
    bytes: &[u8],
    replace_existing: bool,
    canonical_root: &Path,
    expected_dst: &Path,
    module_digest: &str,
    expected_hir_schema: u32,
) -> bool {
    let Ok((tmp_path, mut tmp_file)) = create_unique_publish_tmp(tmp_dir) else {
        return false;
    };
    let mut guard = PublishTmpGuard::new(tmp_path.clone());
    if tmp_file.write_all(bytes).is_err()
        || tmp_file.flush().is_err()
        || tmp_file.sync_all().is_err()
    {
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
    match inspect_destination(
        dst,
        canonical_root,
        expected_dst,
        module_digest,
        expected_hir_schema,
    ) {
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
        let name = format!("{WASM_FRAG_STAGE_DIR_PREFIX}{pid}-{seq}");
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
        let candidate = tmp_dir.join(format!("wasm-frag-pub-{pid}-{seq}.tmp"));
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

fn sync_dir_best_effort(dir: &Path) {
    if let Ok(file) = File::open(dir) {
        drop(file.sync_all());
    }
}

fn is_lower_hex_len(value: &str, expected_len: usize) -> bool {
    value.len() == expected_len
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_sha256_hex(value: &str) -> bool {
    is_lower_hex_len(value, SHA256_HEX_LEN)
}
