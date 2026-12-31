//! Read-only integrity audit for `faber cache doctor`.
//!
//! Validates every structural, safety, schema, envelope, digest, and fragment checksum invariant
//! inside `<package_root>/target/faber/ir/v2/` without creating, modifying, or removing any file
//! or directory. Also notes legacy `<package_root>/target/faber/ir/v1/` presence when found.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::Path;

use radix::program::ir_cache::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, BUDGET_STATE_FILE_NAME, BlobEnvelopeError, BlobEnvelopeLimits,
    ENVELOPE_MAGIC, GENERATION_EXTENSION, GENERATIONS_DIR_NAME, GenerationId, GenerationManifest,
    HEAD_EXTENSION, HEADS_DIR_NAME, HeadPointerV2, LLVM_FRAG_STAGE_DIR_PREFIX,
    LLVM_FRAGMENTS_DIR_NAME, LLVM_THINLTO_CACHE_DIR_NAME, STORE_V2_RELATIVE_ROOT,
    STORE_V2_SCHEMA_VERSION, TMP_DIR_NAME, V2BudgetState, V2HeadRoute, V2LockContentionStatus,
    V2Store, WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME, inspect_legacy_v1_store,
    inspect_v2_envelope_file, stream_decode_v2_reader,
};
use serde::Serialize;

use super::cache::{
    OUTPUT_INDEX_DIR_NAME, OUTPUT_TMP_DIR_NAME, OUTPUTS_DIR_NAME, lock_status_label,
};

const DOCTOR_JSON_SCHEMA_VERSION: u32 = 1;
const SHARD_PREFIX_LEN: usize = 2;
const LEGACY_RAW_HASH_BUF_LEN: usize = 16 * 1024;
const WASM_FRAGMENT_EXTENSION: &str = "fwlf";
const WASM_FRAGMENT_TMP_MARKER: &str = ".fwlf.tmp-";
const LLVM_FRAGMENT_EXTENSION: &str = "bc";
const LLVM_FRAGMENT_TMP_MARKER: &str = ".bc.tmp-";

/// Severity of one audit finding emitted by `faber cache doctor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum DoctorSeverity {
    Info,
    Warning,
    Error,
}

/// One actionable finding produced by [`audit_cache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct DoctorFinding {
    pub(super) severity: DoctorSeverity,
    pub(super) area: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) path: Option<String>,
    pub(super) message: String,
}

/// Structured audit report produced by `faber cache doctor`.
#[derive(Debug, Clone, Serialize)]
pub(super) struct CacheDoctorReport {
    pub(super) schema_version: u32,
    pub(super) store: String,
    pub(super) exists: bool,
    pub(super) healthy: bool,
    pub(super) root_unsafe: bool,
    pub(super) error_count: usize,
    pub(super) warning_count: usize,
    pub(super) info_count: usize,
    pub(super) lock_lifetime: &'static str,
    pub(super) lock_commit: &'static str,
    pub(super) checked_heads: usize,
    pub(super) checked_generations: usize,
    pub(super) checked_blobs: usize,
    pub(super) checked_output_indexes: usize,
    pub(super) checked_output_blobs: usize,
    pub(super) checked_wasm_fragments: usize,
    pub(super) checked_llvm_fragments: usize,
    pub(super) legacy_v1_exists: bool,
    pub(super) legacy_v1_bytes: u64,
    pub(super) findings: Vec<DoctorFinding>,
}

/// Audit `<package_root>/target/faber/ir/v2` and note legacy `v1` presence without mutating disk.
pub(super) fn audit_cache(package_root: &Path) -> CacheDoctorReport {
    let v2_root = package_root.join(STORE_V2_RELATIVE_ROOT);
    let v2_store = V2Store::new(&v2_root);
    let locks = v2_store.probe_locks();
    let (lock_lifetime, lifetime_detail) = lock_status_label(&locks.lifetime);
    let (lock_commit, commit_detail) = lock_status_label(&locks.commit);

    let mut report = CacheDoctorReport {
        schema_version: DOCTOR_JSON_SCHEMA_VERSION,
        store: v2_root.display().to_string(),
        exists: false,
        healthy: true,
        root_unsafe: false,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        lock_lifetime,
        lock_commit,
        checked_heads: 0,
        checked_generations: 0,
        checked_blobs: 0,
        checked_output_indexes: 0,
        checked_output_blobs: 0,
        checked_wasm_fragments: 0,
        checked_llvm_fragments: 0,
        legacy_v1_exists: false,
        legacy_v1_bytes: 0,
        findings: Vec::new(),
    };

    match inspect_legacy_v1_store(package_root) {
        Ok(legacy) => {
            report.legacy_v1_exists = legacy.exists;
            report.legacy_v1_bytes = legacy.bytes;
            if legacy.exists {
                report.push(
                    DoctorSeverity::Info,
                    "legacy_v1",
                    Some(&legacy.path),
                    format!(
                        "legacy v1 store present ({} bytes); run `faber cache clean` to remove it when quiescent",
                        legacy.bytes
                    ),
                );
            }
        }
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "legacy_v1",
                Some(&package_root.join(radix::program::ir_cache::STORE_RELATIVE_ROOT)),
                err.to_string(),
            );
        }
    }

    let mut ancestor = package_root.to_path_buf();
    for component in STORE_V2_RELATIVE_ROOT.split('/') {
        ancestor.push(component);
        if component == "v2" {
            break;
        }
        match fs::symlink_metadata(&ancestor) {
            Ok(meta) if meta.file_type().is_symlink() => {
                report.root_unsafe = true;
                report.push(
                    DoctorSeverity::Error,
                    "root",
                    Some(&ancestor),
                    "refusing symlink in v2 cache ancestor path".to_owned(),
                );
                report.finalize();
                return report;
            }
            Ok(_) | Err(_) => {}
        }
    }

    let root_meta = match fs::symlink_metadata(&v2_root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            report.finalize();
            return report;
        }
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "root",
                Some(&v2_root),
                format!("cannot stat v2 cache root: {err}"),
            );
            report.finalize();
            return report;
        }
    };
    if root_meta.file_type().is_symlink() {
        report.root_unsafe = true;
        report.push(
            DoctorSeverity::Error,
            "root",
            Some(&v2_root),
            "refusing symlink at v2 cache root".to_owned(),
        );
        report.finalize();
        return report;
    }
    if !root_meta.file_type().is_dir() {
        report.root_unsafe = true;
        report.push(
            DoctorSeverity::Error,
            "root",
            Some(&v2_root),
            "v2 cache root is not a directory".to_owned(),
        );
        report.finalize();
        return report;
    }
    let canonical_root = match fs::canonicalize(&v2_root) {
        Ok(canonical) => canonical,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "root",
                Some(&v2_root),
                format!("cannot canonicalize v2 cache root: {err}"),
            );
            report.finalize();
            return report;
        }
    };
    if let Ok(canonical_pkg) = fs::canonicalize(package_root)
        && !canonical_root.starts_with(&canonical_pkg)
    {
        report.root_unsafe = true;
        report.push(
            DoctorSeverity::Error,
            "root",
            Some(&v2_root),
            "v2 cache root escapes canonical package root".to_owned(),
        );
        report.finalize();
        return report;
    }
    report.exists = true;

    if let Err(err) = fs::read_dir(&v2_root) {
        report.push(
            DoctorSeverity::Error,
            "permissions",
            Some(&v2_root),
            format!("v2 cache root is not readable: {err}"),
        );
        report.finalize();
        return report;
    }

    check_lock_status(
        &mut report,
        "lifetime.lock",
        &locks.lifetime,
        lifetime_detail,
    );
    check_lock_status(&mut report, "commit.lock", &locks.commit, commit_detail);

    scan_for_symlinks(&v2_root, &canonical_root, &canonical_root, &mut report);
    check_budget_state(&v2_root, &canonical_root, &mut report);

    let known_generations = check_generations(&v2_root, &canonical_root, &mut report);
    check_heads(&v2_root, &canonical_root, &known_generations, &mut report);
    let (blob_count, _) = check_blob_tree(&v2_root, &canonical_root, "blobs", false, &mut report);
    report.checked_blobs = blob_count;

    check_outputs(&v2_root, &canonical_root, &mut report);
    check_wasm_fragments(&v2_root, &canonical_root, &mut report);
    check_llvm_fragments(&v2_root, &canonical_root, &mut report);
    let lto_cache_dir = v2_root.join(LLVM_THINLTO_CACHE_DIR_NAME);
    let expected_lto_cache = canonical_root.join(LLVM_THINLTO_CACHE_DIR_NAME);
    let _readable = check_contained_dir_readable(
        &lto_cache_dir,
        &canonical_root,
        &expected_lto_cache,
        "llvm_thinlto_cache",
        &mut report,
    );
    check_tmp_dir(
        &v2_root.join(TMP_DIR_NAME),
        &canonical_root,
        &canonical_root.join(TMP_DIR_NAME),
        "tmp",
        true,
        &mut report,
    );

    report.finalize();
    report
}

impl CacheDoctorReport {
    fn push(
        &mut self,
        severity: DoctorSeverity,
        area: &'static str,
        path: Option<&Path>,
        message: String,
    ) {
        self.findings.push(DoctorFinding {
            severity,
            area,
            path: path.map(|p| p.display().to_string()),
            message,
        });
    }

    fn finalize(&mut self) {
        let mut errors = 0usize;
        let mut warnings = 0usize;
        let mut infos = 0usize;
        for finding in &self.findings {
            match finding.severity {
                DoctorSeverity::Error => errors = errors.saturating_add(1),
                DoctorSeverity::Warning => warnings = warnings.saturating_add(1),
                DoctorSeverity::Info => infos = infos.saturating_add(1),
            }
        }
        self.error_count = errors;
        self.warning_count = warnings;
        self.info_count = infos;
        self.healthy = errors == 0;
    }
}

/// Render [`CacheDoctorReport`] as concise human-readable text.
pub(super) fn print_report_text(report: &CacheDoctorReport) {
    println!("store: {}", report.store);
    println!(
        "state: {}",
        if !report.exists {
            "absent (healthy)"
        } else if report.healthy {
            "healthy"
        } else {
            "issues found"
        }
    );
    println!(
        "locks: lifetime={}, commit={}",
        report.lock_lifetime, report.lock_commit
    );
    if report.exists {
        println!(
            "checked: {} head(s), {} generation(s), {} blob(s), {} output index(es), {} output blob(s), {} wasm fragment(s), {} llvm fragment(s)",
            report.checked_heads,
            report.checked_generations,
            report.checked_blobs,
            report.checked_output_indexes,
            report.checked_output_blobs,
            report.checked_wasm_fragments,
            report.checked_llvm_fragments
        );
    }
    for finding in &report.findings {
        let level = match finding.severity {
            DoctorSeverity::Info => "info",
            DoctorSeverity::Warning => "warning",
            DoctorSeverity::Error => "error",
        };
        match &finding.path {
            Some(path) => println!("{level} [{}] {path}: {}", finding.area, finding.message),
            None => println!("{level} [{}]: {}", finding.area, finding.message),
        }
    }
    if report.exists || report.error_count > 0 || report.warning_count > 0 {
        println!(
            "summary: {} error(s), {} warning(s), {} info",
            report.error_count, report.warning_count, report.info_count
        );
    }
}

fn check_lock_status(
    report: &mut CacheDoctorReport,
    name: &'static str,
    status: &V2LockContentionStatus,
    detail: Option<String>,
) {
    match status {
        V2LockContentionStatus::Available => {}
        V2LockContentionStatus::Missing => {
            report.push(
                DoctorSeverity::Warning,
                "locks",
                None,
                format!("{name} is missing inside existing v2 cache root"),
            );
        }
        V2LockContentionStatus::Contended => {
            report.push(
                DoctorSeverity::Info,
                "locks",
                None,
                format!("{name} is currently contended by an active reader or writer"),
            );
        }
        V2LockContentionStatus::Unavailable { .. } => {
            report.push(
                DoctorSeverity::Error,
                "locks",
                None,
                format!(
                    "{name} advisory locking unavailable: {}",
                    detail.unwrap_or_default()
                ),
            );
        }
        V2LockContentionStatus::Unsafe { path, detail } => {
            report.push(
                DoctorSeverity::Error,
                "locks",
                Some(path),
                format!("unsafe {name}: {detail}"),
            );
        }
    }
}

fn scan_for_symlinks(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
    report: &mut CacheDoctorReport,
) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "permissions",
                Some(dir),
                format!("cannot read directory: {err}"),
            );
            return;
        }
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let name = entry.file_name();
        let path = dir.join(&name);
        let expected_path = expected_dir.join(&name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(err) => {
                report.push(
                    DoctorSeverity::Error,
                    "permissions",
                    Some(&path),
                    format!("cannot stat entry: {err}"),
                );
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            report.push(
                DoctorSeverity::Error,
                "symlink",
                Some(&path),
                "unexpected symlink inside v2 cache store".to_owned(),
            );
            continue;
        }
        if meta.file_type().is_dir() {
            let Ok(canonical) = fs::canonicalize(&path) else {
                report.push(
                    DoctorSeverity::Error,
                    "permissions",
                    Some(&path),
                    "cannot canonicalize subdirectory".to_owned(),
                );
                continue;
            };
            if canonical != expected_path || !canonical.starts_with(canonical_root) {
                report.push(
                    DoctorSeverity::Error,
                    "symlink",
                    Some(&path),
                    "subdirectory escapes canonical v2 store root".to_owned(),
                );
                continue;
            }
            scan_for_symlinks(&path, canonical_root, &expected_path, report);
        }
    }
}

fn check_contained_dir_readable(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    area: &'static str,
    report: &mut CacheDoctorReport,
) -> bool {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return false,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("cannot stat directory: {err}"),
            );
            return false;
        }
    };
    if meta.file_type().is_symlink() {
        return false;
    }
    if !meta.file_type().is_dir() {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "expected directory inside v2 cache store".to_owned(),
        );
        return false;
    }
    let Ok(canonical) = fs::canonicalize(path) else {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "cannot canonicalize directory".to_owned(),
        );
        return false;
    };
    if canonical != expected_canonical || !canonical.starts_with(canonical_root) {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "directory escapes canonical v2 store root".to_owned(),
        );
        return false;
    }
    if let Err(err) = fs::read_dir(path) {
        report.push(
            DoctorSeverity::Error,
            "permissions",
            Some(path),
            format!("directory is not readable: {err}"),
        );
        return false;
    }
    true
}

fn check_budget_state(v2_root: &Path, canonical_root: &Path, report: &mut CacheDoctorReport) {
    let path = v2_root.join(BUDGET_STATE_FILE_NAME);
    let expected = canonical_root.join(BUDGET_STATE_FILE_NAME);
    let Some(text) = read_safe_utf8(&path, canonical_root, &expected, "budget_state", report)
    else {
        return;
    };
    match serde_json::from_str::<V2BudgetState>(&text) {
        Ok(state) if state.schema_version == STORE_V2_SCHEMA_VERSION => {}
        Ok(state) => report.push(
            DoctorSeverity::Error,
            "budget_state",
            Some(&path),
            format!(
                "unsupported budget state schema version {} (expected {STORE_V2_SCHEMA_VERSION})",
                state.schema_version
            ),
        ),
        Err(err) => report.push(
            DoctorSeverity::Error,
            "budget_state",
            Some(&path),
            format!("invalid budget state JSON: {err}"),
        ),
    }
}

fn check_generations(
    v2_root: &Path,
    canonical_root: &Path,
    report: &mut CacheDoctorReport,
) -> BTreeSet<GenerationId> {
    let mut valid_ids = BTreeSet::new();
    let gen_dir = v2_root.join(GENERATIONS_DIR_NAME);
    let expected_dir = canonical_root.join(GENERATIONS_DIR_NAME);
    if !check_contained_dir_readable(
        &gen_dir,
        canonical_root,
        &expected_dir,
        "generations",
        report,
    ) {
        return valid_ids;
    }
    let blobs_dir = v2_root.join(BLOBS_DIR_NAME);
    let Ok(entries) = fs::read_dir(&gen_dir) else {
        return valid_ids;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let path = gen_dir.join(&file_name);
        let Some(stem) = name_str.strip_suffix(&format!(".{GENERATION_EXTENSION}")) else {
            report.push(
                DoctorSeverity::Warning,
                "generations",
                Some(&path),
                "unexpected non-manifest file in generations/".to_owned(),
            );
            continue;
        };
        let Some(text) = read_safe_utf8(
            &path,
            canonical_root,
            &expected_dir.join(&file_name),
            "generations",
            report,
        ) else {
            continue;
        };
        report.checked_generations = report.checked_generations.saturating_add(1);
        let manifest = match GenerationManifest::from_canonical_json(&text) {
            Ok(manifest) => manifest,
            Err(err) => {
                report.push(
                    DoctorSeverity::Error,
                    "generations",
                    Some(&path),
                    format!("invalid generation manifest: {err}"),
                );
                continue;
            }
        };
        if manifest.generation_id.as_str() != stem {
            report.push(
                DoctorSeverity::Error,
                "generations",
                Some(&path),
                format!(
                    "manifest generation_id `{}` does not match filename stem `{stem}`",
                    manifest.generation_id
                ),
            );
            continue;
        }
        let mut all_blobs_present = true;
        for record in &manifest.artifacts {
            let payload_sha = record.payload_digest.sha256.as_str();
            if !blob_file_exists(&blobs_dir, payload_sha) {
                all_blobs_present = false;
                report.push(
                    DoctorSeverity::Error,
                    "generations",
                    Some(&path),
                    format!("missing referenced payload blob `{payload_sha}`"),
                );
            }
        }
        if all_blobs_present {
            valid_ids.insert(manifest.generation_id);
        }
    }
    valid_ids
}

fn check_heads(
    v2_root: &Path,
    canonical_root: &Path,
    known_generations: &BTreeSet<GenerationId>,
    report: &mut CacheDoctorReport,
) {
    let heads_dir = v2_root.join(HEADS_DIR_NAME);
    let expected_dir = canonical_root.join(HEADS_DIR_NAME);
    if !check_contained_dir_readable(&heads_dir, canonical_root, &expected_dir, "heads", report) {
        return;
    }
    let Ok(entries) = fs::read_dir(&heads_dir) else {
        return;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let path = heads_dir.join(&file_name);
        let Some(stem) = name_str.strip_suffix(&format!(".{HEAD_EXTENSION}")) else {
            report.push(
                DoctorSeverity::Warning,
                "heads",
                Some(&path),
                "unexpected non-head file in heads/".to_owned(),
            );
            continue;
        };
        let route = match V2HeadRoute::new(stem) {
            Ok(route) => route,
            Err(err) => {
                report.push(
                    DoctorSeverity::Error,
                    "heads",
                    Some(&path),
                    format!("invalid head route filename `{stem}`: {err}"),
                );
                continue;
            }
        };
        let Some(text) = read_safe_utf8(
            &path,
            canonical_root,
            &expected_dir.join(&file_name),
            "heads",
            report,
        ) else {
            continue;
        };
        report.checked_heads = report.checked_heads.saturating_add(1);
        let head = match HeadPointerV2::from_canonical_json(&text) {
            Ok(head) => head,
            Err(err) => {
                report.push(
                    DoctorSeverity::Error,
                    "heads",
                    Some(&path),
                    format!("invalid v2 head pointer: {err}"),
                );
                continue;
            }
        };
        if let Some(declared_route) = head.route.as_deref()
            && declared_route != route.as_str()
        {
            report.push(
                DoctorSeverity::Error,
                "heads",
                Some(&path),
                format!(
                    "head route field `{declared_route}` does not match filename route `{route}`"
                ),
            );
        }
        if !known_generations.contains(&head.generation_id) {
            let gen_path = v2_root
                .join(GENERATIONS_DIR_NAME)
                .join(format!("{}.{GENERATION_EXTENSION}", head.generation_id));
            let msg = if gen_path.exists() {
                format!(
                    "head target generation `{}` failed validation or is missing blobs",
                    head.generation_id
                )
            } else {
                format!(
                    "head target generation manifest `{}` is missing",
                    head.generation_id
                )
            };
            report.push(DoctorSeverity::Error, "heads", Some(&path), msg);
        }
    }
}

fn check_blob_tree(
    store_dir: &Path,
    canonical_root: &Path,
    area: &'static str,
    allow_legacy_raw: bool,
    report: &mut CacheDoctorReport,
) -> (usize, usize) {
    let blobs_dir = store_dir.join(BLOBS_DIR_NAME);
    let Ok(expected_store) = fs::canonicalize(store_dir) else {
        return (0, 0);
    };
    let expected_blobs = expected_store.join(BLOBS_DIR_NAME);
    if !check_contained_dir_readable(&blobs_dir, canonical_root, &expected_blobs, area, report) {
        return (0, 0);
    }
    let mut checked = 0usize;
    let mut legacy_raw = 0usize;
    let Ok(shards) = fs::read_dir(&blobs_dir) else {
        return (0, 0);
    };
    for shard_res in shards {
        let Ok(shard_entry) = shard_res else {
            continue;
        };
        let shard_name = shard_entry.file_name();
        let Some(shard_str) = shard_name.to_str() else {
            continue;
        };
        let shard_dir = blobs_dir.join(&shard_name);
        if !is_valid_shard_name(shard_str) {
            report.push(
                DoctorSeverity::Warning,
                area,
                Some(&shard_dir),
                "unexpected entry in blobs/ directory".to_owned(),
            );
            continue;
        }
        let expected_shard = expected_blobs.join(&shard_name);
        if !check_contained_dir_readable(&shard_dir, canonical_root, &expected_shard, area, report)
        {
            continue;
        }
        let Ok(files) = fs::read_dir(&shard_dir) else {
            continue;
        };
        for file_res in files {
            let Ok(file_entry) = file_res else {
                continue;
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let path = shard_dir.join(&file_name);
            let Some(stem) = name_str.strip_suffix(&format!(".{BLOB_EXTENSION}")) else {
                report.push(
                    DoctorSeverity::Warning,
                    area,
                    Some(&path),
                    "unexpected non-blob file in shard directory".to_owned(),
                );
                continue;
            };
            if !is_sha256_hex_name(stem) {
                report.push(
                    DoctorSeverity::Error,
                    area,
                    Some(&path),
                    "blob filename stem is not 64-char lowercase SHA-256 hex".to_owned(),
                );
                continue;
            }
            if !stem.starts_with(shard_str) {
                report.push(
                    DoctorSeverity::Error,
                    area,
                    Some(&path),
                    format!("blob digest prefix does not match shard `{shard_str}`"),
                );
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            checked = checked.saturating_add(1);
            if verify_v2_blob_file(&path, stem, area, allow_legacy_raw, report) {
                legacy_raw = legacy_raw.saturating_add(1);
            }
        }
    }
    (checked, legacy_raw)
}

fn verify_v2_blob_file(
    path: &Path,
    expected_sha256: &str,
    area: &'static str,
    allow_legacy_raw: bool,
    report: &mut CacheDoctorReport,
) -> bool {
    let header = match inspect_v2_envelope_file(path) {
        Ok(header) => header,
        Err(err) => {
            if allow_legacy_raw
                && matches!(
                    err,
                    BlobEnvelopeError::BadMagic { .. } | BlobEnvelopeError::TruncatedHeader { .. }
                )
                && is_intact_legacy_raw_blob(path, expected_sha256)
            {
                return true;
            }
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("invalid v2 blob envelope: {err}"),
            );
            return false;
        }
    };
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("cannot open blob for verification: {err}"),
            );
            return false;
        }
    };
    let on_disk_len = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("cannot stat blob for verification: {err}"),
            );
            return false;
        }
    };
    let mut hasher = handroll::Sha256::new();
    let mut decoded_len = 0u64;
    if let Err(err) = stream_decode_v2_reader(
        &mut file,
        on_disk_len,
        BlobEnvelopeLimits::default(),
        Some(header.uncompressed_len),
        |chunk| {
            hasher.update(chunk);
            decoded_len = decoded_len.saturating_add(chunk.len() as u64);
        },
    ) {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            format!("v2 blob envelope decode failed: {err}"),
        );
        return false;
    }
    if decoded_len != header.uncompressed_len {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            format!(
                "decoded length {decoded_len} != header uncompressed_len {}",
                header.uncompressed_len
            ),
        );
        return false;
    }
    let actual_sha = hasher.finalize_hex();
    if actual_sha != expected_sha256 {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            format!("SHA-256 mismatch: expected `{expected_sha256}`, got `{actual_sha}`"),
        );
    }
    false
}

fn is_intact_legacy_raw_blob(path: &Path, expected_sha256: &str) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut prefix = [0u8; ENVELOPE_MAGIC.len()];
    let mut prefix_len = 0usize;
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; LEGACY_RAW_HASH_BUF_LEN];
    loop {
        let Ok(read) = file.read(&mut buf) else {
            return false;
        };
        if read == 0 {
            break;
        }
        if prefix_len < prefix.len() {
            let take = (prefix.len() - prefix_len).min(read);
            prefix[prefix_len..prefix_len + take].copy_from_slice(&buf[..take]);
            prefix_len += take;
        }
        hasher.update(&buf[..read]);
    }
    if prefix_len == ENVELOPE_MAGIC.len() && prefix == ENVELOPE_MAGIC {
        return false;
    }
    hasher.finalize_hex() == expected_sha256
}

fn check_outputs(v2_root: &Path, canonical_root: &Path, report: &mut CacheDoctorReport) {
    let outputs_dir = v2_root.join(OUTPUTS_DIR_NAME);
    let expected_outputs = canonical_root.join(OUTPUTS_DIR_NAME);
    if !check_contained_dir_readable(
        &outputs_dir,
        canonical_root,
        &expected_outputs,
        "outputs",
        report,
    ) {
        return;
    }

    let (output_blob_count, legacy_raw_blobs) =
        check_blob_tree(&outputs_dir, canonical_root, "outputs_blobs", true, report);
    report.checked_output_blobs = output_blob_count;
    if legacy_raw_blobs > 0 {
        let (noun, verb, pronoun) = if legacy_raw_blobs == 1 {
            ("blob", "predates", "it")
        } else {
            ("blobs", "predate", "them")
        };
        report.push(
            DoctorSeverity::Info,
            "outputs_blobs",
            Some(&outputs_dir.join(BLOBS_DIR_NAME)),
            format!(
                "{legacy_raw_blobs} intact legacy raw output {noun} {verb} the v2 FBRB envelope format and will miss/recompute; run `faber cache clean` to remove {pronoun}"
            ),
        );
    }

    let mut legacy_raw_indexes = 0usize;
    let index_dir = outputs_dir.join(OUTPUT_INDEX_DIR_NAME);
    let expected_index = expected_outputs.join(OUTPUT_INDEX_DIR_NAME);
    if check_contained_dir_readable(
        &index_dir,
        canonical_root,
        &expected_index,
        "outputs_index",
        report,
    ) && let Ok(entries) = fs::read_dir(&index_dir)
    {
        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let path = index_dir.join(&file_name);
            let Some(stem) = name_str.strip_suffix(".json") else {
                report.push(
                    DoctorSeverity::Warning,
                    "outputs_index",
                    Some(&path),
                    "unexpected non-JSON file in outputs/index/".to_owned(),
                );
                continue;
            };
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if !is_sha256_hex_name(stem) {
                report.push(
                    DoctorSeverity::Error,
                    "outputs_index",
                    Some(&path),
                    "output index filename stem is not 64-char lowercase SHA-256 hex".to_owned(),
                );
                continue;
            }
            report.checked_output_indexes = report.checked_output_indexes.saturating_add(1);
            validate_one_output_index(
                &outputs_dir,
                &expected_outputs,
                &path,
                stem,
                &mut legacy_raw_indexes,
                report,
            );
        }
    }
    if legacy_raw_indexes > 0 {
        let (noun, verb, pronoun) = if legacy_raw_indexes == 1 {
            ("entry", "references", "it")
        } else {
            ("entries", "reference", "them")
        };
        report.push(
            DoctorSeverity::Info,
            "outputs_index",
            Some(&index_dir),
            format!(
                "{legacy_raw_indexes} legacy output index {noun} {verb} pre-v2 raw output blobs and will miss/recompute; run `faber cache clean` to remove {pronoun}"
            ),
        );
    }

    check_tmp_dir(
        &outputs_dir.join(OUTPUT_TMP_DIR_NAME),
        canonical_root,
        &expected_outputs.join(OUTPUT_TMP_DIR_NAME),
        "outputs_tmp",
        false,
        report,
    );
}

#[cfg(feature = "hir-fhir")]
fn validate_one_output_index(
    outputs_dir: &Path,
    expected_outputs: &Path,
    index_path: &Path,
    stem: &str,
    legacy_raw_indexes: &mut usize,
    report: &mut CacheDoctorReport,
) {
    match super::ir_cache_output::validate_output_index_entry(
        outputs_dir,
        expected_outputs,
        index_path,
        stem,
    ) {
        Ok(super::ir_cache_output::OutputIndexAuditStatus::ValidV2) => {}
        Ok(super::ir_cache_output::OutputIndexAuditStatus::LegacyRaw) => {
            *legacy_raw_indexes = legacy_raw_indexes.saturating_add(1);
        }
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "outputs_index",
                Some(index_path),
                err,
            );
        }
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn validate_one_output_index(
    _outputs_dir: &Path,
    _expected_outputs: &Path,
    index_path: &Path,
    _stem: &str,
    _legacy_raw_indexes: &mut usize,
    report: &mut CacheDoctorReport,
) {
    report.push(
        DoctorSeverity::Info,
        "outputs_index",
        Some(index_path),
        "full output index validation requires the `hir-fhir` feature".to_owned(),
    );
}

fn check_wasm_fragments(v2_root: &Path, canonical_root: &Path, report: &mut CacheDoctorReport) {
    let frags_dir = v2_root.join(WASM_FRAGMENTS_DIR_NAME);
    let expected_frags = canonical_root.join(WASM_FRAGMENTS_DIR_NAME);
    if !check_contained_dir_readable(
        &frags_dir,
        canonical_root,
        &expected_frags,
        "wasm_fragments",
        report,
    ) {
        return;
    }
    let Ok(emitters) = fs::read_dir(&frags_dir) else {
        return;
    };
    for emitter_res in emitters {
        let Ok(emitter_entry) = emitter_res else {
            continue;
        };
        let emitter_name = emitter_entry.file_name();
        let Some(emitter_str) = emitter_name.to_str() else {
            continue;
        };
        let emitter_dir = frags_dir.join(&emitter_name);
        if !is_sha256_hex_name(emitter_str) {
            report.push(
                DoctorSeverity::Warning,
                "wasm_fragments",
                Some(&emitter_dir),
                "unexpected entry in wasm-fragments/ (expected 64-char emitter SHA-256 dir)"
                    .to_owned(),
            );
            continue;
        }
        let expected_emitter = expected_frags.join(&emitter_name);
        if !check_contained_dir_readable(
            &emitter_dir,
            canonical_root,
            &expected_emitter,
            "wasm_fragments",
            report,
        ) {
            continue;
        }
        let Ok(files) = fs::read_dir(&emitter_dir) else {
            continue;
        };
        for file_res in files {
            let Ok(file_entry) = file_res else {
                continue;
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let path = emitter_dir.join(&file_name);
            if name_str.contains(WASM_FRAGMENT_TMP_MARKER) {
                report.push(
                    DoctorSeverity::Warning,
                    "wasm_fragments",
                    Some(&path),
                    "stale wasm fragment temp file; clear with `faber cache gc` or `faber cache clean`".to_owned(),
                );
                continue;
            }
            let Some(stem) = name_str.strip_suffix(&format!(".{WASM_FRAGMENT_EXTENSION}")) else {
                report.push(
                    DoctorSeverity::Warning,
                    "wasm_fragments",
                    Some(&path),
                    "unexpected file in wasm-fragments emitter directory".to_owned(),
                );
                continue;
            };
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            report.checked_wasm_fragments = report.checked_wasm_fragments.saturating_add(1);
            validate_one_wasm_fragment(&path, stem, report);
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn validate_one_wasm_fragment(path: &Path, stem: &str, report: &mut CacheDoctorReport) {
    if !super::ir_cache_wasm_fragments::is_sha256_hex(stem) {
        report.push(
            DoctorSeverity::Error,
            "wasm_fragments",
            Some(path),
            "wasm fragment filename stem is not 64-char lowercase SHA-256 hex".to_owned(),
        );
        return;
    }
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "wasm_fragments",
                Some(path),
                format!("cannot read wasm fragment: {err}"),
            );
            return;
        }
    };
    if let Err(err) = super::ir_cache_wasm_fragments::validate_fwlf_bytes(
        &bytes,
        stem,
        radix_hir_fhir::SCHEMA_VERSION,
    ) {
        report.push(
            DoctorSeverity::Error,
            "wasm_fragments",
            Some(path),
            format!("invalid .fwlf fragment: {err}"),
        );
    }
}

#[cfg(not(feature = "hir-fhir"))]
fn validate_one_wasm_fragment(path: &Path, _stem: &str, report: &mut CacheDoctorReport) {
    report.push(
        DoctorSeverity::Info,
        "wasm_fragments",
        Some(path),
        "full .fwlf fragment validation requires the `hir-fhir` feature".to_owned(),
    );
}

fn check_llvm_fragments(v2_root: &Path, canonical_root: &Path, report: &mut CacheDoctorReport) {
    let frags_dir = v2_root.join(LLVM_FRAGMENTS_DIR_NAME);
    let expected_frags = canonical_root.join(LLVM_FRAGMENTS_DIR_NAME);
    if !check_contained_dir_readable(
        &frags_dir,
        canonical_root,
        &expected_frags,
        "llvm_fragments",
        report,
    ) {
        return;
    }
    let Ok(emitters) = fs::read_dir(&frags_dir) else {
        return;
    };
    for emitter_res in emitters {
        let Ok(emitter_entry) = emitter_res else {
            continue;
        };
        let emitter_name = emitter_entry.file_name();
        let Some(emitter_str) = emitter_name.to_str() else {
            continue;
        };
        let emitter_dir = frags_dir.join(&emitter_name);
        if !is_sha256_hex_name(emitter_str) {
            report.push(
                DoctorSeverity::Warning,
                "llvm_fragments",
                Some(&emitter_dir),
                "unexpected entry in llvm-fragments/ (expected 64-char emitter SHA-256 dir)"
                    .to_owned(),
            );
            continue;
        }
        let expected_emitter = expected_frags.join(&emitter_name);
        if !check_contained_dir_readable(
            &emitter_dir,
            canonical_root,
            &expected_emitter,
            "llvm_fragments",
            report,
        ) {
            continue;
        }
        let Ok(files) = fs::read_dir(&emitter_dir) else {
            continue;
        };
        for file_res in files {
            let Ok(file_entry) = file_res else {
                continue;
            };
            let file_name = file_entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let path = emitter_dir.join(&file_name);
            if name_str.contains(LLVM_FRAGMENT_TMP_MARKER) {
                report.push(
                    DoctorSeverity::Warning,
                    "llvm_fragments",
                    Some(&path),
                    "stale llvm fragment temp file; clear with `faber cache gc` or `faber cache clean`"
                        .to_owned(),
                );
                continue;
            }
            let Some(stem) = name_str.strip_suffix(&format!(".{LLVM_FRAGMENT_EXTENSION}")) else {
                report.push(
                    DoctorSeverity::Warning,
                    "llvm_fragments",
                    Some(&path),
                    "unexpected file in llvm-fragments emitter directory".to_owned(),
                );
                continue;
            };
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            report.checked_llvm_fragments = report.checked_llvm_fragments.saturating_add(1);
            validate_one_llvm_fragment(&path, stem, report);
        }
    }
}

fn validate_one_llvm_fragment(path: &Path, stem: &str, report: &mut CacheDoctorReport) {
    if !super::ir_cache_llvm_fragments::is_sha256_hex(stem) {
        report.push(
            DoctorSeverity::Error,
            "llvm_fragments",
            Some(path),
            "llvm fragment filename stem is not 64-char lowercase SHA-256 hex".to_owned(),
        );
        return;
    }
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                "llvm_fragments",
                Some(path),
                format!("cannot read llvm fragment: {err}"),
            );
            return;
        }
    };
    if let Err(err) = super::ir_cache_llvm_fragments::validate_llvm_bc_bytes(&bytes, stem) {
        report.push(
            DoctorSeverity::Error,
            "llvm_fragments",
            Some(path),
            format!("invalid .bc fragment: {err}"),
        );
    }
}

fn check_tmp_dir(
    dir: &Path,
    canonical_root: &Path,
    expected_dir: &Path,
    area: &'static str,
    check_stage_dirs: bool,
    report: &mut CacheDoctorReport,
) {
    if !check_contained_dir_readable(dir, canonical_root, expected_dir, area, report) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let path = dir.join(&file_name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let name_str = file_name.to_string_lossy();
        if check_stage_dirs
            && meta.file_type().is_dir()
            && name_str.starts_with(WASM_FRAG_STAGE_DIR_PREFIX)
        {
            report.push(
                DoctorSeverity::Warning,
                area,
                Some(&path),
                "orphaned wasm fragment staging directory; clear with `faber cache gc` or `faber cache clean`".to_owned(),
            );
        } else if check_stage_dirs
            && meta.file_type().is_dir()
            && name_str.starts_with(LLVM_FRAG_STAGE_DIR_PREFIX)
        {
            report.push(
                DoctorSeverity::Warning,
                area,
                Some(&path),
                "orphaned llvm fragment staging directory; clear with `faber cache gc` or `faber cache clean`".to_owned(),
            );
        } else {
            report.push(
                DoctorSeverity::Warning,
                area,
                Some(&path),
                "leftover temporary cache entry; clear with `faber cache gc` or `faber cache clean`".to_owned(),
            );
        }
    }
}

fn read_safe_utf8(
    path: &Path,
    canonical_root: &Path,
    expected_canonical: &Path,
    area: &'static str,
    report: &mut CacheDoctorReport,
) -> Option<String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("cannot stat file: {err}"),
            );
            return None;
        }
    };
    if meta.file_type().is_symlink() {
        return None;
    }
    if !meta.file_type().is_file() {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "expected regular file".to_owned(),
        );
        return None;
    }
    let Ok(canonical) = fs::canonicalize(path) else {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "cannot canonicalize file".to_owned(),
        );
        return None;
    };
    if canonical != expected_canonical || !canonical.starts_with(canonical_root) {
        report.push(
            DoctorSeverity::Error,
            area,
            Some(path),
            "file escapes canonical v2 store root".to_owned(),
        );
        return None;
    }
    match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(err) => {
            report.push(
                DoctorSeverity::Error,
                area,
                Some(path),
                format!("cannot read UTF-8 file: {err}"),
            );
            None
        }
    }
}

fn blob_file_exists(blobs_dir: &Path, sha256: &str) -> bool {
    if !is_sha256_hex_name(sha256) {
        return false;
    }
    let shard = &sha256[..SHARD_PREFIX_LEN];
    let path = blobs_dir
        .join(shard)
        .join(format!("{sha256}.{BLOB_EXTENSION}"));
    fs::symlink_metadata(&path)
        .is_ok_and(|meta| !meta.file_type().is_symlink() && meta.file_type().is_file())
}

fn is_valid_shard_name(name: &str) -> bool {
    name.len() == SHARD_PREFIX_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_sha256_hex_name(name: &str) -> bool {
    name.len() == 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
