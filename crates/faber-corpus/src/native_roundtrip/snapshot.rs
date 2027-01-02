//! Reproducible Rust baseline persistence, integrity verification, and byte-level replay
//! comparison for the native-frontend roundtrip harness.
//!
//! Orchestrates A1 (`inventory`), A3 (`normalize`), and A4 (`outcome`) to capture a complete,
//! content-addressed, atomically staged snapshot directory:
//!
//! - `manifest.jsonl`: sorted A1 [`InventoryEntry`] rows (schema 1).
//! - `results.jsonl`: sorted per-case [`BaselineResultRow`] rows (schema 1), strictly aligned
//!   1-to-1 with `manifest.jsonl`.
//! - `blobs/sha256/<ab>/<sha256>.fab`: content-addressed UTF-8 artifacts (`raw_program`,
//!   `raw_test`, `reconstructed`, `canonical`).
//! - `snapshot.json`: deterministic comparable metadata (zero timestamps, zero timings, zero
//!   absolute filesystem paths).
//! - `run_meta.json`: volatile execution sidecar excluded from deterministic replay comparisons.

#[cfg(test)]
#[path = "snapshot_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::{
    INVENTORY_SCHEMA_VERSION, InventoryEntry, ReconciliationReport, run_inventory,
};
use crate::native_roundtrip::normalize::{
    BlobRef, CANONICAL_STYLE_LABEL, NormalizeStage, NormalizeStatus, SectionEmitFlags,
    canonicalize_document, emit_reference_sections_and_reconstruct, push_blob, verify_blob_ref,
};
use crate::native_roundtrip::outcome::{
    FABER_ROUTE, JudgedCaseOutcome, NormalizationOutcomeInput, NormalizationStatus,
    OUTCOME_SCHEMA_VERSION, OutcomeKind, judge_case_outcome,
};
use crate::native_roundtrip::reference::{
    REFERENCE_SCHEMA_VERSION, RecordedDiagnostic, ReferenceEntry, ReferenceStage, ReferenceStatus,
    display_relative_path, find_repo_root, is_sha256_hex, resolve_cases_root, resolve_entry_path,
    resolve_library_home,
};
use radix::module::driver::peel_raw_source;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Schema version written into `snapshot.json`, `results.jsonl`, and `run_meta.json`.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;

/// Filename for the deterministic inventory JSONL artifact.
pub const MANIFEST_FILE: &str = "manifest.jsonl";

/// Filename for the deterministic per-case result JSONL artifact.
pub const RESULTS_FILE: &str = "results.jsonl";

/// Filename for the deterministic comparable snapshot metadata artifact.
pub const SNAPSHOT_FILE: &str = "snapshot.json";

/// Filename for the volatile sidecar excluded from replay comparisons.
pub const RUN_META_FILE: &str = "run_meta.json";

/// Eligibility classification distinguishing clean reproducible baselines from diagnostic-only
/// failing captures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaselineEligibility {
    /// Clean tree, full suite, zero reconciliation discrepancies, and every case is `emitted` or
    /// `expected_reject`.
    EligibleGreen,
    /// Complete persisted run retained for diagnosis, blocked from serving as a green baseline.
    DiagnosticOnlyRed,
}

impl BaselineEligibility {
    /// Return the stable lowercase string identifier for this eligibility classification.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EligibleGreen => "eligible_green",
            Self::DiagnosticOnlyRed => "diagnostic_only_red",
        }
    }
}

/// Platform metadata recorded in `snapshot.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotPlatform {
    /// Operating system identifier from `std::env::consts::OS`.
    pub os: String,
    /// Architecture identifier from `std::env::consts::ARCH`.
    pub arch: String,
}

/// Frozen harness execution options recorded in `snapshot.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotOptions {
    /// Route name evaluated for source expectations (`"faber"`).
    pub route: String,
    /// Canonical formatter style label (`"canonical"`).
    pub canonical_style: String,
    /// Optional line-width override (`None` for frozen canonical mode).
    pub width: Option<usize>,
    /// Whether locale translation occurred (`false` for same-locale baseline).
    pub translate: bool,
}

impl SnapshotOptions {
    /// Return the frozen canonical same-locale option tuple.
    #[must_use]
    pub fn canonical_default() -> Self {
        Self {
            route: FABER_ROUTE.to_owned(),
            canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
            width: None,
            translate: false,
        }
    }
}

/// One deterministic row written to `results.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineResultRow {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated relative path matching `manifest.jsonl`.
    pub path: String,
    /// Suite-relative corpus identifier.
    pub case_id: String,
    /// SHA-256 hex digest of raw input file bytes.
    pub input_sha256: String,
    /// Resolved reader locale (`en`, `la`, etc.).
    pub locale: String,
    /// Whether a Faber program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Execution provenance for raw program emission (`None` if no program section or not run).
    pub program_flags: Option<SectionEmitFlags>,
    /// Execution provenance for raw `+++ faber test` emission (`None` if no test section or not run).
    pub test_flags: Option<SectionEmitFlags>,
    /// Content-addressed blob reference for the raw emitted program body.
    pub raw_program: Option<BlobRef>,
    /// Content-addressed blob reference for the raw emitted `+++ faber test` body.
    pub raw_test: Option<BlobRef>,
    /// Content-addressed blob reference for the reconstructed document `R`.
    pub reconstructed: Option<BlobRef>,
    /// Content-addressed blob reference for `canonical(R)`.
    pub canonical: Option<BlobRef>,
    /// Whether canonicalization genuinely re-emitted the program section.
    pub canonical_program_reemitted: bool,
    /// Whether canonicalization genuinely re-emitted the `+++ faber test` section.
    pub canonical_test_reemitted: bool,
    /// Non-fatal section warnings collected during reconstruction or canonicalization.
    pub section_warnings: Vec<RecordedDiagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
    /// Full A4 judged case outcome.
    pub judged: JudgedCaseOutcome,
}

/// Deterministic comparable snapshot metadata written to `snapshot.json`.
///
/// Contains zero timestamps, zero timings, and zero absolute filesystem paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotMetadata {
    /// Schema version (`1`).
    pub schema: u32,
    /// `true` only after every artifact and blob has been written and verified.
    pub complete: bool,
    /// Git commit SHA of the checkout (or `"unknown"` outside Git).
    pub git_revision: String,
    /// Whether the Git working tree had uncommitted changes when captured.
    pub git_dirty: bool,
    /// Repo-relative slash path of the corpus suite.
    pub suite: String,
    /// Git tree SHA of the suite path (or `manifest_sha256` fallback outside Git).
    pub suite_revision: String,
    /// Optional single-case filter path when `--case` was supplied.
    pub case_filter: Option<String>,
    /// SHA-256 hex digest of the harness executable (`std::env::current_exe()`).
    pub runner_binary_sha256: String,
    /// SHA-256 hex digest of `--formatter-bin` (or `runner_binary_sha256` when in-process).
    pub formatter_binary_sha256: String,
    /// Sorted Cargo features compiled into `faber-corpus`.
    pub cargo_features: Vec<String>,
    /// SHA-256 hex digest of `<repo_root>/bootstrap.toml`.
    pub bootstrap_pin_sha256: String,
    /// `[stage0].version` parsed from `bootstrap.toml`, if present.
    pub bootstrap_pin_version: Option<String>,
    /// `rustc --version` output string.
    pub toolchain: String,
    /// Host operating system and architecture.
    pub platform: SnapshotPlatform,
    /// Deterministic tree SHA-256 of `<repo_root>/locale/`.
    pub locale_content_sha256: String,
    /// Relative label for the effective library home (for example `"native"`).
    pub library_home: String,
    /// Deterministic tree SHA-256 of the effective library-home directory.
    pub library_content_sha256: String,
    /// Frozen harness options.
    pub options: SnapshotOptions,
    /// SHA-256 hex digest of `manifest.jsonl` bytes.
    pub manifest_sha256: String,
    /// SHA-256 hex digest of `results.jsonl` bytes.
    pub results_sha256: String,
    /// Deterministic digest over `(path, outcome, canonical_sha256)` for every result row.
    pub canonical_corpus_sha256: String,
    /// Inventory reconciliation summary from A1.
    pub reconciliation: ReconciliationReport,
    /// Row counts grouped by judged outcome string.
    pub counts_by_outcome: BTreeMap<String, usize>,
    /// Row counts grouped by reader locale.
    pub counts_by_locale: BTreeMap<String, usize>,
    /// Row counts grouped by underlying reference stage.
    pub counts_by_stage: BTreeMap<String, usize>,
    /// Baseline eligibility classification.
    pub eligibility: BaselineEligibility,
    /// Concrete deterministic reasons why the run is `diagnostic_only_red` (empty when green).
    pub eligibility_blockers: Vec<String>,
}

/// Volatile execution sidecar written to `run_meta.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunMetadata {
    /// Schema version (`1`).
    pub schema: u32,
    /// Total elapsed wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Per-case elapsed durations in milliseconds keyed by relative path.
    pub per_case_elapsed_ms: BTreeMap<String, u64>,
    /// Unix timestamp in seconds when capture started.
    pub started_unix_secs: u64,
    /// Absolute path of the final output directory.
    pub output_dir_abs: String,
    /// Absolute path of the enclosing Git repository root, if any.
    pub repo_root_abs: Option<String>,
    /// Absolute path of the runner executable.
    pub runner_exe_abs: String,
}

/// Options controlling [`capture_baseline`].
#[derive(Debug, Clone)]
pub struct BaselineOptions {
    /// Path to the corpus suite directory (must contain `corpus.toml`).
    pub suite: PathBuf,
    /// Destination directory for the persisted snapshot (must not already exist).
    pub out_dir: PathBuf,
    /// Optional exact repo-relative path to capture a single case.
    pub case_filter: Option<PathBuf>,
    /// Optional library-home override (defaults to `<repo_root>/native`).
    pub library_home: Option<PathBuf>,
    /// Optional external formatter binary path hashed into `formatter_binary_sha256`.
    pub formatter_bin: Option<PathBuf>,
    /// Number of parallel worker processes (`1` runs in-process sequentially).
    pub jobs: usize,
}

/// Summary returned after a successful [`capture_baseline`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineReport {
    /// Destination snapshot directory.
    pub out_dir: PathBuf,
    /// Persisted deterministic metadata.
    pub metadata: SnapshotMetadata,
    /// Number of cases written.
    pub case_count: usize,
}

/// Options controlling [`verify_snapshot`].
#[derive(Debug, Clone, Default)]
pub struct VerifyOptions {
    /// When `true`, check internal integrity and self-consistency only, skipping live runner,
    /// formatter, feature, option, bootstrap, locale, and library-home checks.
    pub offline: bool,
    /// Optional library-home override used when computing live `library_content_sha256`.
    pub library_home: Option<PathBuf>,
    /// Optional formatter binary path used when computing live `formatter_binary_sha256`.
    pub formatter_bin: Option<PathBuf>,
    /// Explicit expected runner binary SHA-256 override (primarily for tests).
    pub expected_runner_binary_sha256: Option<String>,
    /// Explicit expected formatter binary SHA-256 override (primarily for tests).
    pub expected_formatter_binary_sha256: Option<String>,
    /// Explicit expected Cargo feature list override (primarily for tests).
    pub expected_cargo_features: Option<Vec<String>>,
    /// Explicit expected harness options override (primarily for tests).
    pub expected_options: Option<SnapshotOptions>,
    /// Explicit expected `bootstrap.toml` SHA-256 override (primarily for tests).
    pub expected_bootstrap_pin_sha256: Option<String>,
    /// Explicit expected `locale/` tree SHA-256 override (primarily for tests).
    pub expected_locale_content_sha256: Option<String>,
    /// Explicit expected library-home tree SHA-256 override (primarily for tests).
    pub expected_library_content_sha256: Option<String>,
}

/// Summary returned after a successful [`verify_snapshot`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    /// Verified snapshot directory.
    pub baseline_dir: PathBuf,
    /// Verified deterministic metadata.
    pub metadata: SnapshotMetadata,
    /// Number of verified rows.
    pub case_count: usize,
    /// Number of unique verified content-addressed blobs.
    pub blob_count: usize,
    /// Whether live environment checks were skipped (`--offline`).
    pub offline: bool,
}

/// Capture a complete reproducible baseline snapshot atomically into `options.out_dir`.
///
/// Refuses to overwrite any existing `options.out_dir`. Stages all artifacts in a sibling
/// temporary directory, verifies internal integrity before renaming into place, and records
/// failing corpus cases cleanly as `diagnostic_only_red` without aborting persistence.
///
/// # Errors
///
/// Fails closed if `options.out_dir` already exists, suite/library/repo inputs cannot be
/// resolved, inventory discovery fails, blob collisions occur, staging verification fails, or
/// filesystem operations fail.
pub fn capture_baseline(options: &BaselineOptions) -> Result<BaselineReport, String> {
    if options.jobs == 0 {
        return Err("--jobs must be >= 1".to_owned());
    }
    if fs::symlink_metadata(&options.out_dir).is_ok() {
        return Err(format!(
            "refusing to overwrite existing output path: {}",
            options.out_dir.display()
        ));
    }

    let started = Instant::now();
    let started_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());

    let suite_abs = fs::canonicalize(&options.suite)
        .map_err(|error| format!("cannot resolve suite {}: {error}", options.suite.display()))?;
    let repo_root = find_repo_root(&suite_abs).ok_or_else(|| {
        format!(
            "suite {} must reside inside a Git repository checkout for baseline capture",
            suite_abs.display()
        )
    })?;
    let cases_root_abs = resolve_cases_root(&suite_abs)?;
    let library_home_abs = resolve_library_home(Some(&repo_root), options.library_home.as_deref())?;
    let library_home_label = relative_label(&library_home_abs, &repo_root, &suite_abs, "custom");

    let runner_exe = std::env::current_exe()
        .map_err(|error| format!("cannot resolve current runner executable: {error}"))?;
    let runner_binary_sha256 = sha256_file(&runner_exe)?;
    let formatter_binary_sha256 = match options.formatter_bin.as_deref() {
        Some(path) => sha256_file(path)?,
        None => runner_binary_sha256.clone(),
    };

    let (git_revision, git_dirty) = query_git_state(&repo_root);
    let suite_label = display_relative_path(&suite_abs, Some(&repo_root), &suite_abs);
    let (bootstrap_pin_sha256, bootstrap_pin_version) = read_bootstrap_pin(&repo_root)?;
    let toolchain = query_rustc_version()?;
    let locale_content_sha256 = hash_directory_tree(&repo_root.join("locale"))?;
    let library_content_sha256 = hash_directory_tree(&library_home_abs)?;
    let cargo_features = active_cargo_features();

    let inventory = run_inventory(&suite_abs, options.case_filter.as_deref())?;
    let manifest_bytes = serialize_jsonl(&inventory.entries, "manifest row")?;
    let output_dir_abs = absolutize_path(&options.out_dir)?;
    let parent = output_dir_abs.parent().ok_or_else(|| {
        format!(
            "output directory {} has no parent directory for atomic staging",
            output_dir_abs.display()
        )
    })?;

    let (mut rows, blobs, per_case_elapsed_ms) = if options.jobs > 1 && inventory.entries.len() > 1
    {
        fs::create_dir_all(parent).map_err(|error| {
            format!(
                "cannot create parent directory {}: {error}",
                parent.display()
            )
        })?;
        let shard_count = options.jobs.min(inventory.entries.len());
        crate::native_roundtrip::shard::run_parallel_shards(
            &runner_exe,
            &suite_abs,
            &library_home_abs,
            &manifest_bytes,
            &inventory.entries,
            shard_count,
            parent,
        )?
    } else {
        capture_rows_in_process(
            &inventory.entries,
            &repo_root,
            &cases_root_abs,
            &library_home_abs,
        )?
    };

    rows.sort_by(|left, right| left.path.cmp(&right.path));

    let results_bytes = serialize_jsonl(&rows, "result row")?;
    let manifest_sha256 = handroll::sha256_hex(&manifest_bytes);
    let results_sha256 = handroll::sha256_hex(&results_bytes);
    let canonical_corpus_sha256 = compute_canonical_corpus_sha256(&rows);
    let suite_revision =
        query_git_tree_sha(&repo_root, &suite_label).unwrap_or_else(|| manifest_sha256.clone());

    let (counts_by_outcome, counts_by_locale, counts_by_stage) = compute_row_counts(&rows);
    let (eligibility, eligibility_blockers) = compute_eligibility(
        git_dirty,
        inventory.reconciliation.case_filter.as_deref(),
        &inventory.reconciliation,
        &counts_by_outcome,
    );

    let metadata = SnapshotMetadata {
        schema: SNAPSHOT_SCHEMA_VERSION,
        complete: true,
        git_revision,
        git_dirty,
        suite: suite_label,
        suite_revision,
        case_filter: inventory.reconciliation.case_filter.clone(),
        runner_binary_sha256,
        formatter_binary_sha256,
        cargo_features,
        bootstrap_pin_sha256,
        bootstrap_pin_version,
        toolchain,
        platform: SnapshotPlatform {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
        },
        locale_content_sha256,
        library_home: library_home_label,
        library_content_sha256,
        options: SnapshotOptions::canonical_default(),
        manifest_sha256,
        results_sha256,
        canonical_corpus_sha256,
        reconciliation: inventory.reconciliation,
        counts_by_outcome,
        counts_by_locale,
        counts_by_stage,
        eligibility,
        eligibility_blockers,
    };

    let run_meta = RunMetadata {
        schema: SNAPSHOT_SCHEMA_VERSION,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        per_case_elapsed_ms,
        started_unix_secs,
        output_dir_abs: output_dir_abs.display().to_string(),
        repo_root_abs: Some(repo_root.display().to_string()),
        runner_exe_abs: runner_exe.display().to_string(),
    };

    fs::create_dir_all(parent).map_err(|error| {
        format!(
            "cannot create parent directory {}: {error}",
            parent.display()
        )
    })?;
    let base_name = output_dir_abs
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("baseline");
    let staging = tempfile::Builder::new()
        .prefix(&format!("{base_name}.staging-"))
        .tempdir_in(parent)
        .map_err(|error| {
            format!(
                "cannot create staging directory in {}: {error}",
                parent.display()
            )
        })?;
    let staging_path = staging.path().to_path_buf();

    write_staged_artifacts(
        &staging_path,
        &blobs,
        &manifest_bytes,
        &results_bytes,
        &metadata,
        &run_meta,
    )?;

    verify_snapshot(
        &staging_path,
        &VerifyOptions {
            offline: true,
            ..VerifyOptions::default()
        },
    )?;

    if fs::symlink_metadata(&options.out_dir).is_ok() {
        return Err(format!(
            "refusing to overwrite existing output path: {}",
            options.out_dir.display()
        ));
    }

    fs::rename(&staging_path, &options.out_dir).map_err(|error| {
        format!(
            "cannot rename staged snapshot {} into {}: {error}",
            staging_path.display(),
            options.out_dir.display()
        )
    })?;
    // The staging directory has been atomically moved to options.out_dir; prevent TempDir Drop
    // from trying to remove the old path.
    drop(staging.keep());

    Ok(BaselineReport {
        out_dir: options.out_dir.clone(),
        case_count: rows.len(),
        metadata,
    })
}

/// Verify internal integrity, row invariants, blob hashes, recomputed aggregates, and (unless
/// `options.offline`) live runner/formatter/environment consistency for a snapshot directory.
///
/// # Errors
///
/// Fails closed on any missing file, incomplete snapshot, invalid JSON/JSONL, schema mismatch,
/// hash mismatch, duplicate/unsorted/misaligned row, missing/corrupted blob, row invariant
/// violation, aggregate mismatch, eligibility mismatch, or live configuration mismatch.
pub fn verify_snapshot(
    baseline_dir: &Path,
    options: &VerifyOptions,
) -> Result<VerifyReport, String> {
    if !baseline_dir.is_dir() {
        return Err(format!(
            "baseline path is not a directory: {}",
            baseline_dir.display()
        ));
    }

    let snapshot_path = baseline_dir.join(SNAPSHOT_FILE);
    let snapshot_bytes = fs::read(&snapshot_path)
        .map_err(|error| format!("cannot read {}: {error}", snapshot_path.display()))?;
    let metadata: SnapshotMetadata = serde_json::from_slice(&snapshot_bytes)
        .map_err(|error| format!("invalid JSON in {}: {error}", snapshot_path.display()))?;
    if metadata.schema != SNAPSHOT_SCHEMA_VERSION {
        return Err(format!(
            "snapshot schema mismatch: got {}, expected {SNAPSHOT_SCHEMA_VERSION}",
            metadata.schema
        ));
    }
    if !metadata.complete {
        return Err("snapshot is incomplete (complete=false)".to_owned());
    }

    let manifest_path = baseline_dir.join(MANIFEST_FILE);
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|error| format!("cannot read {}: {error}", manifest_path.display()))?;
    let actual_manifest_sha = handroll::sha256_hex(&manifest_bytes);
    if actual_manifest_sha != metadata.manifest_sha256 {
        return Err(format!(
            "manifest.jsonl sha256 mismatch: actual {actual_manifest_sha} != recorded {}",
            metadata.manifest_sha256
        ));
    }

    let results_path = baseline_dir.join(RESULTS_FILE);
    let results_bytes = fs::read(&results_path)
        .map_err(|error| format!("cannot read {}: {error}", results_path.display()))?;
    let actual_results_sha = handroll::sha256_hex(&results_bytes);
    if actual_results_sha != metadata.results_sha256 {
        return Err(format!(
            "results.jsonl sha256 mismatch: actual {actual_results_sha} != recorded {}",
            metadata.results_sha256
        ));
    }

    let manifest_rows: Vec<InventoryEntry> = parse_jsonl(&manifest_bytes, MANIFEST_FILE)?;
    let result_rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;

    verify_manifest_rows(&manifest_rows)?;
    verify_result_rows(&result_rows)?;

    if manifest_rows.len() != result_rows.len() {
        return Err(format!(
            "manifest/results row count mismatch: manifest={} results={}",
            manifest_rows.len(),
            result_rows.len()
        ));
    }

    let mut verified_blobs = BTreeSet::new();
    for (inv, row) in manifest_rows.iter().zip(result_rows.iter()) {
        verify_row_alignment_and_invariants(inv, row, baseline_dir, &mut verified_blobs)?;
    }

    verify_snapshot_aggregates(&metadata, &manifest_rows, &result_rows)?;

    if !options.offline {
        verify_live_environment(baseline_dir, &metadata, options)?;
    }

    Ok(VerifyReport {
        baseline_dir: baseline_dir.to_path_buf(),
        case_count: result_rows.len(),
        blob_count: verified_blobs.len(),
        offline: options.offline,
        metadata,
    })
}

/// Verify both snapshots independently (offline internal integrity) and assert byte-for-byte
/// equality of `manifest.jsonl`, `results.jsonl`, `snapshot.json`, and every referenced blob.
///
/// Excludes volatile `run_meta.json`.
///
/// # Errors
///
/// Returns an error if either snapshot fails verification or any compared file or blob differs.
pub fn compare_snapshots(dir_a: &Path, dir_b: &Path) -> Result<(), String> {
    let offline = VerifyOptions {
        offline: true,
        ..VerifyOptions::default()
    };
    verify_snapshot(dir_a, &offline)
        .map_err(|error| format!("snapshot A ({}) invalid: {error}", dir_a.display()))?;
    verify_snapshot(dir_b, &offline)
        .map_err(|error| format!("snapshot B ({}) invalid: {error}", dir_b.display()))?;

    for filename in [MANIFEST_FILE, RESULTS_FILE, SNAPSHOT_FILE] {
        let bytes_a = fs::read(dir_a.join(filename))
            .map_err(|error| format!("cannot read {}/{filename}: {error}", dir_a.display()))?;
        let bytes_b = fs::read(dir_b.join(filename))
            .map_err(|error| format!("cannot read {}/{filename}: {error}", dir_b.display()))?;
        if bytes_a != bytes_b {
            return Err(format!(
                "{filename} differs between {} and {}",
                dir_a.display(),
                dir_b.display()
            ));
        }
    }

    let results_bytes = fs::read(dir_a.join(RESULTS_FILE))
        .map_err(|error| format!("cannot read {RESULTS_FILE}: {error}"))?;
    let rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;
    let mut blob_paths = BTreeSet::new();
    for row in &rows {
        for blob in present_blobs(row) {
            blob_paths.insert(blob.blob.as_str());
        }
    }

    for rel in blob_paths {
        let bytes_a = fs::read(dir_a.join(rel))
            .map_err(|error| format!("cannot read {}/{rel}: {error}", dir_a.display()))?;
        let bytes_b = fs::read(dir_b.join(rel))
            .map_err(|error| format!("cannot read {}/{rel}: {error}", dir_b.display()))?;
        if bytes_a != bytes_b {
            return Err(format!(
                "blob {rel} differs between {} and {}",
                dir_a.display(),
                dir_b.display()
            ));
        }
    }

    Ok(())
}

/// Capture one inventory row through A3 (`emit_reference_sections_and_reconstruct` +
/// `canonicalize_document`) and A4 (`judge_case_outcome`).
pub(super) fn capture_single_row(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
    library_home_abs: &Path,
) -> Result<(BaselineResultRow, Vec<(String, Vec<u8>)>), String> {
    let canonical_path = resolve_entry_path(inv, repo_root, cases_root_abs)?;
    let raw_bytes = match fs::read(&canonical_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            let reason = format!("cannot read {}: {error}", inv.path);
            let reference = ReferenceEntry {
                schema: REFERENCE_SCHEMA_VERSION,
                path: inv.path.clone(),
                case_id: inv.case_id.clone(),
                input_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                has_program: inv.has_program,
                has_test_section: inv.has_test_section,
                test_only: inv.test_only,
                status: ReferenceStatus::Failed,
                stage: ReferenceStage::Io,
                analysis_ran: false,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                source_body_sha256: None,
                raw_program_sha256: None,
                raw_program_bytes: None,
                raw_program_blob: None,
                body_changed_from_source: None,
                source_diagnostics: Vec::new(),
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            };
            let norm_input = NormalizationOutcomeInput {
                status: NormalizationStatus::HarnessFailure,
                stage: "io".to_owned(),
                reason: Some(reason),
                diagnostics: Vec::new(),
            };
            let judged = judge_case_outcome(inv, &reference, Some(&norm_input));
            return Ok((failed_empty_row(inv, None, None, judged), Vec::new()));
        }
    };
    let source = match String::from_utf8(raw_bytes) {
        Ok(text) => text,
        Err(error) => {
            let reason = format!("file is not valid UTF-8: {error}");
            let reference = ReferenceEntry {
                schema: REFERENCE_SCHEMA_VERSION,
                path: inv.path.clone(),
                case_id: inv.case_id.clone(),
                input_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                has_program: inv.has_program,
                has_test_section: inv.has_test_section,
                test_only: inv.test_only,
                status: ReferenceStatus::Failed,
                stage: ReferenceStage::Io,
                analysis_ran: false,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                source_body_sha256: None,
                raw_program_sha256: None,
                raw_program_bytes: None,
                raw_program_blob: None,
                body_changed_from_source: None,
                source_diagnostics: Vec::new(),
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            };
            let norm_input = NormalizationOutcomeInput {
                status: NormalizationStatus::HarnessFailure,
                stage: "io".to_owned(),
                reason: Some(reason),
                diagnostics: Vec::new(),
            };
            let judged = judge_case_outcome(inv, &reference, Some(&norm_input));
            return Ok((failed_empty_row(inv, None, None, judged), Vec::new()));
        }
    };

    let logical_name = canonical_path.display().to_string();
    let source_body_sha256 = if inv.test_only {
        None
    } else {
        peel_raw_source(&logical_name, &source)
            .ok()
            .map(|peeled| handroll::sha256_hex(peeled.body.as_bytes()))
    };

    let reconstructed =
        match emit_reference_sections_and_reconstruct(&canonical_path, &source, library_home_abs) {
            Ok(reconstructed) => reconstructed,
            Err(failure) => {
                let reference = ReferenceEntry {
                    schema: REFERENCE_SCHEMA_VERSION,
                    path: inv.path.clone(),
                    case_id: inv.case_id.clone(),
                    input_sha256: inv.input_sha256.clone(),
                    locale: inv.locale.clone(),
                    has_program: inv.has_program,
                    has_test_section: inv.has_test_section,
                    test_only: inv.test_only,
                    status: ReferenceStatus::Failed,
                    stage: reference_stage_from_normalize(failure.stage),
                    analysis_ran: failure
                        .program_flags
                        .is_some_and(|flags| flags.analysis_ran),
                    generator_invoked: failure
                        .program_flags
                        .is_some_and(|flags| flags.generator_invoked),
                    generator_substituted: false,
                    reanalysis_ran: failure
                        .program_flags
                        .is_some_and(|flags| flags.reanalysis_ran),
                    reanalysis_passed: failure
                        .program_flags
                        .is_some_and(|flags| flags.reanalysis_passed),
                    source_body_sha256,
                    raw_program_sha256: None,
                    raw_program_bytes: None,
                    raw_program_blob: None,
                    body_changed_from_source: None,
                    source_diagnostics: failure.source_diagnostics.clone(),
                    post_source_diagnostics: failure.post_source_diagnostics.clone(),
                    reanalysis_diagnostics: Vec::new(),
                };
                let norm_input = if inv.test_only
                    || matches!(
                        failure.status,
                        NormalizeStatus::HeaderOnlyRefused
                            | NormalizeStatus::RecoveryRefused
                            | NormalizeStatus::InvalidSections
                            | NormalizeStatus::ProtectedContent
                    )
                    || (failure.source_diagnostics.is_empty()
                        && failure.post_source_diagnostics.is_empty()
                        && failure.reason.is_some())
                {
                    let mut diagnostics = failure.source_diagnostics;
                    diagnostics.extend(failure.post_source_diagnostics);
                    Some(NormalizationOutcomeInput {
                        status: map_normalize_failure_status(failure.status),
                        stage: failure.stage.as_str().to_owned(),
                        reason: failure.reason.map(|reason| {
                            scrub_reason_paths(reason, &canonical_path, repo_root, &inv.path)
                        }),
                        diagnostics,
                    })
                } else {
                    None
                };
                let judged = judge_case_outcome(inv, &reference, norm_input.as_ref());
                return Ok((
                    failed_empty_row(inv, failure.program_flags, failure.test_flags, judged),
                    Vec::new(),
                ));
            }
        };

    let mut row_blobs = Vec::new();
    let raw_program_ref = reconstructed
        .raw_program
        .as_deref()
        .map(|text| push_blob(&mut row_blobs, text));
    let raw_test_ref = reconstructed
        .raw_test
        .as_deref()
        .map(|text| push_blob(&mut row_blobs, text));
    let reconstructed_ref = push_blob(&mut row_blobs, &reconstructed.reconstructed);

    let reference = build_emitted_reference_entry(
        inv,
        source_body_sha256,
        &reconstructed,
        raw_program_ref.as_ref(),
    );

    let mut section_warnings = reconstructed.warnings;
    let mut unknown_sections = reconstructed.unknown_sections;

    let (norm_input, canonical_candidate, canonical_program_reemitted, canonical_test_reemitted) =
        match canonicalize_document(
            &canonical_path,
            &reconstructed.reconstructed,
            library_home_abs,
        ) {
            Ok(canonical) => {
                section_warnings.extend(canonical.warnings);
                unknown_sections.extend(canonical.unknown_sections);
                let mut diagnostics = canonical.source_diagnostics;
                diagnostics.extend(canonical.post_source_diagnostics);
                let norm = NormalizationOutcomeInput {
                    status: NormalizationStatus::Succeeded,
                    stage: "canonicalize".to_owned(),
                    reason: None,
                    diagnostics,
                };
                let bytes = canonical.document.as_bytes().to_vec();
                let sha256 = handroll::sha256_hex(&bytes);
                let byte_len = bytes.len();
                let blob_rel = crate::native_roundtrip::reference::blob_relative_path(&sha256);
                let blob_ref = BlobRef {
                    sha256,
                    bytes: byte_len,
                    blob: blob_rel,
                };
                (
                    norm,
                    Some((blob_ref, bytes)),
                    canonical.program_reemitted,
                    canonical.test_reemitted,
                )
            }
            Err(failure) => {
                let mut diagnostics = failure.source_diagnostics;
                diagnostics.extend(failure.post_source_diagnostics);
                let norm = NormalizationOutcomeInput {
                    status: map_normalize_failure_status(failure.status),
                    stage: failure.stage.as_str().to_owned(),
                    reason: failure.reason.map(|reason| {
                        scrub_reason_paths(reason, &canonical_path, repo_root, &inv.path)
                    }),
                    diagnostics,
                };
                (norm, None, false, false)
            }
        };

    unknown_sections.sort();
    unknown_sections.dedup();

    let judged = judge_case_outcome(inv, &reference, Some(&norm_input));
    let allow_canonical = matches!(
        judged.outcome,
        OutcomeKind::Emitted | OutcomeKind::UnexpectedAccept
    );
    let (canonical_ref, out_prog_reemitted, out_test_reemitted) = if allow_canonical {
        if let Some((blob_ref, bytes)) = canonical_candidate {
            row_blobs.push((blob_ref.blob.clone(), bytes));
            (
                Some(blob_ref),
                canonical_program_reemitted,
                canonical_test_reemitted,
            )
        } else {
            (None, false, false)
        }
    } else {
        (None, false, false)
    };

    Ok((
        BaselineResultRow {
            schema: SNAPSHOT_SCHEMA_VERSION,
            path: inv.path.clone(),
            case_id: inv.case_id.clone(),
            input_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            has_program: inv.has_program,
            has_test_section: inv.has_test_section,
            test_only: inv.test_only,
            program_flags: reconstructed.program_flags,
            test_flags: reconstructed.test_flags,
            raw_program: raw_program_ref,
            raw_test: raw_test_ref,
            reconstructed: Some(reconstructed_ref),
            canonical: canonical_ref,
            canonical_program_reemitted: out_prog_reemitted,
            canonical_test_reemitted: out_test_reemitted,
            section_warnings,
            unknown_sections,
            judged,
        },
        row_blobs,
    ))
}

fn build_emitted_reference_entry(
    inv: &InventoryEntry,
    source_body_sha256: Option<String>,
    reconstructed: &crate::native_roundtrip::normalize::ReconstructedReference,
    raw_program_ref: Option<&BlobRef>,
) -> ReferenceEntry {
    if inv.test_only {
        return ReferenceEntry {
            schema: REFERENCE_SCHEMA_VERSION,
            path: inv.path.clone(),
            case_id: inv.case_id.clone(),
            input_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            has_program: inv.has_program,
            has_test_section: inv.has_test_section,
            test_only: true,
            status: ReferenceStatus::TestOnlyDeferred,
            stage: ReferenceStage::TestOnly,
            analysis_ran: false,
            generator_invoked: false,
            generator_substituted: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            source_body_sha256: None,
            raw_program_sha256: None,
            raw_program_bytes: None,
            raw_program_blob: None,
            body_changed_from_source: None,
            source_diagnostics: reconstructed.source_diagnostics.clone(),
            post_source_diagnostics: reconstructed.post_source_diagnostics.clone(),
            reanalysis_diagnostics: Vec::new(),
        };
    }

    let flags = reconstructed
        .program_flags
        .unwrap_or(SectionEmitFlags::NONE);
    if flags.all_passed()
        && let Some(prog_ref) = raw_program_ref
        && let Some(source_sha) = source_body_sha256
    {
        let body_changed = prog_ref.sha256 != source_sha;
        ReferenceEntry {
            schema: REFERENCE_SCHEMA_VERSION,
            path: inv.path.clone(),
            case_id: inv.case_id.clone(),
            input_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            has_program: inv.has_program,
            has_test_section: inv.has_test_section,
            test_only: false,
            status: ReferenceStatus::Emitted,
            stage: ReferenceStage::Complete,
            analysis_ran: flags.analysis_ran,
            generator_invoked: flags.generator_invoked,
            generator_substituted: false,
            reanalysis_ran: flags.reanalysis_ran,
            reanalysis_passed: flags.reanalysis_passed,
            source_body_sha256: Some(source_sha),
            raw_program_sha256: Some(prog_ref.sha256.clone()),
            raw_program_bytes: Some(prog_ref.bytes),
            raw_program_blob: Some(prog_ref.blob.clone()),
            body_changed_from_source: Some(body_changed),
            source_diagnostics: reconstructed.source_diagnostics.clone(),
            post_source_diagnostics: reconstructed.post_source_diagnostics.clone(),
            reanalysis_diagnostics: Vec::new(),
        }
    } else {
        ReferenceEntry {
            schema: REFERENCE_SCHEMA_VERSION,
            path: inv.path.clone(),
            case_id: inv.case_id.clone(),
            input_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            has_program: inv.has_program,
            has_test_section: inv.has_test_section,
            test_only: false,
            status: ReferenceStatus::Failed,
            stage: ReferenceStage::Prepare,
            analysis_ran: flags.analysis_ran,
            generator_invoked: flags.generator_invoked,
            generator_substituted: false,
            reanalysis_ran: flags.reanalysis_ran,
            reanalysis_passed: flags.reanalysis_passed,
            source_body_sha256,
            raw_program_sha256: None,
            raw_program_bytes: None,
            raw_program_blob: None,
            body_changed_from_source: None,
            source_diagnostics: reconstructed.source_diagnostics.clone(),
            post_source_diagnostics: reconstructed.post_source_diagnostics.clone(),
            reanalysis_diagnostics: Vec::new(),
        }
    }
}

fn failed_empty_row(
    inv: &InventoryEntry,
    program_flags: Option<SectionEmitFlags>,
    test_flags: Option<SectionEmitFlags>,
    judged: JudgedCaseOutcome,
) -> BaselineResultRow {
    BaselineResultRow {
        schema: SNAPSHOT_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        has_program: inv.has_program,
        has_test_section: inv.has_test_section,
        test_only: inv.test_only,
        program_flags,
        test_flags,
        raw_program: None,
        raw_test: None,
        reconstructed: None,
        canonical: None,
        canonical_program_reemitted: false,
        canonical_test_reemitted: false,
        section_warnings: Vec::new(),
        unknown_sections: Vec::new(),
        judged,
    }
}

const fn reference_stage_from_normalize(stage: NormalizeStage) -> ReferenceStage {
    match stage {
        NormalizeStage::Prepare
        | NormalizeStage::Reconstruct
        | NormalizeStage::Canonicalize
        | NormalizeStage::Complete => ReferenceStage::Prepare,
        NormalizeStage::SourceAnalysis => ReferenceStage::SourceAnalysis,
        NormalizeStage::Emit => ReferenceStage::Emit,
        NormalizeStage::CommentPreserve => ReferenceStage::CommentPreserve,
        NormalizeStage::Revalidate => ReferenceStage::Revalidate,
        NormalizeStage::Io => ReferenceStage::Io,
    }
}

const fn map_normalize_failure_status(status: NormalizeStatus) -> NormalizationStatus {
    match status {
        NormalizeStatus::Normalized => NormalizationStatus::Succeeded,
        NormalizeStatus::HeaderOnlyRefused => NormalizationStatus::HeaderOnly,
        NormalizeStatus::RecoveryRefused
        | NormalizeStatus::InvalidSections
        | NormalizeStatus::ProtectedContent => NormalizationStatus::UnsupportedDocument,
        NormalizeStatus::Failed => NormalizationStatus::Failed,
    }
}

fn write_staged_artifacts(
    staging_dir: &Path,
    blobs: &BTreeMap<String, Vec<u8>>,
    manifest_bytes: &[u8],
    results_bytes: &[u8],
    metadata: &SnapshotMetadata,
    run_meta: &RunMetadata,
) -> Result<(), String> {
    for (rel_blob, bytes) in blobs {
        let blob_path = staging_dir.join(rel_blob);
        if let Some(parent) = blob_path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!("cannot create blob directory {}: {error}", parent.display())
            })?;
        }
        if blob_path.exists() {
            let existing = fs::read(&blob_path).map_err(|error| {
                format!("cannot read existing blob {}: {error}", blob_path.display())
            })?;
            if existing != *bytes {
                return Err(format!(
                    "content-addressed blob collision at {}",
                    blob_path.display()
                ));
            }
        } else {
            fs::write(&blob_path, bytes)
                .map_err(|error| format!("cannot write blob {}: {error}", blob_path.display()))?;
        }
    }

    fs::write(staging_dir.join(MANIFEST_FILE), manifest_bytes)
        .map_err(|error| format!("cannot write {MANIFEST_FILE}: {error}"))?;
    fs::write(staging_dir.join(RESULTS_FILE), results_bytes)
        .map_err(|error| format!("cannot write {RESULTS_FILE}: {error}"))?;

    let mut snapshot_json = serde_json::to_string_pretty(metadata)
        .map_err(|error| format!("failed to serialize {SNAPSHOT_FILE}: {error}"))?;
    snapshot_json.push('\n');
    fs::write(staging_dir.join(SNAPSHOT_FILE), snapshot_json)
        .map_err(|error| format!("cannot write {SNAPSHOT_FILE}: {error}"))?;

    let mut run_meta_json = serde_json::to_string_pretty(run_meta)
        .map_err(|error| format!("failed to serialize {RUN_META_FILE}: {error}"))?;
    run_meta_json.push('\n');
    fs::write(staging_dir.join(RUN_META_FILE), run_meta_json)
        .map_err(|error| format!("cannot write {RUN_META_FILE}: {error}"))?;

    Ok(())
}

fn verify_manifest_rows(rows: &[InventoryEntry]) -> Result<(), String> {
    let mut prev_path: Option<&str> = None;
    let mut seen_paths = BTreeSet::new();
    let mut seen_case_ids = BTreeSet::new();
    for entry in rows {
        if entry.schema != INVENTORY_SCHEMA_VERSION {
            return Err(format!(
                "manifest {}: schema mismatch {} (expected {INVENTORY_SCHEMA_VERSION})",
                entry.path, entry.schema
            ));
        }
        if !seen_paths.insert(entry.path.as_str()) {
            return Err(format!("duplicate path in {MANIFEST_FILE}: {}", entry.path));
        }
        if !seen_case_ids.insert(entry.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in {MANIFEST_FILE}: {}",
                entry.case_id
            ));
        }
        if let Some(previous) = prev_path
            && entry.path.as_str() <= previous
        {
            return Err(format!(
                "{MANIFEST_FILE} is not strictly sorted: '{}' after '{previous}'",
                entry.path
            ));
        }
        prev_path = Some(entry.path.as_str());
    }
    Ok(())
}

fn verify_result_rows(rows: &[BaselineResultRow]) -> Result<(), String> {
    let mut prev_path: Option<&str> = None;
    let mut seen_paths = BTreeSet::new();
    let mut seen_case_ids = BTreeSet::new();
    for row in rows {
        if row.schema != SNAPSHOT_SCHEMA_VERSION {
            return Err(format!(
                "result {}: schema mismatch {} (expected {SNAPSHOT_SCHEMA_VERSION})",
                row.path, row.schema
            ));
        }
        if row.judged.schema != OUTCOME_SCHEMA_VERSION {
            return Err(format!(
                "result {}: judged schema mismatch {} (expected {OUTCOME_SCHEMA_VERSION})",
                row.path, row.judged.schema
            ));
        }
        if !seen_paths.insert(row.path.as_str()) {
            return Err(format!("duplicate path in {RESULTS_FILE}: {}", row.path));
        }
        if !seen_case_ids.insert(row.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in {RESULTS_FILE}: {}",
                row.case_id
            ));
        }
        if let Some(previous) = prev_path
            && row.path.as_str() <= previous
        {
            return Err(format!(
                "{RESULTS_FILE} is not strictly sorted: '{}' after '{previous}'",
                row.path
            ));
        }
        prev_path = Some(row.path.as_str());
    }
    Ok(())
}

fn verify_row_alignment_and_invariants(
    inv: &InventoryEntry,
    row: &BaselineResultRow,
    baseline_dir: &Path,
    verified_blobs: &mut BTreeSet<String>,
) -> Result<(), String> {
    if inv.path != row.path
        || inv.case_id != row.case_id
        || inv.input_sha256 != row.input_sha256
        || inv.locale != row.locale
        || inv.has_program != row.has_program
        || inv.has_test_section != row.has_test_section
        || inv.test_only != row.test_only
    {
        return Err(format!(
            "manifest/result mismatch at manifest='{}' result='{}'",
            inv.path, row.path
        ));
    }
    if row.judged.path != row.path
        || row.judged.case_id != row.case_id
        || row.judged.input_sha256 != row.input_sha256
        || row.judged.locale != row.locale
    {
        return Err(format!("{}: judged outcome identity mismatch", row.path));
    }

    for (label, blob_ref) in named_present_blobs(row) {
        verify_blob_ref(&row.path, label, blob_ref, baseline_dir)?;
        verified_blobs.insert(blob_ref.blob.clone());
    }

    match row.judged.outcome {
        OutcomeKind::Emitted => {
            if row.judged.normalization_status != Some(NormalizationStatus::Succeeded) {
                return Err(format!(
                    "{}: emitted row must have normalization_status=succeeded",
                    row.path
                ));
            }
            if !row.judged.source_errors.is_empty()
                || !row.judged.post_source_errors.is_empty()
                || !row.judged.normalization_errors.is_empty()
            {
                return Err(format!(
                    "{}: emitted row must not contain error diagnostics",
                    row.path
                ));
            }
            if row.has_program {
                let flags = row.program_flags.ok_or_else(|| {
                    format!("{}: emitted program row missing program_flags", row.path)
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted program row has incomplete program_flags",
                        row.path
                    ));
                }
                if row.raw_program.is_none() || !row.canonical_program_reemitted {
                    return Err(format!(
                        "{}: emitted program row missing raw_program or canonical_program_reemitted",
                        row.path
                    ));
                }
            } else if row.raw_program.is_some() || row.canonical_program_reemitted {
                return Err(format!(
                    "{}: non-program emitted row must not carry raw_program or canonical_program_reemitted",
                    row.path
                ));
            }
            if row.has_test_section {
                let flags = row
                    .test_flags
                    .ok_or_else(|| format!("{}: emitted test row missing test_flags", row.path))?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted test row has incomplete test_flags",
                        row.path
                    ));
                }
                if row.raw_test.is_none() || !row.canonical_test_reemitted {
                    return Err(format!(
                        "{}: emitted test row missing raw_test or canonical_test_reemitted",
                        row.path
                    ));
                }
            } else if row.raw_test.is_some() || row.canonical_test_reemitted {
                return Err(format!(
                    "{}: non-test emitted row must not carry raw_test or canonical_test_reemitted",
                    row.path
                ));
            }
            if row.reconstructed.is_none() || row.canonical.is_none() {
                return Err(format!(
                    "{}: emitted row missing reconstructed or canonical blob",
                    row.path
                ));
            }
        }
        OutcomeKind::UnexpectedAccept => {
            // Unexpectedly emitted rows may legitimately carry canonical blobs (already verified).
        }
        OutcomeKind::ExpectedReject
        | OutcomeKind::UnexpectedReject
        | OutcomeKind::CapabilityRefusal
        | OutcomeKind::MissingContext
        | OutcomeKind::UnsupportedDocument
        | OutcomeKind::InfrastructureFailure => {
            if row.canonical.is_some()
                || row.canonical_program_reemitted
                || row.canonical_test_reemitted
            {
                return Err(format!(
                    "{}: {} row must not carry canonical blob or reemitted flags",
                    row.path,
                    row.judged.outcome.as_str()
                ));
            }
        }
    }

    Ok(())
}

fn verify_snapshot_aggregates(
    metadata: &SnapshotMetadata,
    manifest_rows: &[InventoryEntry],
    result_rows: &[BaselineResultRow],
) -> Result<(), String> {
    let (counts_by_outcome, counts_by_locale, counts_by_stage) = compute_row_counts(result_rows);
    if counts_by_outcome != metadata.counts_by_outcome {
        return Err("snapshot counts_by_outcome mismatch against results.jsonl".to_owned());
    }
    if counts_by_locale != metadata.counts_by_locale {
        return Err("snapshot counts_by_locale mismatch against results.jsonl".to_owned());
    }
    if counts_by_stage != metadata.counts_by_stage {
        return Err("snapshot counts_by_stage mismatch against results.jsonl".to_owned());
    }
    let canonical_corpus_sha256 = compute_canonical_corpus_sha256(result_rows);
    if canonical_corpus_sha256 != metadata.canonical_corpus_sha256 {
        return Err(format!(
            "snapshot canonical_corpus_sha256 mismatch: actual {canonical_corpus_sha256} != recorded {}",
            metadata.canonical_corpus_sha256
        ));
    }
    if metadata.reconciliation.inventoried_count != manifest_rows.len() {
        return Err(format!(
            "snapshot reconciliation.inventoried_count {} != manifest length {}",
            metadata.reconciliation.inventoried_count,
            manifest_rows.len()
        ));
    }
    if metadata.reconciliation.counts_by_locale != counts_by_locale {
        return Err("snapshot reconciliation.counts_by_locale mismatch".to_owned());
    }
    let (expected_eligibility, expected_blockers) = compute_eligibility(
        metadata.git_dirty,
        metadata.case_filter.as_deref(),
        &metadata.reconciliation,
        &counts_by_outcome,
    );
    if metadata.eligibility != expected_eligibility
        || metadata.eligibility_blockers != expected_blockers
    {
        return Err(format!(
            "snapshot eligibility mismatch: recorded=({:?}, {:?}) expected=({:?}, {:?})",
            metadata.eligibility,
            metadata.eligibility_blockers,
            expected_eligibility,
            expected_blockers
        ));
    }
    if !is_sha256_hex(&metadata.runner_binary_sha256)
        || !is_sha256_hex(&metadata.formatter_binary_sha256)
        || !is_sha256_hex(&metadata.bootstrap_pin_sha256)
        || !is_sha256_hex(&metadata.locale_content_sha256)
        || !is_sha256_hex(&metadata.library_content_sha256)
    {
        return Err("snapshot metadata contains malformed SHA-256 digest".to_owned());
    }
    Ok(())
}

fn verify_live_environment(
    baseline_dir: &Path,
    metadata: &SnapshotMetadata,
    options: &VerifyOptions,
) -> Result<(), String> {
    let expected_runner = match options.expected_runner_binary_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let exe = std::env::current_exe()
                .map_err(|error| format!("cannot resolve current runner executable: {error}"))?;
            sha256_file(&exe)?
        }
    };
    if metadata.runner_binary_sha256 != expected_runner {
        return Err(format!(
            "runner_binary_sha256 mismatch: snapshot={} live={expected_runner}",
            metadata.runner_binary_sha256
        ));
    }

    let expected_formatter = match options.expected_formatter_binary_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => match options.formatter_bin.as_deref() {
            Some(path) => sha256_file(path)?,
            None => expected_runner,
        },
    };
    if metadata.formatter_binary_sha256 != expected_formatter {
        return Err(format!(
            "formatter_binary_sha256 mismatch: snapshot={} live={expected_formatter}",
            metadata.formatter_binary_sha256
        ));
    }

    let expected_features = options
        .expected_cargo_features
        .clone()
        .unwrap_or_else(active_cargo_features);
    if metadata.cargo_features != expected_features {
        return Err(format!(
            "cargo_features mismatch: snapshot={:?} live={expected_features:?}",
            metadata.cargo_features
        ));
    }

    let expected_options = options
        .expected_options
        .clone()
        .unwrap_or_else(SnapshotOptions::canonical_default);
    if metadata.options != expected_options {
        return Err(format!(
            "snapshot options mismatch: snapshot={:?} live={expected_options:?}",
            metadata.options
        ));
    }

    let needs_repo_root = options.expected_bootstrap_pin_sha256.is_none()
        || options.expected_locale_content_sha256.is_none()
        || (options.expected_library_content_sha256.is_none() && options.library_home.is_none());
    let repo_root = if needs_repo_root {
        let abs_dir = absolutize_path(baseline_dir)?;
        find_repo_root(&abs_dir).or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|cwd| find_repo_root(&cwd))
        })
    } else {
        None
    };

    let expected_bootstrap = match options.expected_bootstrap_pin_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let root = repo_root.as_deref().ok_or_else(|| {
                "cannot locate repository root for live bootstrap.toml check; pass --offline"
                    .to_owned()
            })?;
            read_bootstrap_pin(root)?.0
        }
    };
    if metadata.bootstrap_pin_sha256 != expected_bootstrap {
        return Err(format!(
            "bootstrap_pin_sha256 mismatch: snapshot={} live={expected_bootstrap}",
            metadata.bootstrap_pin_sha256
        ));
    }

    let expected_locale = match options.expected_locale_content_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let root = repo_root.as_deref().ok_or_else(|| {
                "cannot locate repository root for live locale/ check; pass --offline".to_owned()
            })?;
            hash_directory_tree(&root.join("locale"))?
        }
    };
    if metadata.locale_content_sha256 != expected_locale {
        return Err(format!(
            "locale_content_sha256 mismatch: snapshot={} live={expected_locale}",
            metadata.locale_content_sha256
        ));
    }

    let expected_library = match options.expected_library_content_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let lib_abs =
                resolve_library_home(repo_root.as_deref(), options.library_home.as_deref())?;
            hash_directory_tree(&lib_abs)?
        }
    };
    if metadata.library_content_sha256 != expected_library {
        return Err(format!(
            "library_content_sha256 mismatch: snapshot={} live={expected_library}",
            metadata.library_content_sha256
        ));
    }

    Ok(())
}

fn compute_row_counts(
    rows: &[BaselineResultRow],
) -> (
    BTreeMap<String, usize>,
    BTreeMap<String, usize>,
    BTreeMap<String, usize>,
) {
    let mut counts_by_outcome = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    for row in rows {
        *counts_by_outcome
            .entry(row.judged.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(row.locale.clone()).or_insert(0) += 1;
        *counts_by_stage
            .entry(row.judged.reference_stage.as_str().to_owned())
            .or_insert(0) += 1;
    }
    (counts_by_outcome, counts_by_locale, counts_by_stage)
}

fn compute_eligibility(
    git_dirty: bool,
    case_filter: Option<&str>,
    reconciliation: &ReconciliationReport,
    counts_by_outcome: &BTreeMap<String, usize>,
) -> (BaselineEligibility, Vec<String>) {
    let mut blockers = Vec::new();
    if git_dirty {
        blockers.push("dirty working tree".to_owned());
    }
    if case_filter.is_some() {
        blockers.push("partial --case filter".to_owned());
    }
    if !reconciliation.discrepancies.is_empty() {
        blockers.push(format!(
            "{} reconciliation discrepancy(ies)",
            reconciliation.discrepancies.len()
        ));
    }
    for (outcome, count) in counts_by_outcome {
        if *count > 0 && outcome != "emitted" && outcome != "expected_reject" {
            blockers.push(format!("{count} {outcome} case(s)"));
        }
    }
    let eligibility = if blockers.is_empty() {
        BaselineEligibility::EligibleGreen
    } else {
        BaselineEligibility::DiagnosticOnlyRed
    };
    (eligibility, blockers)
}

fn compute_canonical_corpus_sha256(rows: &[BaselineResultRow]) -> String {
    let mut buf = String::new();
    for row in rows {
        let canon_sha = row
            .canonical
            .as_ref()
            .map_or("none", |blob| blob.sha256.as_str());
        buf.push_str(&row.path);
        buf.push('\0');
        buf.push_str(row.judged.outcome.as_str());
        buf.push('\0');
        buf.push_str(canon_sha);
        buf.push('\n');
    }
    handroll::sha256_hex(buf.as_bytes())
}

fn named_present_blobs(row: &BaselineResultRow) -> Vec<(&'static str, &BlobRef)> {
    let mut out = Vec::new();
    if let Some(blob) = row.raw_program.as_ref() {
        out.push(("raw_program", blob));
    }
    if let Some(blob) = row.raw_test.as_ref() {
        out.push(("raw_test", blob));
    }
    if let Some(blob) = row.reconstructed.as_ref() {
        out.push(("reconstructed", blob));
    }
    if let Some(blob) = row.canonical.as_ref() {
        out.push(("canonical", blob));
    }
    out
}

fn present_blobs(row: &BaselineResultRow) -> Vec<&BlobRef> {
    let mut out = Vec::new();
    if let Some(blob) = row.raw_program.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.raw_test.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.reconstructed.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.canonical.as_ref() {
        out.push(blob);
    }
    out
}

fn capture_rows_in_process(
    entries: &[InventoryEntry],
    repo_root: &Path,
    cases_root_abs: &Path,
    library_home_abs: &Path,
) -> Result<
    (
        Vec<BaselineResultRow>,
        BTreeMap<String, Vec<u8>>,
        BTreeMap<String, u64>,
    ),
    String,
> {
    let mut rows = Vec::with_capacity(entries.len());
    let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut per_case_elapsed_ms = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();

    for inv in entries {
        if !seen_paths.insert(inv.path.as_str()) {
            return Err(format!("duplicate baseline path detected: {}", inv.path));
        }
        let case_started = Instant::now();
        let (row, row_blobs) =
            capture_single_row(inv, Some(repo_root), cases_root_abs, library_home_abs)?;
        let elapsed = u64::try_from(case_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        per_case_elapsed_ms.insert(inv.path.clone(), elapsed);
        for (rel, bytes) in row_blobs {
            if let Some(existing) = blobs.get(&rel)
                && *existing != bytes
            {
                return Err(format!("content-addressed blob collision for {rel}"));
            }
            blobs.entry(rel).or_insert(bytes);
        }
        rows.push(row);
    }

    Ok((rows, blobs, per_case_elapsed_ms))
}

fn scrub_reason_paths(
    reason: String,
    canonical_path: &Path,
    repo_root: Option<&Path>,
    relative_path: &str,
) -> String {
    let mut out = reason.replace(&canonical_path.display().to_string(), relative_path);
    if let Some(root) = repo_root {
        let root_str = root.display().to_string();
        let with_slash = if root_str.ends_with('/') {
            root_str.clone()
        } else {
            format!("{root_str}/")
        };
        out = out.replace(&with_slash, "");
        out = out.replace(&root_str, ".");
    }
    out
}

pub(super) fn serialize_jsonl<T: Serialize>(rows: &[T], label: &str) -> Result<Vec<u8>, String> {
    let mut out = String::new();
    for row in rows {
        let line = serde_json::to_string(row)
            .map_err(|error| format!("failed to serialize {label}: {error}"))?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out.into_bytes())
}

pub(super) fn parse_jsonl<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    file_name: &str,
) -> Result<Vec<T>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| format!("{file_name} is not valid UTF-8: {error}"))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.is_empty() {
            return Err(format!(
                "{file_name} contains unexpected empty line at line {}",
                index + 1
            ));
        }
        let parsed: T = serde_json::from_str(line).map_err(|error| {
            format!("invalid JSON in {file_name} at line {}: {error}", index + 1)
        })?;
        rows.push(parsed);
    }
    Ok(rows)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    Ok(handroll::sha256_hex(&bytes))
}

fn read_bootstrap_pin(repo_root: &Path) -> Result<(String, Option<String>), String> {
    let path = repo_root.join("bootstrap.toml");
    let bytes =
        fs::read(&path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let sha = handroll::sha256_hex(&bytes);
    let version = std::str::from_utf8(&bytes)
        .ok()
        .and_then(|text| toml::from_str::<toml::Value>(text).ok())
        .and_then(|value| {
            value
                .get("stage0")
                .and_then(|stage0| stage0.get("version"))
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
        });
    Ok((sha, version))
}

fn query_git_state(repo_root: &Path) -> (String, bool) {
    let rev = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map_or_else(|| "unknown".to_owned(), |text| text.trim().to_owned());
    let dirty = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .is_some_and(|output| !output.stdout.is_empty());
    (rev, dirty)
}

fn query_git_tree_sha(repo_root: &Path, suite_rel: &str) -> Option<String> {
    let spec = format!("HEAD:{suite_rel}");
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", &spec])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
}

fn query_rustc_version() -> Result<String, String> {
    let output = Command::new("rustc")
        .arg("--version")
        .output()
        .map_err(|error| format!("cannot invoke rustc --version: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "rustc --version failed with status {}",
            output.status
        ));
    }
    let text = String::from_utf8(output.stdout)
        .map_err(|error| format!("rustc --version output is not valid UTF-8: {error}"))?;
    Ok(text.trim().to_owned())
}

fn hash_directory_tree(root: &Path) -> Result<String, String> {
    let canonical = fs::canonicalize(root)
        .map_err(|error| format!("cannot resolve directory {}: {error}", root.display()))?;
    if !canonical.is_dir() {
        return Err(format!("path is not a directory: {}", canonical.display()));
    }
    let mut files = Vec::new();
    collect_tree_files(&canonical, &canonical, &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let mut buf = String::new();
    for (rel, sha) in files {
        buf.push_str(&rel);
        buf.push('\0');
        buf.push_str(&sha);
        buf.push('\n');
    }
    Ok(handroll::sha256_hex(buf.as_bytes()))
}

fn collect_tree_files(
    dir: &Path,
    root: &Path,
    out: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let mut entries = fs::read_dir(dir)
        .map_err(|error| format!("cannot read directory {}: {error}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("cannot iterate directory {}: {error}", dir.display()))?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        if name == ".git" || name == "target" {
            continue;
        }
        let path = entry.path();
        let meta = fs::metadata(&path)
            .map_err(|error| format!("cannot stat {}: {error}", path.display()))?;
        if meta.is_dir() {
            collect_tree_files(&path, root, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|error| format!("cannot relativize {}: {error}", path.display()))?
                .to_string_lossy()
                .replace('\\', "/");
            let sha = sha256_file(&path)?;
            out.push((rel, sha));
        }
    }
    Ok(())
}

fn relative_label(path: &Path, repo_root: &Path, suite_abs: &Path, fallback: &str) -> String {
    if let Ok(rel) = path.strip_prefix(repo_root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let Ok(rel) = path.strip_prefix(suite_abs) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(fallback)
        .to_owned()
}

fn absolutize_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        let cwd = std::env::current_dir()
            .map_err(|error| format!("cannot determine current directory: {error}"))?;
        Ok(cwd.join(path))
    }
}

fn active_cargo_features() -> Vec<String> {
    let mut features = Vec::new();
    for (enabled, name) in [
        (cfg!(feature = "corpus-rust"), "corpus-rust"),
        (cfg!(feature = "device"), "device"),
        (cfg!(feature = "device-runtime"), "device-runtime"),
        (cfg!(feature = "full-targets"), "full-targets"),
        (cfg!(feature = "hir-faber"), "hir-faber"),
        (cfg!(feature = "hir-fhir"), "hir-fhir"),
        (cfg!(feature = "kir"), "kir"),
        (cfg!(feature = "kir-amdgcn"), "kir-amdgcn"),
        (cfg!(feature = "kir-amdgcn-direct"), "kir-amdgcn-direct"),
        (cfg!(feature = "lir"), "lir"),
        (cfg!(feature = "mir-clif"), "mir-clif"),
        (cfg!(feature = "mir-fmir"), "mir-fmir"),
        (cfg!(feature = "mir-metal"), "mir-metal"),
        (
            cfg!(feature = "prebuilt-clif-runtime"),
            "prebuilt-clif-runtime",
        ),
        (cfg!(feature = "private-tests"), "private-tests"),
        (cfg!(feature = "run"), "run"),
        (cfg!(feature = "test-device"), "test-device"),
    ] {
        if enabled {
            features.push(name.to_owned());
        }
    }
    features.sort();
    features
}
