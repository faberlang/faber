//! Capture genuine same-locale Rust HIR re-emission reference rows for a corpus suite.
//!
//! Consumes A1's deterministic [`inventory::run_inventory`] listing, configures `<repo_root>/native`
//! (or an explicit `--library-home` override) as the library home per file, builds an isolated
//! same-locale `format_session` via `faber_cli_core::commands::format::prepare_format_session`,
//! and invokes `radix::module::driver::faber_format::reemit_faber_staged` directly.
//!
//! Test-only files (`!has_program && has_test_section`) are recorded explicitly as
//! `test_only_deferred` without any fabricated empty-program payload. Emitted program bodies are
//! persisted as content-addressed UTF-8 blobs under `<out>/blobs/sha256/<prefix>/<sha256>.fab`,
//! completely separate from original frontmatter and section metadata.

#[cfg(test)]
#[path = "reference_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::{InventoryEntry, run_inventory};
use faber_cli_core::commands::format::prepare_format_session;
use faber_cli_core::library::reconfigure_library_home_for_input_with_override;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase, Severity};
use radix::module::driver::faber_format::{
    FaberReemitStage, ReemitGeneratorMode, StagedFaberReemitResult, reemit_faber_staged_with_mode,
};
use radix::module::driver::peel_raw_source;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema version written into every `reference.jsonl` row and `reference_summary.json`.
pub const REFERENCE_SCHEMA_VERSION: u32 = 1;

/// Outcome classification for one corpus file during reference capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceStatus {
    /// Source analysis, HIR-to-Faber emission, comment preservation, and revalidation all passed
    /// with no error diagnostics, and the raw generated program blob was stored.
    Emitted,
    /// Capture failed at an explicit stage; no success payload is attached.
    Failed,
    /// Test-only file (`!has_program && has_test_section`) deferred to A3 without fabricating an
    /// empty program output.
    TestOnlyDeferred,
}

impl ReferenceStatus {
    /// Return the stable lowercase string identifier for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Emitted => "emitted",
            Self::Failed => "failed",
            Self::TestOnlyDeferred => "test_only_deferred",
        }
    }
}

/// Exact pipeline stage reached for one corpus file during reference capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceStage {
    /// All stages completed cleanly.
    Complete,
    /// Preparation, session construction, or library/locale setup failed.
    Prepare,
    /// Input source analysis failed (or returned error diagnostics).
    SourceAnalysis,
    /// HIR-to-Faber code generation failed (or was disabled by probe).
    Emit,
    /// Inline comment preservation failed.
    CommentPreserve,
    /// Revalidation (reanalysis, spelling/type/HIR meaning, or structure) failed.
    Revalidate,
    /// Filesystem I/O or UTF-8 decoding failed.
    Io,
    /// Deferred test-only file (no program body to emit).
    TestOnly,
}

impl ReferenceStage {
    /// Return the stable lowercase string identifier for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Prepare => "prepare",
            Self::SourceAnalysis => "source_analysis",
            Self::Emit => "emit",
            Self::CommentPreserve => "comment_preserve",
            Self::Revalidate => "revalidate",
            Self::Io => "io",
            Self::TestOnly => "test_only",
        }
    }
}

impl From<FaberReemitStage> for ReferenceStage {
    fn from(stage: FaberReemitStage) -> Self {
        match stage {
            FaberReemitStage::Prepare => Self::Prepare,
            FaberReemitStage::SourceAnalysis => Self::SourceAnalysis,
            FaberReemitStage::Emit => Self::Emit,
            FaberReemitStage::CommentPreserve => Self::CommentPreserve,
            FaberReemitStage::Revalidate => Self::Revalidate,
            FaberReemitStage::Complete => Self::Complete,
        }
    }
}

/// Structured named argument captured from a compiler diagnostic (no prose dependency).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedDiagnosticArg {
    /// Static template key (for example `issue`, `expected`, `name`).
    pub name: String,
    /// Owned argument value.
    pub value: String,
}

/// Byte-offset source span captured from a compiler diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedSpan {
    /// Inclusive byte offset.
    pub start: u32,
    /// Exclusive byte offset.
    pub end: u32,
}

/// Machine-readable diagnostic record independent of localized message prose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedDiagnostic {
    /// Severity label (`"error"`, `"warning"`, or `"info"`).
    pub severity: String,
    /// Lowercase compiler phase label.
    pub phase: String,
    /// Static diagnostic code (if present).
    pub code: Option<String>,
    /// Central registry identifier (if present).
    pub diagnostic_id: Option<String>,
    /// First `issue` argument value (if present).
    pub issue: Option<String>,
    /// Ordered structured diagnostic arguments.
    pub args: Vec<RecordedDiagnosticArg>,
    /// Optional byte-offset span.
    pub span: Option<RecordedSpan>,
    /// Optional one-based physical line number.
    pub line: Option<u32>,
}

/// One deterministic row written to `reference.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceEntry {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated relative path (primary sort key, matching `inventory.jsonl`).
    pub path: String,
    /// Suite-relative corpus identifier.
    pub case_id: String,
    /// SHA-256 hex digest of the raw input file bytes.
    pub input_sha256: String,
    /// Resolved reader locale (`en`, `la`, etc.).
    pub locale: String,
    /// Whether a Faber program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Reference capture outcome.
    pub status: ReferenceStatus,
    /// Exact stage reached or failed.
    pub stage: ReferenceStage,
    /// Whether input semantic analysis ran.
    pub analysis_ran: bool,
    /// Whether the HIR-to-Faber generator step executed.
    pub generator_invoked: bool,
    /// Whether generator output was substituted by a probe rather than emitted by
    /// `FaberCodegen::generate`.
    #[serde(default)]
    pub generator_substituted: bool,
    /// Whether emitted-source reanalysis ran.
    pub reanalysis_ran: bool,
    /// Whether emitted-source reanalysis and preservation gates passed.
    pub reanalysis_passed: bool,
    /// SHA-256 hex digest of the original peeled program body (when peeled and not test-only).
    pub source_body_sha256: Option<String>,
    /// SHA-256 hex digest of the raw emitted program body (`None` unless `status == emitted`).
    pub raw_program_sha256: Option<String>,
    /// Byte length of the raw emitted program body (`None` unless `status == emitted`).
    pub raw_program_bytes: Option<usize>,
    /// Relative blob path under `--out` (`"blobs/sha256/<ab>/<sha256>.fab"`, `None` unless emitted).
    pub raw_program_blob: Option<String>,
    /// Whether the raw emitted program body differs from the original peeled body.
    pub body_changed_from_source: Option<bool>,
    /// Diagnostics emitted during `Prepare`, `SourceAnalysis`, or `Io`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Diagnostics emitted during `Emit`, `CommentPreserve`, or `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
    /// Underlying structured diagnostics captured when emitted-source preparation or reanalysis
    /// failed (for example beneath an `E0049` summary refusal).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reanalysis_diagnostics: Vec<RecordedDiagnostic>,
}

/// Deterministic summary written to `reference_summary.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceSummary {
    /// Schema version (`1`).
    pub schema: u32,
    /// Suite path label from inventory reconciliation.
    pub suite: String,
    /// Optional `--case` filter label.
    pub case_filter: Option<String>,
    /// Effective library-home directory label.
    pub library_home: String,
    /// Total rows recorded in `reference.jsonl`.
    pub total_count: usize,
    /// Row counts grouped by status string.
    pub counts_by_status: BTreeMap<String, usize>,
    /// Row counts grouped by stage string.
    pub counts_by_stage: BTreeMap<String, usize>,
    /// Row counts grouped by reader locale.
    pub counts_by_locale: BTreeMap<String, usize>,
    /// Count of emitted rows whose generated body differs from the original peeled body.
    pub body_changed_count: usize,
}

/// Complete in-memory output of a reference capture run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceOutput {
    /// Sorted per-case reference rows.
    pub entries: Vec<ReferenceEntry>,
    /// Deterministic aggregate summary.
    pub summary: ReferenceSummary,
    /// Content-addressed blobs keyed by relative blob path (`blobs/sha256/<ab>/<sha256>.fab`).
    pub blobs: BTreeMap<String, Vec<u8>>,
}

/// Run same-locale Rust HIR reference capture for `suite`, optionally narrowed to `case_filter`.
///
/// # Errors
///
/// Fails closed if `suite` or `library_home` cannot be resolved, inventory discovery fails,
/// any case path escapes its expected root, or duplicate rows are produced.
pub fn run_reference(
    suite: &Path,
    case_filter: Option<&Path>,
    library_home: Option<&Path>,
) -> Result<ReferenceOutput, String> {
    run_reference_with_mode(
        suite,
        case_filter,
        library_home,
        &ReemitGeneratorMode::Normal,
    )
}

/// Run reference capture under an explicit [`ReemitGeneratorMode`] probe (for anti-cheat tests).
///
/// # Errors
///
/// Same failure modes as [`run_reference`].
#[doc(hidden)]
pub fn run_reference_with_mode(
    suite: &Path,
    case_filter: Option<&Path>,
    library_home: Option<&Path>,
    generator_mode: &ReemitGeneratorMode,
) -> Result<ReferenceOutput, String> {
    let suite_abs = fs::canonicalize(suite)
        .map_err(|error| format!("cannot resolve suite {}: {error}", suite.display()))?;
    let repo_root = find_repo_root(&suite_abs);
    let library_home_abs = resolve_library_home(repo_root.as_deref(), library_home)?;
    let library_home_label =
        display_relative_path(&library_home_abs, repo_root.as_deref(), &suite_abs);

    let inventory = run_inventory(&suite_abs, case_filter)?;
    let cases_root_abs = resolve_cases_root(&suite_abs)?;

    let mut entries = Vec::with_capacity(inventory.entries.len());
    let mut blobs = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();

    for inv in &inventory.entries {
        if !seen_paths.insert(inv.path.as_str()) {
            return Err(format!("duplicate reference path detected: {}", inv.path));
        }
        let (entry, blob) = capture_single_entry(
            inv,
            repo_root.as_deref(),
            &cases_root_abs,
            &library_home_abs,
            generator_mode,
        )?;
        if let Some((rel_blob, bytes)) = blob {
            blobs.entry(rel_blob).or_insert(bytes);
        }
        entries.push(entry);
    }

    entries.sort_by(|left, right| left.path.cmp(&right.path));

    let mut counts_by_status = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut body_changed_count = 0usize;

    for entry in &entries {
        *counts_by_status
            .entry(entry.status.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_stage
            .entry(entry.stage.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(entry.locale.clone()).or_insert(0) += 1;
        if entry.body_changed_from_source == Some(true) {
            body_changed_count += 1;
        }
    }

    let summary = ReferenceSummary {
        schema: REFERENCE_SCHEMA_VERSION,
        suite: inventory.reconciliation.suite,
        case_filter: inventory.reconciliation.case_filter,
        library_home: library_home_label,
        total_count: entries.len(),
        counts_by_status,
        counts_by_stage,
        counts_by_locale,
        body_changed_count,
    };

    Ok(ReferenceOutput {
        entries,
        summary,
        blobs,
    })
}

/// Write `blobs/`, `reference.jsonl`, and `reference_summary.json` into `out_dir`, then verify
/// every written row against [`verify_reference_row_integrity`].
///
/// # Errors
///
/// Fails closed if creating directories, writing blobs/JSONL/summary, or integrity verification
/// fails.
pub fn write_reference_outputs(out_dir: &Path, output: &ReferenceOutput) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| {
        format!(
            "cannot create output directory {}: {error}",
            out_dir.display()
        )
    })?;

    for (rel_blob, bytes) in &output.blobs {
        let blob_path = out_dir.join(rel_blob);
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

    for entry in &output.entries {
        verify_reference_row_integrity(entry, out_dir)?;
    }

    let mut jsonl = String::new();
    for entry in &output.entries {
        let line = serde_json::to_string(entry).map_err(|error| {
            format!("failed to serialize reference row {}: {error}", entry.path)
        })?;
        jsonl.push_str(&line);
        jsonl.push('\n');
    }
    let jsonl_path = out_dir.join("reference.jsonl");
    fs::write(&jsonl_path, jsonl)
        .map_err(|error| format!("cannot write {}: {error}", jsonl_path.display()))?;

    let mut summary_json = serde_json::to_string_pretty(&output.summary)
        .map_err(|error| format!("failed to serialize reference summary: {error}"))?;
    summary_json.push('\n');
    let summary_path = out_dir.join("reference_summary.json");
    fs::write(&summary_path, summary_json)
        .map_err(|error| format!("cannot write {}: {error}", summary_path.display()))?;

    Ok(())
}

/// Verify anti-cheat and structural invariants for one `ReferenceEntry` and its backing blob.
///
/// Rejects:
/// - Wrong schema version.
/// - Any `emitted` row missing `analysis_ran && generator_invoked && reanalysis_ran &&
///   reanalysis_passed`, carrying an error diagnostic, missing hash/size/blob/source-hash fields,
///   using a malformed SHA-256 or non-canonical blob path, or whose on-disk blob is missing,
///   invalid UTF-8, wrong length, or hashes differently from `raw_program_sha256`.
/// - Any `failed` or `test_only_deferred` row carrying a success payload (`raw_program_sha256`,
///   `raw_program_bytes`, `raw_program_blob`, or `body_changed_from_source`).
/// - Any `test_only` row that is not recorded as `test_only_deferred` at stage `test_only` with
///   all execution flags false.
///
/// # Errors
///
/// Returns a descriptive error naming the violated invariant and case path.
pub fn verify_reference_row_integrity(
    entry: &ReferenceEntry,
    out_dir: &Path,
) -> Result<(), String> {
    if entry.schema != REFERENCE_SCHEMA_VERSION {
        return Err(format!(
            "{}: unexpected schema version {} (expected {REFERENCE_SCHEMA_VERSION})",
            entry.path, entry.schema
        ));
    }

    let has_success_payload = entry.raw_program_sha256.is_some()
        || entry.raw_program_bytes.is_some()
        || entry.raw_program_blob.is_some()
        || entry.body_changed_from_source.is_some();

    if entry.test_only {
        if entry.status != ReferenceStatus::TestOnlyDeferred {
            return Err(format!(
                "{}: test-only row must have status test_only_deferred, got {}",
                entry.path,
                entry.status.as_str()
            ));
        }
        if entry.stage != ReferenceStage::TestOnly {
            return Err(format!(
                "{}: test-only row must have stage test_only, got {}",
                entry.path,
                entry.stage.as_str()
            ));
        }
        if entry.analysis_ran
            || entry.generator_invoked
            || entry.generator_substituted
            || entry.reanalysis_ran
            || entry.reanalysis_passed
        {
            return Err(format!(
                "{}: test-only deferred row must have all execution flags false",
                entry.path
            ));
        }
        if has_success_payload {
            return Err(format!(
                "{}: test-only deferred row must not carry a success payload",
                entry.path
            ));
        }
        return Ok(());
    }

    match entry.status {
        ReferenceStatus::Emitted => {
            if entry.stage != ReferenceStage::Complete {
                return Err(format!(
                    "{}: emitted row must have stage complete, got {}",
                    entry.path,
                    entry.stage.as_str()
                ));
            }
            if entry.generator_substituted {
                return Err(format!(
                    "{}: emitted row must not have generator_substituted=true",
                    entry.path
                ));
            }
            if !(entry.analysis_ran
                && entry.generator_invoked
                && entry.reanalysis_ran
                && entry.reanalysis_passed)
            {
                return Err(format!(
                    "{}: emitted row missing required genuine-generation flags (analysis_ran={}, generator_invoked={}, generator_substituted={}, reanalysis_ran={}, reanalysis_passed={})",
                    entry.path,
                    entry.analysis_ran,
                    entry.generator_invoked,
                    entry.generator_substituted,
                    entry.reanalysis_ran,
                    entry.reanalysis_passed
                ));
            }
            if entry
                .source_diagnostics
                .iter()
                .chain(entry.post_source_diagnostics.iter())
                .any(|diag| diag.severity == "error")
            {
                return Err(format!(
                    "{}: emitted row must not contain error diagnostics",
                    entry.path
                ));
            }
            let sha = entry
                .raw_program_sha256
                .as_deref()
                .ok_or_else(|| format!("{}: emitted row missing raw_program_sha256", entry.path))?;
            if !is_sha256_hex(sha) {
                return Err(format!(
                    "{}: emitted row has invalid raw_program_sha256 '{sha}'",
                    entry.path
                ));
            }
            let source_sha = entry
                .source_body_sha256
                .as_deref()
                .ok_or_else(|| format!("{}: emitted row missing source_body_sha256", entry.path))?;
            if !is_sha256_hex(source_sha) {
                return Err(format!(
                    "{}: emitted row has invalid source_body_sha256 '{source_sha}'",
                    entry.path
                ));
            }
            let byte_len = entry
                .raw_program_bytes
                .ok_or_else(|| format!("{}: emitted row missing raw_program_bytes", entry.path))?;
            let blob_rel = entry
                .raw_program_blob
                .as_deref()
                .ok_or_else(|| format!("{}: emitted row missing raw_program_blob", entry.path))?;
            let expected_rel = blob_relative_path(sha);
            if blob_rel != expected_rel {
                return Err(format!(
                    "{}: emitted row blob path '{blob_rel}' does not match canonical '{expected_rel}'",
                    entry.path
                ));
            }
            let body_changed = entry.body_changed_from_source.ok_or_else(|| {
                format!(
                    "{}: emitted row missing body_changed_from_source",
                    entry.path
                )
            })?;
            let expected_changed = sha != source_sha;
            if body_changed != expected_changed {
                return Err(format!(
                    "{}: emitted row body_changed_from_source={body_changed} disagrees with hash comparison {expected_changed}",
                    entry.path
                ));
            }
            let blob_path = out_dir.join(blob_rel);
            let bytes = fs::read(&blob_path).map_err(|error| {
                format!(
                    "{}: cannot read emitted blob {}: {error}",
                    entry.path,
                    blob_path.display()
                )
            })?;
            std::str::from_utf8(&bytes).map_err(|error| {
                format!(
                    "{}: emitted blob {} is not valid UTF-8: {error}",
                    entry.path,
                    blob_path.display()
                )
            })?;
            if bytes.len() != byte_len {
                return Err(format!(
                    "{}: emitted blob byte length {} does not match recorded {byte_len}",
                    entry.path,
                    bytes.len()
                ));
            }
            let actual_sha = handroll::sha256_hex(&bytes);
            if actual_sha != sha {
                return Err(format!(
                    "{}: emitted blob sha256 {actual_sha} does not match recorded {sha}",
                    entry.path
                ));
            }
            Ok(())
        }
        ReferenceStatus::Failed => {
            if entry.stage == ReferenceStage::Complete || entry.stage == ReferenceStage::TestOnly {
                return Err(format!(
                    "{}: failed row must not have stage {}",
                    entry.path,
                    entry.stage.as_str()
                ));
            }
            if has_success_payload {
                return Err(format!(
                    "{}: failed row must not carry a success payload",
                    entry.path
                ));
            }
            Ok(())
        }
        ReferenceStatus::TestOnlyDeferred => Err(format!(
            "{}: non-test-only row must not have status test_only_deferred",
            entry.path
        )),
    }
}

/// Capture one inventory entry using an isolated per-case same-locale `format_session`.
fn capture_single_entry(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
    library_home_abs: &Path,
    generator_mode: &ReemitGeneratorMode,
) -> Result<(ReferenceEntry, Option<(String, Vec<u8>)>), String> {
    if inv.test_only {
        return Ok((
            ReferenceEntry {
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
                source_diagnostics: Vec::new(),
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            },
            None,
        ));
    }

    let canonical_path = resolve_entry_path(inv, repo_root, cases_root_abs)?;
    let raw_bytes = match fs::read(&canonical_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Ok((
                failed_io_entry(
                    inv,
                    format!("cannot read {}: {error}", canonical_path.display()),
                ),
                None,
            ));
        }
    };
    let source = match String::from_utf8(raw_bytes) {
        Ok(text) => text,
        Err(error) => {
            return Ok((
                failed_io_entry(inv, format!("file is not valid UTF-8: {error}")),
                None,
            ));
        }
    };

    let logical_name = canonical_path.display().to_string();
    let source_body_sha256 = peel_raw_source(&logical_name, &source)
        .ok()
        .map(|peeled| handroll::sha256_hex(peeled.body.as_bytes()));

    reconfigure_library_home_for_input_with_override(Some(library_home_abs), &canonical_path, true);

    let prepared = match prepare_format_session(&canonical_path, &source) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return Ok((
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
                    analysis_ran: false,
                    generator_invoked: false,
                    generator_substituted: false,
                    reanalysis_ran: false,
                    reanalysis_passed: false,
                    source_body_sha256,
                    raw_program_sha256: None,
                    raw_program_bytes: None,
                    raw_program_blob: None,
                    body_changed_from_source: None,
                    source_diagnostics: vec![record_diagnostic(&diagnostic)],
                    post_source_diagnostics: Vec::new(),
                    reanalysis_diagnostics: Vec::new(),
                },
                None,
            ));
        }
    };

    let Some(emit_pack) = prepared.session.config.locale_pack.clone() else {
        let diag = Diagnostic::from_id_bridged_with_message(
            DiagnosticId::Unresolved,
            "format session did not resolve a source locale pack",
        )
        .with_phase(DiagnosticPhase::Lex)
        .with_file(logical_name);
        return Ok((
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
                analysis_ran: false,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                source_body_sha256,
                raw_program_sha256: None,
                raw_program_bytes: None,
                raw_program_blob: None,
                body_changed_from_source: None,
                source_diagnostics: vec![record_diagnostic(&diag)],
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            },
            None,
        ));
    };

    let context_name = prepared.context_path.display().to_string();
    let staged = reemit_faber_staged_with_mode(
        &prepared.session,
        &emit_pack,
        &context_name,
        &source,
        generator_mode,
    );

    Ok(entry_from_staged(inv, source_body_sha256, staged))
}

/// Convert a [`StagedFaberReemitResult`] into a [`ReferenceEntry`] and optional blob payload.
fn entry_from_staged(
    inv: &InventoryEntry,
    source_body_sha256: Option<String>,
    staged: StagedFaberReemitResult,
) -> (ReferenceEntry, Option<(String, Vec<u8>)>) {
    let source_diagnostics: Vec<RecordedDiagnostic> = staged
        .source_diagnostics
        .iter()
        .map(record_diagnostic)
        .collect();
    let post_source_diagnostics: Vec<RecordedDiagnostic> = staged
        .post_source_diagnostics
        .iter()
        .map(record_diagnostic)
        .collect();
    let reanalysis_diagnostics: Vec<RecordedDiagnostic> = staged
        .reanalysis_diagnostics
        .iter()
        .map(record_diagnostic)
        .collect();
    let has_error = staged
        .source_diagnostics
        .iter()
        .chain(staged.post_source_diagnostics.iter())
        .any(Diagnostic::is_error);
    let genuinely_emitted = staged.stage == FaberReemitStage::Complete
        && !has_error
        && staged.analysis_ran
        && staged.generator_invoked
        && !staged.generator_substituted
        && staged.reanalysis_ran
        && staged.reanalysis_passed;

    if genuinely_emitted
        && let Some(output) = staged.output
        && let Some(source_sha) = source_body_sha256
    {
        let bytes = output.code.into_bytes();
        let sha = handroll::sha256_hex(&bytes);
        let byte_len = bytes.len();
        let blob_rel = blob_relative_path(&sha);
        let body_changed = sha != source_sha;
        return (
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
                analysis_ran: staged.analysis_ran,
                generator_invoked: staged.generator_invoked,
                generator_substituted: staged.generator_substituted,
                reanalysis_ran: staged.reanalysis_ran,
                reanalysis_passed: staged.reanalysis_passed,
                source_body_sha256: Some(source_sha),
                raw_program_sha256: Some(sha),
                raw_program_bytes: Some(byte_len),
                raw_program_blob: Some(blob_rel.clone()),
                body_changed_from_source: Some(body_changed),
                source_diagnostics,
                post_source_diagnostics,
                reanalysis_diagnostics,
            },
            Some((blob_rel, bytes)),
        );
    }

    let stage = if !staged.generator_invoked || staged.generator_substituted {
        if staged.stage == FaberReemitStage::Complete || staged.stage == FaberReemitStage::Emit {
            ReferenceStage::Emit
        } else {
            ReferenceStage::from(staged.stage)
        }
    } else if staged.stage == FaberReemitStage::Complete {
        ReferenceStage::Prepare
    } else {
        ReferenceStage::from(staged.stage)
    };
    (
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
            stage,
            analysis_ran: staged.analysis_ran,
            generator_invoked: staged.generator_invoked,
            generator_substituted: staged.generator_substituted,
            reanalysis_ran: staged.reanalysis_ran,
            reanalysis_passed: staged.reanalysis_passed,
            source_body_sha256,
            raw_program_sha256: None,
            raw_program_bytes: None,
            raw_program_blob: None,
            body_changed_from_source: None,
            source_diagnostics,
            post_source_diagnostics,
            reanalysis_diagnostics,
        },
        None,
    )
}

/// Build a structured I/O failure row with no success payload.
fn failed_io_entry(inv: &InventoryEntry, message: String) -> ReferenceEntry {
    let diag = Diagnostic::from_id_bridged_with_message(DiagnosticId::Unresolved, message)
        .with_phase(DiagnosticPhase::Lex)
        .with_file(inv.path.clone());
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
        source_diagnostics: vec![record_diagnostic(&diag)],
        post_source_diagnostics: Vec::new(),
        reanalysis_diagnostics: Vec::new(),
    }
}

/// Convert a compiler [`Diagnostic`] into a locale-independent structured record.
fn record_diagnostic(diagnostic: &Diagnostic) -> RecordedDiagnostic {
    let severity = match diagnostic.severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
    .to_owned();
    let args = diagnostic
        .args
        .iter()
        .map(|arg| RecordedDiagnosticArg {
            name: arg.name.to_owned(),
            value: arg.value.clone(),
        })
        .collect();
    let span = diagnostic.span.map(|span| RecordedSpan {
        start: span.start,
        end: span.end,
    });
    RecordedDiagnostic {
        severity,
        phase: diagnostic.phase.to_string(),
        code: diagnostic.code.map(str::to_owned),
        diagnostic_id: diagnostic.diagnostic_id.map(|id| id.to_string()),
        issue: diagnostic.issue().map(str::to_owned),
        args,
        span,
        line: diagnostic.line,
    }
}

/// Resolve the content-addressed relative blob path for a lowercase SHA-256 hex digest.
pub(crate) fn blob_relative_path(sha256: &str) -> String {
    let prefix = sha256.get(..2).unwrap_or("00");
    format!("blobs/sha256/{prefix}/{sha256}.fab")
}

/// Return true if `value` is exactly 64 lowercase hexadecimal ASCII characters.
pub(crate) fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Resolve the library home directory (`--library-home` override or `<repo_root>/native`).
pub(crate) fn resolve_library_home(
    repo_root: Option<&Path>,
    override_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let candidate = if let Some(dir) = override_dir {
        dir.to_path_buf()
    } else if let Some(root) = repo_root {
        root.join("native")
    } else {
        return Err(
            "cannot infer default library home without enclosing Git repository root; pass --library-home"
                .to_owned(),
        );
    };
    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "cannot resolve library home {}: {error}",
            candidate.display()
        )
    })?;
    if !canonical.is_dir() {
        return Err(format!(
            "library home is not a directory: {}",
            canonical.display()
        ));
    }
    Ok(canonical)
}

/// Resolve the suite's canonical `cases_dir` root from `corpus.toml`.
pub(crate) fn resolve_cases_root(suite_abs: &Path) -> Result<PathBuf, String> {
    let manifest = crate::read_suite_manifest(suite_abs).map_err(|error| error.message)?;
    fs::canonicalize(suite_abs.join(&manifest.cases_dir)).map_err(|error| {
        format!(
            "cannot resolve cases_dir {}: {error}",
            manifest.cases_dir.display()
        )
    })
}

/// Resolve one inventory entry's relative path back to a canonical file inside `cases_root_abs`.
pub(crate) fn resolve_entry_path(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
) -> Result<PathBuf, String> {
    let base = repo_root.unwrap_or(cases_root_abs);
    let candidate = base.join(&inv.path);
    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "{}: cannot resolve input {}: {error}",
            inv.case_id,
            candidate.display()
        )
    })?;
    if !canonical.starts_with(cases_root_abs) {
        return Err(format!(
            "{}: resolved input escapes cases root: {}",
            inv.case_id,
            canonical.display()
        ));
    }
    if !canonical.is_file() {
        return Err(format!(
            "{}: resolved input is not a regular file: {}",
            inv.case_id,
            canonical.display()
        ));
    }
    Ok(canonical)
}

/// Locate the nearest enclosing Git checkout root, if any.
pub(crate) fn find_repo_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

/// Format `path` relative to `repo_root` when present, otherwise relative to `fallback_root`.
pub(crate) fn display_relative_path(
    path: &Path,
    repo_root: Option<&Path>,
    fallback_root: &Path,
) -> String {
    if let Some(root) = repo_root
        && let Ok(relative) = path.strip_prefix(root)
    {
        return slash_path(relative);
    }
    if let Ok(relative) = path.strip_prefix(fallback_root) {
        return slash_path(relative);
    }
    slash_path(path)
}

/// Format a path with forward slashes for cross-platform determinism.
fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
