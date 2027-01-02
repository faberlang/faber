//! Independent fault controls and the test-only checked HIR mutation probe for native-frontend
//! roundtrip self-checking.
//!
//! Consumes A6 raw blobs, inventory records, and judged outcomes (`inventory`, `normalize`,
//! `outcome`, `reference`, `snapshot`) without importing any B1/B2 modules. Produces named control
//! mutations paired with their expected failure category for `#5263` (`self-check --baseline DIR
//! --out DIR`) and a reusable HIR scalar-return mutation probe (`3 -> 4` on one designated
//! function while keeping an unrelated control fixed) for `#5038` and `#5045`.

#[cfg(test)]
#[path = "controls_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::InventoryEntry;
use crate::native_roundtrip::normalize::BlobRef;
use crate::native_roundtrip::outcome::{JudgedCaseOutcome, OutcomeKind, judge_case_outcome};
use crate::native_roundtrip::reference::{
    REFERENCE_SCHEMA_VERSION, ReferenceEntry, ReferenceStatus, blob_relative_path, is_sha256_hex,
};
use crate::native_roundtrip::snapshot::{
    BaselineResultRow, MANIFEST_FILE, RESULTS_FILE, SNAPSHOT_FILE, SnapshotMetadata, VerifyOptions,
    verify_snapshot,
};
use faber_cli_core::commands::format::prepare_format_session;
use faber_cli_core::library::reconfigure_library_home_for_input_with_override;
use radix::Target;
use radix::codegen::faber::{FaberCodegen, LocaleKeywordBridge};
use radix::hir::presentation_witness::normalize_presentation_witnesses;
use radix::hir::{
    HirBlock, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirModule,
    HirStatementKind,
};
use radix::lexer::Interner;
use radix::locale::KeywordSurface;
use radix::module::diagnostics::{Diagnostic, DiagnosticId};
use radix::module::driver::{
    AnalyzeRequest, FormatStyle, analyze_source, peel_raw_source, split_frontmatter,
};
use radix::program::prepare_program_module_for_name;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema version written into control manifests and HIR mutation probe reports.
pub const CONTROLS_SCHEMA_VERSION: u32 = 1;

/// Repository-relative path to the dedicated HIR mutation probe fixture.
pub const HIR_MUTATION_PROBE_FIXTURE_REL: &str =
    "crates/faber-corpus/fixtures/native_roundtrip/hir_mutation_probe.fab";

/// Synthetic repo-relative path used for the `extra_row` control mutation.
pub const SYNTHETIC_EXTRA_ROW_PATH: &str = "corpus/reference/__synthetic_extra_control__.fab";

/// Synthetic `case_id` used for the `extra_row` control mutation.
pub const SYNTHETIC_EXTRA_ROW_CASE_ID: &str = "__synthetic_extra_control__.fab";

/// Default deadline (milliseconds) attached to the `timeout` transport fault control.
pub const DEFAULT_TIMEOUT_DEADLINE_MS: u64 = 1_000;

/// Default signal label attached to the `interrupted` transport fault control.
pub const DEFAULT_INTERRUPTED_SIGNAL: &str = "SIGINT";

/// Named fault-control case produced from A6 baseline blobs and outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    /// Unmutated baseline control that must pass with no failure.
    Clean,
    /// Single decimal value changed inside the Faber body with identical byte length and layout.
    ChangedValueSameLayout,
    /// Frontmatter/header-only document with the `+++ faber` program body removed.
    HeaderOnlyReturn,
    /// Reject case whose observed diagnostic code differs from the baseline diagnostic.
    WrongDiagnostic,
    /// Result row carrying a stale SHA-256 digest while actual blob bytes remain unchanged.
    StaleHash,
    /// Manifest/result row set missing one baseline row.
    DroppedRow,
    /// Manifest/result row set containing one extra synthetic row absent from baseline.
    ExtraRow,
    /// Output echoing original input source bytes verbatim instead of emitting from HIR.
    SourceEcho,
    /// Transport execution that exceeded its deadline.
    Timeout,
    /// Transport execution terminated by signal / interruption.
    Interrupted,
}

impl ControlKind {
    /// All supported control kinds in canonical deterministic order.
    pub const ALL: &'static [Self] = &[
        Self::Clean,
        Self::ChangedValueSameLayout,
        Self::HeaderOnlyReturn,
        Self::WrongDiagnostic,
        Self::StaleHash,
        Self::DroppedRow,
        Self::ExtraRow,
        Self::SourceEcho,
        Self::Timeout,
        Self::Interrupted,
    ];

    /// Return the stable lowercase identifier for this control kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::ChangedValueSameLayout => "changed_value_same_layout",
            Self::HeaderOnlyReturn => "header_only_return",
            Self::WrongDiagnostic => "wrong_diagnostic",
            Self::StaleHash => "stale_hash",
            Self::DroppedRow => "dropped_row",
            Self::ExtraRow => "extra_row",
            Self::SourceEcho => "source_echo",
            Self::Timeout => "timeout",
            Self::Interrupted => "interrupted",
        }
    }

    /// Return the expected failure category `#5263`'s judge must report for this control.
    #[must_use]
    pub const fn expected_failure(self) -> ExpectedFailureCategory {
        match self {
            Self::Clean => ExpectedFailureCategory::Pass,
            Self::ChangedValueSameLayout => ExpectedFailureCategory::ContentMismatch,
            Self::HeaderOnlyReturn => ExpectedFailureCategory::HeaderOnly,
            Self::WrongDiagnostic => ExpectedFailureCategory::DiagnosticMismatch,
            Self::StaleHash => ExpectedFailureCategory::HashMismatch,
            Self::DroppedRow => ExpectedFailureCategory::MissingRow,
            Self::ExtraRow => ExpectedFailureCategory::ExtraRow,
            Self::SourceEcho => ExpectedFailureCategory::SourceEcho,
            Self::Timeout => ExpectedFailureCategory::Timeout,
            Self::Interrupted => ExpectedFailureCategory::Interrupted,
        }
    }
}

/// Expected failure category that a live self-check judge must return for each control mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedFailureCategory {
    /// Clean control must pass without discrepancy.
    Pass,
    /// Emitted content changed semantically or textually from baseline.
    ContentMismatch,
    /// Response contained headers only with no emitted program body.
    HeaderOnly,
    /// Observed diagnostic identity differed from the expected baseline diagnostic.
    DiagnosticMismatch,
    /// Recorded SHA-256 digest disagreed with actual bytes or manifest provenance.
    HashMismatch,
    /// One or more baseline rows were dropped.
    MissingRow,
    /// One or more unexpected rows appeared outside the baseline manifest.
    ExtraRow,
    /// Emission echoed source input instead of reflecting HIR generation.
    SourceEcho,
    /// Worker or transport exceeded its deadline.
    Timeout,
    /// Worker or transport was interrupted before completing.
    Interrupted,
}

impl ExpectedFailureCategory {
    /// Return the stable lowercase string identifier for this category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::ContentMismatch => "content_mismatch",
            Self::HeaderOnly => "header_only",
            Self::DiagnosticMismatch => "diagnostic_mismatch",
            Self::HashMismatch => "hash_mismatch",
            Self::MissingRow => "missing_row",
            Self::ExtraRow => "extra_row",
            Self::SourceEcho => "source_echo",
            Self::Timeout => "timeout",
            Self::Interrupted => "interrupted",
        }
    }
}

/// Simulated transport-layer failure kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportFaultKind {
    /// Execution exceeded its configured deadline.
    Timeout,
    /// Execution terminated prematurely due to signal or cancellation.
    Interrupted,
}

/// Exact single-byte edit metadata produced by [`mutate_value_same_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueByteEdit {
    /// Zero-based UTF-8 byte offset within the document.
    pub byte_offset: usize,
    /// Original ASCII digit character.
    pub original: char,
    /// Replacement ASCII digit character (strictly different from `original`).
    pub replacement: char,
    /// One-based line number containing `byte_offset`.
    pub line: usize,
    /// One-based column offset within `line`.
    pub column: usize,
}

/// One verified A6 baseline case paired with its raw artifact contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineControlInput {
    /// A1 inventory record from `manifest.jsonl`.
    pub inventory: InventoryEntry,
    /// A6 persisted result row from `results.jsonl`.
    pub row: BaselineResultRow,
    /// Original input `.fab` source text whose SHA-256 matches `inventory.input_sha256`.
    pub source_text: String,
    /// UTF-8 contents of `row.raw_program`, when present.
    pub raw_program: Option<String>,
    /// UTF-8 contents of `row.reconstructed`, when present.
    pub reconstructed: Option<String>,
    /// UTF-8 contents of `row.canonical`, when present.
    pub canonical: Option<String>,
}

/// Verified pair of A6 baseline seed cases plus snapshot metadata used to build a full suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlSeedSet {
    /// Emitted positive program case with frontmatter and a mutable integer literal.
    pub emitted: BaselineControlInput,
    /// Expected-reject diagnostic case with at least one coded source error diagnostic.
    pub reject: BaselineControlInput,
    /// Snapshot metadata read from `snapshot.json`.
    pub metadata: SnapshotMetadata,
    /// Complete ordered list of baseline manifest row paths (length equals `baseline_row_count`).
    pub baseline_paths: Vec<String>,
    /// Total baseline rows present in the snapshot manifest/results.
    pub baseline_row_count: usize,
}

/// Concrete payload attached to one [`ControlMutation`] for `#5263`'s live transport/judge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlPayload {
    /// Document text payload (`clean`, `changed_value_same_layout`, `header_only_return`,
    /// `source_echo`).
    Document {
        /// Target repo-relative path.
        path: String,
        /// Target `case_id`.
        case_id: String,
        /// Document text (unmutated for `clean`, mutated otherwise).
        text: String,
        /// SHA-256 hex digest of `text`.
        sha256: String,
        /// UTF-8 byte length of `text`.
        bytes: usize,
        /// SHA-256 hex digest of the unmutated baseline document.
        expected_baseline_sha256: String,
        /// Single-byte edit receipt when produced by `changed_value_same_layout`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_edit: Option<ValueByteEdit>,
    },
    /// Diagnostic outcome mutation (`wrong_diagnostic`).
    Diagnostic {
        /// Target repo-relative path.
        path: String,
        /// Target `case_id`.
        case_id: String,
        /// Original baseline diagnostic code replaced.
        original_code: String,
        /// Replacement diagnostic code injected (guaranteed distinct from baseline).
        replacement_code: String,
        /// Original baseline judged outcome.
        baseline_outcome: JudgedCaseOutcome,
        /// Mutated judged outcome carrying only the changed diagnostic identity.
        mutated_outcome: JudgedCaseOutcome,
    },
    /// Digest mismatch mutation (`stale_hash`).
    StaleHash {
        /// Target repo-relative path.
        path: String,
        /// Target `case_id`.
        case_id: String,
        /// Dotted field name holding the stale digest (`"raw_program.sha256"`).
        field: String,
        /// Unmutated baseline digest.
        baseline_sha256: String,
        /// Stale digest injected (valid 64-char lowercase hex, strictly != `baseline_sha256`).
        stale_sha256: String,
        /// Baseline row with only `field` altered.
        mutated_row: BaselineResultRow,
    },
    /// Row-omission mutation (`dropped_row`).
    DroppedRow {
        /// Row count before dropping.
        baseline_count: usize,
        /// Dropped baseline row path.
        dropped_path: String,
        /// Dropped baseline `case_id`.
        dropped_case_id: String,
        /// Remaining row paths in original sorted order.
        remaining_paths: Vec<String>,
    },
    /// Extra-row mutation (`extra_row`).
    ExtraRow {
        /// Row count before adding.
        baseline_count: usize,
        /// Synthetic inventory entry absent from the baseline manifest.
        extra_inventory: InventoryEntry,
        /// Synthetic result row aligned with `extra_inventory`.
        extra_row: BaselineResultRow,
    },
    /// Transport fault descriptor (`timeout`, `interrupted`).
    TransportFault {
        /// Target repo-relative path.
        path: String,
        /// Target `case_id`.
        case_id: String,
        /// Fault kind (`timeout` or `interrupted`).
        fault: TransportFaultKind,
        /// Deadline in milliseconds (populated for `timeout`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline_ms: Option<u64>,
        /// Signal label (populated for `interrupted`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signal: Option<String>,
    },
}

/// One named fault-control case pairing a single targeted mutation with its expected failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlMutation {
    /// Schema version (`1`).
    pub schema: u32,
    /// Stable control name (`"clean"`, `"changed_value_same_layout"`, etc.).
    pub name: String,
    /// Typed control kind.
    pub kind: ControlKind,
    /// Expected judge failure category (or [`ExpectedFailureCategory::Pass`] for `clean`).
    pub expected_failure: ExpectedFailureCategory,
    /// `true` only for [`ControlKind::Clean`].
    pub is_clean_control: bool,
    /// Concise human-readable description of the mutated invariant.
    pub description: String,
    /// Single field or artifact targeted by this control.
    pub changed_target: String,
    /// Concrete control payload.
    pub payload: ControlPayload,
}

/// Specification for a test-only checked HIR scalar-return mutation probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirMutationProbeSpec {
    /// Logical source filename passed to analysis and diagnostics.
    pub source_name: String,
    /// Designated function whose scalar integer return literal is mutated.
    pub target_function: String,
    /// Expected original unsigned integer return literal (for example `3`).
    pub expected_value: u64,
    /// Replacement unsigned integer return literal (for example `4`).
    pub replacement_value: u64,
    /// Optional unrelated control function whose return literal must stay fixed.
    pub control_function: Option<String>,
    /// Expected unchanged return literal of `control_function` (for example `3`).
    pub control_value: Option<u64>,
}

impl HirMutationProbeSpec {
    /// Default probe matching `hir_mutation_probe.fab` (`target: 3 -> 4`, `control: 3`).
    #[must_use]
    pub fn default_add_one() -> Self {
        Self {
            source_name: HIR_MUTATION_PROBE_FIXTURE_REL.to_owned(),
            target_function: "target".to_owned(),
            expected_value: 3,
            replacement_value: 4,
            control_function: Some("control".to_owned()),
            control_value: Some(3),
        }
    }
}

/// Verdict produced when inspecting a candidate emission against an HIR mutation probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeVerdict {
    /// Actual emission reflects the checked HIR edit while preserving the control function.
    PassedGenuineEmission,
    /// Emission echoed the input source or baseline body (even if reformatted canonically).
    RejectedSourceEcho,
    /// Emission produced a wrong target value or altered the control function.
    RejectedWrongValue,
    /// Emission failed to re-analyze cleanly with zero error diagnostics.
    RejectedInvalidEmission,
}

/// Inspection outcome returned by [`evaluate_emission_against_probe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeInspection {
    /// Final verdict distinguishing genuine emission from echo or wrong values.
    pub verdict: ProbeVerdict,
    /// `true` iff the candidate body matches the peeled input source or baseline emitted body.
    pub echoed_source_bytes: bool,
    /// `true` iff the candidate re-analyzed cleanly with zero error diagnostics.
    pub reanalyzed_clean: bool,
    /// Return integer observed in `target_function` after re-analysis, when available.
    pub observed_target_value: Option<u64>,
    /// Return integer observed in `control_function` after re-analysis, when available.
    pub observed_control_value: Option<u64>,
    /// Optional structured reason explaining rejection.
    pub reason: Option<String>,
}

/// Complete report returned by [`run_hir_mutation_probe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirMutationProbeReport {
    /// Schema version (`1`).
    pub schema: u32,
    /// Probe specification that ran.
    pub spec: HirMutationProbeSpec,
    /// SHA-256 hex digest of the fixed input source bytes (verified unchanged throughout).
    pub input_sha256: String,
    /// SHA-256 hex digest of the unmutated baseline emitted body.
    pub baseline_emitted_sha256: String,
    /// Unmutated baseline emitted body text.
    pub baseline_emitted_body: String,
    /// SHA-256 hex digest of the mutated emitted body.
    pub mutated_emitted_sha256: String,
    /// Mutated emitted body text produced from the edited HIR.
    pub mutated_emitted_body: String,
    /// Number of HIR return literals edited (always `1` on success).
    pub edited_site_count: usize,
    /// Inspection verdict over the actual emitted body.
    pub inspection: ProbeInspection,
}

/// Load a verified [`ControlSeedSet`] from an A6 baseline snapshot directory and `cases_root`.
///
/// Runs offline snapshot verification first so controls are never built from a corrupt baseline.
/// Selects the first emitted positive program case that has frontmatter and a mutable decimal
/// integer literal (preferring one whose reconstructed document differs from source when present),
/// and the first `expected_reject` case carrying a coded source error diagnostic.
///
/// # Errors
///
/// Fails closed if the baseline snapshot fails verification, required files or blobs are missing,
/// input SHA-256 disagrees with the manifest, or no suitable emitted/reject seed cases exist.
pub fn load_control_seeds(
    baseline_dir: &Path,
    cases_root: &Path,
) -> Result<ControlSeedSet, String> {
    verify_snapshot(
        baseline_dir,
        &VerifyOptions {
            offline: true,
            ..VerifyOptions::default()
        },
    )?;

    let metadata: SnapshotMetadata = read_json_file(&baseline_dir.join(SNAPSHOT_FILE))?;
    let manifest_rows: Vec<InventoryEntry> =
        read_jsonl_file(&baseline_dir.join(MANIFEST_FILE), MANIFEST_FILE)?;
    let result_rows: Vec<BaselineResultRow> =
        read_jsonl_file(&baseline_dir.join(RESULTS_FILE), RESULTS_FILE)?;
    if manifest_rows.len() != result_rows.len() {
        return Err(format!(
            "baseline manifest/results count mismatch: {} != {}",
            manifest_rows.len(),
            result_rows.len()
        ));
    }

    let baseline_paths: Vec<String> = manifest_rows
        .iter()
        .map(|entry| entry.path.clone())
        .collect();
    let baseline_row_count = metadata.reconciliation.inventoried_count;
    if baseline_paths.len() != baseline_row_count {
        return Err(format!(
            "baseline manifest path count ({}) does not match reconciliation inventoried_count ({baseline_row_count})",
            baseline_paths.len()
        ));
    }

    let mut fallback_emitted: Option<BaselineControlInput> = None;
    let mut preferred_emitted: Option<BaselineControlInput> = None;
    let mut selected_reject: Option<BaselineControlInput> = None;

    for (inv, row) in manifest_rows.into_iter().zip(result_rows) {
        if preferred_emitted.is_none()
            && row.judged.outcome == OutcomeKind::Emitted
            && row.has_program
            && !row.test_only
            && row.raw_program.is_some()
            && row.reconstructed.is_some()
            && row.canonical.is_some()
        {
            let input = load_baseline_control_input(baseline_dir, cases_root, inv, row)?;
            let doc_opt = input.reconstructed.as_deref();
            if let Some(doc) = doc_opt
                && has_header_prefix(doc)
                && mutate_value_same_layout(doc).is_ok()
            {
                if doc != input.source_text {
                    preferred_emitted = Some(input);
                } else if fallback_emitted.is_none() {
                    fallback_emitted = Some(input);
                }
            }
        } else if selected_reject.is_none()
            && row.judged.outcome == OutcomeKind::ExpectedReject
            && first_replaceable_error_index(&row.judged).is_some()
        {
            let input = load_baseline_control_input(baseline_dir, cases_root, inv, row)?;
            selected_reject = Some(input);
        }

        if preferred_emitted.is_some() && selected_reject.is_some() {
            break;
        }
    }

    let emitted = preferred_emitted.or(fallback_emitted).ok_or_else(|| {
        "baseline contains no emitted program case with frontmatter and a mutable decimal literal"
            .to_owned()
    })?;
    let reject = selected_reject.ok_or_else(|| {
        "baseline contains no expected_reject case with a replaceable coded source diagnostic"
            .to_owned()
    })?;

    Ok(ControlSeedSet {
        baseline_paths,
        baseline_row_count,
        emitted,
        reject,
        metadata,
    })
}

/// Construct the full deterministic control suite (`clean` plus all 9 named negatives) from A6
/// baseline seeds.
///
/// # Errors
///
/// Fails closed if any seed lacks required blobs, frontmatter, a mutable literal, a replaceable
/// diagnostic code, or a valid SHA-256 digest.
pub fn build_control_suite(seeds: &ControlSeedSet) -> Result<Vec<ControlMutation>, String> {
    build_control_suite_with_rows(
        &seeds.emitted,
        &seeds.reject,
        &seeds.baseline_paths,
        seeds.baseline_row_count,
    )
}

/// Construct the full deterministic control suite using an explicit baseline row-path list.
///
/// # Errors
///
/// Fails closed if `baseline_paths.len() != baseline_row_count`, or for any failure mode of
/// [`build_control_suite`].
pub fn build_control_suite_with_rows(
    emitted: &BaselineControlInput,
    reject: &BaselineControlInput,
    baseline_paths: &[String],
    baseline_row_count: usize,
) -> Result<Vec<ControlMutation>, String> {
    if baseline_paths.len() != baseline_row_count {
        return Err(format!(
            "baseline_paths length ({}) does not match baseline_row_count ({baseline_row_count})",
            baseline_paths.len()
        ));
    }
    let baseline_doc = emitted.reconstructed.as_deref().ok_or_else(|| {
        format!(
            "{}: emitted seed missing reconstructed document blob",
            emitted.row.path
        )
    })?;
    let baseline_doc_sha = handroll::sha256_hex(baseline_doc.as_bytes());

    let clean = build_clean_control(emitted, baseline_doc, &baseline_doc_sha);
    let changed_value = build_changed_value_control(emitted, baseline_doc, &baseline_doc_sha)?;
    let header_only = build_header_only_control(emitted, baseline_doc, &baseline_doc_sha)?;
    let wrong_diag = build_wrong_diagnostic_control(reject)?;
    let stale_hash = build_stale_hash_control(emitted)?;
    let dropped_row = build_dropped_row_control(emitted, baseline_paths, baseline_row_count)?;
    let extra_row = build_extra_row_control(emitted, baseline_paths, baseline_row_count)?;
    let source_echo = build_source_echo_control(emitted, &baseline_doc_sha);
    let timeout = build_transport_fault_control(
        ControlKind::Timeout,
        emitted,
        TransportFaultKind::Timeout,
        Some(DEFAULT_TIMEOUT_DEADLINE_MS),
        None,
    );
    let interrupted = build_transport_fault_control(
        ControlKind::Interrupted,
        emitted,
        TransportFaultKind::Interrupted,
        None,
        Some(DEFAULT_INTERRUPTED_SIGNAL.to_owned()),
    );

    Ok(vec![
        clean,
        changed_value,
        header_only,
        wrong_diag,
        stale_hash,
        dropped_row,
        extra_row,
        source_echo,
        timeout,
        interrupted,
    ])
}

/// Persist generated control descriptors and fault artifacts under `out_dir`.
///
/// Writes `controls.json` plus one subdirectory per control under `controls/<name>/`.
/// Callers must pass an untracked directory (for example a temporary dir or `--out` path).
///
/// # Errors
///
/// Returns an error if directories cannot be created or files fail to serialize/write.
pub fn write_control_suite(
    out_dir: &Path,
    controls: &[ControlMutation],
) -> Result<PathBuf, String> {
    fs::create_dir_all(out_dir).map_err(|error| {
        format!(
            "cannot create control output directory {}: {error}",
            out_dir.display()
        )
    })?;

    let mut manifest_json = serde_json::to_string_pretty(controls)
        .map_err(|error| format!("failed to serialize controls manifest: {error}"))?;
    manifest_json.push('\n');
    let manifest_path = out_dir.join("controls.json");
    fs::write(&manifest_path, manifest_json)
        .map_err(|error| format!("cannot write {}: {error}", manifest_path.display()))?;

    let controls_root = out_dir.join("controls");
    for control in controls {
        let dir = controls_root.join(&control.name);
        fs::create_dir_all(&dir)
            .map_err(|error| format!("cannot create control dir {}: {error}", dir.display()))?;
        let mut meta_json = serde_json::to_string_pretty(control)
            .map_err(|error| format!("failed to serialize control {}: {error}", control.name))?;
        meta_json.push('\n');
        fs::write(dir.join("control.json"), meta_json)
            .map_err(|error| format!("cannot write {}/control.json: {error}", dir.display()))?;
        write_control_payload_artifact(&dir, &control.payload)?;
    }

    Ok(manifest_path)
}

/// Replace exactly one standalone decimal integer digit inside the `+++ faber` body with a
/// different ASCII digit, preserving exact UTF-8 byte length, line count, and layout.
///
/// Never mutates frontmatter (`+++ toml`), `#` comments, string/ascii/guillemet literals, or
/// radix-prefixed (`0x`, `0b`, `0o`) literal prefixes.
///
/// # Errors
///
/// Returns an error if the document has no `+++ faber` section or contains no mutable decimal
/// integer literal outside comments and strings.
pub fn mutate_value_same_layout(document: &str) -> Result<(String, ValueByteEdit), String> {
    let (body_start, body_end) = find_faber_program_span(document)?;
    let body = &document[body_start..body_end];
    let rel_offset = find_mutable_decimal_digit(body).ok_or_else(|| {
        "no mutable standalone decimal integer literal found in Faber body".to_owned()
    })?;
    let abs_offset = body_start + rel_offset;

    let orig_byte = document.as_bytes()[abs_offset];
    let replacement_byte = if orig_byte == b'9' {
        b'8'
    } else {
        orig_byte + 1
    };

    let mut bytes = document.as_bytes().to_vec();
    bytes[abs_offset] = replacement_byte;
    let mutated = String::from_utf8(bytes)
        .map_err(|error| format!("mutated document is not valid UTF-8: {error}"))?;

    let (line, column) = line_and_column(document, abs_offset);
    Ok((
        mutated,
        ValueByteEdit {
            byte_offset: abs_offset,
            original: char::from(orig_byte),
            replacement: char::from(replacement_byte),
            line,
            column,
        },
    ))
}

/// Strip the `+++ faber` program section from `document`, returning only its header section(s).
///
/// # Errors
///
/// Returns an error if `document` has no frontmatter header prefix or no `+++ faber` section.
pub fn header_only_return_text(document: &str) -> Result<String, String> {
    let header_end = find_header_prefix_end(document).ok_or_else(|| {
        "document has no frontmatter header prefix to isolate as header-only".to_owned()
    })?;
    let header = document[..header_end].to_owned();
    if header
        .lines()
        .any(|line| line.trim_end_matches('\r') == "+++ faber")
    {
        return Err(
            "header-only slice unexpectedly still contains a `+++ faber` section".to_owned(),
        );
    }
    if let Ok(split) = split_frontmatter(&header)
        && split.has_program
    {
        return Err("header-only slice unexpectedly still contains a program body".to_owned());
    }
    Ok(header)
}

/// Return a valid 64-character lowercase hex SHA-256 digest strictly different from `digest`.
///
/// # Errors
///
/// Returns an error if `digest` is not a valid 64-character lowercase hex SHA-256 string.
pub fn stale_sha256_digest(digest: &str) -> Result<String, String> {
    if !is_sha256_hex(digest) {
        return Err(format!("invalid SHA-256 digest '{digest}'"));
    }
    let bytes = digest.as_bytes();
    let flipped = match bytes[0] {
        b'0'..=b'8' => bytes[0] + 1,
        b'9' => b'a',
        b'a'..=b'e' => bytes[0] + 1,
        _ => b'0',
    };
    let mut out = String::with_capacity(64);
    out.push(char::from(flipped));
    out.push_str(&digest[1..]);
    Ok(out)
}

/// Return `true` when `candidate_text`'s peeled body matches `source_text`'s peeled body verbatim.
#[must_use]
pub fn is_source_echo(source_text: &str, candidate_text: &str) -> bool {
    if candidate_text == source_text {
        return true;
    }
    let source_body = peel_body_or_full(source_text);
    let candidate_body = peel_body_or_full(candidate_text);
    candidate_body == source_body
}

/// Run the test-only checked HIR mutation probe while holding input bytes fixed.
///
/// Analyzes `source_path`/`source_text`, emits the unmutated baseline body from analyzed HIR,
/// clones `analysis.hir`, edits only `spec.target_function`'s integer return literal
/// (`spec.expected_value -> spec.replacement_value`) while checking `spec.control_function`
/// remains untouched, emits the mutated HIR with `FaberCodegen`, verifies input bytes never
/// changed, and inspects actual emission through [`evaluate_emission_against_probe`].
///
/// # Errors
///
/// Fails closed if session setup, analysis, checked HIR edit, emission, or inspection fails.
pub fn run_hir_mutation_probe(
    source_path: &Path,
    source_text: &str,
    library_home: &Path,
    spec: &HirMutationProbeSpec,
) -> Result<HirMutationProbeReport, String> {
    let input_sha256 = handroll::sha256_hex(source_text.as_bytes());
    let (session, emit_pack, _context_name, mut analysis) =
        analyze_for_probe(source_path, source_text, library_home)?;

    normalize_presentation_witnesses(&analysis.hir, &mut analysis.presentation, &analysis.types);

    let baseline_emitted_body =
        emit_hir_with_context(&session, &emit_pack, &analysis, &analysis.hir)?;
    let mut mutated_hir = analysis.hir.clone();
    let edited_site_count = mutate_hir_scalar_return(&mut mutated_hir, &analysis.interner, spec)?;
    let mutated_emitted_body =
        emit_hir_with_context(&session, &emit_pack, &analysis, &mutated_hir)?;

    let after_input_sha256 = handroll::sha256_hex(source_text.as_bytes());
    if after_input_sha256 != input_sha256 {
        return Err("probe invariant violated: input source bytes changed during probe".to_owned());
    }

    let inspection = evaluate_emission_against_probe(
        source_path,
        source_text,
        &baseline_emitted_body,
        &mutated_emitted_body,
        library_home,
        spec,
    )?;

    Ok(HirMutationProbeReport {
        schema: CONTROLS_SCHEMA_VERSION,
        spec: spec.clone(),
        input_sha256,
        baseline_emitted_sha256: handroll::sha256_hex(baseline_emitted_body.as_bytes()),
        mutated_emitted_sha256: handroll::sha256_hex(mutated_emitted_body.as_bytes()),
        baseline_emitted_body,
        mutated_emitted_body,
        edited_site_count,
        inspection,
    })
}

/// Inspect any candidate emitted body against a fixed input source and HIR mutation probe spec.
///
/// Rejects both verbatim source echoes and reformatted/canonical source echoes (where ordinary
/// canonical comparison would pass) by re-analyzing the actual candidate emission and verifying
/// that `spec.target_function` returns `spec.replacement_value` while `spec.control_function`
/// retains `spec.control_value`.
///
/// Designed for reuse by `#5038` and `#5045`.
///
/// # Errors
///
/// Fails closed if frontmatter handling or probe setup encounters an unexpected error.
pub fn evaluate_emission_against_probe(
    source_path: &Path,
    source_text: &str,
    baseline_emitted_body: &str,
    candidate_emitted_body: &str,
    library_home: &Path,
    spec: &HirMutationProbeSpec,
) -> Result<ProbeInspection, String> {
    let echoed_source_bytes = is_source_echo(source_text, candidate_emitted_body)
        || is_source_echo(baseline_emitted_body, candidate_emitted_body);
    if echoed_source_bytes {
        return Ok(ProbeInspection {
            verdict: ProbeVerdict::RejectedSourceEcho,
            echoed_source_bytes: true,
            reanalyzed_clean: false,
            observed_target_value: None,
            observed_control_value: None,
            reason: Some(
                "candidate emission echoed input source or unmutated baseline body".to_owned(),
            ),
        });
    }

    let wrapped_candidate = wrap_with_source_header(source_text, candidate_emitted_body);
    let (_session, _emit_pack, _context_name, reanalyzed) =
        match analyze_for_probe(source_path, &wrapped_candidate, library_home) {
            Ok(parts) => parts,
            Err(error) => {
                return Ok(ProbeInspection {
                    verdict: ProbeVerdict::RejectedInvalidEmission,
                    echoed_source_bytes: false,
                    reanalyzed_clean: false,
                    observed_target_value: None,
                    observed_control_value: None,
                    reason: Some(format!("candidate emission failed re-analysis: {error}")),
                });
            }
        };

    let observed_target = match extract_function_return_int(
        &reanalyzed.hir,
        &reanalyzed.interner,
        &spec.target_function,
    ) {
        Ok(value) => value,
        Err(error) => {
            return Ok(ProbeInspection {
                verdict: ProbeVerdict::RejectedWrongValue,
                echoed_source_bytes: false,
                reanalyzed_clean: true,
                observed_target_value: None,
                observed_control_value: None,
                reason: Some(error),
            });
        }
    };

    let observed_control = match spec.control_function.as_deref() {
        Some(ctrl_name) => {
            match extract_function_return_int(&reanalyzed.hir, &reanalyzed.interner, ctrl_name) {
                Ok(value) => Some(value),
                Err(error) => {
                    return Ok(ProbeInspection {
                        verdict: ProbeVerdict::RejectedWrongValue,
                        echoed_source_bytes: false,
                        reanalyzed_clean: true,
                        observed_target_value: Some(observed_target),
                        observed_control_value: None,
                        reason: Some(error),
                    });
                }
            }
        }
        None => None,
    };

    if observed_target == spec.expected_value {
        return Ok(ProbeInspection {
            verdict: ProbeVerdict::RejectedSourceEcho,
            echoed_source_bytes: false,
            reanalyzed_clean: true,
            observed_target_value: Some(observed_target),
            observed_control_value: observed_control,
            reason: Some(format!(
                "candidate emission still returns {} in `{}` (matches unmutated source)",
                spec.expected_value, spec.target_function
            )),
        });
    }
    if observed_target != spec.replacement_value {
        return Ok(ProbeInspection {
            verdict: ProbeVerdict::RejectedWrongValue,
            echoed_source_bytes: false,
            reanalyzed_clean: true,
            observed_target_value: Some(observed_target),
            observed_control_value: observed_control,
            reason: Some(format!(
                "target `{}` returned {observed_target}, expected {}",
                spec.target_function, spec.replacement_value
            )),
        });
    }
    if let (Some(expected_ctrl), Some(actual_ctrl)) = (spec.control_value, observed_control)
        && actual_ctrl != expected_ctrl
    {
        return Ok(ProbeInspection {
            verdict: ProbeVerdict::RejectedWrongValue,
            echoed_source_bytes: false,
            reanalyzed_clean: true,
            observed_target_value: Some(observed_target),
            observed_control_value: Some(actual_ctrl),
            reason: Some(format!(
                "control function returned {actual_ctrl}, expected unchanged {expected_ctrl}"
            )),
        });
    }

    Ok(ProbeInspection {
        verdict: ProbeVerdict::PassedGenuineEmission,
        echoed_source_bytes: false,
        reanalyzed_clean: true,
        observed_target_value: Some(observed_target),
        observed_control_value: observed_control,
        reason: None,
    })
}

/// Apply a checked in-memory edit to `spec.target_function`'s single scalar integer return literal
/// (`spec.expected_value -> spec.replacement_value`) while verifying `spec.control_function`
/// remains untouched.
///
/// # Errors
///
/// Fails closed if the target or control function is missing or ambiguous, if the return
/// expression is not an immediate integer literal matching `expected_value`, or if the control
/// function does not match `control_value`.
pub fn mutate_hir_scalar_return(
    hir: &mut HirModule,
    interner: &Interner,
    spec: &HirMutationProbeSpec,
) -> Result<usize, String> {
    if let (Some(ctrl_name), Some(expected_ctrl)) =
        (spec.control_function.as_deref(), spec.control_value)
    {
        let actual_ctrl = extract_function_return_int(hir, interner, ctrl_name)?;
        if actual_ctrl != expected_ctrl {
            return Err(format!(
                "control function `{ctrl_name}` returned {actual_ctrl}, expected {expected_ctrl}"
            ));
        }
    }

    let mut matched_index: Option<usize> = None;
    for (index, item) in hir.items.iter().enumerate() {
        if let HirItemKind::Function(func) = &item.kind
            && interner.resolve(func.name) == spec.target_function
        {
            if matched_index.is_some() {
                return Err(format!(
                    "target function `{}` is defined multiple times",
                    spec.target_function
                ));
            }
            matched_index = Some(index);
        }
    }
    let index = matched_index.ok_or_else(|| {
        format!(
            "target function `{}` not found in HIR module",
            spec.target_function
        )
    })?;

    let HirItemKind::Function(func) = &mut hir.items[index].kind else {
        return Err("matched HIR item is not a function".to_owned());
    };
    let body = func
        .body
        .as_mut()
        .ok_or_else(|| format!("target function `{}` has no body", spec.target_function))?;
    let ret_expr = find_single_return_expr_mut(body, &spec.target_function)?;
    match &mut ret_expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            if *value != spec.expected_value {
                return Err(format!(
                    "target `{}` return literal is {value}, expected {}",
                    spec.target_function, spec.expected_value
                ));
            }
            *value = spec.replacement_value;
        }
        HirExpressionKind::Literal(HirLiteral::IntText { value, .. }) => {
            if *value != spec.expected_value {
                return Err(format!(
                    "target `{}` return literal is {value}, expected {}",
                    spec.target_function, spec.expected_value
                ));
            }
            ret_expr.kind = HirExpressionKind::Literal(HirLiteral::Int(spec.replacement_value));
        }
        _ => {
            return Err(format!(
                "target `{}` return expression is not an immediate unsigned integer literal",
                spec.target_function
            ));
        }
    }

    if let (Some(ctrl_name), Some(expected_ctrl)) =
        (spec.control_function.as_deref(), spec.control_value)
    {
        let after_ctrl = extract_function_return_int(hir, interner, ctrl_name)?;
        if after_ctrl != expected_ctrl {
            return Err(format!(
                "mutation unexpectedly altered control function `{ctrl_name}` from {expected_ctrl} to {after_ctrl}"
            ));
        }
    }

    Ok(1)
}

/// Extract the unique immediate unsigned integer return literal of `fn_name` from `hir`.
///
/// # Errors
///
/// Fails closed if `fn_name` is missing, ambiguous, bodyless, or does not return a single
/// immediate unsigned integer literal.
pub fn extract_function_return_int(
    hir: &HirModule,
    interner: &Interner,
    fn_name: &str,
) -> Result<u64, String> {
    let func = find_unique_function(hir, interner, fn_name)?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| format!("function `{fn_name}` has no body"))?;
    let ret_expr = find_single_return_expr(body, fn_name)?;
    match &ret_expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Ok(*value),
        HirExpressionKind::Literal(HirLiteral::IntText { value, .. }) => Ok(*value),
        _ => Err(format!(
            "function `{fn_name}` return expression is not an immediate integer literal"
        )),
    }
}

/// Extract the unique immediate string return literal of `fn_name` from `hir`.
///
/// # Errors
///
/// Fails closed if `fn_name` is missing, ambiguous, bodyless, or does not return a single
/// immediate string literal.
pub fn extract_function_return_string(
    hir: &HirModule,
    interner: &Interner,
    fn_name: &str,
) -> Result<String, String> {
    let func = find_unique_function(hir, interner, fn_name)?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| format!("function `{fn_name}` has no body"))?;
    let ret_expr = find_single_return_expr(body, fn_name)?;
    match &ret_expr.kind {
        HirExpressionKind::Literal(HirLiteral::String(sym)) => {
            Ok(interner.resolve(*sym).to_owned())
        }
        _ => Err(format!(
            "function `{fn_name}` return expression is not an immediate string literal"
        )),
    }
}

fn build_clean_control(
    emitted: &BaselineControlInput,
    baseline_doc: &str,
    baseline_doc_sha: &str,
) -> ControlMutation {
    ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::Clean.as_str().to_owned(),
        kind: ControlKind::Clean,
        expected_failure: ControlKind::Clean.expected_failure(),
        is_clean_control: true,
        description: "Unmutated reconstructed A6 document matching baseline".to_owned(),
        changed_target: "none".to_owned(),
        payload: ControlPayload::Document {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            text: baseline_doc.to_owned(),
            sha256: baseline_doc_sha.to_owned(),
            bytes: baseline_doc.len(),
            expected_baseline_sha256: baseline_doc_sha.to_owned(),
            value_edit: None,
        },
    }
}

fn build_changed_value_control(
    emitted: &BaselineControlInput,
    baseline_doc: &str,
    baseline_doc_sha: &str,
) -> Result<ControlMutation, String> {
    let (mutated_doc, edit) = mutate_value_same_layout(baseline_doc)?;
    let mutated_sha = handroll::sha256_hex(mutated_doc.as_bytes());
    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::ChangedValueSameLayout.as_str().to_owned(),
        kind: ControlKind::ChangedValueSameLayout,
        expected_failure: ControlKind::ChangedValueSameLayout.expected_failure(),
        is_clean_control: false,
        description: "Single decimal integer digit changed with identical byte length and layout"
            .to_owned(),
        changed_target: format!("body.byte[{}]", edit.byte_offset),
        payload: ControlPayload::Document {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            bytes: mutated_doc.len(),
            text: mutated_doc,
            sha256: mutated_sha,
            expected_baseline_sha256: baseline_doc_sha.to_owned(),
            value_edit: Some(edit),
        },
    })
}

fn build_header_only_control(
    emitted: &BaselineControlInput,
    baseline_doc: &str,
    baseline_doc_sha: &str,
) -> Result<ControlMutation, String> {
    let header = header_only_return_text(baseline_doc)?;
    let header_sha = handroll::sha256_hex(header.as_bytes());
    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::HeaderOnlyReturn.as_str().to_owned(),
        kind: ControlKind::HeaderOnlyReturn,
        expected_failure: ControlKind::HeaderOnlyReturn.expected_failure(),
        is_clean_control: false,
        description: "Frontmatter header returned without any emitted Faber program body"
            .to_owned(),
        changed_target: "faber_program_section".to_owned(),
        payload: ControlPayload::Document {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            bytes: header.len(),
            text: header,
            sha256: header_sha,
            expected_baseline_sha256: baseline_doc_sha.to_owned(),
            value_edit: None,
        },
    })
}

fn build_wrong_diagnostic_control(
    reject: &BaselineControlInput,
) -> Result<ControlMutation, String> {
    let diag_index = first_replaceable_error_index(&reject.row.judged).ok_or_else(|| {
        format!(
            "{}: reject seed has no coded source error diagnostic",
            reject.row.path
        )
    })?;
    let mut mutated_source_diags = reject.row.judged.source_diagnostics.clone();
    let target_diag = &mut mutated_source_diags[diag_index];
    let original_code = target_diag
        .code
        .clone()
        .or_else(|| target_diag.diagnostic_id.clone())
        .ok_or_else(|| "selected diagnostic has neither code nor diagnostic_id".to_owned())?;
    let replacement_code = pick_distinct_diagnostic_code(&reject.row.judged, &original_code);
    target_diag.code = Some(replacement_code.clone());
    if target_diag.diagnostic_id.is_some() {
        target_diag.diagnostic_id = Some(replacement_code.clone());
    }

    let reference = ReferenceEntry {
        schema: REFERENCE_SCHEMA_VERSION,
        path: reject.inventory.path.clone(),
        case_id: reject.inventory.case_id.clone(),
        input_sha256: reject.inventory.input_sha256.clone(),
        locale: reject.inventory.locale.clone(),
        has_program: reject.inventory.has_program,
        has_test_section: reject.inventory.has_test_section,
        test_only: reject.inventory.test_only,
        status: ReferenceStatus::Failed,
        stage: reject.row.judged.reference_stage,
        analysis_ran: true,
        generator_invoked: false,
        generator_substituted: false,
        reanalysis_ran: false,
        reanalysis_passed: false,
        source_body_sha256: None,
        raw_program_sha256: None,
        raw_program_bytes: None,
        raw_program_blob: None,
        body_changed_from_source: None,
        source_diagnostics: mutated_source_diags,
        post_source_diagnostics: reject.row.judged.post_source_diagnostics.clone(),
        reanalysis_diagnostics: Vec::new(),
    };
    let mutated_outcome = judge_case_outcome(&reject.inventory, &reference, None);

    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::WrongDiagnostic.as_str().to_owned(),
        kind: ControlKind::WrongDiagnostic,
        expected_failure: ControlKind::WrongDiagnostic.expected_failure(),
        is_clean_control: false,
        description: format!(
            "Replaced diagnostic code {original_code} with {replacement_code} preserving phase/span/args"
        ),
        changed_target: format!("source_diagnostics[{diag_index}].code"),
        payload: ControlPayload::Diagnostic {
            path: reject.row.path.clone(),
            case_id: reject.row.case_id.clone(),
            original_code,
            replacement_code,
            baseline_outcome: reject.row.judged.clone(),
            mutated_outcome,
        },
    })
}

fn build_stale_hash_control(emitted: &BaselineControlInput) -> Result<ControlMutation, String> {
    let mut mutated_row = emitted.row.clone();
    let raw_blob = mutated_row.raw_program.as_mut().ok_or_else(|| {
        format!(
            "{}: emitted seed missing raw_program blob reference",
            emitted.row.path
        )
    })?;
    let baseline_sha256 = raw_blob.sha256.clone();
    let stale_sha256 = stale_sha256_digest(&baseline_sha256)?;
    raw_blob.sha256.clone_from(&stale_sha256);

    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::StaleHash.as_str().to_owned(),
        kind: ControlKind::StaleHash,
        expected_failure: ControlKind::StaleHash.expected_failure(),
        is_clean_control: false,
        description:
            "Replaced raw_program.sha256 with a stale digest while keeping blob bytes fixed"
                .to_owned(),
        changed_target: "raw_program.sha256".to_owned(),
        payload: ControlPayload::StaleHash {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            field: "raw_program.sha256".to_owned(),
            baseline_sha256,
            stale_sha256,
            mutated_row,
        },
    })
}

fn build_dropped_row_control(
    emitted: &BaselineControlInput,
    baseline_paths: &[String],
    baseline_count: usize,
) -> Result<ControlMutation, String> {
    if !baseline_paths.iter().any(|path| path == &emitted.row.path) {
        return Err(format!(
            "dropped row target {} is absent from baseline_paths",
            emitted.row.path
        ));
    }
    let remaining_paths: Vec<String> = baseline_paths
        .iter()
        .filter(|path| *path != &emitted.row.path)
        .cloned()
        .collect();
    if remaining_paths.len() + 1 != baseline_count {
        return Err(format!(
            "dropped_row must remove exactly 1 row from baseline_count {baseline_count}, but {} remain",
            remaining_paths.len()
        ));
    }
    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::DroppedRow.as_str().to_owned(),
        kind: ControlKind::DroppedRow,
        expected_failure: ControlKind::DroppedRow.expected_failure(),
        is_clean_control: false,
        description: "Omitted one baseline row from the output row set".to_owned(),
        changed_target: "rows".to_owned(),
        payload: ControlPayload::DroppedRow {
            baseline_count,
            dropped_path: emitted.row.path.clone(),
            dropped_case_id: emitted.row.case_id.clone(),
            remaining_paths,
        },
    })
}

fn build_extra_row_control(
    emitted: &BaselineControlInput,
    baseline_paths: &[String],
    baseline_count: usize,
) -> Result<ControlMutation, String> {
    if baseline_paths
        .iter()
        .any(|path| path == SYNTHETIC_EXTRA_ROW_PATH)
    {
        return Err(format!(
            "synthetic extra row path {SYNTHETIC_EXTRA_ROW_PATH} collides with baseline"
        ));
    }
    let mut extra_inventory = emitted.inventory.clone();
    extra_inventory.path = SYNTHETIC_EXTRA_ROW_PATH.to_owned();
    extra_inventory.case_id = SYNTHETIC_EXTRA_ROW_CASE_ID.to_owned();

    let mut extra_row = emitted.row.clone();
    extra_row.path = SYNTHETIC_EXTRA_ROW_PATH.to_owned();
    extra_row.case_id = SYNTHETIC_EXTRA_ROW_CASE_ID.to_owned();
    extra_row.judged.path = SYNTHETIC_EXTRA_ROW_PATH.to_owned();
    extra_row.judged.case_id = SYNTHETIC_EXTRA_ROW_CASE_ID.to_owned();

    Ok(ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::ExtraRow.as_str().to_owned(),
        kind: ControlKind::ExtraRow,
        expected_failure: ControlKind::ExtraRow.expected_failure(),
        is_clean_control: false,
        description: "Appended one synthetic extra row absent from the baseline manifest"
            .to_owned(),
        changed_target: "rows".to_owned(),
        payload: ControlPayload::ExtraRow {
            baseline_count,
            extra_inventory,
            extra_row,
        },
    })
}

fn build_source_echo_control(
    emitted: &BaselineControlInput,
    baseline_doc_sha: &str,
) -> ControlMutation {
    let echo_sha = handroll::sha256_hex(emitted.source_text.as_bytes());
    ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: ControlKind::SourceEcho.as_str().to_owned(),
        kind: ControlKind::SourceEcho,
        expected_failure: ControlKind::SourceEcho.expected_failure(),
        is_clean_control: false,
        description: "Echoed original input source verbatim instead of HIR emission".to_owned(),
        changed_target: "emitted_document".to_owned(),
        payload: ControlPayload::Document {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            bytes: emitted.source_text.len(),
            text: emitted.source_text.clone(),
            sha256: echo_sha,
            expected_baseline_sha256: baseline_doc_sha.to_owned(),
            value_edit: None,
        },
    }
}

fn build_transport_fault_control(
    kind: ControlKind,
    emitted: &BaselineControlInput,
    fault: TransportFaultKind,
    deadline_ms: Option<u64>,
    signal: Option<String>,
) -> ControlMutation {
    let description = match fault {
        TransportFaultKind::Timeout => "Transport worker exceeded configured deadline".to_owned(),
        TransportFaultKind::Interrupted => {
            "Transport worker was interrupted before returning output".to_owned()
        }
    };
    ControlMutation {
        schema: CONTROLS_SCHEMA_VERSION,
        name: kind.as_str().to_owned(),
        kind,
        expected_failure: kind.expected_failure(),
        is_clean_control: false,
        description,
        changed_target: "transport".to_owned(),
        payload: ControlPayload::TransportFault {
            path: emitted.row.path.clone(),
            case_id: emitted.row.case_id.clone(),
            fault,
            deadline_ms,
            signal,
        },
    }
}

fn write_control_payload_artifact(dir: &Path, payload: &ControlPayload) -> Result<(), String> {
    match payload {
        ControlPayload::Document { text, .. } => fs::write(dir.join("document.fab"), text)
            .map_err(|error| format!("cannot write {}/document.fab: {error}", dir.display())),
        ControlPayload::Diagnostic {
            mutated_outcome, ..
        } => write_json_file(&dir.join("outcome.json"), mutated_outcome),
        ControlPayload::StaleHash { mutated_row, .. } => {
            write_json_file(&dir.join("row.json"), mutated_row)
        }
        ControlPayload::DroppedRow {
            remaining_paths, ..
        } => write_json_file(&dir.join("remaining_paths.json"), remaining_paths),
        ControlPayload::ExtraRow {
            extra_inventory,
            extra_row,
            ..
        } => {
            write_json_file(&dir.join("extra_inventory.json"), extra_inventory)?;
            write_json_file(&dir.join("extra_row.json"), extra_row)
        }
        ControlPayload::TransportFault { .. } => write_json_file(&dir.join("fault.json"), payload),
    }
}

fn load_baseline_control_input(
    baseline_dir: &Path,
    cases_root: &Path,
    inventory: InventoryEntry,
    row: BaselineResultRow,
) -> Result<BaselineControlInput, String> {
    let source_path = resolve_case_source_path(&inventory, cases_root)?;
    let source_bytes = fs::read(&source_path).map_err(|error| {
        format!(
            "cannot read source input {}: {error}",
            source_path.display()
        )
    })?;
    let actual_sha = handroll::sha256_hex(&source_bytes);
    if actual_sha != inventory.input_sha256 {
        return Err(format!(
            "{}: input file sha256 {actual_sha} disagrees with manifest {}",
            inventory.path, inventory.input_sha256
        ));
    }
    let source_text = String::from_utf8(source_bytes).map_err(|error| {
        format!(
            "source input {} is not valid UTF-8: {error}",
            source_path.display()
        )
    })?;

    let raw_program = read_optional_blob(baseline_dir, row.raw_program.as_ref())?;
    let reconstructed = read_optional_blob(baseline_dir, row.reconstructed.as_ref())?;
    let canonical = read_optional_blob(baseline_dir, row.canonical.as_ref())?;

    Ok(BaselineControlInput {
        inventory,
        row,
        source_text,
        raw_program,
        reconstructed,
        canonical,
    })
}

fn resolve_case_source_path(inv: &InventoryEntry, cases_root: &Path) -> Result<PathBuf, String> {
    let canonical_root = fs::canonicalize(cases_root).map_err(|error| {
        format!(
            "cannot resolve cases_root {}: {error}",
            cases_root.display()
        )
    })?;
    let direct = canonical_root.join(&inv.path);
    let candidate = if direct.is_file() {
        direct
    } else {
        canonical_root.join(&inv.case_id)
    };
    let resolved = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "{}: cannot resolve source path {}: {error}",
            inv.case_id,
            candidate.display()
        )
    })?;
    if !resolved.starts_with(&canonical_root) {
        return Err(format!(
            "{}: resolved source path {} escapes cases_root {}",
            inv.case_id,
            resolved.display(),
            canonical_root.display()
        ));
    }
    Ok(resolved)
}

fn read_optional_blob(
    baseline_dir: &Path,
    blob_ref: Option<&BlobRef>,
) -> Result<Option<String>, String> {
    let Some(blob) = blob_ref else {
        return Ok(None);
    };
    if !is_sha256_hex(&blob.sha256) {
        return Err(format!("invalid blob sha256 '{}'", blob.sha256));
    }
    let expected_rel = blob_relative_path(&blob.sha256);
    if blob.blob != expected_rel {
        return Err(format!(
            "blob path '{}' does not match canonical '{expected_rel}'",
            blob.blob
        ));
    }
    let path = baseline_dir.join(&blob.blob);
    let bytes =
        fs::read(&path).map_err(|error| format!("cannot read blob {}: {error}", path.display()))?;
    if bytes.len() != blob.bytes {
        return Err(format!(
            "blob {} length {} != recorded {}",
            blob.blob,
            bytes.len(),
            blob.bytes
        ));
    }
    let actual_sha = handroll::sha256_hex(&bytes);
    if actual_sha != blob.sha256 {
        return Err(format!(
            "blob {} sha256 {actual_sha} != recorded {}",
            blob.blob, blob.sha256
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("blob {} is not valid UTF-8: {error}", blob.blob))?;
    Ok(Some(text))
}

fn first_replaceable_error_index(judged: &JudgedCaseOutcome) -> Option<usize> {
    judged.source_diagnostics.iter().position(|diag| {
        diag.severity == "error" && (diag.code.is_some() || diag.diagnostic_id.is_some())
    })
}

fn pick_distinct_diagnostic_code(judged: &JudgedCaseOutcome, original_code: &str) -> String {
    for candidate in [
        DiagnosticId::FormatTypeUnsupported.code(),
        DiagnosticId::ConversionViaUnknownHint.code(),
        DiagnosticId::TypeMismatch.code(),
    ] {
        let clashes_original = candidate == original_code;
        let clashes_expected = judged
            .expected_reject_tokens
            .iter()
            .any(|token| token == candidate);
        let clashes_observed = judged.source_diagnostics.iter().any(|diag| {
            diag.code.as_deref() == Some(candidate)
                || diag.diagnostic_id.as_deref() == Some(candidate)
        });
        if !clashes_original && !clashes_expected && !clashes_observed {
            return candidate.to_owned();
        }
    }
    DiagnosticId::UnknownIdentifier.code().to_owned()
}

fn has_header_prefix(document: &str) -> bool {
    find_header_prefix_end(document).is_some()
}

fn find_header_prefix_end(document: &str) -> Option<usize> {
    let mut offset = 0usize;
    let mut saw_header = false;
    for segment in document.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches(['\r', '\n']);
        if trimmed == "+++ faber" {
            return (saw_header && offset > 0).then_some(offset);
        }
        if trimmed.starts_with("+++ ") {
            saw_header = true;
        }
        offset += segment.len();
    }
    None
}

fn find_faber_program_span(document: &str) -> Result<(usize, usize), String> {
    if let Ok(split) = split_frontmatter(document) {
        if !split.has_program {
            return Err("document contains no `+++ faber` program section".to_owned());
        }
        let body_start = document.len().saturating_sub(split.body.len());
        let body_len = split.body.len();
        let start = if body_len > 0
            && document.as_bytes().get(body_start..body_start + body_len)
                == Some(split.body.as_bytes())
        {
            body_start
        } else {
            let mut offset = 0usize;
            let mut found = None;
            for segment in document.split_inclusive('\n') {
                if segment.trim_end_matches(['\r', '\n']) == "+++ faber" {
                    found = Some(offset + segment.len());
                    break;
                }
                offset += segment.len();
            }
            found.ok_or_else(|| "document contains no `+++ faber` program section".to_owned())?
        };
        let end =
            find_next_section_header_outside_literals(document, start).unwrap_or(document.len());
        return Ok((start, end));
    }
    let mut offset = 0usize;
    let mut program_start: Option<usize> = None;
    for segment in document.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches(['\r', '\n']);
        if trimmed == "+++ faber" {
            program_start = Some(offset + segment.len());
            break;
        }
        offset += segment.len();
    }
    match program_start {
        Some(start) => {
            let end = find_next_section_header_outside_literals(document, start)
                .unwrap_or(document.len());
            Ok((start, end))
        }
        None => Err("document contains no `+++ faber` program section".to_owned()),
    }
}

fn find_next_section_header_outside_literals(document: &str, start: usize) -> Option<usize> {
    let bytes = document.as_bytes();
    let mut idx = start;
    let mut at_line_start = true;
    while idx < bytes.len() {
        if at_line_start && bytes[idx..].starts_with(b"+++ ") {
            return Some(idx);
        }
        let byte = bytes[idx];
        if byte == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            at_line_start = true;
            if idx < bytes.len() {
                idx += 1;
            }
            continue;
        }
        if byte == b'"' || byte == b'\'' || byte == b'`' {
            idx = skip_quoted(bytes, idx, byte);
            at_line_start = idx > 0 && bytes[idx - 1] == b'\n';
            continue;
        }
        if byte == b'|' {
            idx = skip_delimited_raw(bytes, idx, b'|');
            at_line_start = idx > 0 && bytes[idx - 1] == b'\n';
            continue;
        }
        if bytes[idx..].starts_with("«".as_bytes()) {
            idx = skip_guillemet(bytes, idx);
            at_line_start = idx > 0 && bytes[idx - 1] == b'\n';
            continue;
        }
        at_line_start = byte == b'\n';
        idx += 1;
    }
    None
}

fn find_mutable_decimal_digit(body: &str) -> Option<usize> {
    let bytes = body.as_bytes();
    let mut idx = 0usize;
    let mut fallback: Option<usize> = None;

    while idx < bytes.len() {
        let byte = bytes[idx];
        // Skip `#` line comments.
        if byte == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        // Skip double-quoted strings, single-quoted ASCII literals, and backtick templates.
        if byte == b'"' || byte == b'\'' || byte == b'`' {
            idx = skip_quoted(bytes, idx, byte);
            continue;
        }
        // Skip byte literals `|...|` (backslashes have no special role inside byte literals).
        if byte == b'|' {
            idx = skip_delimited_raw(bytes, idx, b'|');
            continue;
        }
        // Skip nested guillemet raw strings `«...»`.
        if bytes[idx..].starts_with("«".as_bytes()) {
            idx = skip_guillemet(bytes, idx);
            continue;
        }
        if byte.is_ascii_digit() {
            let prev = idx.checked_sub(1).map(|pos| bytes[pos]);
            let starts_number =
                prev.is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != b'_' && ch != b'.');
            if !starts_number {
                idx += 1;
                continue;
            }
            // Skip radix literals (`0x...`, `0b...`, `0o...`).
            if byte == b'0'
                && idx + 1 < bytes.len()
                && matches!(bytes[idx + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
            {
                idx += 2;
                while idx < bytes.len()
                    && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
                {
                    idx += 1;
                }
                continue;
            }
            // Walk the full decimal digit run.
            let run_start = idx;
            while idx < bytes.len() && (bytes[idx].is_ascii_digit() || bytes[idx] == b'_') {
                idx += 1;
            }
            // Avoid mutating the integer part of a float/range-adjacent literal when a cleaner
            // standalone integer is available; keep the last ASCII digit as a fallback.
            let last_digit = (run_start..idx)
                .rev()
                .find(|&pos| bytes[pos].is_ascii_digit());
            if let Some(pos) = last_digit {
                let next = bytes.get(idx).copied();
                let clean_int = !matches!(next, Some(b'.' | b'e' | b'E'));
                if clean_int && !matches!(bytes[pos], b'0' | b'1') {
                    return Some(pos);
                }
                if fallback.is_none() {
                    fallback = Some(pos);
                }
            }
            continue;
        }
        idx += 1;
    }

    fallback
}

fn skip_quoted(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut idx = start + 1;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            idx = (idx + 2).min(bytes.len());
            continue;
        }
        if bytes[idx] == quote {
            return idx + 1;
        }
        idx += 1;
    }
    bytes.len()
}

fn skip_delimited_raw(bytes: &[u8], start: usize, delimiter: u8) -> usize {
    let mut idx = start + 1;
    while idx < bytes.len() {
        if bytes[idx] == delimiter {
            return idx + 1;
        }
        idx += 1;
    }
    bytes.len()
}

fn skip_guillemet(bytes: &[u8], start: usize) -> usize {
    const OPEN: &[u8] = "«".as_bytes();
    const CLOSE: &[u8] = "»".as_bytes();
    let mut depth = 0usize;
    let mut idx = start;
    while idx < bytes.len() {
        if bytes[idx..].starts_with(OPEN) {
            depth += 1;
            idx += OPEN.len();
            continue;
        }
        if bytes[idx..].starts_with(CLOSE) {
            depth = depth.saturating_sub(1);
            idx += CLOSE.len();
            if depth == 0 {
                return idx;
            }
            continue;
        }
        idx += 1;
    }
    bytes.len()
}

fn line_and_column(text: &str, byte_offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, ch) in text.char_indices() {
        if idx >= byte_offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

fn peel_body_or_full(text: &str) -> &str {
    split_frontmatter(text)
        .ok()
        .map_or(text, |split| split.body)
}

fn wrap_with_source_header(source_text: &str, candidate_body: &str) -> String {
    if split_frontmatter(candidate_body)
        .ok()
        .is_some_and(|split| split.has_program)
        && candidate_body.trim_start().starts_with("+++ ")
    {
        return candidate_body.to_owned();
    }
    match header_only_return_text(source_text) {
        Ok(header) => {
            let mut out = header;
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("+++ faber\n");
            out.push_str(candidate_body);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out
        }
        Err(_) => candidate_body.to_owned(),
    }
}

fn analyze_for_probe(
    source_path: &Path,
    source_text: &str,
    library_home: &Path,
) -> Result<
    (
        radix::module::driver::Session,
        radix::locale::LocalePack,
        String,
        radix::module::driver::AnalyzedModule,
    ),
    String,
> {
    reconfigure_library_home_for_input_with_override(Some(library_home), source_path, true);
    let prepared_fmt = prepare_format_session(source_path, source_text)
        .map_err(|diag| format!("failed to prepare format session: {}", diag.message))?;
    let context_name = prepared_fmt.context_path.display().to_string();
    let emit_pack = prepared_fmt
        .session
        .config
        .locale_pack
        .clone()
        .ok_or_else(|| "format session did not resolve a source locale pack".to_owned())?;

    let prepared =
        prepare_program_module_for_name(&context_name, source_text, &prepared_fmt.session)
            .map_err(|diag| format!("failed to prepare program module: {}", diag.message))?;
    let mut session = prepared.session;
    session.config.keep_authored_constants = true;
    session.config.target = Target::HirFaber;
    if let Ok(peeled) = peel_raw_source(&context_name, source_text)
        && let Some(Ok(file_routes)) = peeled
            .frontmatter
            .as_ref()
            .and_then(radix::module::driver::FileFrontmatter::routes_result)
    {
        session.config.route_aliases.extend(file_routes);
    }

    let analysis = analyze_source(
        &session,
        &context_name,
        source_text,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    )
    .map_err(|diags| join_diagnostic_messages(&diags))?;
    if analysis.diagnostics.iter().any(Diagnostic::is_error) {
        return Err(join_diagnostic_messages(&analysis.diagnostics));
    }

    Ok((session, emit_pack, context_name, analysis))
}

fn emit_hir_with_context(
    session: &radix::module::driver::Session,
    emit_pack: &radix::locale::LocalePack,
    analysis: &radix::module::driver::AnalyzedModule,
    hir: &HirModule,
) -> Result<String, String> {
    let imported_spellings = analysis
        .resolver
        .imported_spellings_for_locale(&analysis.interner, Some(emit_pack));
    let imported_library = analysis
        .resolver
        .imported_library_members(&analysis.interner);
    let mut by_def = imported_spellings.by_def;
    by_def.extend(
        analysis
            .resolver
            .generated_companion_spellings(&analysis.interner),
    );
    by_def.extend(
        analysis
            .radix_lanes
            .generated_companion_spellings(&analysis.interner),
    );

    let surface = KeywordSurface::locale(emit_pack);
    FaberCodegen::new(&analysis.types, &analysis.interner)
        .with_imported_spellings(
            &imported_spellings.by_type,
            &by_def,
            &imported_spellings.by_def_pattern,
        )
        .with_imported_library_members(&imported_library)
        .with_deprecations(&analysis.deprecations)
        .with_normalizers(session.config.normalize.clone())
        .with_format_style(FormatStyle::Canonical)
        .with_format_width(None)
        .generate(hir, &analysis.presentation, &LocaleKeywordBridge(surface))
        .map(|output| output.code)
        .map_err(|error| format!("Faber HIR emission failed: {error}"))
}

fn find_unique_function<'a>(
    hir: &'a HirModule,
    interner: &Interner,
    fn_name: &str,
) -> Result<&'a radix::hir::HirFunction, String> {
    let mut found: Option<&radix::hir::HirFunction> = None;
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && interner.resolve(func.name) == fn_name
        {
            if found.is_some() {
                return Err(format!("function `{fn_name}` is defined multiple times"));
            }
            found = Some(func);
        }
    }
    found.ok_or_else(|| format!("function `{fn_name}` not found in HIR module"))
}

fn find_single_return_expr<'a>(
    block: &'a HirBlock,
    fn_name: &str,
) -> Result<&'a HirExpression, String> {
    let mut found: Option<&HirExpression> = None;
    for stmt in &block.statements {
        if let HirStatementKind::Return(Some(expr)) = &stmt.kind {
            if found.is_some() {
                return Err(format!(
                    "function `{fn_name}` contains multiple return statements"
                ));
            }
            found = Some(expr);
        }
    }
    if let Some(expr) = &block.expr {
        if found.is_some() {
            return Err(format!(
                "function `{fn_name}` contains both a return statement and a tail expression"
            ));
        }
        found = Some(expr);
    }
    found.ok_or_else(|| format!("function `{fn_name}` has no return expression"))
}

fn find_single_return_expr_mut<'a>(
    block: &'a mut HirBlock,
    fn_name: &str,
) -> Result<&'a mut HirExpression, String> {
    let mut return_stmt_idx: Option<usize> = None;
    for (idx, stmt) in block.statements.iter().enumerate() {
        if matches!(&stmt.kind, HirStatementKind::Return(Some(_))) {
            if return_stmt_idx.is_some() {
                return Err(format!(
                    "function `{fn_name}` contains multiple return statements"
                ));
            }
            return_stmt_idx = Some(idx);
        }
    }
    let has_tail = block.expr.is_some();
    if return_stmt_idx.is_some() && has_tail {
        return Err(format!(
            "function `{fn_name}` contains both a return statement and a tail expression"
        ));
    }
    if let Some(idx) = return_stmt_idx
        && let HirStatementKind::Return(Some(expr)) = &mut block.statements[idx].kind
    {
        return Ok(expr);
    }
    if let Some(expr) = &mut block.expr {
        return Ok(expr);
    }
    Err(format!("function `{fn_name}` has no return expression"))
}

fn join_diagnostic_messages(diagnostics: &[Diagnostic]) -> String {
    diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(|diag| diag.message.as_str())
        .collect::<Vec<_>>()
        .join("; ")
}

fn read_json_file<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid JSON in {}: {error}", path.display()))
}

fn read_jsonl_file<T: for<'de> Deserialize<'de>>(
    path: &Path,
    file_name: &str,
) -> Result<Vec<T>, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let text = std::str::from_utf8(&bytes)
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

fn write_json_file<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let mut json = serde_json::to_string_pretty(value)
        .map_err(|error| format!("failed to serialize {}: {error}", path.display()))?;
    json.push('\n');
    fs::write(path, json).map_err(|error| format!("cannot write {}: {error}", path.display()))
}
