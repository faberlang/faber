//! Observed reference coverage mapping, deterministic smoke selection, and Rust source
//! inventory indexing for Phase B (`#5004`, part of `#4989` / `#23`).
//!
//! Consumes a verified Phase A baseline snapshot (`snapshot::verify_snapshot` offline) and
//! reconciles all 2,344 immutable A6 (`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`)
//! `corpus/reference` IDs exactly once without mixing newer reference additions, `behavior`,
//! `product`, or `device` cases into the original denominator.
//!
//! Stage observations are gathered from real Rust compiler data structures (frontmatter peeling,
//! lexer, parser AST visitor, semantic analysis, HIR visitor, semantic fact tables, and recorded
//! diagnostics). Execution is never inferred from filenames.

#[cfg(test)]
#[path = "coverage_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::{INVENTORY_SCHEMA_VERSION, InventoryEntry};
use crate::native_roundtrip::outcome::{FABER_ROUTE, OutcomeKind};
use crate::native_roundtrip::reference::{ReferenceStage, find_repo_root};
use crate::native_roundtrip::snapshot::{
    BaselineEligibility, BaselineResultRow, MANIFEST_FILE, RESULTS_FILE, SnapshotMetadata,
    VerifyOptions, verify_snapshot,
};
use faber_cli_core::commands::format::prepare_format_session;
use faber_cli_core::library::reconfigure_library_home_for_input_with_override;
use radix::Target;
use radix::module::diagnostics::{Diagnostic, Severity};
use radix::module::driver::{
    AnalyzeRequest, AnalyzedModule, FileFrontmatter, analyze_source, peel_raw_source,
};
use radix::module::hir::visit::{
    HirVisitor, walk_expr as walk_hir_expr, walk_item, walk_stmt as walk_hir_stmt,
};
use radix::module::hir::{
    HirExpression, HirExpressionKind, HirItem, HirItemKind, HirStatement, HirStatementKind,
};
use radix::module::lexer::{Interner, lex, lex_with_locale_pack};
use radix::module::parser::{ParseOptions, parse_with_options};
use radix::module::syntax::{
    DepthExceeded, Expr, ExprKind, ImportKind, Program, Stmt, StmtKind, TypeExpr, TypeExprKind,
    Visitor, walk_expr, walk_stmt, walk_type_expr,
};
use radix::program::prepare_program_module_for_name;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema version written into coverage JSON/JSONL artifacts.
pub const COVERAGE_SCHEMA_VERSION: u32 = 1;

/// Immutable Phase A (A6) eligible-green Rust reference commit SHA.
pub const A6_GIT_REVISION: &str = "b1b97ed8c5d1377fdfcd2a953d422cb807ca735f";

/// Expected suite label for the immutable A6 denominator.
pub const A6_SUITE: &str = "corpus/reference";

/// Expected exact case count in the immutable A6 `corpus/reference` denominator.
pub const A6_CASE_COUNT: usize = 2344;

/// Output filename for per-case coverage rows.
pub const COVERAGE_ROWS_FILE: &str = "coverage.jsonl";

/// Output filename for the aggregate coverage and reconciliation summary.
pub const COVERAGE_SUMMARY_FILE: &str = "coverage_summary.json";

/// Output filename for deterministic positive/negative smoke selections per family.
pub const COVERAGE_SMOKE_FILE: &str = "smoke_selection.json";

/// Output filename for the six-document Rust source inventory index (`#5264`–`#5269`).
pub const COVERAGE_INDEX_FILE: &str = "source_inventory_index.json";

/// Overall readiness verdict for a coverage report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageStatus {
    /// Baseline verified, A6 denominator reconciled exactly once, and zero blockers recorded.
    Ready,
    /// One or more explicit blockers prevent treating this coverage run as complete.
    Blocked,
}

impl CoverageStatus {
    /// Return the stable lowercase identifier for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Blocked => "blocked",
        }
    }
}

/// Source-observation status recorded for one coverage row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceStatus {
    /// Real Rust lexer/parser (and analysis when admitted) ran on verified pinned bytes.
    Observed,
    /// Test-only file (`!has_program && has_test_section`); no program body to parse/analyze.
    TestOnly,
    /// Baseline metadata was loaded, but pinned source bytes were not supplied for tracing.
    BaselineOnly,
    /// Pinned source file was missing under the configured observation root.
    MissingPinnedInput,
    /// Pinned source bytes failed SHA-256 verification against `manifest.jsonl`.
    IdentityMismatch,
    /// Reading or UTF-8 decoding the pinned source bytes failed.
    ReadError,
    /// Syntax visitor exceeded its recursion budget while tracing the AST.
    Truncated,
}

impl TraceStatus {
    /// Return the stable lowercase identifier for this trace status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::TestOnly => "test_only",
            Self::BaselineOnly => "baseline_only",
            Self::MissingPinnedInput => "missing_pinned_input",
            Self::IdentityMismatch => "identity_mismatch",
            Self::ReadError => "read_error",
            Self::Truncated => "truncated",
        }
    }
}

/// Category of explicit coverage blocker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageBlockerKind {
    /// Baseline outcome indicates a compiler, formatter, or judge fault.
    BaselineFault,
    /// Row count does not match the pinned A6 denominator (`2,344`).
    DenominatorMismatch,
    /// Snapshot suite is not `corpus/reference`.
    NonReferenceSuite,
    /// Baseline was captured from a dirty Git working tree.
    DirtyBaseline,
    /// Baseline was captured with a `--case` filter instead of the full suite.
    FilteredBaseline,
    /// Baseline revision does not match the immutable A6 SHA.
    RevisionMismatch,
    /// Duplicate `case_id` encountered during reconciliation.
    DuplicateCaseId,
    /// Observed family or row lacks an owning C–F leaf (`#5005`–`#5045`).
    MissingOwner,
    /// Required evidence (blobs, traces, source diagnostics, or inventory docs) is incomplete.
    IncompleteEvidence,
    /// Pinned source input required for observation is missing.
    MissingPinnedInput,
    /// Pinned source input SHA-256 does not match the baseline manifest.
    IdentityMismatch,
    /// Case path belongs to a non-reference suite (`behavior`, `product`, `device`).
    MixedSuiteCase,
}

/// One explicit blocker explaining why coverage is `blocked`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageBlocker {
    /// Blocker classification.
    pub kind: CoverageBlockerKind,
    /// Affected `case_id` or family identifier, when scoped to one item.
    pub subject: Option<String>,
    /// Human-readable explanation.
    pub detail: String,
}

/// Observed diagnostic summary extracted directly from Rust compiler diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ObservedDiagnosticSummary {
    /// Lowercase compiler phase label.
    pub phase: String,
    /// Flat diagnostic code, if present.
    pub code: Option<String>,
    /// Central registry identifier, if present.
    pub diagnostic_id: Option<String>,
    /// Severity label (`"error"`, `"warning"`, or `"info"`).
    pub severity: String,
}

/// Real Rust stage trace collected from pinned source bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedStageTrace {
    /// Observation status.
    pub status: TraceStatus,
    /// Optional human-readable detail when trace is incomplete or truncated.
    pub detail: Option<String>,
    /// Sorted unique syntax family tags visited by the Rust AST walker.
    pub syntax_families: Vec<String>,
    /// Sorted unique HIR family tags visited by the Rust HIR walker.
    pub hir_families: Vec<String>,
    /// Sorted unique import-shape tags observed in parsed AST and/or `LibraryRegistry`.
    pub imports: Vec<String>,
    /// Sorted unique semantic-check/fact tags observed on `AnalyzedModule`.
    pub semantic_checks: Vec<String>,
    /// Structured diagnostics observed during lex/parse/analyze.
    pub observed_diagnostics: Vec<ObservedDiagnosticSummary>,
    /// Count of lexer error tokens/diagnostics observed.
    pub lexer_error_count: usize,
    /// Count of parser error diagnostics observed.
    pub parse_error_count: usize,
    /// Whether semantic analysis ran against the source body.
    pub analyze_ran: bool,
    /// Whether semantic analysis produced a full `AnalyzedModule` HIR tree.
    pub hir_available: bool,
}

impl ObservedStageTrace {
    fn placeholder(status: TraceStatus, detail: Option<String>) -> Self {
        Self {
            status,
            detail,
            syntax_families: Vec::new(),
            hir_families: Vec::new(),
            imports: Vec::new(),
            semantic_checks: Vec::new(),
            observed_diagnostics: Vec::new(),
            lexer_error_count: 0,
            parse_error_count: 0,
            analyze_ran: false,
            hir_available: false,
        }
    }
}

/// One deterministic per-case coverage row persisted to `coverage.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageRow {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated repo-relative path from `manifest.jsonl`.
    pub path: String,
    /// Stable suite-relative corpus identifier.
    pub case_id: String,
    /// SHA-256 hex digest of the pinned raw input file bytes.
    pub input_sha256: String,
    /// Resolved reader locale (`en`, `la`, etc.).
    pub locale: String,
    /// Physical document section labels from `manifest.jsonl`.
    pub sections: Vec<String>,
    /// Whether a Faber program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Optional `[build].target` pin recorded in frontmatter.
    pub bound_target: Option<String>,
    /// Whether `[case.targets.faber] accepts = true` is set.
    pub faber_target_accepts: bool,
    /// Baseline judged outcome string.
    pub outcome: OutcomeKind,
    /// Underlying reference pipeline stage reached.
    pub reference_stage: ReferenceStage,
    /// Canonicalization/normalization status string, if recorded.
    pub normalization_status: Option<String>,
    /// Expected source reject tokens declared in frontmatter.
    pub expected_reject_tokens: Vec<String>,
    /// Sorted unique error diagnostic codes recorded in the baseline row.
    pub diagnostic_codes: Vec<String>,
    /// Sorted unique error diagnostic registry IDs recorded in the baseline row.
    pub diagnostic_ids: Vec<String>,
    /// Sorted unique error diagnostic phases recorded in the baseline row.
    pub diagnostic_phases: Vec<String>,
    /// Sorted unique warning/advisory codes recorded in the baseline row.
    pub warning_codes: Vec<String>,
    /// Observation status for AST/HIR/import/semantic tracing.
    pub trace_status: TraceStatus,
    /// Optional explanation when `trace_status != Observed`.
    pub trace_detail: Option<String>,
    /// Sorted unique syntax families observed on the real Rust AST.
    pub syntax_families: Vec<String>,
    /// Sorted unique HIR families observed on the real Rust HIR.
    pub hir_families: Vec<String>,
    /// Sorted unique import shapes observed on the real AST/HIR.
    pub imports: Vec<String>,
    /// Sorted unique semantic checks/facts observed on `AnalyzedModule`.
    pub semantic_checks: Vec<String>,
    /// Whether the baseline executed the HIR-to-Faber generator for the program body.
    pub program_generator_invoked: bool,
    /// Whether canonicalization genuinely re-emitted the program section.
    pub canonical_program_reemitted: bool,
    /// Whether canonicalization genuinely re-emitted the `+++ faber test` section.
    pub canonical_test_reemitted: bool,
    /// Owning C–F implementation leaves (`#5005`–`#5045`) derived from observed evidence only.
    pub owner_leaves: Vec<String>,
}

/// Deterministic positive and negative smoke selection for one observed family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmokeFamilySelection {
    /// Stable family key (for example `"locale:la"`, `"syntax:func_decl"`, `"hir:call"`).
    pub family: String,
    /// Smallest `case_id` with `outcome == Emitted` exhibiting this family.
    pub positive_case_id: Option<String>,
    /// Smallest `case_id` with `outcome == ExpectedReject` exhibiting this family.
    pub negative_case_id: Option<String>,
    /// Explicit reason when no positive smoke case exists.
    pub positive_missing_reason: Option<String>,
    /// Explicit reason when no negative smoke case exists.
    pub negative_missing_reason: Option<String>,
    /// Total reconciled rows exhibiting this family.
    pub total_cases: usize,
    /// Count of `emitted` rows exhibiting this family.
    pub emitted_cases: usize,
    /// Count of `expected_reject` rows exhibiting this family.
    pub expected_reject_cases: usize,
    /// Owning C–F implementation leaves (`#5005`–`#5045`).
    pub owner_leaves: Vec<String>,
}

/// Index entry for one of the six independent Rust source inventory documents (`#5264`–`#5269`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceInventoryEntry {
    /// GitHub tracking issue (`"#5264"`..`"#5269"`).
    pub issue: String,
    /// Short inventory label (`"input"`, `"parser"`, `"model"`, `"typecheck"`, `"passes"`, `"printer"`).
    pub label: String,
    /// Repo-relative Markdown path under `docs/verification/native-roundtrip/`.
    pub doc_path: String,
    /// Whether `doc_path` currently exists under the inspected repository root.
    pub doc_present: bool,
    /// Exact repo-relative Rust crate directories covered by this inventory.
    pub rust_crates: Vec<String>,
    /// Additional non-crate scopes covered by this inventory (for example frontmatter splitting).
    pub additional_scopes: Vec<String>,
    /// Required join key connecting source evidence rows to B4 coverage rows.
    pub join_key: String,
    /// Primary C–F implementation leaves (`#5005`–`#5045`) consuming this inventory.
    pub owner_leaves: Vec<String>,
    /// Mandatory rule for uncovered Rust branches and post-A6 changes.
    pub gap_policy: String,
}

/// Documented exclusion keeping non-A6 suites out of the immutable `2,344` denominator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupplementalExclusion {
    /// Category (`"newer_reference"`, `"behavior"`, `"product"`, `"device"`).
    pub category: String,
    /// Why this category must not enter the immutable A6 denominator.
    pub description: String,
    /// How supplemental replay tracks this category separately.
    pub replay_policy: String,
}

/// Aggregate reconciliation and coverage summary persisted to `coverage_summary.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageSummary {
    /// Schema version (`1`).
    pub schema: u32,
    /// Overall readiness verdict (`ready` vs `blocked`).
    pub status: CoverageStatus,
    /// Expected immutable A6 commit SHA.
    pub a6_git_revision: String,
    /// Actual commit SHA recorded in `snapshot.json`.
    pub baseline_git_revision: String,
    /// Suite label recorded in `snapshot.json`.
    pub baseline_suite: String,
    /// Suite tree SHA recorded in `snapshot.json`.
    pub baseline_suite_revision: String,
    /// Baseline eligibility classification from `snapshot.json`.
    pub baseline_eligibility: BaselineEligibility,
    /// SHA-256 of `manifest.jsonl` from `snapshot.json`.
    pub manifest_sha256: String,
    /// SHA-256 of `results.jsonl` from `snapshot.json`.
    pub results_sha256: String,
    /// Canonical corpus digest from `snapshot.json`.
    pub canonical_corpus_sha256: String,
    /// Total rows loaded from the baseline snapshot.
    pub total_cases: usize,
    /// Expected immutable A6 denominator (`2,344`).
    pub expected_denominator: usize,
    /// Count of unique case IDs reconciled exactly once.
    pub reconciled_once_count: usize,
    /// Any duplicate case IDs detected.
    pub duplicate_case_ids: Vec<String>,
    /// Case counts grouped by judged outcome string.
    pub counts_by_outcome: BTreeMap<String, usize>,
    /// Case counts grouped by resolved reader locale.
    pub counts_by_locale: BTreeMap<String, usize>,
    /// Case counts grouped by underlying reference stage.
    pub counts_by_stage: BTreeMap<String, usize>,
    /// Case counts grouped by source trace status.
    pub counts_by_trace_status: BTreeMap<String, usize>,
    /// Case counts grouped by owning C–F leaf (`#5005`–`#5045`).
    pub counts_by_owner_leaf: BTreeMap<String, usize>,
    /// Total distinct observed family keys in `smoke_selection.json`.
    pub family_count: usize,
    /// Number of observed families with a positive (`emitted`) smoke selection.
    pub families_with_positive_smoke: usize,
    /// Number of observed families with a negative (`expected_reject`) smoke selection.
    pub families_with_negative_smoke: usize,
    /// Number of observed families explicitly missing a positive smoke case.
    pub families_missing_positive: usize,
    /// Number of observed families explicitly missing a negative smoke case.
    pub families_missing_negative: usize,
    /// Explicit blockers (`empty` iff `status == Ready`).
    pub blockers: Vec<CoverageBlocker>,
    /// Categories explicitly kept outside the immutable A6 denominator.
    pub supplemental_exclusions: Vec<SupplementalExclusion>,
}

/// Complete output of a coverage run, ready to persist via [`write_coverage_outputs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageOutput {
    /// Sorted per-case coverage rows.
    pub rows: Vec<CoverageRow>,
    /// Sorted deterministic smoke selections per observed family.
    pub smoke_selections: Vec<SmokeFamilySelection>,
    /// Canonical six-document Rust source inventory index (`#5264`–`#5269`).
    pub source_inventory_index: Vec<SourceInventoryEntry>,
    /// Aggregate summary and blocker list.
    pub summary: CoverageSummary,
}

/// Options controlling [`run_coverage_with_options`].
#[derive(Debug, Clone)]
pub struct CoverageOptions {
    /// Directory containing the persisted Phase A baseline snapshot.
    pub baseline_dir: PathBuf,
    /// Optional repository root used to locate pinned inputs for real Rust stage observation
    /// and check inventory document presence. Defaults to nearest enclosing Git root of
    /// `baseline_dir`, if any.
    pub observe_source_root: Option<PathBuf>,
    /// Optional library-home override used when tracing pinned inputs (defaults to
    /// `<repo_root>/native` when present).
    pub library_home: Option<PathBuf>,
    /// When `true`, emit `IncompleteEvidence` blockers if any program-bearing row has
    /// `TraceStatus::BaselineOnly`.
    pub require_observed_traces: bool,
    /// When `true`, emit `RevisionMismatch` if `snapshot.git_revision != A6_GIT_REVISION`.
    pub require_a6_revision: bool,
    /// When `true`, emit `IncompleteEvidence` for each missing `#5264`–`#5269` inventory file.
    pub require_inventory_docs: bool,
}

impl CoverageOptions {
    /// Construct strict default options for `baseline_dir`.
    #[must_use]
    pub fn for_baseline(baseline_dir: PathBuf) -> Self {
        Self {
            baseline_dir,
            observe_source_root: None,
            library_home: None,
            require_observed_traces: true,
            require_a6_revision: true,
            require_inventory_docs: false,
        }
    }
}

/// Execute `coverage --baseline DIR --out DIR` and return the summary.
///
/// # Errors
///
/// Returns an error if the baseline snapshot fails offline verification or writing output files
/// fails. Note that coverage blockers (such as dirty/filtered baselines, missing traces, or
/// denominator mismatches) are persisted inside `coverage_summary.json` with
/// `status = "blocked"` rather than dropped.
pub fn coverage(baseline_dir: &Path, out_dir: &Path) -> Result<CoverageSummary, String> {
    let output = run_coverage(baseline_dir)?;
    write_coverage_outputs(out_dir, &output)?;
    Ok(output.summary)
}

/// Build coverage rows, deterministic smoke selections, source inventory index, and reconciliation
/// summary for `baseline_dir` using default options.
///
/// # Errors
///
/// Returns an error if `baseline_dir` fails offline snapshot verification or JSONL parsing.
pub fn run_coverage(baseline_dir: &Path) -> Result<CoverageOutput, String> {
    run_coverage_with_options(&CoverageOptions::for_baseline(baseline_dir.to_path_buf()))
}

/// Build coverage outputs using explicit [`CoverageOptions`].
///
/// # Errors
///
/// Returns an error if `baseline_dir` fails offline snapshot verification or JSONL parsing.
pub fn run_coverage_with_options(options: &CoverageOptions) -> Result<CoverageOutput, String> {
    let verify = verify_snapshot(
        &options.baseline_dir,
        &VerifyOptions {
            offline: true,
            ..VerifyOptions::default()
        },
    )?;
    let metadata = verify.metadata;

    let manifest_bytes = fs::read(options.baseline_dir.join(MANIFEST_FILE))
        .map_err(|error| format!("cannot read {MANIFEST_FILE}: {error}"))?;
    let results_bytes = fs::read(options.baseline_dir.join(RESULTS_FILE))
        .map_err(|error| format!("cannot read {RESULTS_FILE}: {error}"))?;

    let manifest_rows: Vec<InventoryEntry> = parse_jsonl(&manifest_bytes, MANIFEST_FILE)?;
    let result_rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;

    let repo_root = options
        .observe_source_root
        .clone()
        .or_else(|| find_repo_root(&options.baseline_dir));
    let effective_library_home = options
        .library_home
        .clone()
        .or_else(|| repo_root.as_ref().map(|root| root.join("native")));

    let mut blockers = Vec::new();
    check_metadata_blockers(&metadata, options, &mut blockers);

    let index = source_inventory_index(repo_root.as_deref());
    if options.require_inventory_docs {
        for entry in &index {
            if !entry.doc_present {
                blockers.push(CoverageBlocker {
                    kind: CoverageBlockerKind::IncompleteEvidence,
                    subject: Some(entry.issue.clone()),
                    detail: format!(
                        "source inventory document {} is not yet present",
                        entry.doc_path
                    ),
                });
            }
        }
    }

    let mut seen_case_ids = BTreeSet::new();
    let mut duplicate_case_ids = Vec::new();
    let mut rows = Vec::with_capacity(manifest_rows.len());

    for (inv, result) in manifest_rows.iter().zip(result_rows.iter()) {
        if !seen_case_ids.insert(inv.case_id.clone()) {
            duplicate_case_ids.push(inv.case_id.clone());
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::DuplicateCaseId,
                subject: Some(inv.case_id.clone()),
                detail: format!("duplicate case_id '{}' in baseline", inv.case_id),
            });
            continue;
        }
        if is_non_reference_suite_path(&inv.path) {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::MixedSuiteCase,
                subject: Some(inv.case_id.clone()),
                detail: format!(
                    "non-reference suite path '{}' must not enter the A6 denominator",
                    inv.path
                ),
            });
        }
        check_row_evidence_blockers(inv, result, &mut blockers);

        let trace = collect_row_trace(
            inv,
            repo_root.as_deref(),
            effective_library_home.as_deref(),
            options.require_observed_traces,
            &mut blockers,
        );

        let row = build_coverage_row(inv, result, trace);
        if row.owner_leaves.is_empty() {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::MissingOwner,
                subject: Some(row.case_id.clone()),
                detail: "row mapped to zero C-F owning leaves".to_owned(),
            });
        }
        rows.push(row);
    }

    rows.sort_by(|left, right| left.case_id.cmp(&right.case_id));
    let smoke_selections = select_smoke_families(&rows);
    for selection in &smoke_selections {
        if selection.owner_leaves.is_empty() {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::MissingOwner,
                subject: Some(selection.family.clone()),
                detail: format!("family '{}' lacks an owning C-F leaf", selection.family),
            });
        }
    }

    let summary = build_summary(
        &metadata,
        &rows,
        &smoke_selections,
        duplicate_case_ids,
        blockers,
    );

    Ok(CoverageOutput {
        rows,
        smoke_selections,
        source_inventory_index: index,
        summary,
    })
}

/// Write deterministic coverage artifacts into `out_dir`.
///
/// Creates `out_dir` if missing and writes `coverage.jsonl`, `coverage_summary.json`,
/// `smoke_selection.json`, and `source_inventory_index.json`.
///
/// # Errors
///
/// Returns an error if creating `out_dir`, serializing JSON/JSONL, or writing files fails.
pub fn write_coverage_outputs(out_dir: &Path, output: &CoverageOutput) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| {
        format!(
            "cannot create coverage output directory {}: {error}",
            out_dir.display()
        )
    })?;

    let mut jsonl = String::new();
    for row in &output.rows {
        let line = serde_json::to_string(row)
            .map_err(|error| format!("cannot serialize coverage row {}: {error}", row.case_id))?;
        jsonl.push_str(&line);
        jsonl.push('\n');
    }
    fs::write(out_dir.join(COVERAGE_ROWS_FILE), jsonl)
        .map_err(|error| format!("cannot write {COVERAGE_ROWS_FILE}: {error}"))?;

    write_pretty_json(&out_dir.join(COVERAGE_SUMMARY_FILE), &output.summary)?;
    write_pretty_json(&out_dir.join(COVERAGE_SMOKE_FILE), &output.smoke_selections)?;
    write_pretty_json(
        &out_dir.join(COVERAGE_INDEX_FILE),
        &output.source_inventory_index,
    )?;
    Ok(())
}

/// Return the canonical six-document Rust source inventory index (`#5264`–`#5269`).
///
/// Checks whether each inventory Markdown file exists under `repo_root` when provided.
#[must_use]
pub fn source_inventory_index(repo_root: Option<&Path>) -> Vec<SourceInventoryEntry> {
    let entries = [
        (
            "#5264",
            "input",
            "docs/verification/native-roundtrip/input.md",
            vec![
                "crates/radix-diagnostics",
                "crates/radix-semantic-catalog",
                "crates/radix-locale",
                "crates/radix-lexer",
            ],
            vec!["frontmatter/section selection (crates/radix-module/src/driver/source.rs)"],
            vec![
                "#5007", "#5008", "#5009", "#5010", "#5011", "#5012", "#5013",
            ],
        ),
        (
            "#5265",
            "parser",
            "docs/verification/native-roundtrip/parser.md",
            vec!["crates/radix-syntax", "crates/radix-parser"],
            Vec::new(),
            vec![
                "#5014", "#5015", "#5016", "#5017", "#5018", "#5019", "#5020", "#5021",
            ],
        ),
        (
            "#5266",
            "model",
            "docs/verification/native-roundtrip/model.md",
            vec![
                "crates/radix-types",
                "crates/radix-hir",
                "crates/radix-semantic-core",
                "crates/radix-semantic-lower",
            ],
            Vec::new(),
            vec![
                "#5022", "#5023", "#5024", "#5025", "#5026", "#5027", "#5028",
            ],
        ),
        (
            "#5267",
            "typecheck",
            "docs/verification/native-roundtrip/typecheck.md",
            vec!["crates/radix-semantic-typecheck", "crates/radix-intrinsics"],
            Vec::new(),
            vec!["#5029", "#5030", "#5031", "#5032", "#5033", "#5034"],
        ),
        (
            "#5268",
            "passes",
            "docs/verification/native-roundtrip/passes.md",
            vec![
                "crates/radix-semantic",
                "crates/radix-semantic-facts",
                "crates/radix-semantic-borrow",
                "crates/radix-semantic-passes",
                "crates/radix-semantic-kernel",
            ],
            Vec::new(),
            vec!["#5035", "#5036", "#5037"],
        ),
        (
            "#5269",
            "printer",
            "docs/verification/native-roundtrip/printer.md",
            vec!["crates/radix-hir-faber", "crates/radix-format"],
            Vec::new(),
            vec![
                "#5038", "#5039", "#5040", "#5041", "#5042", "#5043", "#5044", "#5045",
            ],
        ),
    ];

    entries
        .into_iter()
        .map(
            |(issue, label, doc_path, crates, extra, leaves)| SourceInventoryEntry {
                issue: issue.to_owned(),
                label: label.to_owned(),
                doc_path: doc_path.to_owned(),
                doc_present: repo_root.is_some_and(|root| root.join(doc_path).is_file()),
                rust_crates: crates.into_iter().map(str::to_owned).collect(),
                additional_scopes: extra.into_iter().map(str::to_owned).collect(),
                join_key: "rust_symbol_or_behavior_group + case_id".to_owned(),
                owner_leaves: leaves.into_iter().map(str::to_owned).collect(),
                gap_policy: "keep uncovered Rust branches and post-A6 #4989 changes visible even with zero A6 rows; assign an owning C-F leaf and split oversized groups before porting".to_owned(),
            },
        )
        .collect()
}

/// Gather real Rust lexer, parser, semantic-analysis, HIR, import, and semantic-check
/// observations for pinned source bytes after verifying `expected_sha256`.
///
/// # Errors
///
/// Returns an error if `raw_bytes` does not match `expected_sha256` or is not valid UTF-8.
pub fn observe_source_bytes(
    case_id: &str,
    locale: &str,
    raw_bytes: &[u8],
    expected_sha256: &str,
    source_path: Option<&Path>,
    library_home: Option<&Path>,
) -> Result<ObservedStageTrace, String> {
    let actual_sha = handroll::sha256_hex(raw_bytes);
    if actual_sha != expected_sha256 {
        return Err(format!(
            "{case_id}: input SHA-256 mismatch (actual {actual_sha} != expected {expected_sha256})"
        ));
    }

    let source = std::str::from_utf8(raw_bytes)
        .map_err(|error| format!("{case_id}: invalid UTF-8 input: {error}"))?;
    let peeled = peel_raw_source(case_id, source).map_err(|error| error.to_string())?;
    if peeled.test.is_some() && peeled.body.trim().is_empty() {
        return Ok(ObservedStageTrace::placeholder(
            TraceStatus::TestOnly,
            Some("test-only document has no program body".to_owned()),
        ));
    }

    let prepared_session = source_path.and_then(|path| {
        if let Some(lib_home) = library_home {
            reconfigure_library_home_for_input_with_override(Some(lib_home), path, true);
        }
        prepare_format_session(path, source).ok()
    });

    let embedded_locale_pack = if prepared_session
        .as_ref()
        .and_then(|prepared| prepared.session.config.locale_pack.as_ref())
        .is_none()
        && !locale.is_empty()
    {
        faber_package::package::embedded_conversion_locale_pack(locale).ok()
    } else {
        None
    };

    let lex_result = match prepared_session
        .as_ref()
        .and_then(|prepared| prepared.session.config.locale_pack.as_ref())
        .or(embedded_locale_pack.as_ref())
    {
        Some(pack) => lex_with_locale_pack(peeled.body, pack),
        None => lex(peeled.body),
    };
    let lexer_error_count = lex_result.errors.len();
    let mut observed_diagnostics = Vec::new();
    for err in &lex_result.errors {
        observed_diagnostics.push(ObservedDiagnosticSummary {
            phase: "lex".to_owned(),
            code: err.diagnostic_id.map(|id| id.code().to_owned()),
            diagnostic_id: err.diagnostic_id.map(|id| id.to_string()),
            severity: "error".to_owned(),
        });
    }

    let edition = prepared_session
        .as_ref()
        .map_or_else(Default::default, |prepared| prepared.session.config.edition);
    let parse_result = parse_with_options(
        lex_result,
        ParseOptions {
            allow_bodyless_functions: false,
            edition,
        },
    );
    let parse_error_count = parse_result.errors.len();
    for err in &parse_result.errors {
        observed_diagnostics.push(ObservedDiagnosticSummary {
            phase: "parse".to_owned(),
            code: err.diagnostic_id.map(|id| id.code().to_owned()),
            diagnostic_id: err.diagnostic_id.map(|id| id.to_string()),
            severity: "error".to_owned(),
        });
    }

    let mut syntax_families = BTreeSet::new();
    let mut imports = BTreeSet::new();
    let mut depth_exceeded: Option<DepthExceeded> = None;
    if let Some(program) = parse_result.program.as_ref() {
        let mut visitor = SyntaxObserverVisitor {
            interner: &parse_result.interner,
            syntax_families: &mut syntax_families,
            imports: &mut imports,
            depth_exceeded: &mut depth_exceeded,
        };
        visitor.visit_program(program);
    }

    let mut hir_families = BTreeSet::new();
    let mut semantic_checks = BTreeSet::new();
    let mut analyze_ran = false;
    let mut hir_available = false;

    if let Some(prepared) = prepared_session.as_ref() {
        let name = source_path
            .and_then(|path| path.to_str())
            .unwrap_or(case_id);
        let analyzed_res = match prepare_program_module_for_name(name, source, &prepared.session) {
            Ok(mut module_prep) => {
                module_prep.session.config.keep_authored_constants = true;
                module_prep.session.config.target = Target::HirFaber;
                if let Some(Ok(file_routes)) = peeled
                    .frontmatter
                    .as_ref()
                    .and_then(FileFrontmatter::routes_result)
                {
                    module_prep.session.config.route_aliases.extend(file_routes);
                }
                analyze_ran = true;
                analyze_source(
                    &module_prep.session,
                    name,
                    source,
                    AnalyzeRequest {
                        cli_program: None,
                        contract: module_prep.contract,
                    },
                )
            }
            Err(diagnostic) => Err(vec![*diagnostic]),
        };
        match analyzed_res {
            Ok(analyzed) => {
                hir_available = true;
                record_compiler_diagnostics(&analyzed.diagnostics, &mut observed_diagnostics);
                observe_analyzed_module(
                    &analyzed,
                    &mut hir_families,
                    &mut imports,
                    &mut semantic_checks,
                );
            }
            Err(diagnostics) => {
                record_compiler_diagnostics(&diagnostics, &mut observed_diagnostics);
            }
        }
    } else if !locale.is_empty() && lexer_error_count == 0 && parse_error_count == 0 {
        semantic_checks.insert("semantic:analysis_skipped_no_source_path".to_owned());
    }

    observed_diagnostics.sort();
    observed_diagnostics.dedup();

    let (status, detail) = match depth_exceeded {
        Some(exceeded) => (
            TraceStatus::Truncated,
            Some(format!(
                "syntax visitor exceeded depth {} (limit {})",
                exceeded.depth, exceeded.limit
            )),
        ),
        None => (TraceStatus::Observed, None),
    };

    Ok(ObservedStageTrace {
        status,
        detail,
        syntax_families: syntax_families.into_iter().collect(),
        hir_families: hir_families.into_iter().collect(),
        imports: imports.into_iter().collect(),
        semantic_checks: semantic_checks.into_iter().collect(),
        observed_diagnostics,
        lexer_error_count,
        parse_error_count,
        analyze_ran,
        hir_available,
    })
}

/// Build deterministic positive and negative smoke selections across every observed family.
///
/// Selects the lexicographically smallest `case_id` with `OutcomeKind::Emitted` as the positive
/// smoke case and the lexicographically smallest `case_id` with `OutcomeKind::ExpectedReject` as
/// the negative smoke case. Missing sides are reported explicitly.
#[must_use]
pub fn select_smoke_families(rows: &[CoverageRow]) -> Vec<SmokeFamilySelection> {
    struct FamilyAccumulator<'a> {
        positive: Option<&'a str>,
        negative: Option<&'a str>,
        total: usize,
        emitted: usize,
        expected_reject: usize,
    }

    let mut families: BTreeMap<String, FamilyAccumulator<'_>> = BTreeMap::new();
    for row in rows {
        for family in observed_families_for_row(row) {
            let entry = families.entry(family).or_insert(FamilyAccumulator {
                positive: None,
                negative: None,
                total: 0,
                emitted: 0,
                expected_reject: 0,
            });
            entry.total += 1;
            match row.outcome {
                OutcomeKind::Emitted => {
                    entry.emitted += 1;
                    if entry
                        .positive
                        .is_none_or(|prev| row.case_id.as_str() < prev)
                    {
                        entry.positive = Some(row.case_id.as_str());
                    }
                }
                OutcomeKind::ExpectedReject => {
                    entry.expected_reject += 1;
                    if entry
                        .negative
                        .is_none_or(|prev| row.case_id.as_str() < prev)
                    {
                        entry.negative = Some(row.case_id.as_str());
                    }
                }
                OutcomeKind::UnexpectedAccept
                | OutcomeKind::UnexpectedReject
                | OutcomeKind::CapabilityRefusal
                | OutcomeKind::MissingContext
                | OutcomeKind::UnsupportedDocument
                | OutcomeKind::InfrastructureFailure => {}
            }
        }
    }

    families
        .into_iter()
        .map(|(family, acc)| {
            let owner_leaves = owners_for_family(&family);
            let positive_missing_reason = if acc.positive.is_none() {
                Some("no emitted baseline case observed this family".to_owned())
            } else {
                None
            };
            let negative_missing_reason = if acc.negative.is_none() {
                Some("no expected_reject baseline case observed this family".to_owned())
            } else {
                None
            };
            SmokeFamilySelection {
                family,
                positive_case_id: acc.positive.map(str::to_owned),
                negative_case_id: acc.negative.map(str::to_owned),
                positive_missing_reason,
                negative_missing_reason,
                total_cases: acc.total,
                emitted_cases: acc.emitted,
                expected_reject_cases: acc.expected_reject,
                owner_leaves,
            }
        })
        .collect()
}

/// Map a coverage row to its owning C–F leaves (`#5005`–`#5045`) strictly from observed stage
/// data (never from filenames).
#[must_use]
pub fn map_owners_for_row(row: &CoverageRow) -> Vec<String> {
    let mut leaves = BTreeSet::new();
    for family in observed_families_for_row(row) {
        for leaf in owners_for_family(&family) {
            leaves.insert(leaf);
        }
    }
    if leaves.is_empty() {
        leaves.insert("#5008".to_owned());
    }
    leaves.into_iter().collect()
}

/// Collect the deterministic family tags genuinely observed on one coverage row.
fn observed_families_for_row(row: &CoverageRow) -> BTreeSet<String> {
    let mut tags = BTreeSet::new();
    tags.insert(format!("locale:{}", row.locale));
    tags.insert(format!("outcome:{}", row.outcome.as_str()));
    tags.insert(format!("stage:{}", row.reference_stage.as_str()));
    if row.test_only {
        tags.insert("section:test_only".to_owned());
    }
    for section in &row.sections {
        tags.insert(format!("section:{}", section.replace(' ', "_")));
    }
    if let Some(target) = row.bound_target.as_deref() {
        tags.insert(format!("bound_target:{target}"));
    }
    if row.faber_target_accepts {
        tags.insert("target_override:faber_accepts".to_owned());
    }
    if row.program_generator_invoked {
        tags.insert("printer:program_emitted".to_owned());
    }
    if row.canonical_program_reemitted {
        tags.insert("printer:canonical_program_reemitted".to_owned());
    }
    if row.canonical_test_reemitted {
        tags.insert("printer:canonical_test_reemitted".to_owned());
    }
    for phase in &row.diagnostic_phases {
        tags.insert(format!("diag_phase:{phase}"));
    }
    for code in &row.diagnostic_codes {
        tags.insert(format!("diag_code:{code}"));
    }
    for warning in &row.warning_codes {
        tags.insert(format!("warning_code:{warning}"));
    }
    for tag in &row.syntax_families {
        tags.insert(tag.clone());
    }
    for tag in &row.hir_families {
        tags.insert(tag.clone());
    }
    for tag in &row.imports {
        tags.insert(tag.clone());
    }
    for tag in &row.semantic_checks {
        tags.insert(tag.clone());
    }
    tags
}

/// Map one observed family key to its owning C–F implementation leaves (`#5005`–`#5045`).
fn owners_for_family(family: &str) -> Vec<String> {
    let leaves: &[&str] = if family.starts_with("locale:") {
        &["#5009", "#5011"]
    } else if family == "section:toml" || family == "section:faber" || family == "section:test_only"
    {
        &["#5008"]
    } else if family == "section:faber_test" {
        &["#5020", "#5044"]
    } else if family.starts_with("section:") {
        &["#5008", "#5044"]
    } else if family.starts_with("bound_target:") || family == "target_override:faber_accepts" {
        &["#5007", "#5045"]
    } else if family.starts_with("outcome:") || family.starts_with("stage:") {
        &["#5007", "#5045"]
    } else if family == "printer:program_emitted" {
        &["#5038", "#5045"]
    } else if family.starts_with("printer:") {
        &["#5044", "#5045"]
    } else if family == "diag_phase:lex" {
        &["#5007", "#5012", "#5013"]
    } else if family == "diag_phase:parse" {
        &["#5007", "#5014", "#5021"]
    } else if family == "diag_phase:resolve" || family == "diag_phase:lower" {
        &["#5007", "#5024", "#5026", "#5028"]
    } else if family == "diag_phase:typecheck" {
        &["#5007", "#5029", "#5030"]
    } else if family == "diag_phase:analysis" {
        &["#5007", "#5035", "#5036", "#5037"]
    } else if family.starts_with("diag_phase:")
        || family.starts_with("diag_code:")
        || family.starts_with("warning_code:")
    {
        &["#5007"]
    } else if family.starts_with("import:") {
        &["#5018", "#5025", "#5039"]
    } else if family.starts_with("syntax:type_") {
        &["#5015", "#5021"]
    } else if family.starts_with("syntax:stmt_func")
        || family.starts_with("syntax:stmt_class")
        || family.starts_with("syntax:stmt_interface")
        || family.starts_with("syntax:stmt_enum")
        || family.starts_with("syntax:stmt_union")
        || family.starts_with("syntax:stmt_type_alias")
        || family.starts_with("syntax:stmt_schema")
        || family.starts_with("syntax:stmt_space")
        || family.starts_with("syntax:stmt_import")
        || family.starts_with("syntax:stmt_size_decl")
    {
        &["#5018", "#5021"]
    } else if family.starts_with("syntax:stmt_describe")
        || family.starts_with("syntax:stmt_test")
        || family.starts_with("syntax:stmt_extract")
        || family.starts_with("syntax:stmt_entry")
    {
        &["#5020", "#5021"]
    } else if family.starts_with("syntax:stmt_") {
        &["#5019", "#5021"]
    } else if family.starts_with("syntax:expr_array")
        || family.starts_with("syntax:expr_object")
        || family.starts_with("syntax:expr_tuple")
        || family.starts_with("syntax:expr_closure")
        || family.starts_with("syntax:expr_range")
        || family.starts_with("syntax:expr_construct")
        || family.starts_with("syntax:expr_reduce")
        || family.starts_with("syntax:expr_carried_reduce")
        || family.starts_with("syntax:expr_scan")
        || family.starts_with("syntax:expr_map")
        || family.starts_with("syntax:expr_sort")
        || family.starts_with("syntax:expr_sort_keys")
    {
        &["#5017", "#5021"]
    } else if family.starts_with("syntax:expr_literal") {
        &["#5013", "#5016"]
    } else if family.starts_with("syntax:expr_") {
        &["#5016", "#5021"]
    } else if family.starts_with("hir:item_") {
        &["#5023", "#5027", "#5041"]
    } else if family.starts_with("hir:stmt_") {
        &["#5023", "#5028", "#5042"]
    } else if family.starts_with("hir:expr_array")
        || family.starts_with("hir:expr_struct")
        || family.starts_with("hir:expr_tuple")
        || family.starts_with("hir:expr_reduction")
        || family.starts_with("hir:expr_carried_reduction")
        || family.starts_with("hir:expr_carried_reduce")
        || family.starts_with("hir:expr_scan")
        || family.starts_with("hir:expr_sort")
        || family.starts_with("hir:expr_sort_keys")
        || family.starts_with("hir:expr_point_construct")
        || family.starts_with("hir:expr_space_specialize")
        || family.starts_with("hir:expr_shaped_")
    {
        &["#5023", "#5028", "#5043"]
    } else if family.starts_with("hir:expr_") {
        &["#5023", "#5028", "#5040"]
    } else if family.starts_with("semantic:kernel_")
        || family.starts_with("semantic:device_")
        || family == "semantic:callable_discipline"
    {
        &["#5036", "#5037"]
    } else if family.starts_with("semantic:shape_") || family.starts_with("semantic:tensor_") {
        &["#5033", "#5037"]
    } else if family == "semantic:provenance" {
        &["#5035", "#5037"]
    } else if family == "semantic:ordo_order" {
        &["#5034", "#5037"]
    } else if family.starts_with("semantic:may_fail")
        || family.starts_with("semantic:direct_failure")
        || family.starts_with("semantic:async")
        || family.starts_with("semantic:generator")
        || family.starts_with("semantic:requires_await")
    {
        &["#5031", "#5037"]
    } else if family.starts_with("semantic:local_constants")
        || family.starts_with("semantic:annotation_contracts")
        || family.starts_with("semantic:cli_program")
        || family.starts_with("semantic:discard_binding")
        || family.starts_with("semantic:library_")
    {
        &["#5037"]
    } else if family.starts_with("semantic:") {
        &["#5032", "#5037"]
    } else {
        &[]
    };
    leaves.iter().map(|leaf| (*leaf).to_owned()).collect()
}

/// Categories explicitly separated from the immutable `2,344`-case A6 denominator.
fn supplemental_exclusions() -> Vec<SupplementalExclusion> {
    vec![
        SupplementalExclusion {
            category: "newer_reference".to_owned(),
            description: "corpus/reference .fab files added after b1b97ed8c5d1377fdfcd2a953d422cb807ca735f (for example concept/space-opt-7-3/space-opt-7-3.fab and concept/space-opt-7-4/space-opt-7-4.fab)".to_owned(),
            replay_policy: "run in a separate supplemental replay pinned to current HEAD SHA, flags, provider, IDs, and expected results".to_owned(),
        },
        SupplementalExclusion {
            category: "behavior".to_owned(),
            description: "corpus/behavior cases are execution/semantic regressions, not part of the A6 single-file roundtrip denominator".to_owned(),
            replay_policy: "track separately against affected Phase C-F/G leaves and post-A6 #4989 changes".to_owned(),
        },
        SupplementalExclusion {
            category: "product".to_owned(),
            description: "corpus/product end-to-end packaging/CLI cases are outside the single-file A6 frontend denominator".to_owned(),
            replay_policy: "keep outside A6 denominator and verify via owning product/backend checks".to_owned(),
        },
        SupplementalExclusion {
            category: "device".to_owned(),
            description: "corpus/device GPU/CPU-KIR/cluster cases require execution controls beyond authored-form frontend roundtrip".to_owned(),
            replay_policy: "track under #5268 / #5047 independently of source acceptance".to_owned(),
        },
    ]
}

fn check_metadata_blockers(
    metadata: &SnapshotMetadata,
    options: &CoverageOptions,
    blockers: &mut Vec<CoverageBlocker>,
) {
    if metadata.suite != A6_SUITE {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::NonReferenceSuite,
            subject: Some(metadata.suite.clone()),
            detail: format!("expected suite '{A6_SUITE}', got '{}'", metadata.suite),
        });
    }
    if metadata.git_dirty {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::DirtyBaseline,
            subject: None,
            detail: "baseline snapshot was captured from a dirty working tree".to_owned(),
        });
    }
    if let Some(filter) = metadata.case_filter.as_deref() {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::FilteredBaseline,
            subject: Some(filter.to_owned()),
            detail: format!("baseline snapshot is filtered to case '{filter}'"),
        });
    }
    if options.require_a6_revision && metadata.git_revision != A6_GIT_REVISION {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::RevisionMismatch,
            subject: Some(metadata.git_revision.clone()),
            detail: format!(
                "baseline git_revision '{}' != pinned A6 '{A6_GIT_REVISION}'",
                metadata.git_revision
            ),
        });
    }
    if metadata.eligibility != BaselineEligibility::EligibleGreen {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::BaselineFault,
            subject: None,
            detail: format!(
                "baseline eligibility is '{}' (blockers: {})",
                metadata.eligibility.as_str(),
                metadata.eligibility_blockers.join("; ")
            ),
        });
    }
    if !metadata.reconciliation.discrepancies.is_empty() {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::IncompleteEvidence,
            subject: None,
            detail: format!(
                "baseline reconciliation has {} discrepanc(ies)",
                metadata.reconciliation.discrepancies.len()
            ),
        });
    }
    if metadata.reconciliation.inventoried_count != A6_CASE_COUNT {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::DenominatorMismatch,
            subject: Some(metadata.reconciliation.inventoried_count.to_string()),
            detail: format!(
                "baseline inventoried_count={} != expected A6 denominator {A6_CASE_COUNT}",
                metadata.reconciliation.inventoried_count
            ),
        });
    }
}

fn check_row_evidence_blockers(
    inv: &InventoryEntry,
    result: &BaselineResultRow,
    blockers: &mut Vec<CoverageBlocker>,
) {
    if inv.schema != INVENTORY_SCHEMA_VERSION {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::IncompleteEvidence,
            subject: Some(inv.case_id.clone()),
            detail: format!("unexpected inventory schema {}", inv.schema),
        });
    }
    match result.judged.outcome {
        OutcomeKind::Emitted => {
            if result.reconstructed.is_none() || result.canonical.is_none() {
                blockers.push(CoverageBlocker {
                    kind: CoverageBlockerKind::IncompleteEvidence,
                    subject: Some(inv.case_id.clone()),
                    detail: "emitted row missing reconstructed or canonical blob".to_owned(),
                });
            }
        }
        OutcomeKind::ExpectedReject => {
            if result.judged.source_errors.is_empty() {
                blockers.push(CoverageBlocker {
                    kind: CoverageBlockerKind::IncompleteEvidence,
                    subject: Some(inv.case_id.clone()),
                    detail: "expected_reject row has empty source_errors".to_owned(),
                });
            }
        }
        OutcomeKind::UnexpectedAccept
        | OutcomeKind::UnexpectedReject
        | OutcomeKind::CapabilityRefusal
        | OutcomeKind::MissingContext
        | OutcomeKind::UnsupportedDocument
        | OutcomeKind::InfrastructureFailure => {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::BaselineFault,
                subject: Some(inv.case_id.clone()),
                detail: format!(
                    "baseline row has non-eligible outcome '{}'",
                    result.judged.outcome.as_str()
                ),
            });
        }
    }
}

fn collect_row_trace(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    library_home: Option<&Path>,
    require_observed_traces: bool,
    blockers: &mut Vec<CoverageBlocker>,
) -> ObservedStageTrace {
    if inv.test_only {
        return ObservedStageTrace::placeholder(
            TraceStatus::TestOnly,
            Some("test-only document has no program body".to_owned()),
        );
    }

    let Some(root) = repo_root else {
        if require_observed_traces {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::IncompleteEvidence,
                subject: Some(inv.case_id.clone()),
                detail: "no source root available for real Rust stage observation".to_owned(),
            });
        }
        return ObservedStageTrace::placeholder(
            TraceStatus::BaselineOnly,
            Some("no source root provided".to_owned()),
        );
    };

    let candidate_path = root.join(&inv.path);
    if !candidate_path.is_file() {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::MissingPinnedInput,
            subject: Some(inv.case_id.clone()),
            detail: format!("pinned source file not found at '{}'", inv.path),
        });
        return ObservedStageTrace::placeholder(
            TraceStatus::MissingPinnedInput,
            Some(format!("missing {}", inv.path)),
        );
    }

    let raw_bytes = match fs::read(&candidate_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::IncompleteEvidence,
                subject: Some(inv.case_id.clone()),
                detail: format!("cannot read '{}': {error}", inv.path),
            });
            return ObservedStageTrace::placeholder(
                TraceStatus::ReadError,
                Some(error.to_string()),
            );
        }
    };

    let actual_sha = handroll::sha256_hex(&raw_bytes);
    if actual_sha != inv.input_sha256 {
        blockers.push(CoverageBlocker {
            kind: CoverageBlockerKind::IdentityMismatch,
            subject: Some(inv.case_id.clone()),
            detail: format!(
                "SHA-256 mismatch for '{}' (actual {actual_sha} != manifest {})",
                inv.path, inv.input_sha256
            ),
        });
        return ObservedStageTrace::placeholder(
            TraceStatus::IdentityMismatch,
            Some(format!(
                "actual {actual_sha} != expected {}",
                inv.input_sha256
            )),
        );
    }

    match observe_source_bytes(
        &inv.case_id,
        &inv.locale,
        &raw_bytes,
        &inv.input_sha256,
        Some(&candidate_path),
        library_home,
    ) {
        Ok(trace) => {
            if trace.status == TraceStatus::Truncated {
                blockers.push(CoverageBlocker {
                    kind: CoverageBlockerKind::IncompleteEvidence,
                    subject: Some(inv.case_id.clone()),
                    detail: trace
                        .detail
                        .clone()
                        .unwrap_or_else(|| "trace truncated".to_owned()),
                });
            }
            trace
        }
        Err(error) => {
            blockers.push(CoverageBlocker {
                kind: CoverageBlockerKind::IncompleteEvidence,
                subject: Some(inv.case_id.clone()),
                detail: error.clone(),
            });
            ObservedStageTrace::placeholder(TraceStatus::ReadError, Some(error))
        }
    }
}

fn build_coverage_row(
    inv: &InventoryEntry,
    result: &BaselineResultRow,
    trace: ObservedStageTrace,
) -> CoverageRow {
    let mut diagnostic_codes = BTreeSet::new();
    let mut diagnostic_ids = BTreeSet::new();
    let mut diagnostic_phases = BTreeSet::new();
    for diag in result
        .judged
        .source_errors
        .iter()
        .chain(result.judged.post_source_errors.iter())
        .chain(result.judged.normalization_errors.iter())
    {
        if !diag.key.phase.is_empty() {
            diagnostic_phases.insert(diag.key.phase.clone());
        }
        if let Some(code) = diag.key.code.as_deref() {
            diagnostic_codes.insert(code.to_owned());
        }
        if let Some(id) = diag.key.diagnostic_id.as_deref() {
            diagnostic_ids.insert(id.to_owned());
        }
    }
    let mut warning_codes = BTreeSet::new();
    for warning in &result.judged.warnings {
        if let Some(code) = warning.code.as_deref() {
            warning_codes.insert(code.to_owned());
        }
    }

    let faber_target_accepts = inv
        .target_overrides
        .get(FABER_ROUTE)
        .is_some_and(|pin| pin.accepts);
    let program_generator_invoked = result
        .program_flags
        .as_ref()
        .is_some_and(|flags| flags.generator_invoked);

    let mut row = CoverageRow {
        schema: COVERAGE_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        sections: inv.sections.clone(),
        has_program: inv.has_program,
        has_test_section: inv.has_test_section,
        test_only: inv.test_only,
        bound_target: inv.bound_target.clone(),
        faber_target_accepts,
        outcome: result.judged.outcome,
        reference_stage: result.judged.reference_stage,
        normalization_status: result.judged.normalization_status.map(|status| {
            match status {
                crate::native_roundtrip::outcome::NormalizationStatus::Succeeded => "succeeded",
                crate::native_roundtrip::outcome::NormalizationStatus::Failed => "failed",
                crate::native_roundtrip::outcome::NormalizationStatus::HeaderOnly => "header_only",
                crate::native_roundtrip::outcome::NormalizationStatus::UnsupportedDocument => {
                    "unsupported_document"
                }
                crate::native_roundtrip::outcome::NormalizationStatus::HarnessFailure => {
                    "harness_failure"
                }
            }
            .to_owned()
        }),
        expected_reject_tokens: result.judged.expected_reject_tokens.clone(),
        diagnostic_codes: diagnostic_codes.into_iter().collect(),
        diagnostic_ids: diagnostic_ids.into_iter().collect(),
        diagnostic_phases: diagnostic_phases.into_iter().collect(),
        warning_codes: warning_codes.into_iter().collect(),
        trace_status: trace.status,
        trace_detail: trace.detail,
        syntax_families: trace.syntax_families,
        hir_families: trace.hir_families,
        imports: trace.imports,
        semantic_checks: trace.semantic_checks,
        program_generator_invoked,
        canonical_program_reemitted: result.canonical_program_reemitted,
        canonical_test_reemitted: result.canonical_test_reemitted,
        owner_leaves: Vec::new(),
    };
    row.owner_leaves = map_owners_for_row(&row);
    row
}

fn build_summary(
    metadata: &SnapshotMetadata,
    rows: &[CoverageRow],
    smoke_selections: &[SmokeFamilySelection],
    duplicate_case_ids: Vec<String>,
    blockers: Vec<CoverageBlocker>,
) -> CoverageSummary {
    let mut counts_by_outcome = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    let mut counts_by_trace_status = BTreeMap::new();
    let mut counts_by_owner_leaf = BTreeMap::new();

    for row in rows {
        *counts_by_outcome
            .entry(row.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(row.locale.clone()).or_insert(0) += 1;
        *counts_by_stage
            .entry(row.reference_stage.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_trace_status
            .entry(row.trace_status.as_str().to_owned())
            .or_insert(0) += 1;
        for leaf in &row.owner_leaves {
            *counts_by_owner_leaf.entry(leaf.clone()).or_insert(0) += 1;
        }
    }

    let families_with_positive_smoke = smoke_selections
        .iter()
        .filter(|sel| sel.positive_case_id.is_some())
        .count();
    let families_with_negative_smoke = smoke_selections
        .iter()
        .filter(|sel| sel.negative_case_id.is_some())
        .count();
    let families_missing_positive = smoke_selections.len() - families_with_positive_smoke;
    let families_missing_negative = smoke_selections.len() - families_with_negative_smoke;

    let status = if blockers.is_empty() {
        CoverageStatus::Ready
    } else {
        CoverageStatus::Blocked
    };

    CoverageSummary {
        schema: COVERAGE_SCHEMA_VERSION,
        status,
        a6_git_revision: A6_GIT_REVISION.to_owned(),
        baseline_git_revision: metadata.git_revision.clone(),
        baseline_suite: metadata.suite.clone(),
        baseline_suite_revision: metadata.suite_revision.clone(),
        baseline_eligibility: metadata.eligibility,
        manifest_sha256: metadata.manifest_sha256.clone(),
        results_sha256: metadata.results_sha256.clone(),
        canonical_corpus_sha256: metadata.canonical_corpus_sha256.clone(),
        total_cases: metadata.reconciliation.inventoried_count,
        expected_denominator: A6_CASE_COUNT,
        reconciled_once_count: rows.len(),
        duplicate_case_ids,
        counts_by_outcome,
        counts_by_locale,
        counts_by_stage,
        counts_by_trace_status,
        counts_by_owner_leaf,
        family_count: smoke_selections.len(),
        families_with_positive_smoke,
        families_with_negative_smoke,
        families_missing_positive,
        families_missing_negative,
        blockers,
        supplemental_exclusions: supplemental_exclusions(),
    }
}

fn is_non_reference_suite_path(path: &str) -> bool {
    path.starts_with("corpus/behavior/")
        || path.starts_with("corpus/product/")
        || path.starts_with("corpus/device/")
}

fn parse_jsonl<T: for<'de> Deserialize<'de>>(bytes: &[u8], label: &str) -> Result<Vec<T>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| format!("{label} is not valid UTF-8: {error}"))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: T = serde_json::from_str(line)
            .map_err(|error| format!("invalid JSON in {label} line {}: {error}", idx + 1))?;
        rows.push(row);
    }
    Ok(rows)
}

fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let mut encoded = serde_json::to_string_pretty(value)
        .map_err(|error| format!("cannot serialize {}: {error}", path.display()))?;
    encoded.push('\n');
    fs::write(path, encoded).map_err(|error| format!("cannot write {}: {error}", path.display()))
}

fn record_compiler_diagnostics(
    diagnostics: &[Diagnostic],
    out: &mut Vec<ObservedDiagnosticSummary>,
) {
    for diag in diagnostics {
        let severity = match diag.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        };
        out.push(ObservedDiagnosticSummary {
            phase: diag.phase.to_string(),
            code: diag.code.map(str::to_owned),
            diagnostic_id: diag.diagnostic_id.map(|id| id.to_string()),
            severity: severity.to_owned(),
        });
    }
}

fn observe_analyzed_module(
    analyzed: &AnalyzedModule,
    hir_families: &mut BTreeSet<String>,
    imports: &mut BTreeSet<String>,
    semantic_checks: &mut BTreeSet<String>,
) {
    let mut visitor = HirObserverVisitor { hir_families };
    visitor.visit_program(&analyzed.hir);

    if !analyzed.libraries.bindings.is_empty() {
        imports.insert("import:library_registry_binding".to_owned());
        semantic_checks.insert("semantic:library_bindings".to_owned());
    }
    if !analyzed.libraries.items.is_empty() {
        semantic_checks.insert("semantic:library_items".to_owned());
    }
    if !analyzed.shape_obligations.calls.is_empty()
        || !analyzed.shape_obligations.functions.is_empty()
        || !analyzed.shape_obligations.stores.is_empty()
    {
        semantic_checks.insert("semantic:shape_obligations".to_owned());
    }
    if !analyzed.shape_obligations.call_size_bindings.is_empty() {
        semantic_checks.insert("semantic:shape_size_bindings".to_owned());
    }
    if !analyzed.tensor_edge_policies.calls.is_empty()
        || !analyzed.tensor_edge_policies.shifted_expressions.is_empty()
    {
        semantic_checks.insert("semantic:tensor_edge_policies".to_owned());
    }
    if !analyzed
        .tensor_edge_policies
        .ordo_order
        .comparisons
        .is_empty()
    {
        semantic_checks.insert("semantic:ordo_order".to_owned());
    }
    if !analyzed.kernel_requirements.kernels.is_empty() {
        semantic_checks.insert("semantic:kernel_requirements".to_owned());
    }
    if !analyzed.kernel_requirements.regions.is_empty() {
        semantic_checks.insert("semantic:device_regions".to_owned());
    }
    if !analyzed.kernel_eligibility.functions.is_empty() {
        semantic_checks.insert("semantic:kernel_eligibility".to_owned());
    }
    if !analyzed.callable_discipline.is_empty() {
        semantic_checks.insert("semantic:callable_discipline".to_owned());
    }
    if !analyzed.local_constant_facts.is_empty() {
        semantic_checks.insert("semantic:local_constants".to_owned());
    }
    if !analyzed.annotation_contracts.applications.is_empty() {
        semantic_checks.insert("semantic:annotation_contracts".to_owned());
    }
    if !analyzed.provenance.is_empty() {
        semantic_checks.insert("semantic:provenance".to_owned());
    }
    if analyzed.cli_program.is_some() {
        semantic_checks.insert("semantic:cli_program".to_owned());
    }
    if !analyzed.discard_binding_exprs.is_empty() {
        semantic_checks.insert("semantic:discard_binding".to_owned());
    }
    if analyzed
        .function_facts
        .by_def
        .values()
        .chain(analyzed.function_facts.entry.iter())
        .any(|fact| fact.may_fail)
    {
        semantic_checks.insert("semantic:may_fail".to_owned());
    }
    if analyzed
        .function_facts
        .by_def
        .values()
        .chain(analyzed.function_facts.entry.iter())
        .any(|fact| fact.direct_failure)
    {
        semantic_checks.insert("semantic:direct_failure".to_owned());
    }
    if analyzed
        .function_facts
        .by_def
        .values()
        .chain(analyzed.function_facts.entry.iter())
        .any(|fact| fact.is_async)
    {
        semantic_checks.insert("semantic:async".to_owned());
    }
    if analyzed
        .function_facts
        .by_def
        .values()
        .chain(analyzed.function_facts.entry.iter())
        .any(|fact| fact.is_generator)
    {
        semantic_checks.insert("semantic:generator".to_owned());
    }
    if analyzed
        .function_facts
        .by_def
        .values()
        .chain(analyzed.function_facts.entry.iter())
        .any(|fact| fact.requires_await)
    {
        semantic_checks.insert("semantic:requires_await".to_owned());
    }
}

struct SyntaxObserverVisitor<'a> {
    interner: &'a Interner,
    syntax_families: &'a mut BTreeSet<String>,
    imports: &'a mut BTreeSet<String>,
    depth_exceeded: &'a mut Option<DepthExceeded>,
}

impl Visitor for SyntaxObserverVisitor<'_> {
    fn visit_program(&mut self, program: &Program) {
        for stmt in &program.statements {
            self.visit_stmt(stmt);
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        self.syntax_families
            .insert(format!("syntax:stmt_{}", stmt_kind_label(&stmt.kind)));
        if let StmtKind::Import(import) = &stmt.kind {
            if let Some(target) = import.target.as_ref() {
                let target_word = self.interner.resolve(target.name);
                self.imports
                    .insert(format!("import:target_native:{target_word}"));
            }
            let raw_path = self.interner.resolve(import.path);
            let origin = if raw_path.starts_with("norma:") {
                "norma"
            } else if raw_path.starts_with("./") || raw_path.starts_with("../") {
                "relative"
            } else {
                "other"
            };
            self.imports.insert(format!("import:origin:{origin}"));
            let kind_label = match &import.kind {
                ImportKind::Named { .. } => "named",
                ImportKind::Wildcard { .. } => "wildcard",
                ImportKind::Selective { .. } => "selective",
            };
            self.imports.insert(format!("import:kind:{kind_label}"));
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        self.syntax_families
            .insert(format!("syntax:expr_{}", expr_kind_label(&expr.kind)));
        walk_expr(self, expr);
    }

    fn visit_type_expr(&mut self, ty: &TypeExpr) {
        self.syntax_families
            .insert(format!("syntax:type_{}", type_expr_kind_label(&ty.kind)));
        walk_type_expr(self, ty);
    }

    fn on_depth_exceeded(&mut self, report: DepthExceeded) {
        if self.depth_exceeded.is_none() {
            *self.depth_exceeded = Some(report);
        }
    }
}

struct HirObserverVisitor<'a> {
    hir_families: &'a mut BTreeSet<String>,
}

impl HirVisitor for HirObserverVisitor<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        self.hir_families
            .insert(format!("hir:item_{}", hir_item_kind_label(&item.kind)));
        walk_item(self, item);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.hir_families
            .insert(format!("hir:stmt_{}", hir_stmt_kind_label(&stmt.kind)));
        walk_hir_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.hir_families
            .insert(format!("hir:expr_{}", hir_expr_kind_label(&expr.kind)));
        walk_hir_expr(self, expr);
    }
}

const fn stmt_kind_label(kind: &StmtKind) -> &'static str {
    match kind {
        StmtKind::Var(_) => "var",
        StmtKind::SizeDecl(_) => "size_decl",
        StmtKind::Func(_) => "func",
        StmtKind::Class(_) => "class",
        StmtKind::Interface(_) => "interface",
        StmtKind::TypeAlias(_) => "type_alias",
        StmtKind::Schema(_) => "schema",
        StmtKind::Space(_) => "space",
        StmtKind::Enum(_) => "enum",
        StmtKind::Union(_) => "union",
        StmtKind::Import(_) => "import",
        StmtKind::Describe(_) => "describe",
        StmtKind::Test(_) => "test",
        StmtKind::Extract(_) => "extract",
        StmtKind::Block(_) => "block",
        StmtKind::Expr(_) => "expr",
        StmtKind::IncDec(_) => "inc_dec",
        StmtKind::If(_) => "if",
        StmtKind::For(_) => "for",
        StmtKind::Stop => "stop",
        StmtKind::Switch(_) => "switch",
        StmtKind::Match(_) => "match",
        StmtKind::Guard(_) => "guard",
        StmtKind::Do(_) => "do",
        StmtKind::Return(_) => "return",
        StmtKind::ReturnThread(_) => "return_thread",
        StmtKind::Break(_) => "break",
        StmtKind::Continue(_) => "continue",
        StmtKind::Throw(_) => "throw",
        StmtKind::Panic(_) => "panic",
        StmtKind::Pass(_) => "pass",
        StmtKind::Assert(_) => "assert",
        StmtKind::Require(_) => "require",
        StmtKind::Reject(_) => "reject",
        StmtKind::Output(_) => "output",
        StmtKind::Entry(_) => "entry",
        StmtKind::ReturnAwait(_) => "return_await",
        StmtKind::AwaitDiscard(_) => "await_discard",
        StmtKind::YieldAwait(_) => "yield_await",
    }
}

const fn expr_kind_label(kind: &ExprKind) -> &'static str {
    match kind {
        ExprKind::Ident(_) => "ident",
        ExprKind::Literal(_) => "literal",
        ExprKind::Empty(_) => "empty",
        ExprKind::KeywordLiteral(_) => "keyword_literal",
        ExprKind::Binary(_) => "binary",
        ExprKind::Unary(_) => "unary",
        ExprKind::Ternary(_) => "ternary",
        ExprKind::Call(_) => "call",
        ExprKind::Member(_) => "member",
        ExprKind::Index(_) => "index",
        ExprKind::SuperscriptPower(_) => "superscript_power",
        ExprKind::Gradient(_) => "gradient",
        ExprKind::OptionalChain(_) => "optional_chain",
        ExprKind::NonNull(_) => "non_null",
        ExprKind::Assign(_) => "assign",
        ExprKind::Ascribe(_) => "ascribe",
        ExprKind::Variant(_) => "variant",
        ExprKind::Closure(_) => "closure",
        ExprKind::Yield(_) => "yield",
        ExprKind::Array(_) => "array",
        ExprKind::Object(_) => "object",
        ExprKind::Range(_) => "range",
        ExprKind::Conversion(_) => "conversion",
        ExprKind::ShapedConversion(_) => "shaped_conversion",
        ExprKind::FormatCall(_) => "format_call",
        ExprKind::Read(_) => "read",
        ExprKind::Route(_) => "route",
        ExprKind::Comptime(_) => "comptime",
        ExprKind::Embed(_) => "embed",
        ExprKind::Self_(_) => "self",
        ExprKind::Paren(_) => "paren",
        ExprKind::TypeCheck(_) => "type_check",
        ExprKind::Tuple(_) => "tuple",
        ExprKind::Construct(_) => "construct",
        ExprKind::Reduce(_) => "reduce",
        ExprKind::CarriedReduce(_) => "carried_reduce",
        ExprKind::Scan(_) => "scan",
        ExprKind::Map(_) => "map",
        ExprKind::Sort(_) => "sort",
        ExprKind::SortKeys(_) => "sort_keys",
        ExprKind::CopyInto(_) => "copy_into",
        ExprKind::Trap(_) => "trap",
        ExprKind::CallDefault(_) => "call_default",
        ExprKind::Format(_) => "format",
        ExprKind::SpaceSpecialize(_) => "space_specialize",
    }
}

const fn type_expr_kind_label(kind: &TypeExprKind) -> &'static str {
    match kind {
        TypeExprKind::Infer => "infer",
        TypeExprKind::UnionHole => "union_hole",
        TypeExprKind::FieldListHole => "field_list_hole",
        TypeExprKind::Named(_, _) => "named",
        TypeExprKind::Qualified(_, _) => "qualified",
        TypeExprKind::Tensor(_, _) => "tensor",
        TypeExprKind::Sparse(_, _) => "sparse",
        TypeExprKind::Vector(_, _) => "vector",
        TypeExprKind::Matrix(_, _) => "matrix",
        TypeExprKind::Atomic(_) => "atomic",
        TypeExprKind::PromiseFailable(_, _) => "promise_failable",
        TypeExprKind::AsyncCursor(_, _) => "async_cursor",
        TypeExprKind::Func(_) => "func",
        TypeExprKind::Union(_) => "union",
        TypeExprKind::Intersection(_) => "intersection",
        TypeExprKind::ParamInt { .. } => "param_int",
        TypeExprKind::ParamFloat { .. } => "param_float",
        TypeExprKind::ParamBits { .. } => "param_bits",
        TypeExprKind::ParamDecimal { .. } => "param_decimal",
        TypeExprKind::ParamWords { .. } => "param_words",
        TypeExprKind::ParamPages { .. } => "param_pages",
        TypeExprKind::Point(_) => "point",
        TypeExprKind::Field { .. } => "field",
    }
}

const fn hir_item_kind_label(kind: &HirItemKind) -> &'static str {
    match kind {
        HirItemKind::Function(_) => "function",
        HirItemKind::Struct(_) => "struct",
        HirItemKind::Enum(_) => "enum",
        HirItemKind::Interface(_) => "interface",
        HirItemKind::TypeAlias(_) => "type_alias",
        HirItemKind::Schema(_) => "schema",
        HirItemKind::Constant(_) => "constant",
        HirItemKind::Import(_) => "import",
        HirItemKind::Space(_) => "space",
    }
}

const fn hir_stmt_kind_label(kind: &HirStatementKind) -> &'static str {
    match kind {
        HirStatementKind::Local(_) => "local",
        HirStatementKind::Expr(_) => "expr",
        HirStatementKind::Return(_) => "return",
        HirStatementKind::ReturnThread(_) => "return_thread",
        HirStatementKind::ReduceNext(_) => "reduce_next",
        HirStatementKind::ReduceStop => "reduce_stop",
        HirStatementKind::UnsupportedReduceStop => "unsupported_reduce_stop",
        HirStatementKind::Break(_) => "break",
        HirStatementKind::Continue(_) => "continue",
        HirStatementKind::Pass => "pass",
        HirStatementKind::IncDec { .. } => "inc_dec",
        HirStatementKind::Guard { .. } => "guard",
    }
}

const fn hir_expr_kind_label(kind: &HirExpressionKind) -> &'static str {
    match kind {
        HirExpressionKind::Path(_) => "path",
        HirExpressionKind::Literal(_) => "literal",
        HirExpressionKind::Empty => "empty",
        HirExpressionKind::Binary(_, _, _) => "binary",
        HirExpressionKind::Unary(_, _) => "unary",
        HirExpressionKind::Call(_, _, _, _) => "call",
        HirExpressionKind::Gradient { .. } => "gradient",
        HirExpressionKind::MethodCall { .. } => "method_call",
        HirExpressionKind::Field(_, _) => "field",
        HirExpressionKind::Index(_, _) => "index",
        HirExpressionKind::OptionalChain { .. } => "optional_chain",
        HirExpressionKind::NonNull { .. } => "non_null",
        HirExpressionKind::Block(_) => "block",
        HirExpressionKind::If { .. } => "if",
        HirExpressionKind::Match { .. } => "match",
        HirExpressionKind::PolicyDispatch { .. } => "policy_dispatch",
        HirExpressionKind::PolicyTest { .. } => "policy_test",
        HirExpressionKind::For { .. } => "for",
        HirExpressionKind::ForLockstep { .. } => "for_lockstep",
        HirExpressionKind::ForFields { .. } => "for_fields",
        HirExpressionKind::MapFields { .. } => "map_fields",
        HirExpressionKind::ForRange { .. } => "for_range",
        HirExpressionKind::Range { .. } => "range",
        HirExpressionKind::Assign(_, _) => "assign",
        HirExpressionKind::Marked { .. } => "marked",
        HirExpressionKind::ConversionAssign { .. } => "conversion_assign",
        HirExpressionKind::Array(_) => "array",
        HirExpressionKind::Struct(_, _) => "struct",
        HirExpressionKind::Tuple(_, _) => "tuple",
        HirExpressionKind::FormatCall(_, _) => "format_call",
        HirExpressionKind::ReadLine => "read_line",
        HirExpressionKind::Comptime(_) => "comptime",
        HirExpressionKind::Embed(_) => "embed",
        HirExpressionKind::Assert { .. } => "assert",
        HirExpressionKind::Panic(_) => "panic",
        HirExpressionKind::Throw(_) => "throw",
        HirExpressionKind::Handled { .. } => "handled",
        HirExpressionKind::Trap { .. } => "trap",
        HirExpressionKind::CallDefault { .. } => "call_default",
        HirExpressionKind::Closure { .. } => "closure",
        HirExpressionKind::LegacySuspend(_) => "legacy_suspend",
        HirExpressionKind::ReturnAwait(_) => "return_await",
        HirExpressionKind::Await(_) => "await",
        HirExpressionKind::Yield(_) => "yield",
        HirExpressionKind::Ascribe { .. } => "ascribe",
        HirExpressionKind::Conversion { .. } => "conversion",
        HirExpressionKind::Widen { .. } => "widen",
        HirExpressionKind::Route { .. } => "route",
        HirExpressionKind::Ref(_, _) => "ref",
        HirExpressionKind::Deref(_) => "deref",
        HirExpressionKind::TypeCheck { .. } => "type_check",
        HirExpressionKind::CopyInto { .. } => "copy_into",
        HirExpressionKind::SinkInto { .. } => "sink_into",
        HirExpressionKind::Format { .. } => "format",
        HirExpressionKind::Error => "error",
        HirExpressionKind::Reduction { .. } => "reduction",
        HirExpressionKind::CarriedReduction { .. } => "carried_reduction",
        HirExpressionKind::CarriedReduce { .. } => "carried_reduce",
        HirExpressionKind::Scan { .. } => "scan",
        HirExpressionKind::Sort { .. } => "sort",
        HirExpressionKind::ShapedCompare { .. } => "shaped_compare",
        HirExpressionKind::ShapedConversion { .. } => "shaped_conversion",
        HirExpressionKind::ShapedConversionAssign { .. } => "shaped_conversion_assign",
        HirExpressionKind::PointConstruct { .. } => "point_construct",
        HirExpressionKind::SpaceSpecialize { .. } => "space_specialize",
        HirExpressionKind::SortKeys { .. } => "sort_keys",
    }
}
