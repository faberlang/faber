//! Coordinate source analysis, HIR aspect recognition, and optional Lean checking.
//!
//! Source text and a diagnostic name enter the prepared-program analysis path, which may discover
//! imports when the name identifies a file. Successful analysis supplies coherent HIR and types to
//! `crate::aspect`; recognition, proof generation, and coverage classification live there, not
//! here. Analysis failure returns diagnostics without coverage. Otherwise success requires at least
//! one coverage entry and every entry to be proven; a clean analysis alone is not verification.
//!
//! Locale/import preparation can read support files. A configured Lean checker may write temporary
//! projects and launch Lake/Lean; tool failures remain coverage evidence, not source diagnostics.
//! Without a checker, recognized records are marked unavailable rather than trusted. This service
//! does not execute the input program, print a report, or exit the process; the caller owns those
//! product decisions.

use crate::aspect::{
    HirAspectBackendKind, HirAspectCheckResult, HirAspectCheckStatus, HirAspectCoverageReport, HirAspectCoverageStatus,
    HirAspectEvidence, HirAspectRecordKind, HirAspectReport, HirAspectVerifier, LeanAspectChecker,
    LeanAspectCheckerConfig, report_hir_aspects, summarize_hir_aspect_coverage,
};
use crate::diagnostics::Diagnostic;
use crate::driver::{AnalyzedModule, Config, Session};

/// Evidence used for recognized obligations when the caller supplies no checker configuration.
const LEAN_UNSET_SUMMARY: &str = "no Lean checker was configured";

/// Analysis diagnostics and aspect-verification outcome for one source input.
///
/// An empty diagnostic list is not proof of verification: inspect `success` and `coverage`.
#[derive(Debug)]
pub struct VerifySourceResult {
    /// `None` when preparation or analysis failed; `Some` may contain no aspect entries.
    pub coverage: Option<HirAspectCoverageReport>,
    /// Preparation/analysis diagnostics in producer order, possibly empty or warning-only.
    /// Checker failures are represented in `coverage` instead of being appended here.
    pub diagnostics: Vec<Diagnostic>,
    /// True only after successful analysis with nonempty coverage whose entries are all `Proven`.
    /// Missing tools, failed/skipped/abstracted entries, and no entries all leave this false.
    pub success: bool,
}

/// Analyze and verify source using the default configuration and checkout locale-root discovery.
///
/// `name` labels diagnostics and participates in file/import discovery; `source` is the supplied
/// source text, not a filename to read. `None` for `checker_config` records checker-unavailable
/// evidence for recognized obligations and cannot produce success. This does not run the program.
/// Use [`verify_source_with_config`] when embedding with a caller-owned locale policy.
///
/// # Errors
///
/// Preparation and analysis failures are returned in `VerifySourceResult::diagnostics` with no
/// coverage. Checker I/O, toolchain, timeout, and proof failures are returned as coverage evidence
/// with `success == false`, not as a Rust `Err`.
#[must_use]
pub fn verify_source(name: &str, source: &str, checker_config: Option<LeanAspectCheckerConfig>) -> VerifySourceResult {
    verify_source_with_config(name, source, checker_config, &Config::default().with_dev_locale_root())
}

/// Analyze and verify source under a caller-owned configuration.
///
/// Clones `locale_config` into a fresh session, preserving its reader-pack root and loader for
/// frontmatter resolution. Other configuration fields are also retained. `name` may trigger
/// file/import discovery; `source` supplies the text. Neither argument is written by this service.
/// A configured checker may create temporary proof files and invoke Lake/Lean; with `None`, only
/// recognition and checker-unavailable coverage are produced.
///
/// # Errors
///
/// Preparation/analysis failures return diagnostics, `coverage: None`, and `success: false`.
/// After analysis, checker failures stay in coverage and success requires nonempty, all-proven
/// entries. Diagnostics from successful analysis are retained independently of that predicate.
#[must_use]
pub fn verify_source_with_config(
    name: &str,
    source: &str,
    checker_config: Option<LeanAspectCheckerConfig>,
    locale_config: &Config,
) -> VerifySourceResult {
    let session = Session::new(locale_config.clone());
    let analysis = match crate::program::analyze_prepared_program_name(&session, name, source) {
        Ok(analysis) => analysis,
        Err(diagnostics) => return VerifySourceResult { coverage: None, diagnostics, success: false },
    };

    let coverage = coverage_for_analysis(&analysis, checker_config);
    let success = coverage_proves_success(&coverage);

    VerifySourceResult { coverage: Some(coverage), diagnostics: analysis.diagnostics, success }
}

/// Recognize aspects against one analysis's own type arena, then join ordered checker results.
///
/// Recognition does not use source-name rendering; the report and type identities come from the
/// same analyzed module. The checker owns temporary-project creation and cleanup.
fn coverage_for_analysis(
    analysis: &AnalyzedModule,
    checker_config: Option<LeanAspectCheckerConfig>,
) -> HirAspectCoverageReport {
    let aspect_report = report_hir_aspects(&analysis.hir, &analysis.types);
    let check_results = match checker_config {
        Some(config) => LeanAspectChecker::new(config, std::env::temp_dir()).verify(&aspect_report),
        None => checker_unavailable_results(&aspect_report),
    };
    summarize_hir_aspect_coverage(&aspect_report, &check_results, HirAspectBackendKind::Lean)
}

/// Refuse vacuous success: checking no obligations must not certify an unverified program.
#[must_use]
fn coverage_proves_success(coverage: &HirAspectCoverageReport) -> bool {
    let entries = coverage.entries();
    !entries.is_empty()
        && entries
            .iter()
            .all(|entry| entry.status == HirAspectCoverageStatus::Proven)
}

/// Supply one unavailable result per recognized record, in report order.
///
/// Coverage joins checker results positionally over recognized records only; skipped and unproven
/// candidates must not consume a placeholder and shift subsequent results.
#[must_use]
fn checker_unavailable_results(report: &HirAspectReport) -> Vec<HirAspectCheckResult> {
    report
        .records()
        .iter()
        .filter(|record| record.record_kind == HirAspectRecordKind::Recognized)
        .map(|_| HirAspectCheckResult {
            status: HirAspectCheckStatus::ToolchainMissing,
            evidence: HirAspectEvidence(LEAN_UNSET_SUMMARY.to_owned()),
            counterexample: Vec::new(),
            backend: HirAspectBackendKind::Lean,
        })
        .collect()
}
