//! Source analysis followed by HIR aspect recognition and optional Lean checking.
//!
//! This service accepts source text and locale/import policy, obtains a coherent analyzed module
//! through `crate::program`, and returns diagnostics plus per-obligation coverage. Recognition,
//! proof generation, and coverage classification belong to `crate::aspect`; product adapters own
//! rendering and exit status. No target code is emitted and the source program is not executed.
//!
//! Analysis failure returns no coverage. Once analysis succeeds, missing tools and checker failures
//! are coverage outcomes rather than compiler diagnostics. Success requires at least one coverage
//! entry and every entry to be `Proven`; an empty report is not a proof. Analysis can read locale,
//! import, and manifest files. A configured Lean checker can write temporary projects, invoke
//! `lake`/`lean`, and kill a timed-out build; cleanup is best effort in the checker.

use crate::aspect::{
    HirAspectBackendKind, HirAspectCheckResult, HirAspectCheckStatus, HirAspectCoverageReport, HirAspectCoverageStatus,
    HirAspectEvidence, HirAspectRecordKind, HirAspectReport, HirAspectVerifier, LeanAspectChecker,
    LeanAspectCheckerConfig, report_hir_aspects, summarize_hir_aspect_coverage,
};
use crate::diagnostics::Diagnostic;
use crate::driver::{AnalyzedModule, Config, Session};

/// Evidence used when no checker was requested, distinct from a failed tool invocation.
const LEAN_UNSET_SUMMARY: &str = "no Lean checker was configured";

/// Owned analysis diagnostics and aspect-verification outcome for one source module.
///
/// Inspect both channels: failed verification need not produce an error diagnostic. The service
/// constructs consistent fields, but public fields also permit caller-constructed values.
#[derive(Debug)]
pub struct VerifySourceResult {
    /// `None` if import preparation or source analysis failed; otherwise `Some`, even when the
    /// report has no entries or the checker is unavailable. Presence alone does not mean proven.
    pub coverage: Option<HirAspectCoverageReport>,
    /// Preparation/analysis diagnostics in producer order, possibly empty or warning-only.
    /// Checker evidence lives in `coverage`, not in this vector.
    pub diagnostics: Vec<Diagnostic>,
    /// True only after successful analysis with nonempty, entirely `Proven` coverage.
    /// Failed, skipped, abstracted, and empty coverage all yield false.
    pub success: bool,
}

/// Analyze and verify supplied source using the default development locale configuration.
///
/// `name` labels diagnostics and, if it names an existing file, anchors import preparation; the
/// root text is still `source`. Uses `Config::default().with_dev_locale_root()` and delegates to
/// [`verify_source_with_config`]. `checker_config == None` records unavailable-checker evidence
/// without attempting Lean; it does not opt out of the all-proven success requirement.
///
/// # Errors
///
/// Failures are carried in [`VerifySourceResult`], not a Rust `Result`: preparation/analysis
/// errors suppress coverage, while checker failures remain in coverage with `success == false`.
#[must_use]
pub fn verify_source(name: &str, source: &str, checker_config: Option<LeanAspectCheckerConfig>) -> VerifySourceResult {
    verify_source_with_config(name, source, checker_config, &Config::default().with_dev_locale_root())
}

/// Analyze and verify source under a caller-supplied driver configuration.
///
/// Clones `locale_config` into a new session, preserving its reader-pack root, loader, and other
/// analysis policy. The caller must supply the locale resources required by frontmatter. `name`
/// is the diagnostic/import origin: an existing file enables file-backed import preparation,
/// while other names use the default import contract. The supplied root text is not reread.
///
/// `Some(checker_config)` enables the external Lean checker and its temporary-file/process effects;
/// `None` records `ToolchainMissing` for each recognized obligation without invoking a checker.
/// Unrecognized or unprovable candidates retain the coverage summarizer's own classification.
/// No output is printed, no target artifact is written, and no process exit is requested here.
///
/// # Errors
///
/// Preparation or analysis failure returns diagnostics, `coverage: None`, and `success: false`.
/// Otherwise analysis diagnostics accompany `Some(coverage)`. Missing tools, timeout, checker
/// errors, or unproven entries make success false through coverage, not this diagnostic list.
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

/// Recognize aspects in one analyzed HIR/type pair and preserve report order when checking.
/// The summarizer pairs results with recognized records by position, not by a fresh name lookup.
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

/// Refuse vacuous success: neither zero obligations nor an undecided obligation proves coverage.
#[must_use]
fn coverage_proves_success(coverage: &HirAspectCoverageReport) -> bool {
    let entries = coverage.entries();
    !entries.is_empty()
        && entries
            .iter()
            .all(|entry| entry.status == HirAspectCoverageStatus::Proven)
}

/// Supply one unavailable result per recognized record so coverage retains every obligation.
/// Other record kinds are classified by the summarizer without consuming a checker result.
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
