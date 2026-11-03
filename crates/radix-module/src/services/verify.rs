//! Source analysis followed by HIR aspect recognition and optional Lean checking.
//!
//! This service accepts source text and locale/import policy, obtains a coherent analyzed module
//! through `crate::program`, and returns diagnostics plus per-obligation coverage. Recognition,
//! proof generation, and coverage classification belong to `crate::aspect`; product adapters own
//! rendering and exit status. No target code is emitted and the source program is not executed.
//!
//! `report_hir_aspects` in `crate::aspect` owns recognition of the analyzed module's HIR; imported
//! provider carriage is not separately traversed by this service. Coverage therefore describes
//! the reported obligations, not a proof of the whole package or of runtime behavior.
//!
//! Analysis failure returns no coverage. Once analysis returns an `AnalyzedModule`, missing tools
//! and checker failures are coverage outcomes rather than compiler diagnostics. The success flag
//! requires nonempty, entirely `Proven` coverage; it does not recheck retained diagnostic severity.
//! Analysis can read locale, import, and manifest files. A configured Lean checker can write
//! temporary projects, invoke `lake`/`lean`, and kill a timed-out build; cleanup is best effort in
//! the checker.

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
    /// Entries use the coverage report's canonical span/aspect/status/node order, not checker
    /// order.
    pub coverage: Option<HirAspectCoverageReport>,
    /// Preparation/analysis diagnostics in producer order, possibly empty or warning-only.
    /// A returned module can also retain late analysis errors; they are not filtered here.
    /// Checker evidence lives in `coverage`, not in this vector.
    pub diagnostics: Vec<Diagnostic>,
    /// True only when analysis returned a module and coverage is nonempty and entirely `Proven`.
    /// Failed, skipped, abstracted, and empty coverage all yield false. Does not independently
    /// inspect diagnostic severity or apply warning-denial policy; callers must inspect both
    /// channels when deciding whether source is acceptable.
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
/// Failures are carried in [`VerifySourceResult`], not a Rust `Result`: an error return from
/// preparation/analysis suppresses coverage, while checker failures remain in coverage with
/// `success == false`. Retained diagnostics from a returned module are not reclassified.
#[must_use]
pub fn verify_source(name: &str, source: &str, checker_config: Option<LeanAspectCheckerConfig>) -> VerifySourceResult {
    verify_source_with_config(name, source, checker_config, &Config::default().with_dev_locale_root())
}

/// Analyze and verify source under a caller-supplied driver configuration.
///
/// Clones `locale_config` into a new session, preserving its reader-pack root, loader, target,
/// and other analysis policy. Despite the parameter name, this is not a locale-only override:
/// driver qualification uses the configured target. Warning-denial promotion is not applied here,
/// because the service analyzes source without entering `compile_analyzed`.
/// The caller must supply the locale resources required by frontmatter. `name`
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
/// Otherwise retained analysis diagnostics accompany `Some(coverage)`, without a separate severity
/// check by this service. Missing tools, timeout, checker errors, or unproven entries make success
/// false through coverage, not this diagnostic list.
/// Toolchain absence, checker errors, and timeout become `Abstracted` entries rather than claims
/// that the obligation is false. A checker refutation becomes `Failed`; both prevent success.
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
/// The summarizer pairs results with recognized records by position, not by a fresh name lookup;
/// its final coverage constructor then sorts entries independently for deterministic reporting.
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
/// A `None` checker request must retain recognized obligations as abstracted coverage rather than
/// filter them out: otherwise disabling the checker could make an incomplete report look proven.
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
