//! Coverage classification and text rendering for one HIR aspect report.
//!
//! Recognition lives in `report`; verifier implementations supply outcomes for its recognized
//! records. This module joins those inputs by position, assigns report-local obligation IDs, and
//! retains every report record as a coverage entry. The caller must keep report and results from
//! the same run: identities and backend tags are not cross-checked. Missing trailing results are
//! explicit `Abstracted` entries; surplus results are ignored. Unprovable and skipped candidates
//! retain their recognition outcomes without consuming results.
//!
//! Construction sorts owned entries and assumptions without validating their consistency. Rendering
//! borrows that data and returns unlocalized text; neither operation emits diagnostics, performs
//! I/O, nor executes the source program. `crate::services::verify_source` sequences analysis,
//! recognition, optional checking, and this summary; its success policy rejects empty or
//! not-entirely-proven coverage. A coverage report describes recorded aspects, not whole-program
//! correctness.

use super::verifier::{HirAspectCheckResult, HirAspectCheckStatus};
use super::{
    HirAspectBackendKind, HirAspectKind, HirAspectObligationId, HirAspectReason, HirAspectRecord, HirAspectRecordKind,
    HirAspectReport, HirAspectSpan,
};
use crate::hir::HirId;
use handroll::FxHashMap;

#[cfg(test)]
#[path = "coverage_test.rs"]
mod tests;

/// Header line of the per-obligation entries section.
const COVERAGE_ENTRIES_HEADER: &str = "aspect coverage\n";
/// Header line of the recorded-assumptions section.
const COVERAGE_ASSUMPTIONS_HEADER: &str = "assumptions\n";
/// Body line printed when no assumption was recorded.
const COVERAGE_NO_ASSUMPTIONS: &str = "- none\n";

/// Summarize one aspect report plus its verifier results into a coverage
/// report.
///
/// Pairing contract: `check_results` must carry exactly one result per
/// `Recognized` record of `report`, in report order — the contract every
/// `HirAspectVerifier` implementation returns. Results are matched to
/// recognized records by position (not by identity lookup): the `i`-th result
/// belongs to the `i`-th recognized record. A shorter list is not an error;
/// the unmatched recognized records surface as `Abstracted` entries carrying
/// `MissingCheckerResult`, so an absent checker run is visible in the output
/// instead of silently dropping obligations. Not-proven records become
/// `Failed` and skipped candidates become `Skipped`, both independent of the
/// checker. Surplus results are ignored. A missing result in the middle cannot
/// be detected: every subsequent result would be attributed to the wrong record.
///
/// `backend` labels every entry, including unchecked candidates; the backend
/// stored in each result is not consulted. The returned report records no
/// assumptions; a caller that has them builds one directly with
/// [`HirAspectCoverageReport::new`]. An empty aspect report yields no entries,
/// regardless of how many checker results were supplied. No diagnostics or I/O occur.
#[must_use]
pub fn summarize_hir_aspect_coverage(
    report: &HirAspectReport,
    check_results: &[HirAspectCheckResult],
    backend: HirAspectBackendKind,
) -> HirAspectCoverageReport {
    // Assign identities before coverage sorting: ordinals belong to the original report,
    // including non-recognized records, not to the compact result list. The map preserves
    // those identities for the second pass but cannot validate the positional pairing.
    let mut checks = FxHashMap::default();
    let mut check_iter = check_results.iter();
    for (index, record) in report.records().iter().enumerate() {
        if record.record_kind == HirAspectRecordKind::Recognized
            && let Some(result) = check_iter.next()
        {
            checks.insert(obligation_id(record, index), result);
        }
    }
    let entries = report
        .records()
        .iter()
        .enumerate()
        .map(|(index, record)| coverage_entry(index, record, &checks, backend))
        .collect();
    HirAspectCoverageReport::new(entries, Vec::new())
}

/// Joined coverage report: one entry per aspect record, plus the assumptions
/// the proofs rest on.
///
/// Entries and assumptions are sorted at construction (see
/// [`HirAspectCoverageReport::new`]) and exposed only through shared slices.
/// Equal inputs render equal text; ties preserve input order, so permuting
/// entries with equal sort keys need not give the same report. Empty entries
/// mean no aspects were recorded, not that a proof succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectCoverageReport {
    /// One entry per aspect record of the summarized report, sorted by span,
    /// then aspect, status, and node id.
    entries: Vec<HirAspectCoverageEntry>,
    /// Recorded assumptions, sorted by status then name. Empty when the
    /// summarizer built the report.
    assumptions: Vec<HirAspectAssumption>,
}

impl HirAspectCoverageReport {
    /// Adopt entries and assumptions, stably sorting each into report order.
    ///
    /// Entries sort by span start/end, aspect, status, and node ID; assumptions
    /// by status then name. Duplicates are retained. The caller is responsible
    /// for matching status to reason and for resolving entry assumption names
    /// against the supplied assumptions: this constructor validates neither.
    pub fn new(mut entries: Vec<HirAspectCoverageEntry>, mut assumptions: Vec<HirAspectAssumption>) -> Self {
        entries.sort_by_key(HirAspectCoverageEntry::sort_key);
        assumptions.sort_by_key(HirAspectAssumption::sort_key);
        Self { entries, assumptions }
    }

    /// Borrow entries in report order; empty means no records were supplied.
    #[must_use]
    pub fn entries(&self) -> &[HirAspectCoverageEntry] {
        &self.entries
    }

    /// Borrow recorded assumptions in report order; empty means none were recorded,
    /// not that every proof is independent of external assumptions.
    #[must_use]
    pub fn assumptions(&self) -> &[HirAspectAssumption] {
        &self.assumptions
    }

    /// Render the report as the human-readable text the developer CLI prints
    /// (the same output as [`render_hir_aspect_coverage`]).
    #[must_use]
    pub fn render_text(&self) -> String {
        render_hir_aspect_coverage(self)
    }
}

/// Coverage of one aspect record: where the obligation came from, what status
/// it reached, and why.
///
/// Built either from a report record (plus a check result, for recognized
/// records) or directly by a caller that knows all the parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectCoverageEntry {
    /// Which aspect family this obligation belongs to.
    pub aspect: HirAspectKind,
    /// Source span of the recorded site, or the explicit reason it has
    /// none.
    pub span: HirAspectSpan,
    /// Originating node in the report's HIR identity namespace; `None` for a
    /// summary without a node. This is not a cross-compilation source identity.
    pub node_id: Option<HirId>,
    /// Backend label supplied to the summarizer or constructor. This does not
    /// imply a checker ran, and is not validated against the result's backend.
    pub backend: HirAspectBackendKind,
    /// Outcome of this obligation; see [`HirAspectCoverageStatus`].
    pub status: HirAspectCoverageStatus,
    /// Why the status was assigned; see [`HirAspectCoverageReason`].
    pub reason: HirAspectCoverageReason,
    /// Names of assumptions this entry's proof rests on, in rendering order.
    /// Populated only by direct construction; the summarizer leaves it empty.
    /// Names, duplicates, and references to the report's assumption list are
    /// not validated or sorted.
    pub assumption_names: Vec<String>,
}

impl HirAspectCoverageEntry {
    /// Store one entry exactly as supplied, without checking status/reason
    /// consistency or assumption references. No sorting or deduplication occurs;
    /// report construction later sorts entries, not their assumption names.
    #[must_use]
    pub fn new(
        aspect: HirAspectKind,
        span: HirAspectSpan,
        node_id: Option<HirId>,
        backend: HirAspectBackendKind,
        status: HirAspectCoverageStatus,
        reason: HirAspectCoverageReason,
        assumption_names: Vec<String>,
    ) -> Self {
        Self { aspect, span, node_id, backend, status, reason, assumption_names }
    }

    /// Build an entry that carries no assumptions from a report record and
    /// its computed status/reason.
    fn from_record(
        record: &HirAspectRecord,
        backend: HirAspectBackendKind,
        status: HirAspectCoverageStatus,
        reason: HirAspectCoverageReason,
    ) -> Self {
        Self::new(record.aspect, record.span, record.node_id, backend, status, reason, Vec::new())
    }

    /// Canonical sort key: source span start, then span end, aspect, status,
    /// and finally node id (`u32::MAX` standing in for "no node", so entries
    /// without a node sort after those with one at the same position).
    fn sort_key(&self) -> HirAspectCoverageEntrySortKey {
        HirAspectCoverageEntrySortKey {
            span_start: self.span.sort_start(),
            span_end: self.span.sort_end(),
            aspect: self.aspect,
            status: self.status,
            node_id: self.node_id.map_or(u32::MAX, |id| id.0),
        }
    }
}

/// Outcome of one coverage obligation.
///
/// The distinction that matters to consumers: `Proven` is the only status
/// that counts as success for the typed verify service (a non-empty entry
/// list that is all `Proven`). Its strength is limited by the recognizer and
/// backend's proof model; it is not a program-execution guarantee.
/// `Abstracted` records that no checker verdict exists at all — the toolchain
/// was missing, errored, timed out, or produced no result for the obligation.
/// `Abstracted` is therefore neither a proof nor a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HirAspectCoverageStatus {
    /// A checker discharged the obligation.
    Proven,
    /// A checker found a violation, or the recognizer found the candidate and
    /// could not prove it.
    Failed,
    /// The HIR shape suggested an aspect candidate this stage cannot prove;
    /// no proof was attempted.
    Skipped,
    /// No checker verdict exists: the toolchain was unavailable, errored, or
    /// timed out, or no result was paired with the obligation.
    Abstracted,
}

/// Why a coverage entry carries its status.
///
/// Failed and undecided outcomes retain the checker's evidence strings
/// verbatim (`summary` is backend text, not a localized diagnostic). Successful
/// evidence and counterexamples are discarded in favor of `CheckerPassed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HirAspectCoverageReason {
    /// The checker accepted the generated proof.
    CheckerPassed,
    /// The checker rejected the proof, with its summary and, when produced,
    /// counterexample trace lines.
    CheckerFailed {
        /// The checker's own summary text.
        summary: String,
        /// Counterexample trace lines, empty when the checker produced none.
        counterexample: Vec<String>,
    },
    /// The checker toolchain was not installed or not reachable (carries the
    /// checker's message).
    CheckerUnavailable(String),
    /// The checker run itself failed (carries the error text).
    CheckerError(String),
    /// The checker exceeded its deadline (carries the timeout text).
    CheckerTimeout(String),
    /// A recognized record had no paired check result — the caller's result
    /// list was shorter than the recognized-record count.
    MissingCheckerResult {
        /// Identity of the obligation whose verdict is missing.
        id: HirAspectObligationId,
    },
    /// The recognizer found the candidate but could not prove it (carries the
    /// recognizer's structured reason).
    AspectNotProven(HirAspectReason),
    /// The HIR shape suggested a candidate this stage does not even attempt
    /// (carries the structural reason).
    SkippedCandidate(HirAspectReason),
}

/// One assumption a coverage report rests on: a fact the proofs take as
/// given, with a record of whether it was itself checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectAssumption {
    /// Caller-chosen assumption name, referenced from entry `assumption_names`.
    /// Uniqueness and existence of references are not enforced.
    pub name: String,
    /// Whether the assumption was verified or is taken on trust.
    pub status: HirAspectAssumptionStatus,
    /// One-line description of what is being assumed.
    pub summary: String,
}

impl HirAspectAssumption {
    /// Label an assumption as checked without running a check. The caller must
    /// already have established the fact described by `summary`.
    pub fn checked(name: impl Into<String>, summary: impl Into<String>) -> Self {
        Self { name: name.into(), status: HirAspectAssumptionStatus::Checked, summary: summary.into() }
    }

    /// Label an assumption as trusted (for example a fact outside checked HIR).
    /// This records a trust boundary; it does not establish the fact itself.
    pub fn trusted(name: impl Into<String>, summary: impl Into<String>) -> Self {
        Self { name: name.into(), status: HirAspectAssumptionStatus::Trusted, summary: summary.into() }
    }

    /// Sort key: checked assumptions before trusted ones, then by name, so
    /// the rendered list is stable.
    fn sort_key(&self) -> (HirAspectAssumptionStatus, String) {
        (self.status, self.name.clone())
    }
}

/// Whether an assumption was verified or is taken on trust.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HirAspectAssumptionStatus {
    /// The assumption was itself established by a check.
    Checked,
    /// The assumption is accepted without proof; the report names it so a
    /// reader can see the trust boundary.
    Trusted,
}

/// Fields of the entry sort key in comparison order; derived `Ord` gives
/// the documented ordering (span, aspect, status, node).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HirAspectCoverageEntrySortKey {
    span_start: u32,
    span_end: u32,
    aspect: HirAspectKind,
    status: HirAspectCoverageStatus,
    node_id: u32,
}

/// Map one report record onto its coverage entry by record kind: recognized
/// records consult the checker results, unproven candidates fail, and
/// skipped candidates stay skipped.
fn coverage_entry(
    index: usize,
    record: &HirAspectRecord,
    checks: &FxHashMap<HirAspectObligationId, &HirAspectCheckResult>,
    backend: HirAspectBackendKind,
) -> HirAspectCoverageEntry {
    match record.record_kind {
        HirAspectRecordKind::Recognized => checked_entry(index, record, checks, backend),
        HirAspectRecordKind::NotProven => HirAspectCoverageEntry::from_record(
            record,
            backend,
            HirAspectCoverageStatus::Failed,
            HirAspectCoverageReason::AspectNotProven(record.reason),
        ),
        HirAspectRecordKind::SkippedCandidate => HirAspectCoverageEntry::from_record(
            record,
            backend,
            HirAspectCoverageStatus::Skipped,
            HirAspectCoverageReason::SkippedCandidate(record.reason),
        ),
    }
}

/// Coverage entry for one recognized record: pair it with its check result,
/// or record the missing verdict as `Abstracted` when the result list ran
/// short.
fn checked_entry(
    index: usize,
    record: &HirAspectRecord,
    checks: &FxHashMap<HirAspectObligationId, &HirAspectCheckResult>,
    backend: HirAspectBackendKind,
) -> HirAspectCoverageEntry {
    let obligation_id = obligation_id(record, index);
    let Some(result) = checks.get(&obligation_id) else {
        return HirAspectCoverageEntry::from_record(
            record,
            backend,
            HirAspectCoverageStatus::Abstracted,
            HirAspectCoverageReason::MissingCheckerResult { id: obligation_id },
        );
    };

    let (status, reason) = coverage_from_check_result(result);
    HirAspectCoverageEntry::from_record(record, backend, status, reason)
}

/// Compute a report-local identity using the index among all sorted records,
/// not just recognized records. Reordering or filtering the report changes IDs.
fn obligation_id(record: &HirAspectRecord, index: usize) -> HirAspectObligationId {
    HirAspectObligationId { aspect: record.aspect, node_id: record.node_id, ordinal: index }
}

/// Translate one checker status into a coverage status and reason. The
/// toolchain-missing, error, and timeout outcomes all abstract rather than
/// fail: they say nothing about the obligation itself.
fn coverage_from_check_result(result: &HirAspectCheckResult) -> (HirAspectCoverageStatus, HirAspectCoverageReason) {
    match result.status {
        HirAspectCheckStatus::Proven => (HirAspectCoverageStatus::Proven, HirAspectCoverageReason::CheckerPassed),
        HirAspectCheckStatus::Failed => (
            HirAspectCoverageStatus::Failed,
            HirAspectCoverageReason::CheckerFailed {
                summary: result.evidence.0.clone(),
                counterexample: result.counterexample.clone(),
            },
        ),
        HirAspectCheckStatus::ToolchainMissing => (
            HirAspectCoverageStatus::Abstracted,
            HirAspectCoverageReason::CheckerUnavailable(result.evidence.0.clone()),
        ),
        HirAspectCheckStatus::Error => (
            HirAspectCoverageStatus::Abstracted,
            HirAspectCoverageReason::CheckerError(result.evidence.0.clone()),
        ),
        HirAspectCheckStatus::Timeout => (
            HirAspectCoverageStatus::Abstracted,
            HirAspectCoverageReason::CheckerTimeout(result.evidence.0.clone()),
        ),
    }
}

/// Render a coverage report as the deterministic text the developer CLI
/// prints: an `aspect coverage` section with one line per entry (status and
/// reason, plus `under <assumptions>` when the entry names any), then an
/// `assumptions` section (or `- none`).
///
/// Output is stable for a given report: entries and assumptions are already
/// sorted, and counterexample lines join with `" | "`. Empty reports still
/// render both section headers and `- none` for assumptions. Evidence and
/// names are interpolated without escaping or newline normalization; callers
/// requiring single-line entries must provide single-line text. Returns an
/// owned string without printing it or consulting the source text.
#[must_use]
pub fn render_hir_aspect_coverage(report: &HirAspectCoverageReport) -> String {
    let mut out = String::new();
    out.push_str(COVERAGE_ENTRIES_HEADER);
    for entry in report.entries() {
        out.push_str("- ");
        out.push_str(aspect_label(entry.aspect));
        out.push(' ');
        out.push_str(&span_label(entry.span));
        out.push(' ');
        out.push_str(node_label(entry.node_id).as_str());
        out.push_str(": ");
        out.push_str(status_label(entry.status));
        if !entry.assumption_names.is_empty() {
            out.push_str(" under ");
            out.push_str(&entry.assumption_names.join(", "));
        }
        out.push_str(" (");
        out.push_str(&reason_label(&entry.reason));
        out.push_str(")\n");
    }

    out.push_str(COVERAGE_ASSUMPTIONS_HEADER);
    if report.assumptions().is_empty() {
        out.push_str(COVERAGE_NO_ASSUMPTIONS);
    } else {
        for assumption in report.assumptions() {
            out.push_str("- ");
            out.push_str(assumption_status_label(assumption.status));
            out.push(' ');
            out.push_str(&assumption.name);
            out.push_str(": ");
            out.push_str(&assumption.summary);
            out.push('\n');
        }
    }
    out
}

/// Stable per-aspect label used in the rendered report.
fn aspect_label(aspect: HirAspectKind) -> &'static str {
    match aspect {
        HirAspectKind::DiscerneOmnia => "discerne_omnia",
        HirAspectKind::UnrollEquivalence => "unroll_equivalence",
        HirAspectKind::MaskNeutrality => "mask_neutrality",
        HirAspectKind::GatePurity => "gate_purity",
    }
}

/// Stable status word used in the rendered report.
fn status_label(status: HirAspectCoverageStatus) -> &'static str {
    match status {
        HirAspectCoverageStatus::Proven => "proven",
        HirAspectCoverageStatus::Failed => "failed",
        HirAspectCoverageStatus::Skipped => "skipped",
        HirAspectCoverageStatus::Abstracted => "abstracted",
    }
}

/// Stable assumption-status word used in the rendered report.
fn assumption_status_label(status: HirAspectAssumptionStatus) -> &'static str {
    match status {
        HirAspectAssumptionStatus::Checked => "checked",
        HirAspectAssumptionStatus::Trusted => "trusted",
    }
}

/// Human phrase for one reason. These strings are report text, not
/// diagnostics: they are not localized and not asserted by identity tests.
fn reason_label(reason: &HirAspectCoverageReason) -> String {
    match reason {
        HirAspectCoverageReason::CheckerPassed => "checker passed".to_owned(),
        HirAspectCoverageReason::CheckerFailed { summary, counterexample } => {
            if counterexample.is_empty() {
                format!("checker failed: {summary}")
            } else {
                format!("checker failed: {summary}; counterexample: {}", counterexample.join(" | "))
            }
        }
        HirAspectCoverageReason::CheckerUnavailable(summary) => format!("checker unavailable: {summary}"),
        HirAspectCoverageReason::CheckerError(summary) => format!("checker error: {summary}"),
        HirAspectCoverageReason::CheckerTimeout(summary) => format!("checker timed out: {summary}"),
        HirAspectCoverageReason::MissingCheckerResult { id } => {
            format!("missing checker result for obligation {id:?}")
        }
        HirAspectCoverageReason::AspectNotProven(reason) => format!("not proven: {reason:?}"),
        HirAspectCoverageReason::SkippedCandidate(reason) => format!("skipped candidate: {reason:?}"),
    }
}

/// Render a span as `span=<start>..<end>`, or the no-span reason when the
/// record summarizes something without a source location.
fn span_label(span: HirAspectSpan) -> String {
    match span {
        HirAspectSpan::Source(span) => format!("span={}..{}", span.start, span.end),
        HirAspectSpan::NoSpan(reason) => format!("span=none:{reason:?}"),
    }
}

/// Render the HIR node identity as `hir=<id>`, or `hir=none` when the
/// record has no node.
fn node_label(node_id: Option<HirId>) -> String {
    node_id.map_or_else(|| "hir=none".to_owned(), |id| format!("hir={}", id.0))
}
