//! Backend-neutral verifier interface for aspect obligations.
//!
//! [`HirAspectVerifier`] is the seam between the data-first aspect report
//! and any concrete checking strategy; the Lean implementation lives in
//! `lean_checker`. Results are plain data — status, evidence text, a backend
//! tag — so the coverage summarizer and the developer CLI can aggregate them
//! without coupling to a verifier.

use super::{HirAspectBackendKind, HirAspectReport};

/// Normalized evidence string produced by a verifier run.
///
/// Free-form text for a human reading a report or failure ticket; the
/// wrapped string is the whole payload, and empty means the verifier had
/// nothing to add beyond its status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectEvidence(pub String);

/// Outcome of checking a single verification obligation.
///
/// Carries the status, human-readable evidence, the counter-example trace
/// when one was produced, and the backend tag so that callers can aggregate
/// or display results without coupling to any specific verifier. One result
/// corresponds to exactly one obligation (see [`HirAspectVerifier::verify`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectCheckResult {
    /// Terminal classification of this check.
    pub status: HirAspectCheckStatus,
    /// Human-readable evidence text; may be empty when the status alone
    /// says everything (for example a clean pass).
    pub evidence: HirAspectEvidence,
    /// Counter-example or witness trace lines, when the backend produced
    /// one. The Lean backend produces none and leaves this empty.
    pub counterexample: Vec<String>,
    /// Which backend produced this result.
    pub backend: HirAspectBackendKind,
}

/// Verification status for one obligation.
///
/// `Proven` and `Failed` are verdicts; the other three variants leave the
/// obligation *undecided* and are distinguished so callers can tell an
/// environment problem (no toolchain, timeout) from a checker fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectCheckStatus {
    /// All checks passed; the obligation was discharged.
    Proven,
    /// A violation was found, or a registered obligation could not be
    /// discharged. Never treated as ignorable.
    Failed,
    /// The checker itself failed (launch or project failure); the
    /// obligation is undecided.
    Error,
    /// The check exceeded the allowed deadline; the obligation is
    /// undecided. The Lean backend kills its `lake` child when this
    /// happens.
    Timeout,
    /// External tooling is not available on this host; the obligation is
    /// undecided. Coverage summarizes this as an abstracted entry, never as
    /// proven — a host without the toolchain cannot fake a pass, and the
    /// undecided state stays visible instead of being folded into a pass
    /// or a toolchain-independent failure.
    ToolchainMissing,
}

/// Backend-agnostic verifier over a complete aspect report.
///
/// Implementations map an [`HirAspectReport`] to a set of per-obligation
/// results via some verification strategy (the in-tree example is the Lean
/// proof checker in `lean_checker`).
pub trait HirAspectVerifier {
    /// Verify all obligations in `report` and return the check results.
    ///
    /// Contract: exactly one result per `Recognized` record, in report
    /// order — the coverage summarizer matches results to records by
    /// position, so a short or reordered result list misattributes
    /// verdicts. `NotProven` and `SkippedCandidate` records owe no result.
    /// Implementations may spawn external processes and write temporary
    /// files; they must not mutate the report and must not panic on
    /// checker-side trouble (report it as a result instead).
    fn verify(&self, report: &HirAspectReport) -> Vec<HirAspectCheckResult>;
}
