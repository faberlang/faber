//! Backend-neutral verifier interface for aspect obligations.
//!
//! [`HirAspectVerifier`] borrows a recognition report and returns one owned result per recognized
//! record, in report order. Neither result IDs nor source arenas travel back: the caller must keep
//! the vector paired with its original report for `coverage` to summarize it correctly. Recognition
//! and checked-HIR admission belong to `report`, not to this interface.
//!
//! Checker failures are result data, not compiler diagnostics or Rust errors. Only `Proven` means
//! the backend accepted its proof model; undecided results must remain distinct from a proof. The
//! data types here have no I/O, but implementations may write files and run tools. The external
//! Lean implementation in `lean_checker` batches obligations and can share one build/audit outcome
//! across multiple records; result count does not imply a separate process for every obligation.

use super::{HirAspectBackendKind, HirAspectReport};

/// Normalized evidence string produced by a verifier run.
///
/// Free-form text for a human reading a report or failure ticket; the
/// public tuple field `.0` is the whole payload, and empty means the verifier
/// had nothing to add beyond its status. Text is neither localized nor
/// escaped, and is not a stable machine-readable diagnostic identity.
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
    /// The backend accepted the obligation under its recognition assumptions
    /// and proof model. This is not a claim of whole-program correctness or
    /// execution equivalence beyond that model.
    Proven,
    /// A violation was found, or a registered obligation could not be
    /// discharged. Never treated as ignorable.
    Failed,
    /// The checker could not complete (for example, a launch or filesystem
    /// failure); the obligation is undecided. The Lean backend instead maps
    /// a completed nonzero build exit to `Failed`.
    Error,
    /// The check exceeded the allowed deadline; the obligation is
    /// undecided. The Lean backend attempts to kill its `lake` child on expiry.
    /// This status does not promise termination of descendant processes
    /// or a deadline for separate audit commands.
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
/// proof checker in `lean_checker`). Input preconditions remain the report
/// producer's responsibility; this trait does not re-run semantic analysis.
pub trait HirAspectVerifier {
    /// Verify all obligations in `report` and return the check results.
    ///
    /// Contract: exactly one result per `Recognized` record, in report
    /// order — the coverage summarizer matches results to records by
    /// position. A missing middle result or reordered list misattributes
    /// verdicts; a missing suffix becomes explicit absent-result coverage.
    /// `NotProven` and `SkippedCandidate` records owe no result. No recognized
    /// records means an empty vector, not vacuous verification success.
    ///
    /// Implementations may batch checks, spawn external processes, and write
    /// temporary files; document those effects on the implementation. They
    /// must not mutate the report or panic on checker-side trouble: return
    /// failed or undecided results, preserving count and order even on a
    /// shared build failure. Each result must identify its actual backend.
    fn verify(&self, report: &HirAspectReport) -> Vec<HirAspectCheckResult>;
}
