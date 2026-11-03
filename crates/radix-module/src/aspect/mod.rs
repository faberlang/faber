//! Recognition, optional external checking, and coverage for HIR verification aspects.
//!
//! An aspect names a narrow verification model: explicit enum-variant heads for `discerne omnia`,
//! or structural unroll, additive mask, and gate-purity properties associated with AIR (Autograd
//! IR). AIR is a pure-functional value graph between HIR and MIR; these aspects inspect HIR shapes
//! and model facts, not the AIR graph itself. This is a side analysis, not HIR-to-MIR lowering,
//! target emission, or execution. Successful semantic analysis and coherent HIR/type/interner state
//! are prerequisites, not facts re-established here.
//!
//! The data flow is [`report_hir_aspects`] (or [`report_hir_aspects_with_interner`]) to an owned,
//! sorted [`HirAspectReport`], then [`HirAspectVerifier::verify`] to positional check results, then
//! [`summarize_hir_aspect_coverage`] to sorted coverage. Only recognized records consume checker
//! results. Keep report and results from the same run: obligation ordinals and HIR IDs are local,
//! not persistent identities, and the positional join does not validate result provenance.
//!
//! `report` owns collection, `obligation` identity, `verifier` the backend-neutral result contract,
//! and `coverage` status classification and rendering. The `air_*_proof` modules own structural
//! models, recognizers, and Lean source; `lean_checker` owns external-tool orchestration. AIR
//! shapes outside those models can yield no record, and `discerne omnia` currently generates only a
//! trivial Lean theorem after recognition. Neither empty nor proven coverage certifies every source
//! construct or target behavior.
//!
//! Recognition and summarization only construct data, without diagnostics or I/O. The Lean checker
//! writes temporary projects and runs `lake`/`lean`; detected checker trouble becomes failed or
//! undecided results, and cleanup is best effort. `crate::services::verify_source` and its
//! `_with_config` variant own source analysis and the nonempty, all-proven success policy.
//! [`render_hir_aspect_coverage`] returns text without printing it.

mod air_mask_proof;
mod air_purity_proof;
mod air_unroll_proof;
mod coverage;
/// External Lean project execution, trust-audit helpers, and normalized checker outcomes.
pub mod lean_checker;
mod obligation;
mod report;
mod verifier;

/// Reduction-family identity owned by the additive mask proof model.
pub use air_mask_proof::MaskNeutralityFamily;
/// Structural purity terms and named discrepancies owned by the gate-purity model.
pub use air_purity_proof::{GateHoleIssue, GatePurityFinding, PurityTerm};
/// Loop-head routes and lane facts owned by the unroll correspondence model.
pub use air_unroll_proof::{UnrollRoute, UnrollRouteFacts};
/// Coverage data, positional result summarization, and text rendering from `coverage`.
pub use coverage::{
    HirAspectAssumption, HirAspectAssumptionStatus, HirAspectCoverageEntry, HirAspectCoverageReason,
    HirAspectCoverageReport, HirAspectCoverageStatus, render_hir_aspect_coverage, summarize_hir_aspect_coverage,
};
/// Lean execution and audit API; configuration, effects, and limitations live in `lean_checker`.
pub use lean_checker::{
    AxiomAudit, AxiomDependency, AxiomVerdict, LakeResult, LeanAspectChecker, LeanAspectCheckerConfig, SorryVerdict,
    combined_verdict, normalize_result, parse_axiom_output,
};
/// Report-local identity and owned obligation carriers from `obligation`.
pub use obligation::{HirAspectBackendKind, HirAspectObligation, HirAspectObligationId};
/// Checked-HIR recognition entry points and their owned records from `report`.
pub use report::{
    HirAspectDetail, HirAspectKind, HirAspectNoSpanReason, HirAspectPrecondition, HirAspectReason, HirAspectRecord,
    HirAspectRecordKind, HirAspectReport, HirAspectSpan, report_hir_aspects, report_hir_aspects_with_interner,
};
/// Backend-neutral checking contract and result vocabulary from `verifier`.
pub use verifier::{HirAspectCheckResult, HirAspectCheckStatus, HirAspectEvidence, HirAspectVerifier};
