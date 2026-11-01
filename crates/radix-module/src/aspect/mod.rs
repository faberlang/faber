//! HIR aspect recognition, checking, and coverage summary.
//!
//! An *aspect* is a named verification target over checked HIR: `discerne
//! omnia` exhaustive enum coverage, or one of the structural AIR proof
//! obligations (unroll equivalence, mask neutrality, gate purity). This
//! module owns the data model and the pipeline around it:
//!
//! - `report` recognizes aspect candidates in checked HIR and builds the
//!   deterministic [`HirAspectReport`] (entry points [`report_hir_aspects`]
//!   and [`report_hir_aspects_with_interner`]);
//! - `verifier` is the backend-neutral checking interface, and
//!   `lean_checker` implements it with an external Lean toolchain;
//! - `coverage` joins a report with check results into the per-obligation
//!   summary the developer CLI prints for `verify`;
//! - `obligation` gives recognized records a stable, backend-neutral
//!   identity;
//! - the `air_*_proof` modules own each AIR aspect's Lean proof source and
//!   shape recognizer.
//!
//! Everything here only constructs data, except the Lean checker, which
//! launches external `lake`/`lean` processes and writes throwaway project
//! directories under the system temp root. Input HIR and type tables are
//! never mutated. The product-facing entry point is
//! `crate::services::verify_source` with its `_with_config` variant;
//! coverage rendering is [`render_hir_aspect_coverage`] fed by
//! [`summarize_hir_aspect_coverage`].

mod air_mask_proof;
mod air_purity_proof;
mod air_unroll_proof;
mod coverage;
pub mod lean_checker;
mod obligation;
mod report;
mod verifier;

pub use air_mask_proof::MaskNeutralityFamily;
pub use air_purity_proof::{GateHoleIssue, GatePurityFinding, PurityTerm};
pub use air_unroll_proof::{UnrollRoute, UnrollRouteFacts};
pub use coverage::{
    HirAspectAssumption, HirAspectAssumptionStatus, HirAspectCoverageEntry, HirAspectCoverageReason,
    HirAspectCoverageReport, HirAspectCoverageStatus, render_hir_aspect_coverage, summarize_hir_aspect_coverage,
};
pub use lean_checker::{
    AxiomAudit, AxiomDependency, AxiomVerdict, LakeResult, LeanAspectChecker, LeanAspectCheckerConfig, SorryVerdict,
    combined_verdict, normalize_result, parse_axiom_output,
};
pub use obligation::{HirAspectBackendKind, HirAspectObligation, HirAspectObligationId};
pub use report::{
    HirAspectDetail, HirAspectKind, HirAspectNoSpanReason, HirAspectPrecondition, HirAspectReason, HirAspectRecord,
    HirAspectRecordKind, HirAspectReport, HirAspectSpan, report_hir_aspects, report_hir_aspects_with_interner,
};
pub use verifier::{HirAspectCheckResult, HirAspectCheckStatus, HirAspectEvidence, HirAspectVerifier};
