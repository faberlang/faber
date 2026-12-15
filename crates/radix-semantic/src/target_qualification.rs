//! Compatibility import path for target qualification of an analyzed application.
//!
//! `analyzed_application` owns the records and classifier. Qualification borrows a coherent
//! `AnalyzedApplication`, a target identity, and caller-supplied borrow diagnostics; it returns
//! status, sorted/deduplicated gap slugs, notes, and the unchanged base snapshot stamp. Coverage
//! gaps and Rust-target borrow errors produce `Unsupported`; warnings alone do not reject.
//!
//! Targets without a coverage classifier receive `SupportedWithLimitations`, not a coverage
//! proof. An empty borrow-diagnostic slice is treated as no borrow errors; this wrapper cannot
//! establish that the caller ran a borrow checker. Borrow diagnostics for other targets do
//! not affect the verdict. The driver owns qualification sequencing and must keep the report
//! with the snapshot whose stamp it names. This re-export adds no mutation, diagnostics, I/O,
//! or target execution. A supported result proves neither compiled-in backend availability nor
//! successful emission or a product route.

#[allow(unused_imports)] // public re-export surface for G5 consumers
/// Canonical qualification status, report, and classifier from `analyzed_application`.
///
/// See `crate::analyzed_application::qualify_for_target` for the classification boundary.
/// An `Unsupported` verdict is returned as report data, not a Rust `Err`; callers decide how
/// to diagnose or refuse emission. Machine consumers should inspect status and gap slugs,
/// rather than parse the human-readable notes. Empty slugs alone do not distinguish full
/// classifier acceptance from a target with no classifier.
///
/// Both paths name the same types and function, so reports can be passed between callers
/// without conversion; this path does not define a second policy or run target tools.
pub use super::analyzed_application::{
    QualificationStatus, TargetQualification, qualify_for_target,
};
