//! Facade for AST-to-HIR lowering implemented in [`radix_semantic::lower`].
//!
//! The caller supplies one parsed, collected, and resolved program with its matching mutable
//! resolver, type table, and interner. Optional CLI, reader-locale, and annotation contracts shape
//! bindings but do not replace those prerequisites; lowering does not rerun them or check arena
//! provenance. The `LowerRequest` fields define the different meanings of absent optional inputs.
//! Lowering can extend all three borrowed stores, including on recovery, with no rollback.
//!
//! `lower` returns `(LoweredProgram, Vec<LowerError>)`: HIR and `HirPresentation` together, plus
//! errors in a separate tuple element rather than a `Result`. Resolved definitions retain their
//! identities; synthesized bindings and HIR nodes receive per-run identities in their respective
//! namespaces. Source spans and presentation witnesses accompany normalized syntax. Missing
//! executable entry is valid, and most expression types remain absent until typechecking.
//!
//! A returned tree is not a typecheck certificate: error nodes can remain, and the semantic
//! coordinator stops before typechecking if lowering reported errors. An empty error vector only
//! establishes that this pass reported no errors. This facade adds no pass, diagnostic reporting,
//! or I/O; file embeds and build-time blocks are represented here, not read or executed.
//! Typechecking and later analyses belong to `radix_semantic`, while `crate::hir` exposes the
//! resulting representation to source emitters, artifact adapters, and HIR-to-MIR lowering.

/// Lowering requests, diagnostics, and implementation APIs from `radix_semantic::lower`.
///
/// Use `lower` for a fresh context that returns presentation and errors with HIR. The defining
/// module also exposes `Lowerer`, whose stateful API has separate error-draining and context-reuse
/// requirements.
pub use radix_semantic::lower::*;

#[cfg(test)]
#[path = "annotation_test.rs"]
mod annotation_test;

#[cfg(test)]
#[path = "generic_call_test.rs"]
mod generic_call_test;

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

#[cfg(test)]
#[path = "instans_type_test.rs"]
mod instans_type_tests;

#[cfg(test)]
#[path = "schema_test.rs"]
mod schema_tests;
