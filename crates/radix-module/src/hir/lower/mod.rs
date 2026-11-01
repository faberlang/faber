//! Facade for AST-to-HIR lowering implemented in [`radix_semantic::lower`].
//!
//! The caller supplies one parsed, collected, and resolved program with its matching mutable
//! resolver, type table, and interner. Optional CLI, reader-locale, and annotation contracts shape
//! bindings but do not replace those prerequisites. Lowering can extend all three borrowed stores
//! and returns `LoweredProgram` (HIR plus presentation) alongside recoverable `LowerError` values.
//!
//! Resolved definitions retain their identities; synthesized bindings and HIR nodes receive
//! lowering-local identities. Source spans and presentation witnesses accompany normalized syntax.
//! A returned tree is not a typecheck certificate: error nodes can remain, and the semantic
//! coordinator stops before typechecking if lowering reported errors. This facade adds no pass or
//! I/O; its test modules cover the public integration. Typechecking and later analyses belong to
//! `radix_semantic`, while `crate::hir` exposes the resulting representation to consumers.

/// Lowering requests, diagnostics, and implementation APIs from `radix_semantic::lower`.
pub use radix_semantic::lower::*;

#[cfg(test)]
#[path = "annotation_test.rs"]
mod annotation_test;

#[cfg(test)]
#[path = "generic_call_test.rs"]
mod generic_call_test;

#[cfg(test)]
#[path = "schema_test.rs"]
mod schema_test;

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

#[cfg(test)]
#[path = "instans_type_test.rs"]
mod instans_type_tests;
