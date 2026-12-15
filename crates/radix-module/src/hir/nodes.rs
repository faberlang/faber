//! HIR node and neutral fact re-exports from [`radix_hir`].
//!
//! The defining crate owns node fields, variants, and traversal contracts; this file adds no data
//! model or validation. `DefId` names definitions, `HirId` names annotatable nodes, and `TypeId`
//! and symbols require the matching type table and interner. A `HirModule` alone does not prove
//! analysis succeeded, and optional types must be interpreted by their individual field contracts.
//!
//! Lowering in `radix_semantic::lower` produces HIR and its presentation sidecar; the module driver
//! carries them with analyzed facts to codegen or MIR lowering. Rewrites must consider both the
//! semantic IDs and the sidecar: trivia and authored-form witnesses cannot all be recovered from
//! the tree. Visitors in `radix_hir::visit` traverse nodes, not their companion type/symbol arenas,
//! and traversal alone does not establish validity. Re-exporting performs no I/O or diagnostics
//! and does not change these identity scopes.

/// Representation and fact carriers defined and documented by `radix_hir`.
///
/// The wildcard forwards the foundation crate's public surface for use by the enclosing HIR
/// facade; it does not create distinct wrapper types or a separate ID namespace.
pub use radix_hir::*;
