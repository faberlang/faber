//! HIR node and neutral fact re-exports from [`radix_hir`].
//!
//! The defining crate owns node fields, variants, and traversal contracts; this file adds no data
//! model or validation. `DefId` names definitions, `HirId` names annotatable nodes, and `TypeId`
//! and symbols require the matching type table and interner. A `HirModule` alone does not prove
//! analysis succeeded, and optional types must be interpreted by their individual field contracts.
//!
//! Lowering in `radix_semantic::lower` produces HIR and its presentation sidecar; the module driver
//! carries them with analyzed facts to codegen or MIR lowering. Re-exporting performs no I/O or
//! diagnostics and does not change these identity scopes.

/// Representation and fact carriers defined and documented by `radix_hir`.
pub use radix_hir::*;
