//! Compatibility exports for resolved tensor edge-policy and shifted-view facts.
//!
//! `radix_hir::TensorEdgePolicyTable` owns the canonical representation shared with HIR
//! consumers; semantic typechecking produces its checked policy identities, provenance,
//! and generic provider obligations. Keep its HIR, definition, type, and index IDs with the
//! originating analyzed snapshot. Deferred policies still require specialization.
//! This file only preserves import paths: it does not resolve policies, validate tables,
//! emit diagnostics, execute callbacks, or perform I/O. See the canonical HIR types and
//! `passes::typecheck` for the representation and its producer respectively.

/// Canonical HIR policy selectors, provider requirements/implementations, shift provenance,
/// and side table. Re-exporting preserves identity rather than copying semantic state.
pub use radix_hir::{
    ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement,
    TensorEdgePolicyTable, TensorShiftContext,
};
