//! Compatibility exports for resolved tensor edge-policy and shifted-view facts.
//!
//! `radix_hir::TensorEdgePolicyTable` owns the canonical representation shared with HIR
//! consumers. Expression checking records `limes` dispatch and shifted-view provenance;
//! `passes::typecheck::tensor_edge_policy_generic` then propagates generic requirements and
//! validates concrete providers after body checking. Deferred policies still require
//! specialization. The same table also carries resolved enum comparison order in `ordo_order`.
//!
//! Keep HIR, definition, type, and index IDs with the originating analyzed snapshot. An empty
//! table means no retained facts, not that every policy was checked or rejected. Read
//! diagnostics alongside the rows: invalid provider rows can be skipped after a diagnostic.
//! This file only preserves import paths; it does not resolve policies, validate tables,
//! emit diagnostics, execute callbacks, or perform I/O. Downstream HIR/MIR consumers use the
//! canonical HIR representation, not a semantic-crate copy.

/// Canonical HIR policy selectors, provider requirements/implementations, shift provenance,
/// and side table. Re-exporting preserves identity rather than copying semantic state.
/// `ResolvedTensorEdgePolicy::Deferred` retains a type identity, not an executable callback;
/// consumers must resolve it before concrete dispatch. Field contracts live in `radix_hir`.
pub use radix_hir::{
    ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement,
    TensorEdgePolicyTable, TensorShiftContext,
};
