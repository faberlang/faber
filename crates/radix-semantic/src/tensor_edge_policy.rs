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
//! A shifted-view marker must travel with its original shape and displacement-expression ID;
//! an optional tensor element type alone cannot recover that provenance. Rewrites and linking
//! must preserve or remap these facts with the HIR, rather than reuse numerically equal IDs
//! from another analysis.
//!
//! This file only preserves import paths; it does not resolve policies, validate tables,
//! emit diagnostics, execute callbacks, or perform I/O. Downstream HIR/MIR consumers use the
//! canonical HIR representation, not a semantic-crate copy.

/// Canonical HIR policy selectors, provider requirements/implementations, shift provenance,
/// and side table. Re-exporting preserves identity rather than copying semantic state.
/// `ResolvedTensorEdgePolicy::Deferred` retains a type identity, not an executable callback;
/// consumers must resolve it before concrete dispatch. Requirements and concrete providers
/// match by policy type, element type, and rank; provider-vector order is not a fallback
/// priority. A missing call row is not an implicit builtin policy. Field contracts live in
/// `radix_hir::TensorEdgePolicyTable`, including the distinct key spaces for shifted expressions,
/// shifted bindings, resolved calls, and enum ordering.
pub use radix_hir::{
    ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement,
    TensorEdgePolicyTable, TensorShiftContext,
};
