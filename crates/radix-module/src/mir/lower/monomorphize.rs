//! Test host for module-local generic specialization and shape finalization.
//!
//! `radix_mir_lower::lower::monomorphize` owns discovery, instance reuse, call rewriting,
//! and final substitution in the lowerer's matching type/shape arena. The parent lowerer rejects
//! accumulated errors before constructing validated MIR; these helpers are not validation tokens.
//! This test-only adapter restores the parent and substitution-helper scope used by the companion
//! tests. It adds no specialization, state, or I/O. Cross-module specialization is exposed by the
//! sibling `package_instantiate` adapter rather than implemented here.
//!
//! Instance keys retain declaration-ordered type and shape witnesses; a source definition alone
//! cannot identify a specialization. Finalization can extend the type arena and discards stale
//! layout handles for substituted types, so callers rebuild layouts before validation. Invalid
//! arena handles can panic, and unchecked shape-product arithmetic can overflow; this adapter
//! does not convert those caller-contract failures into diagnostics or roll back mutations.

/// Forward the implementation surface owned by `radix_mir_lower::lower::monomorphize`.
pub use radix_mir_lower::lower::monomorphize::*;

// Companion tests share the parent construction scope through `super::*`.
/// Parent test scope; these names do not introduce another lowering context.
pub use super::*;
/// Shared type/shape substitution helpers owned by `radix_mir::generic`.
pub use radix_mir::generic::{
    MirShapeBindings, bind_generic_type_witness_with_shapes, canonical_index, function_contains_shape_size,
    instantiate_existing_generic_type, instantiate_generic_type_with_shapes, substitute_shape_size_constants,
    substitute_tensor_from_flat_shape_size_constants,
};
/// Projection-result type lookup owned by `radix_mir::ty`.
pub use radix_mir::ty::index_projection_result_ty;
/// MIR identities, call shapes, and generic records used by specialization fixtures.
pub use radix_mir::{
    MirBuiltinEdgePolicy, MirCallee, MirEdgePolicy, MirExternalFunctionIdentity, MirFunction, MirFunctionId,
    MirFunctionIndex, MirGenericBindings, MirIntrinsic, MirMonomorphization, MirMonomorphizationKey, MirOperand,
    MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatementKind, MirTerminatorKind, MirType,
    type_contains_param,
};
/// Arena-local shape-expression identity from the semantic type table.
pub use radix_semantic::IndexId;

#[cfg(test)]
#[path = "monomorphize_test.rs"]
mod tests;
