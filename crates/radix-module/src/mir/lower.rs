//! Module-driver access to analyzed-HIR lowering and its integration tests.
//!
//! Production lowering lives in `radix_mir_lower::lower`; this file re-exports it without
//! adding a second lowering path. `lower_analyzed_unit` requires a coherent analyzed application
//! view, extends owned copies of its type and symbol arenas, and returns `LoweredMirUnit` with
//! a `ValidatedMir` token and companion specialization/device metadata. Missing semantic facts,
//! unsupported HIR, and invalid produced MIR use the `MirError` channel, not partial success.
//! Neither this adapter nor the lowerer executes the program or launches target tools.
//!
//! The test-only imports and child adapters preserve the scope used by companion tests that
//! also call the module driver. They are not additional production API requirements. Semantic
//! analysis belongs upstream in `radix-semantic`; validation belongs to `radix-mir`, and the
//! parent `mir` module exposes the resulting program to execution and emission consumers.
//!
//! Bare program construction in the test scope deliberately bypasses the analyzed-input boundary.
//! Such fixtures still need a matching validation context before reaching a validated consumer;
//! a successful helper call or empty error list is not a replacement token. Generic templates,
//! closure environments, and device facts travel beside executable functions in `LoweredMirUnit`,
//! and package remapping must preserve them together rather than only merging function vectors.

/// Production lowering API owned by `radix_mir_lower::lower`; no wrapper changes its contracts.
pub use radix_mir_lower::lower::*;

// Companion tests use `super::*`; keep their driver-facing scope separate from production APIs.
/// Hash containers from `handroll` used to assemble fixture side tables.
#[cfg(test)]
pub use handroll::{FxHashMap, FxHashSet};
/// HIR traversal hooks owned by `radix_hir::visit`, used to inspect lowered-source fixtures.
#[cfg(test)]
pub use radix_hir::visit::HirVisitor;
/// HIR node constructors and definition identities owned by `radix-hir`.
#[cfg(test)]
pub use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirParamMode, HirRangeKind,
};
/// Lexer-owned interner, symbols, and spans; fixtures must keep symbols with their interner.
#[cfg(test)]
pub use radix_lexer::{Interner, Span, Symbol};
/// Device metadata and launch-entry classification owned by `radix_mir::device`.
#[cfg(test)]
pub use radix_mir::device::MirDeviceFunctionMetadataMap;
/// MIR construction and validation vocabulary owned by `radix-mir`, for companion fixtures.
#[cfg(test)]
pub use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirBinOp, MirBlock, MirBlockId, MirBuiltinEdgePolicy, MirCallee, MirConstant,
    MirEdgePolicy, MirFunction, MirFunctionId, MirGenericBindings, MirIntrinsic, MirKernelShaderStage,
    MirLocal as MirLocalDecl, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirProviderKind, MirRuntimeCall, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirShapeRelation, MirStatement,
    MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
    dump_program,
};
/// Expression visitor contract owned by `radix_mir_lower::lower::expr`.
#[cfg(test)]
pub use radix_mir_lower::lower::expr::HirExpressionLoweringVisitor;
/// Semantic types, shape facts, and arena-local identities for constructing analyzed fixtures.
#[cfg(test)]
pub use radix_semantic::{
    IndexExpr, NumericWidth, Primitive, RuntimeExtentId, ShapeRelation, ShapeRelationBoundary, Type, TypeId, TypeTable,
};
/// Collection/kernel intrinsic identities and access posture owned by `radix-types`.
#[cfg(test)]
pub use radix_types::MirCollectionOp;
/// Standard shared-state carriers used in fixture metadata; not process-global lowering state.
#[cfg(test)]
pub use std::sync::Arc;

// These child adapters keep driver-dependent tests above the lowering crate in the dependency
// graph. Their glob imports provide test construction tools, not a second lowering implementation.
#[cfg(test)]
mod expr;
#[cfg(test)]
mod monomorphize;
#[cfg(test)]
mod package_instantiate;
#[cfg(test)]
mod place;

#[cfg(test)]
#[path = "lower/bounded_acquisition_execute_test.rs"]
mod bounded_acquisition_execute_tests;
#[cfg(test)]
#[path = "lower/bounded_value_execute_test.rs"]
mod bounded_value_execute_tests;
#[cfg(test)]
#[path = "lower/conversion_check_test.rs"]
mod conversion_check_tests;
#[cfg(test)]
#[path = "lower/display_tokens_test.rs"]
mod display_tokens_tests;
#[cfg(test)]
#[path = "lower/empty_dense_test.rs"]
mod empty_dense_tests;
#[cfg(test)]
#[path = "lower/entry_args_test.rs"]
mod entry_args_tests;
#[cfg(test)]
#[path = "lower/failable_float_round_test.rs"]
mod failable_float_round_tests;
#[cfg(test)]
#[path = "lower_glyph_test.rs"]
mod glyph_tests;
#[cfg(test)]
#[path = "lower/map_size_guard_test.rs"]
mod map_size_guard_tests;
#[cfg(test)]
#[path = "lower/octeti_itera_test.rs"]
mod octeti_itera_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "lower/octeti_tensor_run_test.rs"]
mod octeti_tensor_run_tests;
#[cfg(test)]
#[path = "optional_field_unwrap_test.rs"]
mod optional_field_unwrap_tests;
#[cfg(test)]
#[path = "own_textus_test.rs"]
mod own_textus_tests;
#[cfg(test)]
#[path = "lower/runtime_shape_test.rs"]
mod runtime_shape_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "lower/slot_pin_run_test.rs"]
mod slot_pin_run_tests;
#[cfg(test)]
#[path = "lower_test.rs"]
mod tests;
