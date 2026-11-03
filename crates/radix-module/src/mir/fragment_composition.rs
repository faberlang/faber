//! Test-facing adapter for concrete device-call composition.
//!
//! The rewriting implementation and budget/error contracts live in
//! `radix_mir_lower::fragment_composition`. It consumes specialized functions with coherent
//! role and monomorphization metadata, expands device-to-device calls, and leaves validation
//! to its caller. A composition error can leave partial mutations; that output must be rejected.
//! This file adds no rewriting or validation: it restores the shared import scope for the
//! composition and corpus tests below. The parent `mir` module includes it only in test builds;
//! production orchestration reaches the implementation through `mir::lower`.
//!
//! Composition changes the function vector, not the borrowed role/metadata maps. Preserve those
//! maps in the same ID namespace and rebuild the validation boundary after rewriting. Explicit
//! budgets bound expansion per function; zero is a real limit, and exhaustion is not permission
//! to retain a device call. The re-export also exposes a thread-local budget override for tests;
//! no adapter code performs I/O, renders diagnostics, or executes a composed function.

/// Forward the API owned by `radix_mir_lower::fragment_composition` without additional checks.
pub use radix_mir_lower::fragment_composition::*;

// Companion tests import this scope with `super::*`; these are not pass-owned data types.
/// Hash containers used by the companion tests; implementations belong to `handroll`.
pub use handroll::{FxHashMap, FxHashSet};
/// Structured diagnostic arguments from `radix-diagnostics`, also used in test expectations.
pub use radix_diagnostics::DiagnosticArg;
/// Source-definition identity shared with the analyzed HIR and its role maps.
pub use radix_hir::DefId;
/// Lexer-owned source coordinates and, where imported, the matching symbol arena.
pub use radix_lexer::{Interner, Span};
/// Synthetic-device metadata carrier owned by `radix_mir::device`.
pub use radix_mir::device::MirDeviceFunctionMetadataMap;
/// MIR constructors and identity helpers owned by `radix-mir`, exposed for companion tests.
pub use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBlock, MirBlockId, MirCallee, MirConversion, MirDeviceRole,
    MirFunction, MirFunctionId, MirFunctionOrigin, MirIntrinsic, MirKeyValueOperand, MirLocal, MirLocalId,
    MirMonomorphization, MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp, MirParam, MirParamMode,
    MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
/// Lookup of named diagnostic arguments, owned by `radix-semantic`.
pub use radix_semantic::arg_value;

#[cfg(test)]
#[path = "fragment_corpus_test.rs"]
mod corpus;
#[cfg(test)]
#[path = "fragment_composition_test.rs"]
mod tests;
