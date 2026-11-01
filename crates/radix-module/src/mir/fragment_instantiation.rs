//! Test-facing adapter for specialized device-call legality checks.
//!
//! `radix_mir_lower::fragment_instantiation` owns the read-only checks over concrete functions,
//! matching type/layout arenas, roles, effects, and monomorphization records. Its diagnostics
//! precede composition; an empty result is not a general MIR validation proof. This file only
//! exposes that API and the imports needed by its companion tests, with no additional checks,
//! mutation, I/O, or diagnostic rendering. The parent includes this adapter only for tests;
//! production phase ordering belongs to the lowerer in `radix-mir-lower`.

/// Forward the API owned by `radix_mir_lower::fragment_instantiation` without additional checks.
pub use radix_mir_lower::fragment_instantiation::*;

// Companion tests import this scope with `super::*`; these are not pass-owned data types.
/// Hash containers used by the companion tests; implementations belong to `handroll`.
pub use handroll::FxHashMap;
/// Structured diagnostic arguments from `radix-diagnostics`, also used in test expectations.
pub use radix_diagnostics::DiagnosticArg;
/// Source-definition identity shared with the analyzed HIR and its role maps.
pub use radix_hir::DefId;
/// Lexer-owned source byte spans for call-site and definition diagnostics.
pub use radix_lexer::Span;
/// Synthetic-device metadata carrier owned by `radix_mir::device`.
pub use radix_mir::device::MirDeviceFunctionMetadataMap;
/// MIR constructors and identity helpers owned by `radix-mir`, exposed for companion tests.
pub use radix_mir::{
    MirCallee, MirDeviceRole, MirFunction, MirFunctionId, MirFunctionIndex, MirFunctionOrigin, MirKernelShaderStage,
    MirLayoutTable, MirMonomorphization, MirOperand, MirParamMode, MirPlace, MirPlaceBase, MirStatementKind,
    MirTerminatorKind, MirType, MirValueId, type_contains_param,
};
/// Semantic type/effect inputs and diagnostic argument lookup owned by `radix-semantic`.
pub use radix_semantic::{
    Primitive, Type, TypeId, TypeTable, arg_value,
    passes::fragment_definition::{DeviceEffectKind, FragmentEffectTable},
};

#[cfg(test)]
#[path = "fragment_instantiation_test.rs"]
mod tests;
