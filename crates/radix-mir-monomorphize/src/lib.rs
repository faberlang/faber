//! MIR monomorphization, cross-module package generic instantiation, shape finalization,
//! deferred tensor-policy specialization, and carrier passes for Radix.

pub mod bounded_byte_instantiation;
pub mod carriers;
pub mod empty_channel;
pub mod error;
pub mod monomorphize;
pub mod package_instantiate;
pub mod projection_carrier;
pub mod tensor_edge;

pub(crate) use radix_mir_fragment::fragment_composition;
pub(crate) use tensor_edge::portable_tensor_edge_type_identity;

pub use error::{
    MirError, MirGenericParam, MonomorphizeContext, PendingSortDirection, PendingTensorLimes,
    PendingTensorLimesDispatch, PendingTensorPolicy, attention_error, byte_view_static_size_in,
    canonicalize_deferred_policy_word, checked_policy_marker, expand_deferred_vector_ops,
    finalize_byte_view_helper_size, finalize_filum_group_dimensions, index_contains_runtime_extent,
    index_may_contain_runtime_extent, mir_lower_issue, resolve_tensor_edge_policy_type,
    rope_layout_op, routed_contract_extents, routed_contract_types, scaled_contract_types,
    scatter_policy_code, shadowed_owner_size_params, softmax_mask_op, sort_direction_descending,
};
pub use package_instantiate::{
    ImportedDeviceIndex, ImportedDeviceRegistration, ImportedDeviceRoute, PackageStructMetadata,
    instantiate_merged_generic_calls, instantiate_merged_generic_calls_with_closure_environments,
    instantiate_merged_generic_calls_with_devices,
    instantiate_merged_generic_calls_with_devices_and_metadata,
    instantiate_merged_generic_calls_with_existing_monomorphizations,
    instantiate_merged_generic_calls_with_tensor_edge_policy,
};
pub use tensor_edge::{
    MirSortDirectionTemplate, MirTensorEdgeAppliedArg, MirTensorEdgePolicyMetadata,
    MirTensorEdgePolicyProvider, MirTensorEdgePolicySelector, MirTensorEdgeShapeIdentity,
    MirTensorEdgeTypeIdentity, MirTensorLimesTemplate, MirTensorPolicyDestination,
    MirTensorPolicyHelperTemplate, MirTensorPolicyOp, MirTensorPolicyTemplate,
};

#[allow(unused_imports)]
pub(crate) use handroll::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
pub(crate) use radix_hir::visit::{HirVisitor, walk_expr, walk_pattern, walk_program};
#[allow(unused_imports)]
pub(crate) use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCatch, HirConst, HirConversionTarget,
    HirExpression, HirExpressionKind, HirField, HirForMode, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirLocal, HirMatchArm, HirMethod, HirNonNullKind, HirObjectField,
    HirObjectKey, HirOptionalChainKind, HirParamMode, HirPattern, HirRangeKind,
    HirReductionLockstep, HirStatement, HirStatementKind, HirStruct, HirTypeParam, HirUnOp,
};
#[allow(unused_imports)]
pub(crate) use radix_lexer::{Interner, Span, Symbol};
#[allow(unused_imports)]
pub(crate) use radix_mir::device::{
    MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, is_public_entry,
};
#[allow(unused_imports)]
pub(crate) use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirBuiltinEdgePolicy, MirCallee, MirCaptureMode, MirClosureCallee,
    MirClosureCapture, MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue,
    MirConstant, MirConversion, MirConversionFlavor, MirDeviceRole, MirEdgePolicy,
    MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirGenericBindings,
    MirIntrinsic, MirKernelShaderStage, MirKeyValueOperand, MirLaneOp, MirLayoutTable, MirLiftOp,
    MirLocal as MirLocalDecl, MirLocalId, MirMonomorphization, MirNamedOperand, MirOperand,
    MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirProvider, MirProviderKind, MirReduceOp,
    MirRuntimeCall, MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal, MirShapeBinding,
    MirShapeCheck, MirShapeExpr, MirShapeRelation, MirStatement, MirStatementKind,
    MirStructFieldDefaults, MirSwitchCase, MirSyntheticFunctionIdentity, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirTypeCheckOp, MirUnOp, MirValidationContext,
    MirValue, MirValueId, MirValueKind, MirVectorOp, ValidatedMir, dump_program,
    terminator_successors, type_contains_param,
};
#[allow(unused_imports)]
pub(crate) use radix_semantic_core::{
    ConversionPair, IndexExpr, IndexId, NumericWidth, Primitive, RuntimeExtentId,
    RuntimeSizeBinding, ShapeRelation, ShapeRelationBoundary, Type, TypeId, TypeTable,
};
#[allow(unused_imports)]
pub(crate) use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
#[allow(unused_imports)]
pub(crate) use radix_types::{
    AppliedArg, MirCollectionOp, MirKernelBuiltin, MirMathFunction, SemanticMutability,
};
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Mutex};

pub(crate) mod checked_runtime {
    pub(crate) use crate::error::finalize_byte_view_helper_size;
}

pub(crate) mod control {
    pub(crate) use crate::error::finalize_filum_group_dimensions;
}

pub(crate) mod runtime {
    pub(crate) use crate::error::{
        attention_error, canonicalize_deferred_policy_word, rope_layout_op, scatter_policy_code,
        softmax_mask_op, sort_direction_descending,
    };
}

pub(crate) mod runtime_size_carrier {
    pub(crate) use crate::error::return_tensor_carries_size;
}

#[cfg(test)]
#[path = "rope_policy_op_test.rs"]
mod rope_policy_op_test;
