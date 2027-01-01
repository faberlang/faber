//! Core MIR data model, physical layout tables, CFG/value analyses, and shared metadata.
//!
//! This crate owns the foundational representation shared by `radix-mir-abi`,
//! `radix-mir-validate`, `radix-mir`, and downstream IR consumers that do not
//! need kernel ABI reflection, validation, or S-expression codecs.

#![allow(clippy::struct_excessive_bools)] // structural: MIR/layout records model orthogonal flags

use serde::{Deserialize, Serialize};

pub mod ai_workbench_stage5;
pub mod capability;
pub mod class_param;
/// Collection-op statement classification shared with `radix-kir-lower`.
pub mod collection_ops;
pub mod collection_recipe_ops;
/// Structured control-flow shape recognizers.
pub mod control;
pub mod device;
pub mod device_copy_into;
pub mod display_tokens;
pub mod dump;
/// Index-literal resolution helpers shared with `radix-kir-lower`.
pub mod figura;
/// The exact float summation law shared by the interpreter and native backends.
mod float_sum;
pub mod generator_frame;
pub mod generic;
pub mod gradient;
pub mod inference_blocker_matrix;
pub mod kernel_module;
pub mod lane_op;
pub mod layout;
/// Shared list→tensor shape helpers used by validation and the MIR runner.
pub mod list_tensor_conversion;
pub mod literal_indexed_access;
/// Params-then-locals type lookup shared with `radix-kir-lower`.
pub mod local_ty;
/// Literal matrix shape resolution for MIR validation and the runner.
pub mod matrix_shape;
pub mod names;
pub mod nodes;
pub mod placement;
pub mod rank2_reduction_readiness;
/// Deterministic, read-only MIR reachability query and artifact root policies.
pub mod reachability;
/// Shared statement/value read analysis for device-program lowering.
pub mod read_analysis;
pub mod resident_transpose;
pub mod resident_view;
pub mod result_use;
/// Static-shape rewrite refusal vocabulary; owned by `shape_fold_error.rs`.
pub mod shape_fold_error;
pub mod store_trap;
pub mod struct_layout;
pub mod structurize;
pub mod tensor_expansion;
pub mod tensor_operation_floor;
pub mod tensor_operation_parity;
pub mod tensor_placement;
pub mod tensor_runtime_abi;
pub mod tensor_systems_target;
/// Tensor type inspection helpers shared with `radix-kir-lower`.
pub mod tensor_type;
/// Infallible text appending helper shared with `radix-kir-lower`.
pub mod text;
pub mod ty;
pub mod validate;
pub mod vector_expand;
/// Literal vector width resolution for MIR layout and the runner.
pub mod vector_width;
pub mod visit;
pub mod wrapping_store;

#[cfg(test)]
mod control_test;
#[cfg(test)]
mod dump_test;
#[cfg(test)]
mod function_index_test;
#[cfg(test)]
mod layout_packed_test;
#[cfg(test)]
mod layout_test;
#[cfg(test)]
mod param_mode_test;
#[cfg(test)]
mod resident_view_test;
#[cfg(test)]
mod struct_layout_test;
#[cfg(test)]
mod structurize_test;
#[cfg(test)]
mod ty_test;
#[cfg(test)]
mod wrapping_store_test;

pub use ai_workbench_stage5::{
    AiWorkbenchStage5Facet, AiWorkbenchStage5Row, AiWorkbenchStage5Status,
    ai_workbench_stage5_native_status, ai_workbench_stage5_rows,
};
pub use device::{
    FragmentSurvivor, FragmentSurvivorKind, MirDeviceContext, MirDeviceRole,
    NUCLEUM_FRAGMENT_SURVIVED, device_entry_roles_from_hir, device_roles_from_hir,
    first_surviving_fragment_call, reject_nucleum_fragment_survivors, surviving_nucleum_fragments,
};
pub use display_tokens::{DisplayTokensId, MirDisplayTokens};
pub use dump::dump_program;
pub use float_sum::ExactF64Sum;
pub use generic::{
    MirGenericBindings, MirPolicyBindings, bind_generic_type_witness,
    bind_generic_type_witness_with_policies, fold_shape_size_constant,
    function_contains_shape_size, instantiate_existing_generic_type,
    instantiate_existing_generic_type_with_policies, instantiate_generic_type_with_policies,
    rewrite_function_constants, substitute_shape_size_constants, type_contains_param,
};
pub use inference_blocker_matrix::{
    InferenceBlockerKind, InferenceBlockerRow, InferenceBlockerStatus, InferenceNonClaim,
    InferenceNonClaimKind, inference_blocker_rows, inference_non_claims,
};
pub use layout::{
    MirAggregateCarrier, MirAggregateFamily, MirAggregateLayout, MirAtomicLayout,
    MirDeviceMatrixLayout, MirDeviceVectorLayout, MirDeviceViewElement, MirDeviceViewLayout,
    MirLayout, MirLayoutError, MirLayoutKind, MirLayoutTable, MirPackedBitOrder,
    MirPackedNumericFormat, MirPackedNumericLayout, MirScalarLayout, MirStridedView,
    MirTensorLocusLayout, MirTensorStorageLayout, MirTensorStrideLayout, MirTensorViewLayout,
    non_native_int_carrier, non_native_int_element_width, non_native_int_width,
};
pub use names::{
    MirNames, ascii_literal_identity, external_function_import_name, kernel_entry_name,
    octeti_literal_identity, regex_flags_literal_identity, regex_literal_flags_suffix,
    regex_pattern_literal_identity, text_literal_identity, unique_kernel_entry_name,
    unique_kernel_entry_name_with_metadata,
};
pub use nodes::*;
pub use radix_types::{
    CapabilityGap, KernelModule, Lowerability, MirAtomicOp, MirCollectionOp, MirComplexOp,
    MirKernelAxis, MirKernelBuiltin,
};
pub use rank2_reduction_readiness::{
    Rank2ReductionReadinessPath, Rank2ReductionReadinessRow, Rank2ReductionReadinessStatus,
    rank2_reduction_readiness_rows,
};
pub use reachability::{
    ArtifactRootKind, ArtifactRoots, DependencyClass, DependencySite, DependencyTarget,
    MirReachability, ReachabilityDependency, ReachabilityReason, ReachabilityRouteDiagnostic,
    ReachabilityRoutes, program_reachability, program_reachability_with_routes,
};
pub use struct_layout::{
    MAX_STRUCT_LAYOUT_BYTES, MirStructField, MirStructLayout, StructLayoutRefusal, is_struct_type,
    is_tensor_field_type, resolve_struct_layout, resolve_struct_uniform_layout,
};
pub use tensor_operation_floor::{
    TensorOperationFloorFamily, TensorOperationFloorRow, TensorOperationFloorStatus,
    TensorOperationFloorTarget, required_tensor_operation_floor_families,
    tensor_operation_floor_rows,
};
pub use tensor_operation_parity::{
    TensorOperationFamily, TensorOperationParityRow, TensorParityStatus, TensorParityTarget,
    indexed_access_parity,
};
pub use tensor_placement::{
    TensorPlacementFacet, TensorPlacementOperation, TensorPlacementPolicyRow,
    TensorPlacementStatus, tensor_placement_operations, tensor_placement_policy_rows,
};
pub use tensor_runtime_abi::{
    TensorRuntimeAbiFacet, TensorRuntimeAbiRow, TensorRuntimeAbiStatus, TensorRuntimeAbiTarget,
    tensor_runtime_abi_rows,
};
pub use tensor_systems_target::{
    TensorSystemsTarget, TensorSystemsTargetLayout, TensorSystemsTargetRank,
    TensorSystemsTargetRow, TensorSystemsTargetStatus, selected_tensor_systems_family,
    tensor_systems_target_rows,
};
pub use ty::{
    MirTypeError, MirTypeLookup, constant_ty, index_projection_result_ty, option_chain_base_ty,
    option_payload_ty, place_base_ty, tuple_index_projection,
};
pub use validate::{
    APPLIED_STRUCT_FIELD_ARGUMENT_COUNT_MISMATCH, DEFERRED_VECTOR_OP_SURVIVED,
    INTEGER_PAYLOAD_I64_SENTINEL, INTEGER_PAYLOAD_U8_SENTINEL, INTEGER_PAYLOAD_U64_SENTINEL,
    MirEnumRepresentation, MirFunctionIntRanges, MirFunctionSignature, MirIntRange, MirInterner,
    MirParamSignature, MirScalarValueDomain, MirTypeTable, MirValidationContext,
    MirValidationError, TENSOR_PERMUTE_MISMATCH, UNCONSUMED_PERMUTE_STAGING,
};
pub use visit::{
    terminator_successors, walk_operand, walk_place, walk_stmt, walk_terminator, walk_value,
};
pub use wrapping_store::{
    WrappingStoreRegion, WrappingStoreSite, wrapping_reduce_width, wrapping_store_regions,
};

/// Shader stage used for reflected entry identity and per-entry resource visibility.
///
/// Each value denotes one stage, not a bitmask combining several stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelShaderStage {
    /// Compute entry executed through a workgroup dispatch.
    Compute,
    /// Vertex entry producing positions and optional varyings for a draw.
    Vertex,
    /// Fragment entry consuming varyings and producing render-target outputs.
    Fragment,
}

impl MirKernelShaderStage {
    /// Return the canonical lowercase descriptor spelling without allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
        }
    }
}

/// Sentinel element count for tensors whose dimensions depend on launch-time runtime values.
///
/// The value is reserved, not a literal allocation count. `u64::MAX` is not the marker and remains
/// subject to ordinary checked byte-length overflow.
pub const RUNTIME_SHAPED_ELEMENT_COUNT: u64 = u64::MAX - 1;

/// Version of the MIR S-expression envelope understood by `radix-mir::sexp`.
pub const MIR_SEXP_SCHEMA_VERSION: u64 = 2;

/// Schema version of the self-contained MIR arena S-expression document.
pub const MIR_ARENA_SCHEMA_VERSION: u64 = 5;

/// Field name of the built-in error-message projection: `.nuntius` on a
/// `text` or `ignotum` value reads the message text as an identity read of
/// the payload (no copy, no method call). Type checking, MIR lowering and MIR
/// validation all compare the projected field symbol against this constant,
/// so the spelling of the built-in field has exactly one home.
pub const HANDLER_MESSAGE_FIELD: &str = "nuntius";
