//! Middle IR: the execution-shaped representation that backends consume.
//!
//! This crate is the facade over `radix-mir-core`, `radix-mir-abi`, and
//! `radix-mir-validate`, and owns the `ValidatedMir`-dependent MIR S-expression
//! codec ([`sexp`]), static conversion/integer cost analysis ([`cost_analysis`]),
//! and conservative device-lowerability gate ([`device::safe`]).
//!
//! It deliberately does not own HIR→MIR lowering (`radix-mir-lower`),
//! portable images (`radix-mir-fmir`), native execution (`radix-mir-clif`), or
//! the lowerings to LIR and KIR (`radix-lir-lower`, `radix-kir-lower`); those
//! crates consume the model defined here.

#![allow(clippy::struct_excessive_bools)] // structural: ABI structs model hardware flags

pub mod cost_analysis;
pub mod device;
pub mod sexp;

pub use radix_mir_abi::{abi, kernel_shift_view, shader_contract, shared_gemv};
pub use radix_mir_core::{
    ai_workbench_stage5, capability, class_param, collection_ops, collection_recipe_ops, control,
    device_copy_into, display_tokens, dump, figura, generator_frame, generic, gradient,
    inference_blocker_matrix, kernel_module, lane_op, layout, list_tensor_conversion,
    literal_indexed_access, local_ty, matrix_shape, names, nodes, placement,
    rank2_reduction_readiness, reachability, read_analysis, resident_transpose, resident_view,
    result_use, shape_fold_error, store_trap, struct_layout, structurize, tensor_expansion,
    tensor_operation_floor, tensor_operation_parity, tensor_placement, tensor_runtime_abi,
    tensor_systems_target, tensor_type, text, ty, vector_expand, vector_width, visit,
    wrapping_store,
};
pub use radix_mir_validate::validate;

#[cfg(test)]
mod device_copy_into_test;
#[cfg(test)]
mod generator_frame_test;
#[cfg(test)]
mod inf_test;
#[cfg(test)]
mod kernel_shift_view_test;
#[cfg(test)]
mod lane_op_test;
#[cfg(test)]
mod rational_test;
#[cfg(test)]
mod space_opt_device_plan_test;
#[cfg(test)]
mod tensor_expansion_test;
#[cfg(test)]
mod vector_expand_test;
#[cfg(test)]
mod vector_op_test;

// Kernel ABI and shader contracts.
pub use radix_mir_abi::{
    CheckedSite, CheckedSiteKind, ContractProvenance, INDEX_FAULT_TEXT, IndexGuard, LaneIndexProof,
    MirAbiError, MirBoundResourceReflection, MirBroadcastDeclaration, MirColorTargetFormat,
    MirDepthCompareFunction, MirDepthStencilState, MirFaultKind, MirFaultSite,
    MirFragmentOutputReflection, MirFunctionAbi, MirFunctionAbiParam, MirGpuReflection,
    MirGraphicsPipelineReflection, MirInputStepMode, MirKernelBufferBindingKind,
    MirKernelBuiltinInput, MirKernelBuiltinInputReflection, MirKernelBuiltinUsage,
    MirKernelDispatchSize, MirKernelLaunchBindGroup, MirKernelLaunchBindGroupLayoutEntry,
    MirKernelLaunchBinding, MirKernelLaunchPipelineBindGroupLayout, MirKernelLaunchPipelineLayout,
    MirKernelLaunchPlan, MirKernelOffsetMode, MirKernelProvenance, MirKernelReflection,
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceReflection,
    MirKernelResourceRole, MirKernelResultLayout, MirKernelResultShape, MirKernelShaderAccess,
    MirKernelShaderStage, MirKernelSignature, MirKernelWorkgroupCount, MirPrimitiveTopology,
    MirRankExtensionBroadcast, MirRuntimeAbi, MirRuntimeAbiFamily, MirRuntimeAbiKind,
    MirSlabOriginBinding, MirStencilFaceState, MirStencilOp, MirVaryingInterpolation,
    MirVaryingReflection, MirVertexInputFormat, MirVertexInputReflection,
    MirWebGpuBindGroupDescriptor, MirWebGpuBindGroupEntryDescriptor,
    MirWebGpuBindGroupLayoutDescriptor, MirWebGpuBindGroupLayoutEntryDescriptor,
    MirWebGpuDispatchWorkgroups, MirWebGpuLaunchAdapter, MirWebGpuPipelineLayoutDescriptor,
    MirWebGpuVertexAttributeDescriptor, MirWebGpuVertexBufferLayoutDescriptor,
    MirWebGpuVertexStepMode, MirWorkgroupSize, ParameterAliases, ResultPresence,
    ShaderBoundResourceBinding, ShaderFragmentOutput, ShaderPipelineState, ShaderResourceBinding,
    ShaderStageIoRole, ShaderVarying, ShaderVertexAttribute, ThrowSite, UnprovenIndex,
    UnprovenVectorIndex, bound_resource_reflection_from_shader_contract, checked_site_text,
    checked_sites, collection_op_workgroup_count, color_target_format_from_code, d64_fault_site,
    depth_compare_function_from_code, fragment_entry_from_shader_contract,
    fragment_output_reflection_from_shader_contract, graphics_pipeline_from_shader_contract,
    grid_reduce_helper_tensors, input_step_mode_from_code, is_d64_type, is_optional_result,
    primitive_topology_from_code, rank_extension_broadcast_fact, reject_kernel_matrix_abi,
    resource_access_from_code, resource_kind_from_code, resource_reflection_from_shader_contract,
    resource_role_from_code, source_fragment_entry_from_shader_contract,
    source_vertex_entry_from_shader_contract, stage_io_role_from_code, throw_sites,
    unproven_indexes, unproven_vector_indexes, validate_varying_consistency,
    varying_interpolation_from_code, varying_reflection_from_shader_contract,
    vertex_entry_from_shader_contract, vertex_format_from_code,
    vertex_input_reflection_from_shader_contract,
};
// Static cost classification of MIR conversions and integer operations.
pub use cost_analysis::{
    COST_BASIS, CostBasisRow, CostClass, CostFamily, CostFunctionRollup, CostSite, CostSiteKind,
    CostTag, IntegerOperation, IntegerOperationSite, IntegerPrecision, IntegerWidth, amplify_class,
    basis_tag, classify_conversion, conversion_family, cost_rollups, cost_sites, foldable_tag,
    integer_operation_sites, uncosted_tag,
};
// Device-role classification of definitions, surviving fragments, and conservative lowerability.
pub use device::{
    FragmentSurvivor, FragmentSurvivorKind, MirDeviceContext, MirDeviceRole,
    NUCLEUM_FRAGMENT_SURVIVED, classify_device_safe, classify_device_safe_for_target_entry,
    device_entry_roles_from_hir, device_roles_from_hir, first_surviving_fragment_call,
    reject_nucleum_fragment_survivors, surviving_nucleum_fragments,
};
// Core MIR model, layout, generic, naming, reachability, reporting, and helper re-exports.
pub use radix_mir_core::nodes::*;
pub use radix_mir_core::{
    AiWorkbenchStage5Facet, AiWorkbenchStage5Row, AiWorkbenchStage5Status, ArtifactRootKind,
    ArtifactRoots, CapabilityGap, DependencyClass, DependencySite, DependencyTarget,
    DisplayTokensId, ExactF64Sum, HANDLER_MESSAGE_FIELD, InferenceBlockerKind, InferenceBlockerRow,
    InferenceBlockerStatus, InferenceNonClaim, InferenceNonClaimKind, KernelModule, Lowerability,
    MAX_STRUCT_LAYOUT_BYTES, MirAggregateCarrier, MirAggregateFamily, MirAggregateLayout,
    MirAtomicLayout, MirAtomicOp, MirCollectionOp, MirComplexOp, MirDeviceMatrixLayout,
    MirDeviceVectorLayout, MirDeviceViewElement, MirDeviceViewLayout, MirDisplayTokens,
    MirGenericBindings, MirKernelAxis, MirKernelBuiltin, MirLayout, MirLayoutError, MirLayoutKind,
    MirLayoutTable, MirNames, MirPackedBitOrder, MirPackedNumericFormat, MirPackedNumericLayout,
    MirPolicyBindings, MirReachability, MirScalarLayout, MirStridedView, MirStructField,
    MirStructLayout, MirTensorLocusLayout, MirTensorStorageLayout, MirTensorStrideLayout,
    MirTensorViewLayout, MirTypeError, MirTypeLookup, Rank2ReductionReadinessPath,
    Rank2ReductionReadinessRow, Rank2ReductionReadinessStatus, ReachabilityDependency,
    ReachabilityReason, ReachabilityRouteDiagnostic, ReachabilityRoutes, StructLayoutRefusal,
    TensorOperationFamily, TensorOperationFloorFamily, TensorOperationFloorRow,
    TensorOperationFloorStatus, TensorOperationFloorTarget, TensorOperationParityRow,
    TensorParityStatus, TensorParityTarget, TensorPlacementFacet, TensorPlacementOperation,
    TensorPlacementPolicyRow, TensorPlacementStatus, TensorRuntimeAbiFacet, TensorRuntimeAbiRow,
    TensorRuntimeAbiStatus, TensorRuntimeAbiTarget, TensorSystemsTarget, TensorSystemsTargetLayout,
    TensorSystemsTargetRank, TensorSystemsTargetRow, TensorSystemsTargetStatus,
    WrappingStoreRegion, WrappingStoreSite, ai_workbench_stage5_native_status,
    ai_workbench_stage5_rows, ascii_literal_identity, bind_generic_type_witness,
    bind_generic_type_witness_with_policies, constant_ty, dump_program,
    external_function_import_name, fold_shape_size_constant, function_contains_shape_size,
    index_projection_result_ty, indexed_access_parity, inference_blocker_rows,
    inference_non_claims, instantiate_existing_generic_type,
    instantiate_existing_generic_type_with_policies, instantiate_generic_type_with_policies,
    is_struct_type, is_tensor_field_type, kernel_entry_name, non_native_int_carrier,
    non_native_int_element_width, non_native_int_width, octeti_literal_identity,
    option_chain_base_ty, option_payload_ty, place_base_ty, program_reachability,
    program_reachability_with_routes, rank2_reduction_readiness_rows, regex_flags_literal_identity,
    regex_literal_flags_suffix, regex_pattern_literal_identity,
    required_tensor_operation_floor_families, resolve_struct_layout, resolve_struct_uniform_layout,
    rewrite_function_constants, selected_tensor_systems_family, substitute_shape_size_constants,
    tensor_operation_floor_rows, tensor_placement_operations, tensor_placement_policy_rows,
    tensor_runtime_abi_rows, tensor_systems_target_rows, terminator_successors,
    text_literal_identity, tuple_index_projection, type_contains_param, unique_kernel_entry_name,
    unique_kernel_entry_name_with_metadata, walk_operand, walk_place, walk_stmt, walk_terminator,
    walk_value, wrapping_reduce_width, wrapping_store_regions,
};
// Validation entry points, the validation context, and the proof token.
pub use radix_mir_validate::{
    APPLIED_STRUCT_FIELD_ARGUMENT_COUNT_MISMATCH, DEFERRED_VECTOR_OP_SURVIVED, DetachedMir,
    INTEGER_PAYLOAD_I64_SENTINEL, INTEGER_PAYLOAD_U8_SENTINEL, INTEGER_PAYLOAD_U64_SENTINEL,
    MirEnumRepresentation, MirFunctionIntRanges, MirFunctionSignature, MirIntRange, MirInterner,
    MirParamSignature, MirScalarValueDomain, MirTypeTable, MirValidationContext,
    MirValidationError, TENSOR_PERMUTE_MISMATCH, UNCONSUMED_PERMUTE_STAGING, ValidatedMir,
    validate_program, validate_program_with_device_roles,
};
