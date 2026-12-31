//! Shared MIR callable, runtime-helper, and device-kernel ABI facts, shader contracts,
//! shared-input GEMV signatures, and kernel shift-view analysis.

#![allow(clippy::struct_excessive_bools)] // structural: ABI structs model hardware flags

pub mod abi;
/// Device lowering of `shift` views, shared with `radix-kir-lower`.
pub mod kernel_shift_view;
pub mod shader_contract;
/// Shared-input GEMV admission and launch facts.
pub mod shared_gemv;

#[cfg(test)]
mod shared_gemv_test;

pub(crate) use radix_mir_core::{
    class_param, collection_ops, collection_recipe_ops, device_copy_into, local_ty, read_analysis,
    resident_transpose, shape_fold_error, store_trap, tensor_type, visit, *,
};

pub use abi::{
    CheckedSite, CheckedSiteKind, INDEX_FAULT_TEXT, IndexGuard, LaneIndexProof, MirAbiError,
    MirBoundResourceReflection, MirBroadcastDeclaration, MirColorTargetFormat,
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
    MirWebGpuVertexStepMode, MirWorkgroupSize, ParameterAliases, ResultPresence, ThrowSite,
    UnprovenIndex, UnprovenVectorIndex, checked_site_text, checked_sites,
    collection_op_workgroup_count, d64_fault_site, grid_reduce_helper_tensors, is_d64_type,
    is_optional_result, rank_extension_broadcast_fact, reject_kernel_matrix_abi, throw_sites,
    unproven_indexes, unproven_vector_indexes, validate_varying_consistency,
};
pub use shader_contract::{
    ContractProvenance, ShaderBoundResourceBinding, ShaderFragmentOutput, ShaderPipelineState,
    ShaderResourceBinding, ShaderStageIoRole, ShaderVarying, ShaderVertexAttribute,
    bound_resource_reflection_from_shader_contract, color_target_format_from_code,
    depth_compare_function_from_code, fragment_entry_from_shader_contract,
    fragment_output_reflection_from_shader_contract, graphics_pipeline_from_shader_contract,
    input_step_mode_from_code, primitive_topology_from_code, resource_access_from_code,
    resource_kind_from_code, resource_reflection_from_shader_contract, resource_role_from_code,
    source_fragment_entry_from_shader_contract, source_vertex_entry_from_shader_contract,
    stage_io_role_from_code, varying_interpolation_from_code,
    varying_reflection_from_shader_contract, vertex_entry_from_shader_contract,
    vertex_format_from_code, vertex_input_reflection_from_shader_contract,
};
