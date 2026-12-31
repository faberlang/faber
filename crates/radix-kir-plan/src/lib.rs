//! Device program construction, kernel plans, decomposition, host partitioning,
//! boundary ABI, and distributed execution plans for KIR.

pub mod artifact_completeness;
pub mod boundary_abi;
pub mod device_plan_compiler;
pub mod device_plan_ingress;
pub mod device_program;
pub mod device_program_plans;
pub mod device_semantics;
/// Target-neutral placement and execution plans above a single-device semantic program.
pub mod distributed;
pub mod field_view;
pub mod host_partition;
pub mod kernel_decomposition;
pub mod kernel_plan;
pub mod kir_build;
pub mod pointwise_fusion;
#[doc(hidden)]
pub mod product_view;
pub mod static_shape_fold;

#[cfg(test)]
mod elementwise_plan_test;

pub(crate) use radix_kir_builders::{elementwise_plan, gemv, product, records};
pub(crate) mod indexed {
    pub(crate) use radix_kir_builders::helpers::is_indexed_op;
}
pub(crate) mod lane {
    pub(crate) use radix_kir_builders::helpers::{LANE_WORKGROUP, is_valid_lane_workgroup};
}
pub(crate) mod product_recipe {
    pub(crate) use radix_kir_builders::helpers::{
        Slot, has_shared_product_widening, resident_widening, riding_widenings, slot_of_operand,
        slot_of_place, widened_source,
    };
}
pub(crate) mod tensor_topk_recipe {
    pub(crate) use radix_kir_builders::helpers::returns_indices;
}

pub use artifact_completeness::{
    ArtifactPacketFacts, CompletenessError, EntrypointSymbolFact, LaunchDimensionFact,
    PreparedResourceFact, ReflectedKernelFact, ReflectedResourceFact, RegionPreparationFacts,
    check_preparation_completeness, derive_region_preparation_facts,
};
pub use boundary_abi::{
    BoundaryAbiError, BoundaryAbiKind, BoundaryCall, CallBinding, CallBindingRole,
    CallFailureBehavior, ExecutionDescriptor, HOST_CALL_ABI_VERSION, HostDeviceCall, MemberKernel,
    PreparedLaunchOccurrence, PreparedLaunchRegion, PreparedRegion, RegionArgumentLayout,
    derive_boundary_calls_with_program, derive_host_device_calls, derive_prepared_launch_regions,
    execution_descriptor_hash, validate_boundary_abi,
};
pub use device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRegistry, BufferRole, BufferVersion,
    DataFlowPair, DeviceProgram, DeviceProgramError, DeviceProgramLifetime, DeviceResource,
    KernelEmission, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit, ObservationCadence,
    RegistryBuffer, RegistryVersion, ResultBuffer,
};
pub use device_program_plans::{
    BackendRequirement, BindDescriptor, BindLayout, DECODE_GEMV_SELECTION_ENABLED,
    DECODE_GEMV_UNIFORM, ExecutorPlanExtension, KernelLaunchDescriptor, LaunchBufferSlot,
    LibraryBind, LibrarySelection, LogicalSignature, OffsetBinding, PACKED_BLOCK_BYTES_UNIFORM,
    PACKED_BLOCK_ELEMENTS_UNIFORM, PACKED_BYTES_UNIFORM, PACKED_LAYOUT_GGML_TYPE_ID_UNIFORM,
    PlanMappingError, PlanProvenance, QUANTIZED_GEMM_ENTRY, QUANTIZED_GEMV_ENTRY, RecipeKind,
    UniformBinding, UniformType, WorkspaceBinding, carried_plan_agrees, executor_plan_extension,
    kernel_plan_for_function, launch_descriptors, plan_for_collection_op,
    subchain_signature_for_emission,
};
pub use field_view::{
    MappingPointPayloadDescriptor, ScalarFieldViewDescriptor, ScalarFieldViewError,
};
pub use host_partition::{
    CallsiteId, CallsiteRecord, EffectBoundaryRecord, HostPartition, HostPartitionError,
    PartitionMember, PartitionRecord, PartitionRole, RegionRecord, callee_function_ids,
    derive_host_partition, derive_partition_record, derive_partition_record_with_metadata,
};
pub use kernel_decomposition::{
    KernelDecomposition, KernelSubchain, decompose_kernel_function,
    decompose_kernel_function_matching, decompose_kernel_function_split,
    decompose_kernel_function_with_limit, decompose_kernel_function_with_options,
};
pub use kernel_plan::{
    BarrierPhase, BarrierPoint, CollectionKernelPlan, GroupedMatMulPlan, MatMulClass, MatMulDims,
    MatMulPlan, MatMulShapes, OobPaddingPolicy, PackedAdmissionError, PackedDequantError,
    PackedDequantKind, PackedDequantResolution, PlanValidationError, QuantizedGatherPlan,
    QuantizedMatMulPlan, ROW_REDUCTION_WORKGROUP_X, ReduceOp, ReductionPlan, RowReductionFacts,
    SIMDGROUP_MATMUL_MAX_N, SharedMemoryLayout, SimdgroupMatMulFacts, SsmConv1dPlan, SsmScanPlan,
    TRANSPOSE_WORKGROUP_X, TransposePlan, admit_quantized_gather, admit_quantized_matmul,
    causal_softmax_row_reduction_admission, layernorm_row_reduction_admission,
    matmul_class_for_extents, rmsnorm_row_reduction_admission, simdgroup_matmul_admission,
};
pub use static_shape_fold::{
    FoldedShapeFact, ShapeFactSource, ShapeFoldError, ShapeFoldKind, ShapeFoldOutcome,
    ShapeFoldReport, ShapeFoldedAdmission, admit_device_shape_materialization, fold_static_shapes,
    fold_validated_device_program,
};
