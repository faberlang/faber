//! MIR to KIR lowering facade, recipe dispatch, grid reductions, scans, and profiling.

pub use radix_kir_builders::{
    COMPLEX_ELEMENT_NOT_YET, ConcreteTensorShape, DEFAULT_STOP_FLAG_BUFFER,
    ElementwiseBarrierError, ElementwiseExpr, ElementwiseInput, ElementwiseOp, ElementwiseOutput,
    ElementwisePlan, IndexMapping, LowerError, NumericalPolicy, ReassociationPolicy, RefusalClass,
    STOP_FLAG_WORD_BYTES, SourceSpanFact, StopGateError, StopGateSpec, attention, constant_fold,
    crux_entropia_int, elementwise_plan, exact_f32_sum, gate_kernel, gate_program, gather,
    gemm_epilogue, gemv, group_write_scope, logsumexp, plan_elementwise, product, records, rope,
    row_stats, row_wide, scatter_add, signature, stop_gate, stop_gate_stmt, tensor_topk,
};
pub use radix_kir_lane::lane;
pub use radix_kir_plan::{
    ArtifactPacketFacts, BackendRequirement, BarrierPhase, BarrierPoint, BindDescriptor,
    BindLayout, Binding, BoundaryAbiError, BoundaryAbiKind, BoundaryCall, BufferId, BufferIdentity,
    BufferLifetime, BufferRegistry, BufferRole, BufferVersion, CallBinding, CallBindingRole,
    CallFailureBehavior, CallsiteId, CallsiteRecord, CollectionKernelPlan, CompletenessError,
    DECODE_GEMV_SELECTION_ENABLED, DECODE_GEMV_UNIFORM, DataFlowPair, DeviceProgram,
    DeviceProgramError, DeviceProgramLifetime, DeviceResource, EffectBoundaryRecord,
    EntrypointSymbolFact, ExecutionDescriptor, ExecutorPlanExtension, FoldedShapeFact,
    GroupedMatMulPlan, HOST_CALL_ABI_VERSION, HostDeviceCall, HostPartition, HostPartitionError,
    KernelDecomposition, KernelEmission, KernelLaunchDescriptor, KernelLaunchPlan, KernelSubchain,
    KernelUnit, LaunchBufferSlot, LaunchDimensionFact, LaunchId, LaunchUnit, LibraryBind,
    LibrarySelection, LogicalSignature, MappingPointPayloadDescriptor, MatMulClass, MatMulDims,
    MatMulPlan, MatMulShapes, MemberKernel, ObservationCadence, OffsetBinding, OobPaddingPolicy,
    PACKED_BLOCK_BYTES_UNIFORM, PACKED_BLOCK_ELEMENTS_UNIFORM, PACKED_BYTES_UNIFORM,
    PACKED_LAYOUT_GGML_TYPE_ID_UNIFORM, PackedAdmissionError, PackedDequantError,
    PackedDequantKind, PackedDequantResolution, PartitionMember, PartitionRecord, PartitionRole,
    PlanMappingError, PlanProvenance, PlanValidationError, PreparedLaunchOccurrence,
    PreparedLaunchRegion, PreparedRegion, PreparedResourceFact, QUANTIZED_GEMM_ENTRY,
    QUANTIZED_GEMV_ENTRY, QuantizedGatherPlan, QuantizedMatMulPlan, ROW_REDUCTION_WORKGROUP_X,
    RecipeKind, ReduceOp, ReductionPlan, ReflectedKernelFact, ReflectedResourceFact,
    RegionArgumentLayout, RegionPreparationFacts, RegionRecord, RegistryBuffer, RegistryVersion,
    ResultBuffer, RowReductionFacts, SIMDGROUP_MATMUL_MAX_N, ScalarFieldViewDescriptor,
    ScalarFieldViewError, ShapeFactSource, ShapeFoldError, ShapeFoldKind, ShapeFoldOutcome,
    ShapeFoldReport, ShapeFoldedAdmission, SharedMemoryLayout, SimdgroupMatMulFacts, SsmConv1dPlan,
    SsmScanPlan, TRANSPOSE_WORKGROUP_X, TransposePlan, UniformBinding, UniformType,
    WorkspaceBinding, admit_device_shape_materialization, admit_quantized_gather,
    admit_quantized_matmul, artifact_completeness, boundary_abi, callee_function_ids,
    carried_plan_agrees, causal_softmax_row_reduction_admission, check_preparation_completeness,
    decompose_kernel_function, decompose_kernel_function_matching, decompose_kernel_function_split,
    decompose_kernel_function_with_limit, decompose_kernel_function_with_options,
    derive_boundary_calls_with_program, derive_host_device_calls, derive_host_partition,
    derive_partition_record, derive_partition_record_with_metadata, derive_prepared_launch_regions,
    derive_region_preparation_facts, device_plan_compiler, device_plan_ingress, device_program,
    device_program_plans, device_semantics, distributed, execution_descriptor_hash,
    executor_plan_extension, fold_static_shapes, fold_validated_device_program, host_partition,
    kernel_decomposition, kernel_plan, kernel_plan_for_function, kir_build, launch_descriptors,
    layernorm_row_reduction_admission, matmul_class_for_extents, plan_for_collection_op,
    pointwise_fusion, product_view, rmsnorm_row_reduction_admission, simdgroup_matmul_admission,
    static_shape_fold, subchain_signature_for_emission, validate_boundary_abi,
};

pub mod attention_operands;
pub mod crux_rows;
pub mod distributed_sum;
pub mod gemv_recipe;
pub mod grid_recipe;
pub mod grid_reduce;
pub mod indexed;
pub mod integer_cross_entropy_recipe;
pub mod logsumexp_recipe;
pub mod product_recipe;
pub mod profile;
pub mod profile_resources;
pub mod quantized;
pub mod recipes;
pub mod reduce_tail;
pub mod routed_contraction;
pub mod scan;
pub mod shaped_compare;
pub mod space_opt_bounds;
pub mod space_opt_compact;
pub mod space_opt_dense;
pub mod space_opt_prep;
pub mod space_opt_suffix;
pub mod tensor_topk_recipe;

#[cfg(test)]
mod empty_attention_test;
#[cfg(test)]
mod gather_test;
#[cfg(test)]
mod packed_negative_matrix_test;
#[cfg(test)]
#[path = "product_recipe_test.rs"]
mod product_recipe_test;
#[cfg(test)]
mod rope_test;
#[cfg(test)]
mod runtime_empty_rope_test;
#[cfg(test)]
mod scatter_add_test;
#[cfg(test)]
mod shaped_compare_test;
#[cfg(test)]
mod space_opt_bounds_test;
#[cfg(test)]
mod space_opt_bounds_validation_test;
#[cfg(test)]
mod space_opt_compact_test;
#[cfg(test)]
mod space_opt_dense_test;
#[cfg(test)]
mod space_opt_prep_test;
#[cfg(test)]
mod space_opt_suffix_test;
#[cfg(test)]
mod space_opt_suffix_validation_test;

#[cfg(test)]
mod device_program_lane_suite_test;
#[cfg(test)]
mod lane_profile_suite_test;
