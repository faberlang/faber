//! Module-driver facade for execution-shaped MIR and its consumers.
//!
//! `radix-mir` owns nodes, program-local identities, layouts, validation, and structural analyses;
//! `radix-mir-lower` owns analyzed-HIR lowering. With `mir-core`, this module exposes those APIs,
//! feature-gated text consumers and interpretation, and tests that need the module driver. It
//! does not define another IR. A compiled-in consumer and a program admitted by that consumer
//! are separate facts: enabling a feature does not make every validated program executable.
//!
//! A bare `MirProgram` needs its matching type/symbol arenas and semantic side tables. Function
//! IDs belong to the program; block/local/temp identities belong to their function, and value
//! uses are block-local. `lower_analyzed_unit` requires a coherent analyzed application view,
//! extends owned copies of the type and symbol arenas, and returns `LoweredMirUnit` with a
//! `ValidatedMir` token plus companion linking metadata. Validation proves MIR well-formedness,
//! not source analysis, runtime safety, or complete target support. Package merging must remap
//! identities and rebuild validation rather than combining raw numeric IDs. Device roles and
//! synthetic-function metadata must accompany the program they describe; absent source identity
//! alone does not imply a device role.
//!
//! Re-exports add no checks or effects. Lowering/validation can reject input, and each consumer
//! can still refuse valid MIR outside its supported subset. Text APIs construct artifacts without
//! launching toolchains; `run_source` and `run_analyzed` deliberately execute through a mutable
//! host and can perform process effects, including nonreturning exit/abort requests. See
//! `crate::driver` for phase routing, the execution orchestration below for analyzed/source runs,
//! and the owning public crates for representation and validation contracts. Test-only adapters
//! below preserve companion-test scopes without adding production paths.

// Device-pass adapters exist only for companion tests; production lowering uses the public crate.
/// Companion-test scope for the device-call rewriting pass.
#[cfg(test)]
pub(crate) mod fragment_composition;
/// Companion-test scope for specialized device-call checks.
#[cfg(test)]
pub(crate) mod fragment_instantiation;
/// Analyzed-HIR lowering re-exports and driver-dependent companion tests.
mod lower;
/// Device preparation uses the lowerer-owned deferred vector expansion pass.
#[cfg(feature = "device")]
pub(crate) use lower::expand_deferred_vector_ops;
// Feature gates control API availability, independently of per-program target admission.
#[cfg(feature = "mir-coverage")]
mod coverage;
#[cfg(feature = "interpreter")]
mod runner;
#[cfg(feature = "mir-sexp")]
mod sexp_text;
#[cfg(feature = "mir-wasm")]
mod wasm_text;

#[cfg(test)]
#[path = "test_support.rs"]
/// Compile-probe and raw MIR/ABI fixture builders for this crate's own tests.
pub mod test_support;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "corpus_u64_jit_test.rs"]
mod corpus_u64_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
mod u64_regression_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "never_channel_jit_test.rs"]
mod never_channel_jit_test;
#[cfg(test)]
#[path = "never_channel_kernel_test.rs"]
mod never_channel_kernel_test;

#[cfg(all(test, feature = "mir-clif"))]
mod await_name_hole_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
mod witness_high_bound_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
mod cpu_dispatch_corpus_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "corpus_overflow_trap_jit_test.rs"]
mod corpus_overflow_trap_jit_test;

#[cfg(test)]
#[path = "policy_float_literal_store_test.rs"]
mod policy_float_literal_store_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "corpus_euler_jit_test.rs"]
mod corpus_euler_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "wide_power_jit_test.rs"]
mod wide_power_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "corpus_lockstep_jit_test.rs"]
mod corpus_lockstep_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "corpus_range_lockstep_jit_test.rs"]
mod corpus_range_lockstep_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
mod invalid_aligned_step_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "optional_first_f32_arithmetic_jit_test.rs"]
mod optional_first_f32_arithmetic_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "count_methods_proven_jit_test.rs"]
mod count_methods_proven_jit_test;

#[cfg(test)]
#[path = "fmir_target_delegation_test.rs"]
mod fmir_target_delegation_test;

#[cfg(test)]
#[path = "float_literal_receiver_test.rs"]
mod float_literal_receiver_test;
#[cfg(all(test, feature = "mir-clif"))]
#[path = "list_mutation_jit_test.rs"]
mod list_mutation_jit_test;
#[cfg(all(test, feature = "mir-clif"))]
#[path = "wide_tensor_store_test.rs"]
mod wide_tensor_store_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "fused_widening_test.rs"]
mod fused_widening_test;
#[cfg(test)]
#[path = "integer_literal_method_test.rs"]
mod integer_literal_method_test;
#[cfg(test)]
#[path = "itera_destructure_test.rs"]
mod itera_destructure_tests;
#[cfg(test)]
#[path = "unbounded_loop_test.rs"]
mod unbounded_loop_test;

#[cfg(test)]
#[path = "bounded_itera_test.rs"]
mod bounded_itera_test;

#[cfg(test)]
#[path = "bounded_index_test.rs"]
mod bounded_index_test;

#[cfg(test)]
#[path = "bounded_cord_methods_test.rs"]
mod bounded_cord_methods_test;

#[cfg(test)]
#[path = "runtime_extent_itera_test.rs"]
mod runtime_extent_itera_test;

#[cfg(test)]
#[path = "runtime_size_arithmetic_test.rs"]
mod runtime_size_arithmetic_test;

#[cfg(all(test, feature = "interpreter"))]
#[path = "reducta_filum_test.rs"]
mod reducta_filum_test;

#[cfg(all(test, feature = "interpreter"))]
#[path = "kernel_host_lowering_test.rs"]
mod kernel_host_lowering_test;

#[cfg(test)]
#[path = "fault_sites_test.rs"]
mod fault_sites_test;

#[cfg(test)]
#[path = "float_generic_kernel_test.rs"]
mod float_generic_kernel_test;
#[cfg(test)]
#[path = "index_proof_test.rs"]
mod index_proof_test;
#[cfg(test)]
#[path = "integer_generic_kernel_test.rs"]
mod integer_generic_kernel_test;
#[cfg(test)]
#[path = "word_route_test.rs"]
mod word_route_test;

#[cfg(test)]
#[path = "kernel_get_set_test.rs"]
mod kernel_get_set_test;

#[cfg(test)]
#[path = "kernel_throw_test.rs"]
mod kernel_throw_test;

#[cfg(test)]
#[path = "kernel_assert_test.rs"]
mod kernel_assert_test;

#[cfg(test)]
#[path = "literal_row_guard_test.rs"]
mod literal_row_guard_test;

#[cfg(test)]
#[path = "f16_const_lut_print_test.rs"]
mod f16_const_lut_print_test;

#[cfg(all(test, feature = "mir-sexp", feature = "mir-wasm", feature = "mir-metal"))]
#[path = "device_block_erase_test.rs"]
mod device_block_erase_test;

#[cfg(test)]
#[path = "grid_reduce_test.rs"]
mod grid_reduce_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "lockstep_lane_head_test.rs"]
mod lockstep_lane_head_test;

#[cfg(test)]
#[path = "control_coverage_test.rs"]
mod control_coverage_test;

#[cfg(test)]
#[path = "device_value_join_test.rs"]
mod device_value_join_test;
#[cfg(test)]
#[path = "kernel_call_body_test.rs"]
mod kernel_call_body_test;
#[cfg(test)]
#[path = "kernel_tier_test.rs"]
mod kernel_tier_test;
#[cfg(test)]
#[path = "lane_form_test.rs"]
mod lane_form_test;

// Representation and structural helpers retain their ownership in `radix-mir`.
#[cfg(feature = "kir-lower")]
pub use radix_kir_lower::{artifact_completeness, boundary_abi, device_semantics, host_partition};
/// Core representation, reflection vocabulary, and structural modules owned by `radix-mir`.
pub use radix_mir::{
    DisplayTokensId, KernelModule, MirAtomicOp, MirCollectionOp, MirColorTargetFormat, MirDepthCompareFunction,
    MirDepthStencilState, MirDisplayTokens, MirGraphicsPipelineReflection, MirInputStepMode, MirPrimitiveTopology,
    MirStencilFaceState, MirStencilOp, abi, ai_workbench_stage5, capability, device, dump, generic,
    inference_blocker_matrix, layout, names, nodes, rank2_reduction_readiness, tensor_operation_floor,
    tensor_operation_parity, tensor_placement, tensor_runtime_abi, tensor_systems_target, ty, validate, visit,
};

/// Structural target-coverage classification; a row is not an execution proof.
#[cfg(feature = "mir-coverage")]
pub use coverage::{MIR_COVERAGE_TARGETS, MirCoverageTarget, classify_mir_coverage};
/// Pre-intern common synthesized format/provider spellings in the caller's mutable interner.
///
/// Forwarded from `radix-mir-lower`: existing symbol IDs are preserved and repeated calls are
/// harmless. This does not enumerate every spelling lowering may add to its own interner copy.
pub use lower::prepare_mir_lowering_interner;
/// Analyzed-unit lowering, specialization records, and package APIs owned by `radix-mir-lower`.
pub use lower::{
    ImportedDeviceIndex, ImportedDeviceRegistration, ImportedDeviceRoute, KernelEligibilityRejection,
    KernelEligibilityRejectionReason, KernelLowering, LoweredMirUnit, MirError, MirGenericParam, MirLoweringOptions,
    MirRuntimeRecordField, MirRuntimeRecordValue, MirTensorEdgeAppliedArg, MirTensorEdgePolicyMetadata,
    MirTensorEdgePolicyProvider, MirTensorEdgePolicySelector, MirTensorEdgeShapeIdentity, MirTensorEdgeTypeIdentity,
    MirTensorLimesTemplate, PackageStructMetadata, RangeGuardI64Edges, dump_analyzed_unit, holds_print_site,
    instantiate_merged_generic_calls, instantiate_merged_generic_calls_with_devices,
    instantiate_merged_generic_calls_with_devices_and_metadata,
    instantiate_merged_generic_calls_with_existing_monomorphizations,
    instantiate_merged_generic_calls_with_tensor_edge_policy, lower_analyzed_unit,
};
/// Host boundary ABI validation and prepared-region carriers owned by `radix_kir_lower::boundary_abi`.
#[cfg(feature = "kir-lower")]
pub use radix_kir_lower::boundary_abi::{
    BoundaryAbiError, BoundaryAbiKind, BoundaryCall, HOST_CALL_ABI_VERSION, PreparedRegion, validate_boundary_abi,
};
// Partition, call, and preparation facts are separate gates: a partition record alone
// does not prove that resources and reflected entrypoints form an executable artifact.
/// Resource/entrypoint completeness facts and checks owned by `radix_kir_lower::artifact_completeness`.
#[cfg(feature = "kir-lower")]
pub use radix_kir_lower::artifact_completeness::{
    ArtifactPacketFacts, CompletenessError, EntrypointSymbolFact, LaunchDimensionFact, PreparedResourceFact,
    ReflectedKernelFact, ReflectedResourceFact, RegionPreparationFacts, check_preparation_completeness,
    derive_region_preparation_facts,
};
/// Typed host/device calls and execution identity owned by `radix_kir_lower::boundary_abi`.
#[cfg(feature = "kir-lower")]
pub use radix_kir_lower::boundary_abi::{
    CallBinding, CallBindingRole, CallFailureBehavior, ExecutionDescriptor, HostDeviceCall, MemberKernel,
    RegionArgumentLayout, derive_host_device_calls, execution_descriptor_hash,
};
/// Human-readable MIR dump owned by `radix-mir`; not the portable image wire format.
pub use radix_mir::dump_program;
// Partition records retain callsite identities and effect boundaries across artifact assembly.
/// Partition membership, callsite, and effect records owned by `radix_kir_lower::host_partition`.
#[cfg(feature = "kir-lower")]
pub use radix_kir_lower::host_partition::{
    CallsiteId, CallsiteRecord, EffectBoundaryRecord, HostPartition, HostPartitionError, PartitionMember,
    PartitionRecord, PartitionRole, RegionRecord, derive_host_partition, derive_partition_record,
    derive_partition_record_with_metadata,
};
/// Node definitions owned by `radix_mir::nodes`; constructing a node does not validate it.
pub use radix_mir::nodes::*;
/// Bounded AI-workload readiness facts owned by `radix-mir`, not a blanket target guarantee.
pub use radix_mir::{
    AiWorkbenchStage5Facet, AiWorkbenchStage5Row, AiWorkbenchStage5Status, ai_workbench_stage5_native_status,
    ai_workbench_stage5_rows,
};
/// Device-role derivation and structural admission owned by `radix_mir::device`.
pub use radix_mir::{
    MirDeviceContext, MirDeviceRole, classify_device_safe, classify_device_safe_for_target_entry,
    device_entry_roles_from_hir, device_roles_from_hir,
};
// Imported source roles and source-less synthetic-kernel facts use explicit metadata carriers.
/// Generic witness map shared by the lowerer and driver integration.
pub(crate) use radix_mir::MirGenericBindings;
/// Imported-entry role merging and explicit synthetic-device metadata from `radix_mir::device`.
pub use radix_mir::device::{
    MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, MirImportedEntryError, MirImportedEntryFact,
    merge_imported_entry_roles,
};
/// Type-parameter detection used when asserting specialization in companion tests.
#[cfg(test)]
pub(crate) use radix_mir::type_contains_param;
/// Structural admission verdicts from `radix-mir`; acceptance is not program execution.
pub use radix_mir::{CapabilityGap, Lowerability};
/// Validation context, scalar payload conventions, and owned proof token from `radix-mir`.
pub use radix_mir::{
    INTEGER_PAYLOAD_I64_SENTINEL, INTEGER_PAYLOAD_U8_SENTINEL, INTEGER_PAYLOAD_U64_SENTINEL, MirEnumRepresentation,
    MirFunctionSignature, MirInterner, MirParamSignature, MirScalarValueDomain, MirTypeTable, MirValidationContext,
    MirValidationError, ValidatedMir, validate_program,
};
/// Bounded inference-support and non-claim tables owned by `radix-mir`.
pub use radix_mir::{
    InferenceBlockerKind, InferenceBlockerRow, InferenceBlockerStatus, InferenceNonClaim, InferenceNonClaimKind,
    inference_blocker_rows, inference_non_claims,
};
/// Kernel ABI, reflection, and launch-description types owned by `radix-mir`; no GPU dispatch.
pub use radix_mir::{
    MirAbiError, MirFragmentOutputReflection, MirFunctionAbi, MirFunctionAbiParam, MirGpuReflection, MirKernelAxis,
    MirKernelBufferBindingKind, MirKernelBuiltin, MirKernelBuiltinInput, MirKernelBuiltinInputReflection,
    MirKernelDispatchSize, MirKernelLaunchBindGroup, MirKernelLaunchBindGroupLayoutEntry, MirKernelLaunchBinding,
    MirKernelLaunchPipelineBindGroupLayout, MirKernelLaunchPipelineLayout, MirKernelLaunchPlan, MirKernelOffsetMode,
    MirKernelProvenance, MirKernelReflection, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceReflection, MirKernelResourceRole, MirKernelShaderAccess, MirKernelShaderStage,
    MirKernelSignature, MirKernelWorkgroupCount, MirRuntimeAbi, MirRuntimeAbiFamily, MirRuntimeAbiKind,
    MirVaryingInterpolation, MirVaryingReflection, MirVertexInputFormat, MirVertexInputReflection,
    MirWebGpuBindGroupDescriptor, MirWebGpuBindGroupEntryDescriptor, MirWebGpuBindGroupLayoutDescriptor,
    MirWebGpuBindGroupLayoutEntryDescriptor, MirWebGpuDispatchWorkgroups, MirWebGpuLaunchAdapter,
    MirWebGpuPipelineLayoutDescriptor, MirWebGpuVertexAttributeDescriptor, MirWebGpuVertexBufferLayoutDescriptor,
    MirWebGpuVertexStepMode, MirWorkgroupSize, ShaderStageIoRole, reject_kernel_matrix_abi,
    validate_varying_consistency,
};
/// Semantic-to-storage layout descriptions owned by `radix_mir::layout`.
pub use radix_mir::{
    MirAggregateCarrier, MirAggregateFamily, MirAggregateLayout, MirAtomicLayout, MirDeviceMatrixLayout,
    MirDeviceVectorLayout, MirDeviceViewElement, MirDeviceViewLayout, MirLayout, MirLayoutError, MirLayoutKind,
    MirLayoutTable, MirPackedBitOrder, MirPackedNumericFormat, MirPackedNumericLayout, MirScalarLayout,
    MirTensorLocusLayout, MirTensorStorageLayout, MirTensorStrideLayout, MirTensorViewLayout,
};
/// Operand/place result-type queries and failures owned by `radix_mir::ty`.
pub use radix_mir::{
    MirTypeError, MirTypeLookup, constant_ty, index_projection_result_ty, option_chain_base_ty, option_payload_ty,
    place_base_ty,
};
/// Rank-two reduction readiness observations owned by `radix-mir`.
pub use radix_mir::{
    Rank2ReductionReadinessPath, Rank2ReductionReadinessRow, Rank2ReductionReadinessStatus,
    rank2_reduction_readiness_rows,
};
/// Cross-target tensor-operation parity observations owned by `radix-mir`.
pub use radix_mir::{
    TensorOperationFamily, TensorOperationParityRow, TensorParityStatus, TensorParityTarget, indexed_access_parity,
};
/// Minimum tensor-operation support rows owned by `radix-mir`.
pub use radix_mir::{
    TensorOperationFloorFamily, TensorOperationFloorRow, TensorOperationFloorStatus, TensorOperationFloorTarget,
    required_tensor_operation_floor_families, tensor_operation_floor_rows,
};
/// Tensor placement policy observations owned by `radix-mir`.
pub use radix_mir::{
    TensorPlacementFacet, TensorPlacementOperation, TensorPlacementPolicyRow, TensorPlacementStatus,
    tensor_placement_operations, tensor_placement_policy_rows,
};
/// Tensor runtime-ABI support rows owned by `radix-mir`.
pub use radix_mir::{
    TensorRuntimeAbiFacet, TensorRuntimeAbiRow, TensorRuntimeAbiStatus, TensorRuntimeAbiTarget, tensor_runtime_abi_rows,
};
/// Tensor-system target selection and readiness rows owned by `radix-mir`.
pub use radix_mir::{
    TensorSystemsTarget, TensorSystemsTargetLayout, TensorSystemsTargetRank, TensorSystemsTargetRow,
    TensorSystemsTargetStatus, selected_tensor_systems_family, tensor_systems_target_rows,
};
/// Runtime value model and host contract owned by `radix-mir-values`; no execution engine.
#[cfg(feature = "mir-core")]
pub use radix_mir_values::{
    BufferHost, Host, RUNNER_KERNEL_REFUSED_ISSUE, RunnerError, RunnerStats, StdioHost, Value, configure_shuffle_seed,
    reset_execution_state, serve_route,
};
/// Execution APIs: local source/analyzed orchestration plus the `radix-mir-interpreter` surface.
///
/// `run_source` and analyzed-unit wrappers honor normal signed-integer entry returns via host
/// exit; raw `run_entry` discards the result. Both can expose effects before a runtime error.
/// Structural lowerability and bounded behavioral classification are separate observations,
/// not guarantees that all paths of a program will complete.
#[cfg(feature = "interpreter")]
pub use runner::{
    RunSourceError, RunnerDispatchStatus, RunnerKernelPolicy, RunnerRunOutcome, classify_run_tier,
    classify_runner_lowerability, run_analyzed, run_analyzed_with_kernel_lowering, run_entry,
    run_entry_with_kernel_policy, run_entry_with_stats, run_entry_with_stats_and_kernel_policy, run_function,
    run_function_with_kernel_policy, run_function_with_limits, run_function_with_limits_and_kernel_policy,
    run_function_with_stats_and_limits, run_function_with_stats_and_limits_and_kernel_policy,
    run_function_with_step_budget, run_source, runner_dispatch_status,
};
/// Racket text classification/emission exposed by the feature-gated adapter.
#[cfg(feature = "mir-sexp")]
pub use sexp_text::{
    MirSexpTextProbeError, SexpCliPlan, SexpCliPlanError, classify_sexp_lowerability, emit_sexp_text,
    emit_sexp_text_with_cli, not_yet_issue,
};
/// Single-module and package-aware WAT emission exposed by the feature-gated adapter.
#[cfg(feature = "mir-wasm")]
pub use wasm_text::{MirWasmTextProbeError, emit_wasm_text_probe, emit_wasm_text_probe_package_aware};

/// Handler-message projection spelling shared with MIR lowering and consumers.
pub use radix_mir::HANDLER_MESSAGE_FIELD;
/// MIR naming and literal-identity helpers owned by `radix_mir::names`.
pub use radix_mir::{
    MirNames, ascii_literal_identity, external_function_import_name, octeti_literal_identity,
    regex_flags_literal_identity, regex_literal_flags_suffix, regex_pattern_literal_identity, text_literal_identity,
};
/// Structural walkers and CFG successor enumeration owned by `radix_mir::visit`.
pub use radix_mir::{terminator_successors, walk_operand, walk_place, walk_stmt, walk_terminator, walk_value};

// Driver-facing integration tests use this facade as their shared construction scope.
#[cfg(test)]
#[path = "abi_test.rs"]
mod abi_tests;
#[cfg(test)]
#[path = "ai_workbench_stage5_test.rs"]
mod ai_workbench_stage5_tests;
#[cfg(test)]
#[path = "axis_residual_run_test.rs"]
mod axis_residual_run_tests;
#[cfg(test)]
#[path = "capability_test.rs"]
mod capability_tests;
#[cfg(test)]
#[path = "plain_wide_wrapping_multiply_clif_test.rs"]
mod plain_wide_wrapping_multiply_clif_test;
#[cfg(test)]
#[path = "round_store_width_clif_test.rs"]
mod round_store_width_clif_test;

#[cfg(test)]
#[path = "cli_record_fields_test.rs"]
mod cli_record_fields_tests;

#[cfg(all(test, feature = "interpreter"))]
#[path = "constant_fold_agreement_test.rs"]
mod constant_fold_agreement_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "decimal_projection_compare_test.rs"]
mod decimal_projection_compare_tests;

#[cfg(test)]
#[path = "device_test.rs"]
mod device_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "exact_integer_test.rs"]
mod exact_integer_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "inc_dec_store_test.rs"]
mod inc_dec_store_tests;
#[cfg(test)]
#[path = "inf_d64_conversion_test.rs"]
mod inf_d64_conversion_test;
#[cfg(test)]
#[path = "inference_blocker_matrix_test.rs"]
mod inference_blocker_matrix_tests;
#[cfg(test)]
#[path = "infinity_literal_test.rs"]
mod infinity_literal_tests;
#[cfg(test)]
#[path = "layout_test.rs"]
mod layout_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "matrix_store_test.rs"]
mod matrix_store_tests;
#[cfg(test)]
#[path = "membership_test.rs"]
mod membership_tests;
#[cfg(test)]
#[path = "nodes_test.rs"]
mod nodes_tests;
#[cfg(test)]
#[path = "numeric_unary_test.rs"]
mod numeric_unary_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "param_decimal_test.rs"]
mod param_decimal_tests;
#[cfg(test)]
#[path = "rank2_reduction_readiness_test.rs"]
mod rank2_reduction_readiness_tests;
#[cfg(test)]
#[path = "record_literal_test.rs"]
mod record_literal_tests;

#[cfg(all(test, feature = "interpreter"))]
#[path = "ascii_unicode_escape_test.rs"]
mod ascii_unicode_escape_tests;
#[cfg(test)]
#[path = "tensor_bracket_range_test.rs"]
mod tensor_bracket_range_tests;
#[cfg(test)]
#[path = "tensor_operation_floor_test.rs"]
mod tensor_operation_floor_tests;
#[cfg(test)]
#[path = "tensor_operation_parity_test.rs"]
mod tensor_operation_parity_tests;
#[cfg(test)]
#[path = "tensor_placement_test.rs"]
mod tensor_placement_tests;
#[cfg(test)]
#[path = "tensor_runtime_abi_test.rs"]
mod tensor_runtime_abi_tests;
#[cfg(test)]
#[path = "tensor_systems_target_test.rs"]
mod tensor_systems_target_tests;
#[cfg(all(test, feature = "interpreter"))]
#[path = "textus_unicode_escape_test.rs"]
mod textus_unicode_escape_tests;
#[cfg(test)]
#[path = "true_division_zero_trap_test.rs"]
mod true_division_zero_trap_tests;
#[cfg(test)]
#[path = "ty_test.rs"]
mod ty_tests;
#[cfg(test)]
#[path = "vector_deferral_test.rs"]
mod vector_deferral_tests;

#[cfg(test)]
#[allow(unused_imports)]
#[path = "names_test.rs"]
mod names_unit;

#[cfg(test)]
#[allow(unused_imports)]
#[path = "validate_test.rs"]
mod validate_unit;

#[cfg(test)]
#[allow(unused_imports)]
#[path = "validate_enum_representation_test.rs"]
mod validate_enum_unit;

#[cfg(test)]
#[allow(unused_imports)]
#[path = "visit_test.rs"]
mod visit_unit;

#[cfg(test)]
#[cfg(all(test, feature = "interpreter"))]
#[path = "eligible_scope_test.rs"]
mod eligible_scope_tests;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "width_constant_test.rs"]
mod width_constant_test;

#[cfg(all(test, any(feature = "mir-clif", feature = "interpreter")))]
#[path = "integer_param_exact_intermediate_test.rs"]
mod integer_param_exact_intermediate_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "negative_power_jit_test.rs"]
mod negative_power_jit_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "sermo_send_clif_refusal_test.rs"]
mod sermo_send_clif_refusal_test;

#[cfg(test)]
#[path = "attention_cached_test.rs"]
mod attention_cached_test;

#[cfg(test)]
#[path = "list_tensor_index_kernel_arg_test.rs"]
mod list_tensor_index_kernel_arg_test;

#[cfg(all(test, any(feature = "mir-clif", feature = "interpreter")))]
#[path = "float_literal_single_round_test.rs"]
mod float_literal_single_round_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "dual_helper_float_widen_jit_test.rs"]
mod dual_helper_float_widen_jit_test;
