//! Portable MIR device wire schemas: the FMIR wire model and admission checks.
//!
//! This crate owns the device-program, executor-plan, host-execution, and
//! distributed wire records plus their version gates and integrity checks.
//! Package linking, arena reconstruction, and execution-context validation live
//! in `radix-program::mir::image`; host effects, file I/O, toolchain invocation,
//! and device launch policy belong to the product layer.
//!
//! Admission returns only after the present device section passes its checks;
//! it preserves serialized IDs and arena order. Success is not a `ValidatedMir`
//! proof, a source-hash verification, or a guarantee that a backend or host is
//! available. Shared admission failures use [`FmirImageError`] rather than
//! diagnostics or partial wire data; individual schema helpers expose their own
//! errors. These APIs operate in memory and do not read paths, write files, or
//! launch processes. See [`schema`] for representation and identity rules and
//! [`error`] for failure categories.

/// Structured serialization and admission failures; see [`FmirImageError`].
pub mod error;
/// Wire carriers, version constants, canonical identities, and device admission APIs.
pub mod schema;

/// The failure type owned by [`error`], shared by schema admission.
pub use error::FmirImageError;
/// Package/device wire data and integrity APIs owned by [`schema`].
pub use schema::{
    ARTIFACT_ABI_VERSION, ARTIFACT_REFLECTION_VERSION, ArtifactCompatibilityRow,
    ArtifactCompatibilityTable, DeviceArtifactFormat, DevicePayloadEncoding,
    DevicePayloadEncodingError, DeviceTargetId, EXECUTOR_PLAN_SECTION_VERSION,
    FmirArtifactReflection, FmirDeviceArtifact, FmirDeviceArtifactsSection, FmirDeviceBackend,
    FmirDeviceInput, FmirDeviceProgramSection, FmirDeviceSection, FmirDeviceSelection,
    FmirDeviceSymbol, FmirExecutorPlanSection, FmirReflectedKernel, FmirReflectedResource,
    MaterializationStage, PACKAGE_MIR_ARTIFACT_VERSION, WireBackendRequirement, WireBarrierPhase,
    WireBarrierPoint, WireBatchedMatMulPlan, WireBatchedRowSoftmaxPlan, WireBatchedTransposePlan,
    WireBindDescriptor, WireBinding, WireBufferIdentity, WireBufferLifetime, WireBufferRole,
    WireBufferVersion, WireCollectionKernelPlan, WireDependencyEdge, WireDeviceProgram,
    WireDeviceResource, WireDispatchSize, WireEpsilon, WireExecutorPlan, WireInitializationPolicy,
    WireKernelLaunchPlan, WireKernelUnit, WireLaunchUnit, WireLibraryBind, WireLogicalSignature,
    WireMatMulLayout, WireMatMulPlan, WireMatMulSharedMemory, WireObservationCadence,
    WireObservationFact, WireOffsetBinding, WireOobPaddingPolicy, WirePermutePlan,
    WirePlanProvenance, WireProgramLifetime, WireReduceOp, WireReductionPlan, WireResourceAccess,
    WireResultBuffer, WireSemanticValue, WireSemanticValueOrigin, WireSharedMemoryLayout,
    WireStorageLayout, WireTransposePlan, WireUniformBinding, WireWorkgroupCount,
    WireWorkgroupSize, WireWorkspaceBinding, admit_device_section_with_compat,
    canonical_program_bytes, canonical_unpadded_base64, default_compatibility_table,
    device_identity_hash, is_known_host_requirement, is_known_target_feature,
    packet_sha256_canonical, sha256_digest, validate_artifact_combination,
    validate_compiled_in_target, validate_duplicate_target_features, validate_target_features,
};
/// Versioned host execution and invocation projections owned by [`schema`].
pub use schema::{
    HOST_EXECUTION_SCHEMA, HOST_EXECUTION_WIRE_VERSION, HOST_INVOCATION_SCHEMA,
    HOST_INVOCATION_WIRE_VERSION, HostExecutionProjectionError, HostExecutionWireError,
    WireHostAccessV1, WireHostArtifactV1, WireHostBindingWindowV1, WireHostDependencyV1,
    WireHostExecutionEnvelopeV1, WireHostExecutionProgramV1, WireHostInitializationV1,
    WireHostInvocationEnvelopeV1, WireHostInvocationV1, WireHostInvocationWindowV1,
    WireHostKernelSlotV1, WireHostKernelV1, WireHostLaunchBindingV1, WireHostLaunchV1,
    WireHostObservationV1, WireHostResourceLifetimeV1, WireHostResourceV1, WireHostTargetV1,
    encode_host_execution_v1, encode_host_invocation_v1, host_execution_sha256,
    host_invocation_sha256, project_host_execution_v1,
};

#[cfg(test)]
#[path = "device_payload_test.rs"]
mod device_payload_test;

#[cfg(test)]
#[path = "inf_test.rs"]
mod inf_test;

#[cfg(test)]
#[path = "serialization_test.rs"]
mod serialization_test;

#[cfg(test)]
mod rational_test;
