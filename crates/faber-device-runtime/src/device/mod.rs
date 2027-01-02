//! Product orchestration for target-neutral device programs, payloads, and optional execution.
//!
//! `program` translates training facts and construction errors, then applies the product's
//! device-effect gate. Shared MIR owns ABI/plan derivation, decomposition, buffer identity,
//! dependency ordering, and semantic validation; this module does not infer those facts from
//! emitted text. `training` recognizes persistent parameters and gradient edges, `wire`
//! serializes the program, and `section` packages the FMIR device payload. Backend emitters
//! and runtime drivers remain separate consumers.
//!
//! Inputs are a coherent `LoweredMirUnit` (validated MIR, interner, companions, and function
//! metadata) plus package selection and inputs. Outputs are the program
//! with its semantic sidecar and/or an FMIR device section. Function/type/local identities must
//! retain their matching arenas; buffer and launch IDs belong to the constructed program.
//! Absence of a payload is distinct from an empty executable or available runtime support.
//!
//! Under `device-runtime`, `image` builds backend artifacts and reflected binding facts;
//! `session_dispatch` binds runner values and launches through an admitted session. `cpu_engine`
//! supplies CPU device execution, `element` owns codecs, and `span_plan`/`split_advice` describe
//! partition placement. Package MIR orchestration installs the image and its facts together.
//!
//! Construction and boundary failures return diagnostics without a partial validated payload.
//! The image route may omit individually refused functions and retain their reasons so calls
//! fail closed; it does not silently execute them on the host. Most construction is in memory,
//! but source-location enrichment reads the entry file, payload/image toolchain paths may launch
//! external compilers, and session execution has device and host effects. Feature availability,
//! target admission, and executable device support are separate checks.

use radix_diagnostics::Diagnostic;
use radix_kir_lower::device_program::{
    BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, LaunchId,
};
use radix_kir_lower::device_semantics::{
    DeviceSemantics, InitializationPolicy, LosslessMirCompanionEntry, SemanticValueOrigin,
    ValueGeneration,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::device::MirCompanionDerivativeKind;
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_fmir::schema::{
    WireCompanionDerivativeKind, WireCompanionRelation, WireCompanionSelectedInput,
    WireCompanionSelectedOutput,
};
use radix_mir_fmir::{
    FmirDeviceArtifactsSection, FmirDeviceInput, FmirDeviceProgramSection, FmirDeviceSection,
    FmirDeviceSelection, WireBarrierPhase, WireBarrierPoint, WireBinding, WireBufferIdentity,
    WireBufferLifetime, WireBufferRole, WireBufferVersion, WireCollectionKernelPlan,
    WireDependencyEdge, WireDeviceProgram, WireDeviceResource, WireDispatchSize,
    WireInitializationPolicy, WireKernelLaunchPlan, WireKernelUnit, WireLaunchUnit, WireMatMulPlan,
    WireMatMulSharedMemory, WireObservationCadence, WireObservationFact, WireOobPaddingPolicy,
    WireProgramLifetime, WireReduceOp, WireReductionPlan, WireResourceAccess, WireResultBuffer,
    WireSemanticValue, WireSemanticValueOrigin, WireSharedMemoryLayout, WireStorageLayout,
    WireTransposePlan, WireWorkgroupCount, WireWorkgroupSize,
};
use std::collections::BTreeMap;

/// The typed diagnostic for a rejected cross-boundary value. The versioned
/// call-ABI gate (radix-mir `boundary_abi`) fails at compile time
/// with one typed class — wrong type, shape, lifetime, mutation of a
/// read-only resource, or observation of unlaunched work — carried on the
/// diagnostic so a fixture can assert the rejection without a launch.
fn boundary_abi_diag(class: &'static str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::DeviceBoundaryAbiViolation,
        format!("boundary call ABI: {}", message.into()),
    )
    .with_arg("class", class)
}

// Payload construction remains usable without the in-process execution feature. Keep runtime
// modules behind the same gate so packaging does not require driver/session initialization.
/// CPU device-form MIR execution and image registration; assembled by `image`.
#[cfg(feature = "device-runtime")]
pub mod cpu_engine;

pub mod amd;
pub mod element;
#[cfg(feature = "device-runtime")]
pub mod handoff_trace;
pub mod image;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_attention;
pub mod kir_gemv;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_grid;
#[cfg(all(test, feature = "mir-clif"))]
#[path = "kir_grid_cpu_test.rs"]
mod kir_grid_cpu_test;
#[cfg(all(test, feature = "mir-metal"))]
#[path = "kir_grid_test.rs"]
mod kir_grid_test;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_lane;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_product;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_target;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_units;
#[cfg(feature = "device-runtime")]
pub mod metal_schedule;
pub mod residency_machine;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod space_opt_dispatch;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod space_opt_reconcile;
pub use kir_gemv::kir_gemv_units;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub use kir_target::KirRowUnits;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub use {
    kir_attention::{attention_wire_records, kir_attention_units},
    kir_grid::{kir_grid_units, kir_grid_units_with_space_opt_budget},
    kir_lane::kir_lane_units,
    kir_product::kir_product_units,
    kir_quantized::kir_quantized_units,
    kir_scan::kir_scan_units,
    kir_target::{
        ModuleSink, kir_crux_entropia_units, kir_gather_units, kir_rope_units, kir_row_units,
        kir_scatter_add_units, lane_resource_elems, nominal_device, resource_elems,
        row_wire_records,
    },
    kir_units::{KirProgram, KirSelection, kir_session_units, refuse_unlaunched_kir_owned},
};
#[cfg(all(test, feature = "run"))]
mod carried_record_resident_test;
#[cfg(all(feature = "device", feature = "device-runtime", feature = "mir-clif"))]
pub mod cpu_kir;
#[cfg(all(feature = "device", feature = "device-runtime", feature = "mir-clif"))]
pub mod cpu_kir_lane;
#[cfg(feature = "device-runtime")]
pub(super) mod grouped_result;
#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-clif",
    feature = "mir-metal"
))]
#[path = "kir_lane_nested_test.rs"]
mod kir_lane_nested_test;
#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "kir-amdgcn",
    feature = "device"
))]
mod kir_ownership_test;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_quantized;
#[cfg(all(feature = "device", feature = "device-runtime"))]
pub mod kir_scan;
#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-metal"
))]
mod kir_split_test;
#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-metal",
    feature = "kir-amdgcn",
    feature = "kir-amdgcn-direct",
    feature = "device"
))]
mod kir_tensor_test;
#[cfg(feature = "mir-clif")]
pub mod native_clif;
pub mod program;
pub mod section;
#[cfg(feature = "device-runtime")]
pub(super) mod space_point_result;
#[cfg(feature = "device-runtime")]
pub use space_point_result::{SpacePointResultError, VirtualPointResult};
#[cfg(feature = "device-runtime")]
pub mod session_dispatch;
#[cfg(feature = "device-runtime")]
pub mod span_plan;
#[cfg(feature = "device-runtime")]
pub mod split_advice;
use radix_kir_lower::kir_build::device_diag;
#[cfg(test)]
use radix_kir_lower::kir_build::training;
pub mod wire;

#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-metal",
    feature = "device"
))]
#[path = "kir_print_test_support.rs"]
mod kir_print_test_support;
// The paired CPU backward-entry regression for the pointwise and resident
// right-transpose folds; OS-free so the CPU pairs run outside the Metal gate.
// The pure device-kernel chain's fused lowering: one synthetic closure unit
// beside the composed kernel it must agree with.
#[cfg(all(test, feature = "run"))]
#[path = "device_chain_fusion_test.rs"]
mod device_chain_fusion_test;
#[cfg(all(
    test,
    feature = "device",
    feature = "device-runtime",
    feature = "mir-metal",
    feature = "device"
))]
mod rename_invariance_test;

#[cfg(feature = "device-runtime")]
pub use image::kir_owned_reflections;
/// Product-side device construction, target refusals, and source enrichment; owned by `program`.
pub use program::{
    TARGET_REQUIREMENTS_ISSUE, attach_dependency_cycle_locations, device_program_with_emissions,
    metal_refused_kernels, width_refusal_location,
};

/// Request a typed host/device partition from the lowered package's MIR and interner.
///
/// `Some` contains the shared `radix_kir_lower::HostPartition` with device kernels, the remaining
/// host functions, and checked boundary-call regions; `None` means that derivation admitted no
/// device kernel, not necessarily that the input has no compute-stage bodies. Unlike the
/// metadata-aware program builder, this wrapper calls `derive_host_partition`, which supplies
/// empty function metadata. It does not forward `lowered.device_function_metadata`, companions,
/// or training facts; the shared constructor's missing-metadata rule therefore admits no entry
/// through this path. No target probing, code emission, or execution occurs.
///
/// # Errors
/// Maps boundary-ABI rejection to `E_DEVICE_BOUNDARY_ABI` with a named `class`; other derivation
/// failures become `E_DEVICE_DESCRIPTOR`. No diagnostics are printed.
///
/// # Panics
/// Inherits shared-constructor consistency assertions; the MIR and separately supplied interner
/// must describe the same snapshot.
#[allow(dead_code)] // seam kept for the NGAB1 host-partition tests/consumers
pub fn host_partition_for_lowered<'b, 'a: 'b>(
    lowered: impl Into<radix_mir::device::MirDeviceUnitView<'b, 'a>>,
) -> Result<Option<radix_kir_lower::HostPartition>, Vec<Diagnostic>> {
    let lowered = lowered.into();
    use radix_kir_lower::host_partition::HostPartitionError;
    match radix_kir_lower::host_partition::derive_host_partition(
        lowered.validated,
        lowered.interner,
    ) {
        Ok(partition) if partition.has_device() => Ok(Some(partition)),
        Ok(_) => Ok(None),
        Err(HostPartitionError::Boundary(error)) => Err(vec![boundary_abi_diag(
            error.class().spelling(),
            error.to_string(),
        )]),
        Err(error) => Err(vec![device_diag("host partition", error.to_string())]),
    }
}
/// CPU engine registration API; see `cpu_engine`.
#[cfg(feature = "device-runtime")]
pub use cpu_engine::CpuLaneEngine;
/// Image construction for focused tests; see `image`.
#[cfg(feature = "test-device")]
pub use image::device_image_for_lowered;
#[cfg(feature = "test-device")]
pub use image::fold_override;
/// Image artifacts, timings, and reflected-fault installation; owned by `image`.
#[cfg(feature = "device-runtime")]
pub use image::{
    DeviceImageBackend, DeviceImageTiming, GenusArg, ResourceSource, device_image_for_lowered_in,
    empty_reduction::EmptyReduction, install_fault_sites,
};
/// FMIR device-section assembly and its result carrier; owned by `section`.
pub use section::{DeviceSectionBuild, device_section_for_program};
/// Runtime counters returned by `session_dispatch`.
#[cfg(feature = "device-runtime")]
pub use session_dispatch::{DeviceRefusalClass, DispatcherReceipt};
/// Session-backed runner dispatch; owned by `session_dispatch`.
#[cfg(feature = "device-runtime")]
pub use session_dispatch::{ExtentArg, FaultSite, FunctionReturnShape, SessionKernelDispatcher};
/// Placement role classification used by `span_plan`.
#[cfg(feature = "device-runtime")]
pub use span_plan::{PlacementLimits, SlabRole};
/// Placement plans, audits, and advice rendering; owned by `split_advice`.
#[cfg(feature = "device-runtime")]
pub use split_advice::{
    AdviceDevice, advice_diagnostic, audit_diagnostic, lane_advisories, placement_plan,
    placement_table, span_audit, split_advice,
};
/// Training recognition for in-crate tests; owned by `training`.
#[cfg(test)]
#[allow(unused_imports)]
pub use training::{
    GradientLink, StepSource, TrainableParam, TrainingPlanFacts, training_plan_facts,
};
/// Canonical program wire conversion and plan version; owned by `wire`.
pub use wire::{DEVICE_RUN_PLAN_VERSION, wire_program_for_program};

// Imported `⇥` kernels inside `do all` deliver faults at the block.
#[cfg(test)]
#[path = "imported_fault_delivery_test.rs"]
mod imported_fault_delivery_test;

#[cfg(all(test, feature = "run", feature = "device-runtime"))]
mod training_test;
