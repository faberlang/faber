//! Project a constructed device program and its semantic sidecar into the portable FMIR wire.
//!
//! The target-neutral constructor in `radix_kir_lower::device_program` owns program/semantic
//! validation. This module maps kernels, launch geometry, resources, generations, dependencies,
//! results, and companion relations to `radix-mir-fmir` schema records. `section.rs` combines
//! the projection with executor choices, KIR class records, and host input values; those facts
//! do not belong in the canonical program record here.
//!
//! Inputs must describe the same program, retain constructor launch order, and use the
//! constructor's one-value-per-buffer numeric identity convention. Projection checks missing
//! generation/initialization facts and unsupported wire layouts, but is not full admission:
//! shapes and graph consistency remain producer/decoder obligations. The current element-type
//! spelling is always `f32`; no type arena is consulted here. Kernel references use declaration-
//! vector indices, while producer selection uses launch-vector order; neither numeric launch IDs
//! nor function IDs are substitutes for those positions.
//!
//! Success returns owned wire data, not serialized bytes or a validation token. Production
//! helpers do no filesystem, process, or device I/O and return descriptor diagnostics on local
//! failures. Boundary tests exercise postcard codecs and separate KV-cache section admission;
//! byte decoding alone does not admit those sections.

use super::{
    BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, CollectionKernelPlan,
    DeviceProgram, DeviceProgramLifetime, DeviceResource, DeviceSemantics, InitializationPolicy,
    LaunchId, LosslessMirCompanionEntry, MirCompanionDerivativeKind, MirKernelResourceAccess,
    MirTensorStorageLayout, MirType, SemanticValueOrigin, WireBarrierPhase, WireBarrierPoint,
    WireBinding, WireBufferIdentity, WireBufferLifetime, WireBufferRole, WireBufferVersion,
    WireCollectionKernelPlan, WireCompanionDerivativeKind, WireCompanionRelation,
    WireCompanionSelectedInput, WireCompanionSelectedOutput, WireDependencyEdge, WireDeviceProgram,
    WireDeviceResource, WireDispatchSize, WireInitializationPolicy, WireKernelLaunchPlan,
    WireKernelUnit, WireLaunchUnit, WireMatMulPlan, WireMatMulSharedMemory, WireObservationCadence,
    WireObservationFact, WireOobPaddingPolicy, WireProgramLifetime, WireReduceOp,
    WireReductionPlan, WireResourceAccess, WireResultBuffer, WireSemanticValue,
    WireSemanticValueOrigin, WireSharedMemoryLayout, WireStorageLayout, WireTransposePlan,
    WireWorkgroupCount, WireWorkgroupSize,
};
use super::{Diagnostic, device_diag};
use radix_kir_lower::kernel_plan::{PlanDim, PlanEpsilon};
use radix_mir::MirScalarLayout;
use radix_mir::abi::{MirBroadcastDeclaration, MirRankExtensionBroadcast, PackedStorageLayout};
use radix_mir_fmir::schema::{
    WireAxisReductionPlan, WireBatchedAttentionKind, WireBatchedAttentionPlan,
    WireBroadcastDeclaration, WireBroadcastFact, WireCausalMaskedSoftmaxPlan, WireEpsilon,
    WireGatherPlan, WireGridReducePlan, WireGroupedMatMulPlan, WireLaneGridPlan,
    WireLayerNormalizationPlan, WireMatMulLayout, WirePackedStorageLayout, WirePermutePlan,
    WireQuantizedMatMulPlan, WireReducedProjection, WireRmsNormalizationPlan, WireRopePlan,
    WireRowSoftmaxPlan, WireScanPlan, WireSsmConv1dPlan, WireSsmScanPlan,
};
// Doc-link surface: the carried generation type appears only in an
// intra-doc link here; the import keeps the link resolvable from this module.
#[allow(unused_imports)]
use super::ValueGeneration;

// ---------------------------------------------------------------------------
// Canonical device-program projection
// ---------------------------------------------------------------------------

/// Device-program representation version emitted by package section assembly.
///
/// Must exactly match `radix_mir_fmir::schema::WIRE_DEVICE_PROGRAM_VERSION`; the const
/// assertion below enforces this in every build of the module, not only tests. The decoder
/// rejects other versions rather than treating older records as this representation.
/// Representation changes must update both sides: canonical program bytes participate in
/// artifact identity, including shapes, generations, initialization, observation cadence, and
/// lifetime. Version history: 17 → 18 makes `RepeatingStep` count-free, leaving repetition
/// count in internal training facts rather than portable wire identity. Version 18 → 19
/// accompanies the thread-region mode metadata carrier. Version 19 → 20 narrows
/// KIR parameter bindings in class records.
pub const DEVICE_RUN_PLAN_VERSION: u32 = 26;

// A one-sided version change is a representation mismatch, not backward compatibility.
// Keeping the assertion outside cfg(test) makes that mismatch a compile-time failure.
const _: () = assert!(
    DEVICE_RUN_PLAN_VERSION == radix_mir_fmir::schema::WIRE_DEVICE_PROGRAM_VERSION,
    "the faber constructor ratchet and the radix wire ratchet must bump together"
);

/// Project a constructor-produced program and matching semantic facts without broadcast overrides.
///
/// Delegates to `wire_program_for_program_with_broadcast_facts` with an empty slice, so plans
/// use their ordinary wire variants. Retains declared ordering and carried identities; it does
/// not derive broadcast facts from shapes or inspect backend source. Host input values and
/// artifact symbol mappings are deliberately absent from the result. The returned record also
/// omits the version envelope; `section.rs` attaches `DEVICE_RUN_PLAN_VERSION` when assembling it.
///
/// The caller must uphold the constructor identity/ordering invariants in the module header.
///
/// # Errors
/// Returns `E_DEVICE_DESCRIPTOR` diagnostics for unsupported plan layouts, missing semantic
/// bindings, launches or initialization facts, and missing, zero, or ambiguous write generations.
/// Success is projection, not complete wire admission.
pub fn wire_program_for_program(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
) -> Result<WireDeviceProgram, Vec<Diagnostic>> {
    wire_program_for_program_with_broadcast_facts(program, semantics, &[])
}

/// Project the same constructor facts with optional per-kernel rank-extension broadcast records.
///
/// `broadcast_facts` is indexed by kernel declaration order, not launch ID or function ID.
/// A missing slice entry or `None` means no override; surplus entries are ignored. An elementwise
/// plan with a fact becomes `RankExtensionAdd`; other plan kinds ignore the supplied fact.
/// Shapes are copied, not validated or inferred by this function.
///
/// Requires the same program/semantics identity and launch-order invariants as the ordinary
/// projection. Kernel, launch, result, value, root, dependency, and relation vectors retain
/// their input order. Launch kernel indices outside `u32` become `u32::MAX`, rather than
/// producing an error here.
///
/// # Errors
/// Returns `E_DEVICE_DESCRIPTOR` diagnostics for unsupported plan layouts or missing/ambiguous
/// carried resource facts. No partially projected program is returned. Full version, shape,
/// and graph admission belongs to the producer and portable decoder.
pub fn wire_program_for_program_with_broadcast_facts(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    broadcast_facts: &[Option<&MirRankExtensionBroadcast>],
) -> Result<WireDeviceProgram, Vec<Diagnostic>> {
    // This optional standalone descriptor has one binding and generation per kernel
    // declaration, and no host CFG to drive another iteration. Do not serialize the
    // first call's bindings as if they applied to every occurrence.
    if !program.loop_launches.is_empty() {
        return Err(vec![device_diag(
            "launches",
            "standalone device programs do not represent host-loop call-site bindings",
        )]);
    }
    // Keeping plan conversion separate gives layout failures priority over missing resource facts.
    // Generation and initialization lookup starts only after every plan has a wire representation.
    let plans = program
        .kernels
        .iter()
        .enumerate()
        .map(|(kernel_index, kernel)| {
            wire_plan(
                &kernel.plan,
                broadcast_facts.get(kernel_index).copied().flatten(),
            )
            .map_err(|diagnostic| vec![diagnostic])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let kernels = wire_kernel_units(program, semantics, plans)?;
    Ok(WireDeviceProgram {
        kernels,
        launches: program
            .launches
            .iter()
            .map(|launch| WireLaunchUnit {
                id: launch.id.0,
                kernel_index: u32::try_from(launch.kernel_index).unwrap_or(u32::MAX),
            })
            .collect(),
        lifetime: match program.lifetime {
            DeviceProgramLifetime::SingleRun => WireProgramLifetime::SingleRun,
            DeviceProgramLifetime::RepeatingStep => WireProgramLifetime::RepeatingStep,
        },
        results: program
            .results
            .iter()
            .map(|result| WireResultBuffer {
                buffer: wire_buffer_identity(&result.buffer),
                version: wire_buffer_version(&result.version),
                role: wire_role(result.role),
                produced_by: result.produced_by.0,
                // A result observes its producing launch. Cadence is an independent declared
                // fact: neither buffer shape nor allocation lifetime determines readback timing.
                observation: WireObservationFact {
                    at_launch: result.produced_by.0,
                    cadence: match result.cadence {
                        radix_kir_lower::device_program::ObservationCadence::PerStep => {
                            WireObservationCadence::PerStep
                        }
                        radix_kir_lower::device_program::ObservationCadence::EndOfRun => {
                            WireObservationCadence::EndOfRun
                        }
                    },
                },
            })
            .collect(),
        // Preserve semantic identities and their origins instead of using artifact symbols
        // as a substitute for program meaning.
        semantic_values: semantics
            .values
            .iter()
            .map(|value| WireSemanticValue {
                id: value.id.0,
                name: value.name.clone(),
                origin: wire_origin(&value.origin),
            })
            .collect(),
        // Roots and edges are constructor facts. Copy them rather than rediscovering a graph
        // from kernel declarations, which need not be in dependency order.
        roots: semantics.roots.iter().map(|root| root.0).collect(),
        dependencies: semantics
            .dependencies
            .iter()
            .map(|edge| WireDependencyEdge {
                producer: edge.producer.0,
                consumer: edge.consumer.0,
                buffer: edge.buffer.0,
                version: edge.version,
            })
            .collect(),
        relations: semantics.relations.iter().map(wire_relation).collect(),
    })
}

/// Pair each kernel with its projected plan and attach resource generations and initialization.
///
/// The caller supplies exactly one plan per kernel; `zip` would otherwise silently truncate.
/// Resource order and launch geometry are preserved. Local fact lookup failures abort the whole
/// result, while geometry and consistency checks remain the constructor/decoder's responsibility.
fn wire_kernel_units(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    plans: Vec<WireCollectionKernelPlan>,
) -> Result<Vec<WireKernelUnit>, Vec<Diagnostic>> {
    program
        .kernels
        .iter()
        .zip(plans)
        .enumerate()
        .map(|(kernel_index, (kernel, plan))| {
            let resources = kernel
                .resources
                .iter()
                .map(|resource| {
                    Ok(WireDeviceResource {
                        buffer: wire_buffer_identity(&resource.buffer),
                        version: wire_buffer_version(&resource.version),
                        binding: WireBinding {
                            group: resource.binding.group,
                            binding: resource.binding.binding,
                        },
                        access: wire_access(resource.access),
                        // Writes carry their producer generation. Reads carry
                        // the latest prior generation, or generation 0 when
                        // they consume the separately initialized first value.
                        generation: wire_slot_generation(
                            program,
                            semantics,
                            kernel_index,
                            resource,
                        )?,
                        initialization: wire_initialization_policy(semantics, resource.buffer.id)?,
                    })
                })
                .collect::<Result<Vec<_>, Diagnostic>>()
                .map_err(|diagnostic| vec![diagnostic])?;
            Ok(WireKernelUnit {
                function: kernel.function.0,
                entry: kernel.entry.clone(),
                plan,
                resources,
                launch: WireKernelLaunchPlan {
                    workgroup: WireWorkgroupSize {
                        x: kernel.launch.workgroup.x,
                        y: kernel.launch.workgroup.y,
                        z: kernel.launch.workgroup.z,
                    },
                    dispatch_size: WireDispatchSize {
                        x: kernel.launch.dispatch_size.x,
                        y: kernel.launch.dispatch_size.y,
                        z: kernel.launch.dispatch_size.z,
                    },
                    workgroup_count: WireWorkgroupCount {
                        x: kernel.launch.workgroup_count.x,
                        y: kernel.launch.workgroup_count.y,
                        z: kernel.launch.workgroup_count.z,
                    },
                },
            })
        })
        .collect()
}

/// Select a resource slot's generation from the carried [`ValueGeneration`] rows.
///
/// Resolves the buffer's semantic binding and the first launch naming this kernel index; the
/// constructor path must therefore not reuse one kernel unit for incompatible launch generations.
/// A write/read-write slot needs exactly one nonzero generation produced by that launch. A read
/// takes the latest producer preceding it in `program.launches` (generation breaks position ties),
/// or reserved generation zero if no earlier producer exists. Content version is a separate axis.
/// For read-write access the slot carries the outgoing producer generation, not a second incoming
/// read generation; initialization policy remains a separate resource fact.
///
/// Missing bindings/launches and missing, zero, or ambiguous write generations return descriptor
/// diagnostics. This lookup does not verify dependency edges or initialization validity.
fn wire_slot_generation(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    kernel_index: usize,
    resource: &DeviceResource,
) -> Result<u32, Diagnostic> {
    let value = semantics
        .bindings
        .iter()
        .find(|binding| binding.buffer == resource.buffer.id)
        .map(|binding| binding.value)
        .ok_or_else(|| {
            device_diag(
                "generation",
                format!(
                    "buffer {} has no carried semantic-value binding",
                    resource.buffer.id.0
                ),
            )
        })?;
    let Some(launch) = program
        .launches
        .iter()
        .find(|launch| launch.kernel_index == kernel_index)
    else {
        return Err(device_diag(
            "generation",
            format!("kernel {kernel_index} has no carried launch"),
        ));
    };
    match resource.access {
        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
            let matching = semantics
                .generations
                .iter()
                .filter(|generation| {
                    generation.value == value && generation.produced_by == launch.id
                })
                .collect::<Vec<_>>();
            match matching.as_slice() {
                [generation] if generation.generation > 0 => Ok(generation.generation),
                [] => Err(device_diag(
                    "generation",
                    format!(
                        "write to buffer {} at launch {} has no carried producer generation",
                        resource.buffer.id.0, launch.id.0
                    ),
                )),
                [_] => Err(device_diag(
                    "generation",
                    format!(
                        "write to buffer {} at launch {} carries reserved generation 0",
                        resource.buffer.id.0, launch.id.0
                    ),
                )),
                _ => Err(device_diag(
                    "generation",
                    format!(
                        "write to buffer {} at launch {} has ambiguous producer generations",
                        resource.buffer.id.0, launch.id.0
                    ),
                )),
            }
        }
        MirKernelResourceAccess::Read => {
            let position = launch_position(program, launch.id);
            Ok(semantics
                .generations
                .iter()
                .filter(|generation| {
                    generation.value == value
                        && launch_position(program, generation.produced_by) < position
                })
                .max_by_key(|generation| {
                    (
                        launch_position(program, generation.produced_by),
                        generation.generation,
                    )
                })
                .map_or(0, |generation| generation.generation))
        }
    }
}

/// Position in the declared execution sequence, or `usize::MAX` if no launch has that ID.
/// The sentinel keeps unknown producers after all real launches during read-generation lookup;
/// it is not an admission check for malformed semantic input.
fn launch_position(program: &DeviceProgram, launch: LaunchId) -> usize {
    program
        .launches
        .iter()
        .position(|candidate| candidate.id == launch)
        .unwrap_or(usize::MAX)
}

/// Preserve the origin discriminator and function/local identity without consulting MIR bodies.
/// Synthetic labels are cloned; host inputs carry no source-location identity.
fn wire_origin(origin: &SemanticValueOrigin) -> WireSemanticValueOrigin {
    match origin {
        SemanticValueOrigin::MirLocal { function, local } => WireSemanticValueOrigin::MirLocal {
            function: function.0,
            local: *local,
        },
        SemanticValueOrigin::HostInput => WireSemanticValueOrigin::HostInput,
        SemanticValueOrigin::Synthetic { label } => WireSemanticValueOrigin::Synthetic {
            label: label.clone(),
        },
    }
}

/// Preserve a primal/companion relation, including selected input/output order and typed IDs.
/// These numeric identities are copied, not resolved against a type arena in this module.
fn wire_relation(entry: &LosslessMirCompanionEntry) -> WireCompanionRelation {
    WireCompanionRelation {
        primal: entry.primal.0,
        companion: entry.companion.0,
        derivative: match entry.derivative {
            MirCompanionDerivativeKind::ReverseModeVjp => {
                WireCompanionDerivativeKind::ReverseModeVjp
            }
        },
        device_resident: entry.device_resident,
        selected_inputs: entry
            .selected_inputs
            .iter()
            .map(|selected| WireCompanionSelectedInput {
                param: selected.param.0,
                position: selected.position,
                ty: selected.ty.0,
                gradient_slot: selected.gradient_slot,
            })
            .collect(),
        selected_outputs: entry
            .selected_outputs
            .iter()
            .map(|selected| WireCompanionSelectedOutput {
                position: selected.position,
                ty: selected.ty.0,
                upstream_gradient_ty: selected.upstream_gradient_ty.0,
            })
            .collect(),
    }
}

/// Copy the first carried initialization policy for a buffer, or return a descriptor error.
///
/// Policy describes how the first defined storage state is obtained: zero-fill, host upload,
/// or kernel initialization. This projection deliberately does not derive it from role, access,
/// or lifetime; the constructor's semantic sidecar already made that decision.
fn wire_initialization_policy(
    semantics: &DeviceSemantics,
    buffer: BufferId,
) -> Result<WireInitializationPolicy, Diagnostic> {
    semantics
        .initializations
        .iter()
        .find(|fact| fact.buffer == buffer)
        .map(|fact| match fact.policy {
            InitializationPolicy::ZeroFill => WireInitializationPolicy::ZeroFill,
            InitializationPolicy::HostProvided => WireInitializationPolicy::HostProvided,
            InitializationPolicy::KernelInitialized => WireInitializationPolicy::KernelInitialized,
        })
        .ok_or_else(|| {
            device_diag(
                "initialization",
                format!("buffer {} has no carried initialization fact", buffer.0),
            )
        })
}

/// Copy allocation identity, storage, role, and lifetime into each wire buffer reference.
///
/// The semantic-value ID is the buffer ID's numeric value. This relies on the constructor's
/// one-value-per-buffer convention, not merely on generic `DeviceSemantics` validity.
fn wire_buffer_identity(identity: &BufferIdentity) -> WireBufferIdentity {
    WireBufferIdentity {
        id: identity.id.0,
        name: identity.name.clone(),
        role: wire_role(identity.role),
        storage: match identity.storage {
            MirTensorStorageLayout::DeviceHandle => WireStorageLayout::DeviceHandle,
            MirTensorStorageLayout::HostOwned => WireStorageLayout::HostOwned,
            // Sparse storage must remain distinguishable from ordinary host/device allocation.
            MirTensorStorageLayout::Sparse => WireStorageLayout::Sparse,
        },
        lifetime: match identity.lifetime {
            BufferLifetime::PerProgram => WireBufferLifetime::PerProgram,
            BufferLifetime::PerStep => WireBufferLifetime::PerStep,
            BufferLifetime::ObservationPoint => WireBufferLifetime::ObservationPoint,
        },
        semantic_value: identity.id.0,
    }
}

/// Copy a content version with its literal shape and optional reduced-resource projection.
///
/// `shape == None` means no concrete shape vector was carried, not a scalar or empty tensor.
/// `reduced_projection == None` means no reduced mapping was carried; neither is guessed from
/// element count. Shape-product consistency is not checked here, and the element type is
/// currently spelled `f32` regardless of the carried `MirType` (see `data_type_spelling`).
/// Callers must supply buffers compatible with that spelling; this helper does not enforce it.
fn wire_buffer_version(version: &BufferVersion) -> WireBufferVersion {
    WireBufferVersion {
        version: version.version,
        element_ty: data_type_spelling(version.element_ty),
        element_count: version.element_count,
        // Equal flattened counts do not imply equal ranks or dimensions.
        shape: version.shape.clone(),
        // Keep-dims consumers need the producer's mapping, not a count-based reconstruction.
        reduced_projection: version
            .reduced_projection
            .map(|projection| WireReducedProjection {
                axis_extent: projection.axis_extent,
                inner_stride: projection.inner_stride,
            }),
    }
}

/// Preserve the declared input/output role independently of access and initialization.
fn wire_role(role: BufferRole) -> WireBufferRole {
    match role {
        BufferRole::Input => WireBufferRole::Input,
        BufferRole::Output => WireBufferRole::Output,
        BufferRole::InOut => WireBufferRole::InOut,
    }
}

/// Preserve read, write, and read-write access without collapsing in-place mutation.
fn wire_access(access: MirKernelResourceAccess) -> WireResourceAccess {
    match access {
        MirKernelResourceAccess::Read => WireResourceAccess::Read,
        MirKernelResourceAccess::Write => WireResourceAccess::Write,
        MirKernelResourceAccess::ReadWrite => WireResourceAccess::ReadWrite,
    }
}

/// Convert a collection-kernel plan to the portable representation supported by this wire.
///
/// For elementwise plans only, `Some(broadcast)` supplies a rank-extension-add record; `None`
/// leaves ordinary elementwise behavior. Non-elementwise plans ignore `broadcast`. Carried
/// shapes and plan dimensions are not validated here. Runtime gather dimensions use zero in the
/// wire's numeric fields. Distributed sums are represented by their portable tree-reduction
/// fallback; native term-body facts are not retained in that variant. Synchronization schedules,
/// scratch layouts, and bit-encoded numeric parameters are carried verbatim, not regenerated.
/// Empty vectors remain empty; this layer does not repair missing plan facts.
///
/// # Errors
/// Returns an `E_DEVICE_DESCRIPTOR` diagnostic for dense matmul layouts other than f32/bf16,
/// packed layouts F16/MXFP4, cross-entropy, or a shared-input GEMV. No fallback layout or plan
/// is substituted for an unsupported one.
pub fn wire_plan(
    plan: &CollectionKernelPlan,
    broadcast: Option<&MirRankExtensionBroadcast>,
) -> Result<WireCollectionKernelPlan, Diagnostic> {
    Ok(match plan {
        CollectionKernelPlan::Elementwise => match broadcast {
            Some(fact) => WireCollectionKernelPlan::RankExtensionAdd(wire_broadcast_fact(fact)),
            None => WireCollectionKernelPlan::Elementwise,
        },
        CollectionKernelPlan::Permute(plan) => WireCollectionKernelPlan::Permute(WirePermutePlan {
            dims: plan.dims.clone(),
            map: plan.map.clone(),
            elements: plan.elements,
            workgroup: plan.workgroup,
        }),
        CollectionKernelPlan::CruxEntropia(_) | CollectionKernelPlan::IntegerCrossEntropy(_) => {
            return Err(super::device_diag(
                "wire",
                "cross-entropy has no portable wire plan",
            ));
        }
        CollectionKernelPlan::LogSumExp(_) => {
            return Err(super::device_diag(
                "wire",
                "logsumexp is an in-process target plan",
            ));
        }
        CollectionKernelPlan::Topk(_) => {
            return Err(super::device_diag(
                "wire",
                "tensor topk is an in-process target plan",
            ));
        }
        // The scatter-add facts round-trip on the wire, but this producer
        // cannot spell the u32 ID carrier: `data_type_spelling` stamps every
        // buffer version's element type as `f32`, and admission rejects an
        // IDs binding that does not declare `u32`. Refuse here rather than
        // emit a payload admission will refuse.
        CollectionKernelPlan::Indexed(_) => {
            return Err(super::device_diag(
                "wire",
                "indexed gather and scatter are in-process target plans",
            ));
        }
        CollectionKernelPlan::ScatterAdd(_) => {
            return Err(super::device_diag(
                "wire",
                "scatter-add has no portable wire plan from MIR: the wire cannot declare its u32 ID carrier",
            ));
        }
        CollectionKernelPlan::SharedInputGemv(_) => {
            return Err(super::device_diag(
                "wire",
                "shared-input GEMV is an in-process target plan",
            ));
        }
        CollectionKernelPlan::TiledMatMul(matmul) => {
            if matmul.right_view.is_some() {
                return Err(super::device_diag(
                    "wire",
                    "a strided right operand has no portable wire matmul plan",
                ));
            }
            WireCollectionKernelPlan::TiledMatMul(WireMatMulPlan {
                m: matmul.m,
                k: matmul.k,
                n: matmul.n,
                left_layout: wire_matmul_layout(matmul.left_layout)?,
                right_layout: wire_matmul_layout(matmul.right_layout)?,
                tile: matmul.tile,
                workgroup_x: matmul.workgroup_x,
                workgroup_y: matmul.workgroup_y,
                shared_memory: WireMatMulSharedMemory {
                    shared_a: wire_shared_layout(&matmul.shared_memory.shared_a),
                    shared_b: wire_shared_layout(&matmul.shared_memory.shared_b),
                },
                barriers: wire_barrier_points(&matmul.barriers),
                oob_padding: wire_oob_padding(matmul.oob_padding),
            })
        }
        CollectionKernelPlan::TreeReduction(reduction) => {
            WireCollectionKernelPlan::TreeReduction(wire_reduction_plan(
                reduction.op,
                reduction.length,
                reduction.workgroup_x,
                reduction.partials,
                &reduction.shared_memory,
                &reduction.barriers,
                reduction.oob_padding,
            ))
        }
        // The portable fallback needs only the tree-reduction facts. Native term bodies stay
        // in-process rather than being approximated in a wire record that cannot express them.
        CollectionKernelPlan::DistributedSum(distributed) => {
            WireCollectionKernelPlan::TreeReduction(wire_reduction_plan(
                radix_kir_lower::kernel_plan::ReduceOp::Sum,
                distributed.length,
                distributed.workgroup_x,
                distributed.partials,
                &distributed.shared_memory,
                &distributed.barriers,
                distributed.oob_padding,
            ))
        }
        CollectionKernelPlan::Transpose(transpose) => {
            WireCollectionKernelPlan::Transpose(WireTransposePlan {
                m: transpose.m,
                n: transpose.n,
                workgroup_x: transpose.workgroup_x,
                dispatch_x: transpose.dispatch_x,
            })
        }
        CollectionKernelPlan::AxisReduction(plan) => {
            WireCollectionKernelPlan::AxisReduction(WireAxisReductionPlan {
                op: wire_reduce_op(plan.op),
                axis: plan.axis,
                projection: WireReducedProjection {
                    axis_extent: plan.projection.axis_extent,
                    inner_stride: plan.projection.inner_stride,
                },
            })
        }
        CollectionKernelPlan::RowSoftmax(plan) => {
            WireCollectionKernelPlan::RowSoftmax(WireRowSoftmaxPlan { axis: plan.axis })
        }
        CollectionKernelPlan::LayerNormalization(plan) => {
            WireCollectionKernelPlan::LayerNormalization(WireLayerNormalizationPlan {
                axis: plan.axis,
            })
        }
        // Preserve the numeric wire shape: zero denotes a runtime dimension, not a literal
        // extent inferred from another field. Admission of that encoding is downstream.
        CollectionKernelPlan::Gather(plan) => WireCollectionKernelPlan::Gather(WireGatherPlan {
            outer: plan.outer,
            axis: plan.axis,
            table_rows: match plan.table_rows {
                PlanDim::Literal(value) => value,
                PlanDim::Runtime => 0,
            },
            table_cols: match plan.table_cols {
                PlanDim::Literal(value) => value,
                PlanDim::Runtime => 0,
            },
            id_count: match plan.id_count {
                PlanDim::Literal(value) => value,
                PlanDim::Runtime => 0,
            },
        }),
        CollectionKernelPlan::RmsNormalization(plan) => {
            WireCollectionKernelPlan::RmsNormalization(WireRmsNormalizationPlan {
                axis: plan.axis,
                epsilon: match plan.epsilon {
                    PlanEpsilon::Dynamic => WireEpsilon::Dynamic,
                    PlanEpsilon::F32(bits) => WireEpsilon::F32 { bits },
                    PlanEpsilon::F64(bits) => WireEpsilon::F64 { bits },
                },
                width: plan.width,
            })
        }
        CollectionKernelPlan::Rope(plan) => WireCollectionKernelPlan::Rope(WireRopePlan {
            // A launch-bound extent has no wire value; zero records that the
            // literal is unavailable, exactly as the RMS-normalization width does.
            pos: plan.pos.literal().unwrap_or(0),
            dim: plan.dim.literal().unwrap_or(0),
            width: plan.width.literal().unwrap_or(0),
            per_row: plan.per_row,
            rows: plan.rows.literal().unwrap_or(0),
            rotate_half: plan.rotate_half,
        }),
        CollectionKernelPlan::CausalMaskedSoftmax(plan) => {
            WireCollectionKernelPlan::CausalMaskedSoftmax(WireCausalMaskedSoftmaxPlan {
                rows: plan.rows,
                cols: plan.cols,
            })
        }
        CollectionKernelPlan::QuantizedMatMul(plan) => {
            WireCollectionKernelPlan::QuantizedMatMul(WireQuantizedMatMulPlan {
                m: plan.m,
                k: plan.k,
                n: plan.n,
                layout: wire_packed_layout(plan.layout)?,
                tile: plan.tile,
                workgroup_x: plan.workgroup_x,
                workgroup_y: plan.workgroup_y,
            })
        }
        CollectionKernelPlan::GroupedMatMul(plan) => {
            WireCollectionKernelPlan::GroupedMatMul(WireGroupedMatMulPlan {
                m: plan.m,
                k: plan.k,
                n: plan.n,
                groups: plan.groups,
                layout: wire_packed_layout(plan.layout)?,
                tile: plan.tile,
                workgroup_x: plan.workgroup_x,
                workgroup_y: plan.workgroup_y,
            })
        }
        CollectionKernelPlan::BatchedAttention(plan) => {
            WireCollectionKernelPlan::BatchedAttention(WireBatchedAttentionPlan {
                kind: match plan.kind {
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionQ => {
                        WireBatchedAttentionKind::ProjectionQ
                    }
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionK => {
                        WireBatchedAttentionKind::ProjectionK
                    }
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::ProjectionV => {
                        WireBatchedAttentionKind::ProjectionV
                    }
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::Scores => {
                        WireBatchedAttentionKind::Scores
                    }
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::Softmax => {
                        WireBatchedAttentionKind::Softmax
                    }
                    radix_kir_lower::kernel_plan::BatchedAttentionKind::ContextSequenceMajor => {
                        WireBatchedAttentionKind::ContextSequenceMajor
                    }
                },
                kv_heads: plan.kv_heads,
                q_per_kv: plan.q_per_kv,
                seq: plan.seq,
                head_dim: plan.head_dim,
                hidden: plan.hidden,
                layout: plan.layout.map(wire_packed_layout).transpose()?,
                rotate_half: plan.rotate_half,
                output_strides: plan.output_strides,
                scale_bits: plan.scale_bits,
                decode_outputs_per_workgroup: plan.decode_outputs_per_workgroup,
            })
        }
        CollectionKernelPlan::SsmConv1d(plan) => {
            WireCollectionKernelPlan::SsmConv1d(WireSsmConv1dPlan {
                length: plan.length,
                channels: plan.channels,
                kernel_width: plan.kernel_width,
                layout: wire_packed_layout(plan.layout)?,
            })
        }
        CollectionKernelPlan::SsmScan(plan) => WireCollectionKernelPlan::SsmScan(WireSsmScanPlan {
            length: plan.length,
            state_dim: plan.state_dim,
            layout: wire_packed_layout(plan.layout)?,
        }),
        CollectionKernelPlan::SingleLane => WireCollectionKernelPlan::SingleLane,
        CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup,
            group_outer_axes,
            head_axes,
        } => WireCollectionKernelPlan::LaneGrid(WireLaneGridPlan {
            source_resource: source_resource.ok_or_else(|| {
                super::device_diag("wire", "source-free lane grid has no portable wire plan")
            })? as u64,
            rank: *rank,
            nested_workgroup: *nested_workgroup,
            group_outer_axes: *group_outer_axes,
            head_axes: head_axes
                .iter()
                .map(|axis| match *axis {
                    radix_kir_lower::kernel_plan::LaneGridAxis::Literal(n) => {
                        radix_mir_fmir::schema::WireLaneGridAxis::Literal(n)
                    }
                    radix_kir_lower::kernel_plan::LaneGridAxis::Tensor {
                        resource,
                        axis,
                        inclusive,
                    } => radix_mir_fmir::schema::WireLaneGridAxis::Tensor {
                        resource: resource as u64,
                        axis,
                        inclusive,
                    },
                })
                .collect(),
        }),
        CollectionKernelPlan::Scan {
            source_resource,
            rank,
            workgroup,
            blocks_cap,
            group_count,
            partial_layout,
            element_bytes,
            reverse,
        } => WireCollectionKernelPlan::Scan(WireScanPlan {
            source_resource: *source_resource as u64,
            rank: *rank,
            workgroup: *workgroup,
            blocks_cap: *blocks_cap,
            group_count: *group_count,
            partial_value_bytes: partial_layout.value_bytes,
            partial_coordinates: partial_layout.coordinates,
            partial_seen: partial_layout.seen,
            element_bytes: *element_bytes,
            reverse: *reverse,
        }),
        CollectionKernelPlan::GridReduce {
            source_resource,
            virtual_extents,
            result_presence,
            rank,
            group_shape,
            workgroup,
            partials_cap,
            partial_layout,
        } => {
            if source_resource.is_some() == virtual_extents.is_some()
                || (result_presence.is_some() && virtual_extents.is_none())
                || result_presence.as_ref().is_some_and(String::is_empty)
                || virtual_extents.as_ref().is_some_and(|extents| {
                    extents.len() != usize::from(*rank)
                        || extents
                            .iter()
                            .try_fold(1_u64, |n, extent| n.checked_mul(*extent))
                            .is_none()
                })
            {
                return Err(super::device_diag("wire", "invalid grid reduction domain"));
            }
            WireCollectionKernelPlan::GridReduce(WireGridReducePlan {
                source_resource: source_resource.map(|slot| slot as u64),
                virtual_extents: virtual_extents.clone(),
                result_presence: result_presence.clone(),
                rank: *rank,
                group_shape: group_shape.clone(),
                workgroup: *workgroup,
                partials_cap: *partials_cap,
                partial_value_bytes: partial_layout.value_bytes,
                partial_coordinates: partial_layout.coordinates,
                partial_seen: partial_layout.seen,
            })
        }
    })
}

/// Encode an admitted dense matmul layout; reject every layout except f32 and bf16.
/// The descriptor diagnostic names the rejected layout rather than choosing a lossy fallback.
fn wire_matmul_layout(layout: MirScalarLayout) -> Result<WireMatMulLayout, Diagnostic> {
    match layout {
        MirScalarLayout::F32 => Ok(WireMatMulLayout::F32),
        MirScalarLayout::Bf16 => Ok(WireMatMulLayout::Bf16),
        other => Err(device_diag(
            "wire",
            format!(
                "dense matmul layout {} is not on the accepted device wire",
                other.spelling()
            ),
        )),
    }
}

/// Encode the supported packed layouts, rejecting F16/MXFP4 with a descriptor diagnostic.
/// Layout names describe storage encoding, not the logical tensor element type.
fn wire_packed_layout(layout: PackedStorageLayout) -> Result<WirePackedStorageLayout, Diagnostic> {
    match layout {
        PackedStorageLayout::F32 => Ok(WirePackedStorageLayout::F32),
        PackedStorageLayout::Bf16 => Ok(WirePackedStorageLayout::Bf16),
        PackedStorageLayout::Q8_0 => Ok(WirePackedStorageLayout::Q8_0),
        PackedStorageLayout::Q4_K => Ok(WirePackedStorageLayout::Q4_K),
        PackedStorageLayout::Q5_K => Ok(WirePackedStorageLayout::Q5_K),
        PackedStorageLayout::Q6_K => Ok(WirePackedStorageLayout::Q6_K),
        PackedStorageLayout::Q5_0 => Ok(WirePackedStorageLayout::Q5_0),
        PackedStorageLayout::F16 | PackedStorageLayout::MXFP4 => Err(device_diag(
            "wire",
            "F16/MXFP4 packed layout is not on the accepted device wire",
        )),
    }
}

/// Preserve the reduction operator shared by tree and axis plan records.
/// This conversion does not check whether a particular plan admits that operator.
fn wire_reduce_op(op: radix_kir_lower::kernel_plan::ReduceOp) -> WireReduceOp {
    match op {
        radix_kir_lower::kernel_plan::ReduceOp::Sum => WireReduceOp::Sum,
        radix_kir_lower::kernel_plan::ReduceOp::Mean => WireReduceOp::Mean,
        radix_kir_lower::kernel_plan::ReduceOp::Max => WireReduceOp::Max,
        radix_kir_lower::kernel_plan::ReduceOp::Min => WireReduceOp::Min,
    }
}

/// Clone carried operand/result shapes and preserve the declared broadcast kind.
/// This is a projection of an ABI fact, not shape inference or broadcast compatibility checking.
fn wire_broadcast_fact(fact: &MirRankExtensionBroadcast) -> WireBroadcastFact {
    WireBroadcastFact {
        lhs_shape: fact.lhs_shape.clone(),
        rhs_shape: fact.rhs_shape.clone(),
        result_shape: fact.result_shape.clone(),
        declaration: match fact.declaration {
            MirBroadcastDeclaration::RankExtension => WireBroadcastDeclaration::RankExtension,
        },
    }
}

/// Preserve the synchronization phase discriminator without rescheduling barriers.
fn wire_barrier_phase(phase: radix_kir_lower::kernel_plan::BarrierPhase) -> WireBarrierPhase {
    match phase {
        radix_kir_lower::kernel_plan::BarrierPhase::SharedMemoryLoad => {
            WireBarrierPhase::SharedMemoryLoad
        }
        radix_kir_lower::kernel_plan::BarrierPhase::ReductionStep => {
            WireBarrierPhase::ReductionStep
        }
        radix_kir_lower::kernel_plan::BarrierPhase::InnerProductStep => {
            WireBarrierPhase::InnerProductStep
        }
    }
}

/// Preserve barrier order exactly; an empty schedule remains empty.
/// No barriers are synthesized from the plan or shared-memory size.
fn wire_barrier_points(
    barriers: &[radix_kir_lower::kernel_plan::BarrierPoint],
) -> Vec<WireBarrierPoint> {
    barriers
        .iter()
        .map(|barrier| WireBarrierPoint {
            after: wire_barrier_phase(barrier.after),
        })
        .collect()
}

/// Build the common portable tree-reduction record for ordinary and distributed sums.
/// Both paths retain the same scratch layout, barrier order, and out-of-bounds padding policy;
/// this conversion neither recomputes launch geometry nor validates reduction dimensions.
fn wire_reduction_plan(
    op: radix_kir_lower::kernel_plan::ReduceOp,
    length: u64,
    workgroup_x: u32,
    partials: u64,
    shared_memory: &radix_kir_lower::kernel_plan::SharedMemoryLayout,
    barriers: &[radix_kir_lower::kernel_plan::BarrierPoint],
    oob_padding: radix_kir_lower::kernel_plan::OobPaddingPolicy,
) -> WireReductionPlan {
    WireReductionPlan {
        op: wire_reduce_op(op),
        length,
        workgroup_x,
        partials,
        shared_memory: wire_shared_layout(shared_memory),
        barriers: wire_barrier_points(barriers),
        oob_padding: wire_oob_padding(oob_padding),
    }
}

/// Copy scratch-buffer layout, using `u32::MAX` when byte width cannot fit the wire field.
/// The sentinel is a representation fallback, not proof of a valid physical layout.
fn wire_shared_layout(
    layout: &radix_kir_lower::kernel_plan::SharedMemoryLayout,
) -> WireSharedMemoryLayout {
    WireSharedMemoryLayout {
        element_byte_width: u32::try_from(layout.element_byte_width).unwrap_or(u32::MAX),
        slot_count: layout.slot_count,
        buffer_name: layout.buffer_name.clone(),
    }
}

/// Preserve zero-fill padding so out-of-domain lanes do not acquire uninitialized values.
fn wire_oob_padding(
    padding: radix_kir_lower::kernel_plan::OobPaddingPolicy,
) -> WireOobPaddingPolicy {
    match padding {
        radix_kir_lower::kernel_plan::OobPaddingPolicy::ZeroFill => WireOobPaddingPolicy::ZeroFill,
    }
}

/// Return the current device-wire element spelling without resolving the supplied semantic type.
///
/// Always returns `f32`. Callers must not treat this as a general `MirType` formatter or infer
/// packed operand storage from it; widening element-type support requires a real type mapping.
fn data_type_spelling(_ty: MirType) -> String {
    "f32".to_owned()
}

#[cfg(test)]
#[path = "wire_kv_cache_v2_test.rs"]
mod kv_cache_v2_tests;

#[cfg(test)]
#[path = "wire_reduce_op_test.rs"]
mod reduce_op_tests;

#[cfg(test)]
#[path = "wire_lane_grid_test.rs"]
mod lane_grid_tests;

#[cfg(test)]
#[path = "wire_generation_test.rs"]
mod generation_tests;
