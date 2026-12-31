//! Portable distributed execution sections and their MIR reconstruction boundary.
//!
//! Owns the optional `FmirDeviceSection.distributed` payload: declared value-to-buffer
//! placement facts, a delivered logical plan, and its independent hash. Partitions reference
//! the companion `WireDeviceProgram` by kernel indices, launch/buffer IDs, and result triples.
//! Partition, transfer, collective, and barrier IDs belong to the logical plan, not physical
//! devices. Machine binding, transport execution, and device-program serialization live
//! elsewhere; the plan's absence means no distributed section was declared.
//!
//! Wire records and conversions do not establish validity. `schema/admit.rs` checks the
//! section's own version before interpreting fields, validates facts against the companion
//! program, validates the reconstructed plan, compares it with a deterministic derivation,
//! and independently rechecks its hash. List order is preserved here, not normalized; derived
//! partitions and placements must have the order required by that byte comparison. The
//! outer image, device-program wire, section, and logical-plan versions are separate checks.
//!
//! Reconstruction is an equivalence substrate, not executable MIR with a recovered type
//! arena. Only the element spelling `f32` is accepted, mapped to synthetic semantic type ID
//! 1 with no layout ID. Omitted recipe extents use placeholders, and some wire-only facts
//! do not enter `DeviceProgram`. Both delivered and expected plans use this same projection.
//! Producers must hash the wire-reconstructed plan, not producer-local type IDs; the digest
//! helper lives in `schema/distributed_identity.rs`. `schema/hash.rs` owns the independent
//! device-program identity, whose normal inputs exclude this section.
//!
//! Unknown reconstructed element spellings and partition kernel indices too wide for the
//! host return `FmirImageError::DistributedSectionInvalid`. Other malformed references are
//! left to admission. Conversions allocate owned records but emit no diagnostics, read no
//! files, launch no processes, and perform no device work.

use serde::{Deserialize, Serialize};

#[cfg(feature = "kir")]
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit,
    ObservationCadence, ResultBuffer,
};
#[cfg(feature = "kir")]
use radix_kir_lower::device_semantics::SemanticValueId;
#[cfg(feature = "kir")]
use radix_kir_lower::distributed::{
    BarrierId, BarrierOperation, CollectiveId, CollectiveKind, CollectiveOperation,
    DeclaredPlacement, DeviceProgramPartition, DistributedExecutionGraph, DistributedExecutionPlan,
    ExecutionCommitBoundary, ExecutionOperation, LaunchOperation, LogicalPlacement, PartitionId,
    PlacementConstraint, PlacementContract, PlacementFact, PlacementObjective, PlanVersion,
    ResultRef, TransferDirection, TransferId, TransferOperation, TransportPath,
};
#[cfg(feature = "kir")]
use radix_kir_lower::kernel_plan::{
    AxisReductionPlan, BarrierPhase, BarrierPoint, BatchedAttentionKind, BatchedAttentionPlan,
    CausalMaskedSoftmaxPlan, CollectionKernelPlan, GatherPlan, GroupedMatMulPlan,
    LayerNormalizationPlan, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, PlanDim, PlanEpsilon,
    QuantizedMatMulPlan, ReduceOp, ReductionPlan, RmsNormalizationPlan, RopePlan, RowOpDims,
    RowSoftmaxBatch, RowSoftmaxMask, RowSoftmaxPlan, ScatterAddPlan, SharedMemoryLayout,
    SsmConv1dPlan, SsmScanPlan, TransposePlan,
};
#[cfg(feature = "kir")]
use radix_mir_abi::abi::{
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize,
};
#[cfg(feature = "kir")]
use radix_mir_abi::abi::{PackedStorageLayout, ReducedProjection};
use radix_mir_core::MirType;
#[cfg(feature = "kir")]
use radix_mir_core::layout::MirTensorStorageLayout;
#[cfg(feature = "kir")]
use radix_mir_core::{MirFunctionId, MirScalarLayout};
#[cfg(feature = "kir")]
use radix_types::TypeId;

use super::wire::WireStorageLayout;
#[cfg(feature = "kir")]
use super::wire::{
    WireBarrierPhase, WireBarrierPoint, WireBatchedAttentionKind, WireBufferIdentity,
    WireBufferLifetime, WireBufferRole, WireBufferVersion, WireCollectionKernelPlan,
    WireDeviceProgram, WireEpsilon, WireKernelUnit, WireMatMulLayout, WireOobPaddingPolicy,
    WirePackedStorageLayout, WireProgramLifetime, WireReduceOp, WireResourceAccess,
    WireResultBuffer, WireSharedMemoryLayout,
};
#[cfg(feature = "kir")]
use crate::error::FmirImageError;

// ---------------------------------------------------------------------------
// The section + its wire mirror of the portable logical plan
// ---------------------------------------------------------------------------

/// Optional distributed payload carried beside the single-device program in an FMIR image.
///
/// `None` on the enclosing device section means no distributed plan was declared. When
/// present, the program and placement facts must accompany the delivered plan: the plan
/// alone cannot establish that it is the deterministic composition of that program. Unknown
/// serialized fields are rejected; construction alone does not run admission or authorize a
/// distributed execution route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FmirDistributedExecutionSection {
    /// Section version, checked against `WIRE_DISTRIBUTED_SECTION_VERSION` before field admission.
    ///
    /// Independent of the outer image, device-program wire, and logical-plan versions.
    pub v: u32,
    /// Delivered portable logical plan; admission inspects its actual reconstructed bytes.
    pub logical_plan: WireDistributedExecutionPlan,
    /// Derivation inputs binding values to buffers, ownership/replication, and byte counts.
    ///
    /// An empty list declares no placement facts; it is not a request to trust delivered owners.
    pub declared_placement: Vec<WirePlacementFact>,
    /// SHA-256 identity of the wire-reconstructed plan, spelled `sha256:<64 lowercase hex digits>`.
    ///
    /// Admission recomputes it only after plan validation and derivation equivalence; this string
    /// never substitutes for either check.
    pub logical_distributed_plan_hash: String,
}

/// Wire mirror of [`radix_kir_lower::distributed::DistributedExecutionPlan`], without machine bindings.
///
/// All IDs are logical. The kernel indices refer to the companion program, never a backend
/// artifact's symbol order. Conversions preserve vector order; section admission compares the
/// reconstructed encoding against a fresh derivation instead of sorting a delivered plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireDistributedExecutionPlan {
    /// Delivered logical placements and declared constraint/objective metadata.
    pub declared_placement: WireDeclaredPlacement,
    /// Derived logical leaf partitions, ascending by partition ID; not physical device bindings.
    pub partitions: Vec<WireDeviceProgramPartition>,
    /// Derived ordered execution graph and declared result-completion boundary.
    pub graph: WireDistributedExecutionGraph,
    /// Logical-plan shape version checked by the reconstructed plan validator, not the section
    /// version.
    pub version: u32,
}

/// Declared value placements and policy metadata included in logical-plan identity.
///
/// Placement records in derived sections are sorted by value ID. Constraints and objectives
/// are copied into both delivered and expected plans, not passed to the deterministic
/// partition/graph derivation. Empty policy lists declare no constraints or objectives;
/// carrying an objective is not evidence that an optimizer has satisfied it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireDeclaredPlacement {
    /// One ownership/replication record per placed value, ascending by value ID in derived
    /// sections.
    pub placements: Vec<WireLogicalPlacement>,
    /// Declared hard constraints in producer order; empty declares none.
    pub constraints: Vec<WirePlacementConstraint>,
    /// Declared preferences in producer order; empty declares none and does not imply optimization.
    pub objectives: Vec<WirePlacementObjective>,
}

/// Ownership or replication declaration for one program semantic value.
///
/// The value ID names the companion wire program's semantic-value namespace. Unlike a
/// `WirePlacementFact`, this record does not bind a buffer or carry a byte count. Section
/// admission rebuilds these records from facts and compares them with the delivered plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLogicalPlacement {
    /// Program semantic-value ID, not a buffer ID or position in the placement list.
    pub value: u32,
    /// Declared owner or explicit replication set for this value.
    pub contract: WirePlacementContract,
}

/// Explicit owner or coherent-replica contract for a semantic value.
///
/// Mirrors [`radix_kir_lower::distributed::PlacementContract`]. The reconstructed plan validator
/// requires referenced partitions to exist and replicated lists to be nonempty, duplicate-free,
/// and contain the primary. No machine affinity or implicit replication is inferred.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WirePlacementContract {
    /// Exactly one declared owner partition.
    Owned {
        /// The single owner partition.
        owner: u32,
    },
    /// Explicit coherent replication contract.
    Replicated {
        /// The primary replica — the broadcast source.
        primary: u32,
        /// Full logical replica set, including `primary`; admission requires nonempty unique IDs.
        replicas: Vec<u32>,
    },
}

/// Hard placement metadata carried in plan identity, not an input to partition derivation.
///
/// Mirrors [`radix_kir_lower::distributed::PlacementConstraint`]. Referenced partitions must resolve;
/// this wire enum does not allocate memory or select a device to satisfy a budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WirePlacementConstraint {
    /// Declared memory budget of one partition in bytes.
    PartitionBudgetBytes {
        /// The constrained partition.
        partition: u32,
        /// Declared budget in bytes.
        budget_bytes: u64,
    },
    /// Hard residency constraint.
    RequireOwner {
        /// The constrained semantic value.
        value: u32,
        /// The partition that must own it.
        partition: u32,
    },
}

/// Declared placement preference, serialized with kebab-case discriminants.
///
/// Mirrors [`radix_kir_lower::distributed::PlacementObjective`]. These objectives are retained in
/// plan identity but are not optimized by the deterministic derivation in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WirePlacementObjective {
    /// Declared objective: minimize cross-partition transfer bytes.
    MinimizeTransferBytes,
    /// Declared objective: prefer serving values at their owner.
    MaximizeOwnerAffinity,
}

/// Input fact binding a semantic value to a program buffer and declared byte contract.
///
/// Wire admission checks that the value is declared, the buffer is referenced by the
/// companion program, and the byte count is positive. Conversion itself does not establish
/// that relationship or deduplicate facts; deterministic derivation consumes their given
/// order. Placement contracts select logical partitions, not physical devices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WirePlacementFact {
    /// Semantic-value ID declared by the companion wire device program.
    pub value: u32,
    /// Buffer ID referenced by the companion wire device program; not a binding slot.
    pub buffer: u32,
    /// Declared owner or explicit replication set consumed by partition/graph derivation.
    pub contract: WirePlacementContract,
    /// Positive declared content byte count used by derivation; not inferred from resource shape.
    pub byte_count: u64,
}

/// Derived logical leaf referencing subsets of one companion device program.
///
/// The derivation orders partitions by ID, kernels and buffers numerically, launches in
/// program order, and placements by value ID. Conversion preserves those orders. Empty
/// subsets mean this leaf has no entries of that kind; they are not missing side tables.
/// The ID is a logical locator and may be zero, not a physical device ordinal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireDeviceProgramPartition {
    /// Logical partition ID scoped to this plan; zero is a valid locator, not an absent-value
    /// sentinel.
    pub id: u32,
    /// Indices into the companion program's kernel vector, ascending and deduplicated by
    /// derivation.
    pub kernels: Vec<u64>,
    /// Companion program launch IDs in program order, not indices into its launch vector.
    pub launches: Vec<u32>,
    /// Companion program buffer IDs in ascending order.
    pub buffers: Vec<u32>,
    /// Observed results identified by buffer/version/producing-launch triples, not result-vector
    /// indices.
    pub results: Vec<WireResultRef>,
    /// Placement records involving this partition, ascending by semantic-value ID.
    pub placements: Vec<WireLogicalPlacement>,
}

/// Result identity as `(buffer, version, produced_by)` in the companion program.
///
/// The triple identifies an observation independently of its position in the program's
/// result vector. It carries no readback bytes, observation cadence, or physical location.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireResultRef {
    /// Observed buffer ID in the companion device program.
    pub buffer: u32,
    /// Observed content version from the program result, not a plan or schema version.
    pub version: u32,
    /// Companion program launch ID whose completion makes this observation valid.
    pub produced_by: u32,
}

/// Ordered launch and communication declarations above the single-device program.
///
/// Operation order is part of the encoded plan and is preserved on conversion. An empty
/// list declares no operations; it does not request automatic synthesis. This data model
/// does not execute launches, transfers, collectives, or commit mechanics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireDistributedExecutionGraph {
    /// Operations in deterministic plan order; empty declares no execution or communication steps.
    pub operations: Vec<WireExecutionOperation>,
    /// Declared dependencies committing the plan's results, not an observed runtime completion
    /// state.
    pub commit_boundary: WireExecutionCommitBoundary,
}

/// Declared completion dependencies, separate from a content-generation number.
///
/// Barriers use graph-local IDs and launches use companion program IDs. An empty list on
/// one axis declares no dependency on that axis; both empty is the default boundary.
/// Transfer admission requires a nonempty boundary including at least one launch. The
/// executor, not this record, owns completion tracking and transaction mechanics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireExecutionCommitBoundary {
    /// Graph barrier IDs whose completion is required; empty declares no barrier dependency.
    pub barriers: Vec<u32>,
    /// Companion program launch IDs whose completion is required; empty declares no launch
    /// dependency.
    pub launches: Vec<u32>,
}

/// Closed wire operation set for the upper logical execution graph.
///
/// Mirrors [`radix_kir_lower::distributed::ExecutionOperation`]. IDs in each payload retain their
/// own namespace; vector positions are not substitutes for launch or communication IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WireExecutionOperation {
    /// A launch of the semantic program on one partition.
    Launch(WireLaunchOperation),
    /// A host-staged cross-partition transfer.
    Transfer(WireTransferOperation),
    /// An owner-originated broadcast, the only represented collective kind.
    Collective(WireCollectiveOperation),
    /// A barrier synchronizing its participant partitions.
    Barrier(WireBarrierOperation),
}

/// Assignment of one companion program launch to a logical partition.
///
/// The referenced partition must be declared by the plan. A launch ID is not a kernel
/// index: multiple semantic launches can reference the same kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLaunchOperation {
    /// Launch ID in the companion device program, not its kernel index.
    pub launch: u32,
    /// Logical plan partition assigned to execute the launch.
    pub partition: u32,
}

/// Declared host-staged cross-partition move of one semantic value's content.
///
/// The reconstructed plan validator requires positive bytes and generations, consumer
/// generation at least producer generation, declared placement, and resolvable completion
/// dependencies including a launch. Section equivalence additionally compares the delivered
/// move with deterministic derivation. These declarations do not perform a copy or prove
/// that a backend supports the storage layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireTransferOperation {
    /// Transfer identity within this graph's transfer namespace.
    pub id: u32,
    /// Companion program semantic-value ID whose content bytes move.
    pub value: u32,
    /// Logical source partition: owner for a read move, producer partition for a write-back.
    pub source: u32,
    /// Logical destination partition, not a physical device identifier.
    pub destination: u32,
    /// Positive transfer size in bytes from the value's declared byte contract.
    pub byte_count: u64,
    /// Declared host/device direction; deterministic cross-partition moves use `BIDI`.
    pub direction: WireTransferDirection,
    /// Case-sensitive element spelling; this reconstruction boundary accepts only `f32`.
    pub element_ty: String,
    /// Carried storage layout; preserving its marker does not establish backend support.
    pub layout: WireStorageLayout,
    /// Explicit host-staging path label; never an implicit peer-to-peer fallback.
    pub path_label: WireTransportPath,
    /// Positive content generation written by the producer; zero is rejected for transfers.
    pub producer_generation: u32,
    /// Positive generation read by the consumer; must be at least `producer_generation`.
    pub consumer_generation: u32,
    /// Barrier/launch dependencies for committing the move, including at least one launch.
    pub completion_boundary: WireExecutionCommitBoundary,
}

/// Direction label of a declared move, serialized as `h2d`, `d2h`, or `bidi`.
///
/// Mirrors [`radix_kir_lower::distributed::TransferDirection`]. A label describes intent, not
/// completion or proof that two copies can actually proceed concurrently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireTransferDirection {
    /// Host → device.
    H2D,
    /// Device → host.
    D2H,
    /// Both host/device directions, used to label host-staged device-to-device moves.
    BIDI,
}

/// Owner-originated broadcast declaration for one semantic value.
///
/// The plan validator requires a declared placement, positive bytes, at least two participant
/// entries including the source, and source equality with the owner or primary replica.
/// Deterministic derivation supplies ordered participant sets; projection does not normalize
/// a hand-authored list or implement a collective library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireCollectiveOperation {
    /// Collective identity within this graph's collective namespace.
    pub id: u32,
    /// Companion program semantic-value ID distributed by this broadcast.
    pub value: u32,
    /// Closed collective-kind tag; currently only broadcast is representable.
    pub kind: WireCollectiveKind,
    /// Logical owner or primary replica partition, which must appear among participants.
    pub source: u32,
    /// Participant partition IDs, including source and consumers; derivation sorts and
    /// deduplicates.
    pub participants: Vec<u32>,
    /// Positive declared value size in bytes, agreeing with other movers of the same value.
    pub byte_count: u64,
}

/// Closed collective vocabulary mirrored from [`radix_kir_lower::distributed::CollectiveKind`].
///
/// Only owner-originated broadcast is representable. Unsupported serialized discriminants
/// are rejected rather than mapped to a different collective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WireCollectiveKind {
    /// Owner partition → all consumers.
    Broadcast,
}

/// Graph-local synchronization declaration over logical participant partitions.
///
/// Participant IDs must resolve in the plan. Empty participants declare none; this wire
/// record does not itself impose a nonempty-set check or wait for completion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireBarrierOperation {
    /// Barrier identity within this graph, used by completion boundaries.
    pub id: u32,
    /// Logical participant partition IDs; conversion preserves order and permits an empty list.
    pub partitions: Vec<u32>,
}

/// Explicit transport label mirrored from [`radix_kir_lower::distributed::TransportPath`].
///
/// Only `host-staged` is representable. There is no unlabeled path that a consumer may
/// silently reinterpret as peer-to-peer transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireTransportPath {
    /// Copy through host staging memory; this tag does not perform or verify a transport.
    HostStaged,
}

// ---------------------------------------------------------------------------
// Wire → radix-mir reconstruction (the equivalence-gate substrate)
// ---------------------------------------------------------------------------
//
// Delivered and freshly derived plans must pass through the same type reconstruction:
// canonical encoding includes numeric type IDs, which otherwise belong to unrelated arenas.

/// Reconstruct the synthetic element type shared by delivered and expected plan encodings.
///
/// Only `f32` maps to semantic type ID 1 without a layout ID. Other spellings return
/// `FmirImageError::DistributedSectionInvalid`; no producer arena is available to resolve them.
#[cfg(feature = "kir")]
fn mir_type_from_spelling(spelling: &str) -> Result<MirType, FmirImageError> {
    match spelling {
        // A fixed ID makes the two independently reconstructed plans comparable without a
        // producer TypeTable. It must also be used when computing the section's stored hash.
        "f32" => Ok(MirType::semantic(TypeId(1))),
        other => Err(FmirImageError::DistributedSectionInvalid {
            detail: format!(
                "distributed plan element type `{other}` is outside the campaign dtype surface (f32)"
            ),
        }),
    }
}

/// Return the restricted distributed wire element spelling `f32`.
///
/// The argument is deliberately ignored: this helper has no type table and cannot establish
/// that the semantic ID actually denotes `f32`. Callers must restrict input types themselves.
/// The result is always an owned `f32` string, not a general MIR type pretty-printer.
#[must_use]
pub fn spelling_from_mir_type(_ty: MirType) -> String {
    "f32".to_owned()
}

/// Retain the declared buffer access role; it does not determine initialization.
#[cfg(feature = "kir")]
fn wire_role_to_role(role: WireBufferRole) -> BufferRole {
    match role {
        WireBufferRole::Input => BufferRole::Input,
        WireBufferRole::Output => BufferRole::Output,
        WireBufferRole::InOut => BufferRole::InOut,
    }
}

/// Retain allocation lifetime independently of program repetition and observation cadence.
#[cfg(feature = "kir")]
fn wire_lifetime_to_lifetime(lifetime: WireBufferLifetime) -> BufferLifetime {
    match lifetime {
        WireBufferLifetime::PerProgram => BufferLifetime::PerProgram,
        WireBufferLifetime::PerStep => BufferLifetime::PerStep,
        WireBufferLifetime::ObservationPoint => BufferLifetime::ObservationPoint,
    }
}

/// Map storage layout markers without selecting a backend or allocating storage.
#[cfg(feature = "kir")]
fn wire_storage_to_storage(storage: WireStorageLayout) -> MirTensorStorageLayout {
    match storage {
        WireStorageLayout::HostOwned => MirTensorStorageLayout::HostOwned,
        WireStorageLayout::DeviceHandle => MirTensorStorageLayout::DeviceHandle,
        // Sparse is a distinct layout fact, not a synonym for host-owned dense storage.
        WireStorageLayout::Sparse => MirTensorStorageLayout::Sparse,
    }
}

/// Preserve resource access posture used by derivation to locate launch owners and movers.
#[cfg(feature = "kir")]
fn wire_access_to_access(access: WireResourceAccess) -> MirKernelResourceAccess {
    match access {
        WireResourceAccess::Read => MirKernelResourceAccess::Read,
        WireResourceAccess::Write => MirKernelResourceAccess::Write,
        WireResourceAccess::ReadWrite => MirKernelResourceAccess::ReadWrite,
    }
}

/// Rebuild program-local identity and residency facts, not a physical buffer handle.
#[cfg(feature = "kir")]
fn wire_buffer_identity(identity: &WireBufferIdentity) -> BufferIdentity {
    BufferIdentity {
        id: BufferId(identity.id),
        name: identity.name.clone(),
        role: wire_role_to_role(identity.role),
        storage: wire_storage_to_storage(identity.storage),
        lifetime: wire_lifetime_to_lifetime(identity.lifetime),
    }
}

/// Preserve shape and optional reduction projection while resolving the restricted element
/// spelling.
#[cfg(feature = "kir")]
fn wire_buffer_version(version: &WireBufferVersion) -> Result<BufferVersion, FmirImageError> {
    Ok(BufferVersion {
        version: version.version,
        element_ty: mir_type_from_spelling(&version.element_ty)?,
        element_count: version.element_count,
        // Equal flattened counts can have different ranks; only the carried vector preserves
        // the producer's shape rather than inventing one during reconstruction.
        shape: version.shape.clone(),
        // Reduced-resource indexing depends on the producer's axis and stride projection,
        // which cannot be recovered from element count alone.
        reduced_projection: version
            .reduced_projection
            .map(|projection| ReducedProjection {
                axis_extent: projection.axis_extent,
                inner_stride: projection.inner_stride,
            }),
    })
}

/// Preserve workgroup size, dispatch size, and workgroup counts as distinct launch facts.
#[cfg(feature = "kir")]
fn wire_launch_plan(launch: &super::wire::WireKernelLaunchPlan) -> KernelLaunchPlan {
    KernelLaunchPlan {
        workgroup: MirWorkgroupSize {
            x: launch.workgroup.x,
            y: launch.workgroup.y,
            z: launch.workgroup.z,
        },
        dispatch_size: MirKernelDispatchSize {
            x: launch.dispatch_size.x,
            y: launch.dispatch_size.y,
            z: launch.dispatch_size.z,
        },
        workgroup_count: MirKernelWorkgroupCount {
            x: launch.workgroup_count.x,
            y: launch.workgroup_count.y,
            z: launch.workgroup_count.z,
        },
    }
}

/// Copy shared-storage geometry; the byte-width cast assumes it fits the host index width.
#[cfg(feature = "kir")]
fn wire_shared_layout(layout: &WireSharedMemoryLayout) -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: layout.element_byte_width as usize,
        slot_count: layout.slot_count,
        buffer_name: layout.buffer_name.clone(),
    }
}

/// Retain the recipe phase at which a shared-memory barrier is declared.
#[cfg(feature = "kir")]
fn wire_barrier_point(point: &WireBarrierPoint) -> BarrierPoint {
    BarrierPoint {
        after: match point.after {
            WireBarrierPhase::SharedMemoryLoad => BarrierPhase::SharedMemoryLoad,
            WireBarrierPhase::ReductionStep => BarrierPhase::ReductionStep,
            WireBarrierPhase::InnerProductStep => BarrierPhase::InnerProductStep,
        },
    }
}

/// Preserve the sole represented out-of-bounds padding policy rather than inventing one.
#[cfg(feature = "kir")]
fn wire_oob_padding(padding: WireOobPaddingPolicy) -> OobPaddingPolicy {
    match padding {
        WireOobPaddingPolicy::ZeroFill => OobPaddingPolicy::ZeroFill,
    }
}

/// Preserve operand scalar layout independently of the transfer element-type restriction.
#[cfg(feature = "kir")]
fn wire_matmul_layout(layout: WireMatMulLayout) -> MirScalarLayout {
    match layout {
        WireMatMulLayout::F32 => MirScalarLayout::F32,
        WireMatMulLayout::Bf16 => MirScalarLayout::Bf16,
    }
}

/// Preserve the declared reduction operation without executing or reordering it.
#[cfg(feature = "kir")]
fn wire_reduce_op(op: WireReduceOp) -> ReduceOp {
    match op {
        WireReduceOp::Sum => ReduceOp::Sum,
        WireReduceOp::Mean => ReduceOp::Mean,
        WireReduceOp::Max => ReduceOp::Max,
        WireReduceOp::Min => ReduceOp::Min,
    }
}

/// Rebuild the recipe projection needed by distributed equivalence, not a launchable kernel.
///
/// `RankExtensionAdd` projects to `Elementwise`; its broadcast ABI fact is not part of
/// `CollectionKernelPlan`. Legacy row softmax and layer normalization lack extents here,
/// so they receive zero extent placeholders; layer normalization also receives zero epsilon
/// bits. Batched variants carry their own facts rather than defaulting to unbatched plans.
/// Resource indices too wide for `usize` use `usize::MAX` in lane/grid/scan recipes. No
/// recipe validation is performed by this mechanical projection.
#[cfg(feature = "kir")]
fn wire_kernel_plan(plan: &WireCollectionKernelPlan) -> CollectionKernelPlan {
    match plan {
        WireCollectionKernelPlan::Elementwise | WireCollectionKernelPlan::RankExtensionAdd(_) => {
            CollectionKernelPlan::Elementwise
        }
        WireCollectionKernelPlan::TiledMatMul(plan) => wire_tiled_matmul_plan(plan),
        // A distinct variant prevents omitted batch facts from silently decoding as rank two.
        WireCollectionKernelPlan::BatchedTiledMatMul(plan) => wire_batched_tiled_matmul_plan(plan),
        WireCollectionKernelPlan::TreeReduction(plan) => wire_tree_reduction_plan(plan),
        WireCollectionKernelPlan::Transpose(plan) => wire_transpose_plan(plan),
        WireCollectionKernelPlan::Permute(plan) => {
            CollectionKernelPlan::Permute(radix_kir_lower::kernel_plan::PermutePlan {
                dims: plan.dims.clone(),
                map: plan.map.clone(),
                elements: plan.elements,
                workgroup: plan.workgroup,
            })
        }
        // Preserve the leading batch axes rather than treating the trailing swap as rank two.
        WireCollectionKernelPlan::BatchedTranspose(plan) => wire_batched_transpose_plan(plan),
        WireCollectionKernelPlan::AxisReduction(plan) => wire_axis_reduction_plan(plan),
        WireCollectionKernelPlan::RowSoftmax(plan) => {
            CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
                // No extents are carried by this row-softmax mirror. Zero placeholders are
                // sufficient for equivalence derivation, but not for executing this recipe.
                dims: RowOpDims::Literal { rows: 0, width: 0 },
                axis: plan.axis,
                // The legacy wire image carries no batch axes — the
                // ordinary rank-1/2 law. Batched images ride the dedicated
                // `BatchedRowSoftmax` variant, never a silent default.
                batched: None,
            })
        }
        // The batched variant explicitly carries width and an optional mask broadcast count.
        WireCollectionKernelPlan::BatchedRowSoftmax(plan) => wire_batched_row_softmax_plan(plan),
        WireCollectionKernelPlan::LayerNormalization(plan) => {
            CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
                // The wire mirror carries no extents (only the axis); the
                // decoded plan is the equivalence substrate, never launched.
                dims: RowOpDims::Literal { rows: 0, width: 0 },
                axis: plan.axis,
                // The legacy wire mirror carries no layer-norm epsilon.
                epsilon: PlanEpsilon::Dynamic,
            })
        }
        // Rebuild the carried extents verbatim: admission refuses facts that
        // violate the scatter laws, and this projection never repairs one.
        WireCollectionKernelPlan::ScatterAdd(facts) => {
            CollectionKernelPlan::ScatterAdd(ScatterAddPlan {
                id_count: facts.id_count.into(),
                update_rows: facts.update_rows.into(),
                update_cols: facts.update_cols.into(),
                result_rows: facts.result_rows.into(),
                result_cols: facts.result_cols.into(),
                ids_layout: facts.ids_layout,
                element_layout: facts.element_layout,
            })
        }
        // Rebuild only the literal dimensions present on the wire, not inferred runtime extents.
        WireCollectionKernelPlan::Gather(plan) => CollectionKernelPlan::Gather(GatherPlan {
            outer: plan.outer,
            axis: plan.axis,
            table_rows: PlanDim::Literal(plan.table_rows),
            table_cols: PlanDim::Literal(plan.table_cols),
            id_count: PlanDim::Literal(plan.id_count),
        }),
        WireCollectionKernelPlan::RmsNormalization(plan) => {
            CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
                // The wire mirror carries `width` but no row extent; the
                // decoded dims are the literal form of the facts it carries.
                dims: RowOpDims::Literal {
                    rows: 0,
                    width: plan.width,
                },
                axis: plan.axis,
                epsilon: match plan.epsilon {
                    WireEpsilon::Dynamic => PlanEpsilon::Dynamic,
                    WireEpsilon::F32 { bits } => PlanEpsilon::F32(bits),
                    WireEpsilon::F64 { bits } => PlanEpsilon::F64(bits),
                },
                width: plan.width,
            })
        }
        WireCollectionKernelPlan::Rope(plan) => CollectionKernelPlan::Rope(RopePlan {
            // Rebuild the literal extents the wire carries, not a
            // launch-bound extent an encoder left unavailable (zero), the same
            // reconstruction as the gather mirror.
            pos: PlanDim::Literal(plan.pos),
            dim: PlanDim::Literal(plan.dim),
            width: PlanDim::Literal(plan.width),
            per_row: plan.per_row,
            rows: PlanDim::Literal(plan.rows),
            rotate_half: plan.rotate_half,
        }),
        WireCollectionKernelPlan::CausalMaskedSoftmax(plan) => {
            CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
                // The wire mirror carries both extents; the decoded dims are
                // their literal form (matching the wire `MatMulPlan`
                // reconstruction).
                dims: RowOpDims::Literal {
                    rows: plan.rows,
                    width: plan.cols,
                },
                rows: plan.rows,
                cols: plan.cols,
            })
        }
        // Packed recipes retain their explicit storage layout rather than borrowing the
        // restricted element-type spelling used for distributed transfer reconstruction.
        WireCollectionKernelPlan::QuantizedMatMul(plan) => wire_quantized_matmul_plan(plan),
        WireCollectionKernelPlan::GroupedMatMul(plan) => wire_grouped_matmul_plan(plan),
        WireCollectionKernelPlan::BatchedAttention(plan) => wire_batched_attention_plan(plan),
        WireCollectionKernelPlan::SsmConv1d(plan) => {
            CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
                length: plan.length,
                channels: plan.channels,
                kernel_width: plan.kernel_width,
                layout: wire_packed_layout(plan.layout),
            })
        }
        WireCollectionKernelPlan::SsmScan(plan) => CollectionKernelPlan::SsmScan(SsmScanPlan {
            length: plan.length,
            state_dim: plan.state_dim,
            layout: wire_packed_layout(plan.layout),
        }),
        WireCollectionKernelPlan::SingleLane => CollectionKernelPlan::SingleLane,
        WireCollectionKernelPlan::LaneGrid(plan) => CollectionKernelPlan::LaneGrid {
            source_resource: Some(usize::try_from(plan.source_resource).unwrap_or(usize::MAX)),
            rank: plan.rank,
            nested_workgroup: plan.nested_workgroup,
            group_outer_axes: plan.group_outer_axes,
            head_axes: plan
                .head_axes
                .iter()
                .map(|axis| match *axis {
                    super::WireLaneGridAxis::Literal(n) => {
                        radix_kir_lower::kernel_plan::LaneGridAxis::Literal(n)
                    }
                    super::WireLaneGridAxis::Tensor {
                        resource,
                        axis,
                        inclusive,
                    } => radix_kir_lower::kernel_plan::LaneGridAxis::Tensor {
                        resource: usize::try_from(resource).unwrap_or(usize::MAX),
                        axis,
                        inclusive,
                    },
                })
                .collect(),
        },
        WireCollectionKernelPlan::GridReduce(plan) => wire_grid_reduce_plan(plan),
        WireCollectionKernelPlan::Scan(plan) => CollectionKernelPlan::Scan {
            source_resource: usize::try_from(plan.source_resource).unwrap_or(usize::MAX),
            rank: plan.rank,
            workgroup: plan.workgroup,
            blocks_cap: plan.blocks_cap,
            group_count: plan.group_count,
            partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout {
                value_bytes: plan.partial_value_bytes,
                coordinates: plan.partial_coordinates,
                seen: plan.partial_seen,
            },
            element_bytes: plan.element_bytes,
            reverse: plan.reverse,
        },
    }
}

/// Rebuild literal rank-two matmul facts; absent batch axes mean one batch on each side.
#[cfg(feature = "kir")]
fn wire_tiled_matmul_plan(plan: &super::wire::WireMatMulPlan) -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: radix_kir_lower::MatMulDims::Literal {
            m: plan.m,
            k: plan.k,
            n: plan.n,
        },
        m: plan.m,
        k: plan.k,
        n: plan.n,
        left_layout: wire_matmul_layout(plan.left_layout),
        right_layout: wire_matmul_layout(plan.right_layout),
        tile: plan.tile,
        workgroup_x: plan.workgroup_x,
        workgroup_y: plan.workgroup_y,
        shared_memory: MatMulSharedMemory {
            shared_a: wire_shared_layout(&plan.shared_memory.shared_a),
            shared_b: wire_shared_layout(&plan.shared_memory.shared_b),
        },
        barriers: plan.barriers.iter().map(wire_barrier_point).collect(),
        oob_padding: wire_oob_padding(plan.oob_padding),
        // The legacy wire plan carries no batch axes — an ordinary
        // rank-2 image. Batched images ride the dedicated
        // `BatchedTiledMatMul` variant, never a silent default.
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    })
}

/// Rebuild literal matmul dimensions and explicit left/right batch counts without defaulting.
#[cfg(feature = "kir")]
fn wire_batched_tiled_matmul_plan(
    plan: &super::wire::WireBatchedMatMulPlan,
) -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: radix_kir_lower::MatMulDims::Literal {
            m: plan.m,
            k: plan.k,
            n: plan.n,
        },
        m: plan.m,
        k: plan.k,
        n: plan.n,
        left_layout: wire_matmul_layout(plan.left_layout),
        right_layout: wire_matmul_layout(plan.right_layout),
        tile: plan.tile,
        workgroup_x: plan.workgroup_x,
        workgroup_y: plan.workgroup_y,
        shared_memory: MatMulSharedMemory {
            shared_a: wire_shared_layout(&plan.shared_memory.shared_a),
            shared_b: wire_shared_layout(&plan.shared_memory.shared_b),
        },
        barriers: plan.barriers.iter().map(wire_barrier_point).collect(),
        oob_padding: wire_oob_padding(plan.oob_padding),
        batch: plan.batch,
        right_batch: plan.right_batch,
        right_transposed: false,
        right_view: None,
    })
}

/// Retain reduction geometry, shared storage, barriers, and padding as carried recipe facts.
#[cfg(feature = "kir")]
fn wire_tree_reduction_plan(plan: &super::wire::WireReductionPlan) -> CollectionKernelPlan {
    CollectionKernelPlan::TreeReduction(ReductionPlan {
        op: wire_reduce_op(plan.op),
        length: plan.length,
        workgroup_x: plan.workgroup_x,
        partials: plan.partials,
        shared_memory: wire_shared_layout(&plan.shared_memory),
        barriers: plan.barriers.iter().map(wire_barrier_point).collect(),
        oob_padding: wire_oob_padding(plan.oob_padding),
    })
}

/// Rebuild an unbatched transpose; this variant carries no leading batch axes.
#[cfg(feature = "kir")]
fn wire_transpose_plan(plan: &super::wire::WireTransposePlan) -> CollectionKernelPlan {
    CollectionKernelPlan::Transpose(TransposePlan {
        m: plan.m,
        n: plan.n,
        workgroup_x: plan.workgroup_x,
        dispatch_x: plan.dispatch_x,
        // The legacy wire image carries no batch axes — the
        // ordinary rank-2 law. Batched images ride the dedicated
        // `BatchedTranspose` variant, never a silent default.
        batched: None,
    })
}

/// Retain explicit batch axes as `Some`, rather than silently producing an unbatched transpose.
#[cfg(feature = "kir")]
fn wire_batched_transpose_plan(
    plan: &super::wire::WireBatchedTransposePlan,
) -> CollectionKernelPlan {
    CollectionKernelPlan::Transpose(TransposePlan {
        m: plan.m,
        n: plan.n,
        workgroup_x: plan.workgroup_x,
        dispatch_x: plan.dispatch_x,
        batched: Some(plan.batch),
    })
}

/// Preserve the reduction axis and producer-defined resource projection together.
#[cfg(feature = "kir")]
fn wire_axis_reduction_plan(plan: &super::wire::WireAxisReductionPlan) -> CollectionKernelPlan {
    CollectionKernelPlan::AxisReduction(AxisReductionPlan {
        op: wire_reduce_op(plan.op),
        axis: plan.axis,
        // Preserve the producer's projection; reduced element count alone loses axis mapping.
        projection: ReducedProjection {
            axis_extent: plan.projection.axis_extent,
            inner_stride: plan.projection.inner_stride,
        },
    })
}

/// Use carried batch/width as literal dimensions; `None` mask count means no additive mask.
#[cfg(feature = "kir")]
fn wire_batched_row_softmax_plan(
    plan: &super::wire::WireBatchedRowSoftmaxPlan,
) -> CollectionKernelPlan {
    CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims: RowOpDims::Literal {
            rows: plan.batch,
            width: plan.width,
        },
        axis: plan.axis,
        batched: Some(RowSoftmaxBatch {
            batch: plan.batch,
            width: plan.width,
            mask: plan.mask_count.map(|count| RowSoftmaxMask {
                count,
                // The wire facts carry no literal scale; a fused body re-lowered
                // with this plan fails closed instead of computing a different value.
                scale: None,
            }),
        }),
    })
}

/// Retain packed matmul geometry and storage layout without interpreting packed payload bytes.
#[cfg(feature = "kir")]
fn wire_quantized_matmul_plan(plan: &super::wire::WireQuantizedMatMulPlan) -> CollectionKernelPlan {
    CollectionKernelPlan::QuantizedMatMul(QuantizedMatMulPlan {
        m: plan.m,
        k: plan.k,
        n: plan.n,
        layout: wire_packed_layout(plan.layout),
        tile: plan.tile,
        workgroup_x: plan.workgroup_x,
        workgroup_y: plan.workgroup_y,
    })
}

/// Retain grouped matmul geometry, group count, and storage layout without deriving new facts.
#[cfg(feature = "kir")]
fn wire_grouped_matmul_plan(plan: &super::wire::WireGroupedMatMulPlan) -> CollectionKernelPlan {
    CollectionKernelPlan::GroupedMatMul(GroupedMatMulPlan {
        m: plan.m,
        k: plan.k,
        n: plan.n,
        groups: plan.groups,
        layout: wire_packed_layout(plan.layout),
        tile: plan.tile,
        workgroup_x: plan.workgroup_x,
        workgroup_y: plan.workgroup_y,
    })
}

/// Preserve attention shape, optional packed layout, fixed strides/scale bits, and decode geometry.
#[cfg(feature = "kir")]
fn wire_batched_attention_plan(
    plan: &super::wire::WireBatchedAttentionPlan,
) -> CollectionKernelPlan {
    CollectionKernelPlan::BatchedAttention(BatchedAttentionPlan {
        kind: match plan.kind {
            WireBatchedAttentionKind::ProjectionQ => BatchedAttentionKind::ProjectionQ,
            WireBatchedAttentionKind::ProjectionK => BatchedAttentionKind::ProjectionK,
            WireBatchedAttentionKind::ProjectionV => BatchedAttentionKind::ProjectionV,
            WireBatchedAttentionKind::Scores => BatchedAttentionKind::Scores,
            WireBatchedAttentionKind::Softmax => BatchedAttentionKind::Softmax,
            WireBatchedAttentionKind::ContextSequenceMajor => {
                BatchedAttentionKind::ContextSequenceMajor
            }
        },
        kv_heads: plan.kv_heads,
        q_per_kv: plan.q_per_kv,
        seq: plan.seq,
        head_dim: plan.head_dim,
        hidden: plan.hidden,
        layout: plan.layout.map(wire_packed_layout),
        rotate_half: plan.rotate_half,
        output_strides: plan.output_strides,
        scale_bits: plan.scale_bits,
        decode_outputs_per_workgroup: plan.decode_outputs_per_workgroup,
    })
}

/// Preserve group shape and partial layout; an oversized source-resource index becomes
/// `usize::MAX`.
#[cfg(feature = "kir")]
fn wire_grid_reduce_plan(plan: &super::wire::WireGridReducePlan) -> CollectionKernelPlan {
    CollectionKernelPlan::GridReduce {
        source_resource: plan
            .source_resource
            .map(|source| usize::try_from(source).unwrap_or(usize::MAX)),
        virtual_extents: plan.virtual_extents.clone(),
        result_presence: plan.result_presence.clone(),
        rank: plan.rank,
        group_shape: plan.group_shape.clone(),
        workgroup: plan.workgroup,
        partials_cap: plan.partials_cap,
        partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout {
            value_bytes: plan.partial_value_bytes,
            coordinates: plan.partial_coordinates,
            seen: plan.partial_seen,
        },
    }
}

/// Map every packed-storage tag explicitly; no packed type falls back to dense `f32`.
#[cfg(feature = "kir")]
fn wire_packed_layout(layout: WirePackedStorageLayout) -> PackedStorageLayout {
    match layout {
        WirePackedStorageLayout::F32 => PackedStorageLayout::F32,
        WirePackedStorageLayout::Bf16 => PackedStorageLayout::Bf16,
        WirePackedStorageLayout::Q8_0 => PackedStorageLayout::Q8_0,
        WirePackedStorageLayout::Q4_K => PackedStorageLayout::Q4_K,
        WirePackedStorageLayout::Q5_K => PackedStorageLayout::Q5_K,
        WirePackedStorageLayout::Q6_K => PackedStorageLayout::Q6_K,
        WirePackedStorageLayout::Q5_0 => PackedStorageLayout::Q5_0,
    }
}

/// Translate the legacy entry-name convention into a typed operation once at reconstruction.
///
/// Only the plain `Elementwise` wire variant participates. `swiglu*` has precedence and
/// selects `SwiGlu`; otherwise `*residual*` or `sum_o_*` selects `ResidualRmsNorm`; all other
/// names and recipes select `Generated`. This is persisted-name interpretation, not
/// recognition by inspecting an emitted kernel body.
#[cfg(feature = "kir")]
fn wire_library_operation(
    kernel: &WireKernelUnit,
) -> radix_kir_lower::device_plan_compiler::LibraryOperation {
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    if !matches!(kernel.plan, WireCollectionKernelPlan::Elementwise) {
        return LibraryOperation::Generated;
    }
    let entry = kernel.entry.as_str();
    if entry.starts_with("swiglu") {
        LibraryOperation::SwiGlu
    } else if entry.contains("residual") || entry.starts_with("sum_o_") {
        LibraryOperation::ResidualRmsNorm
    } else {
        LibraryOperation::Generated
    }
}

/// Rebuild buffer identity, version, binding slot, and access; unsupported element spellings fail.
#[cfg(feature = "kir")]
fn wire_resource(
    resource: &super::wire::WireDeviceResource,
) -> Result<DeviceResource, FmirImageError> {
    Ok(DeviceResource {
        buffer: wire_buffer_identity(&resource.buffer),
        version: wire_buffer_version(&resource.version)?,
        binding: Binding {
            group: resource.binding.group,
            binding: resource.binding.binding,
        },
        access: wire_access_to_access(resource.access),
    })
}

/// Rebuild a kernel descriptor for derivation, not its body or a callable backend artifact.
#[cfg(feature = "kir")]
fn wire_kernel(kernel: &WireKernelUnit) -> Result<KernelUnit, FmirImageError> {
    if let WireCollectionKernelPlan::GridReduce(plan) = &kernel.plan {
        let valid = match (plan.source_resource, &plan.virtual_extents) {
            (Some(source), None) => {
                usize::try_from(source)
                    .ok()
                    .is_some_and(|source| source < kernel.resources.len())
                    && plan.result_presence.is_none()
            }
            (None, Some(extents)) => {
                !extents.is_empty()
                    && extents.len() == usize::from(plan.rank)
                    && extents
                        .iter()
                        .try_fold(1u64, |n, extent| n.checked_mul(*extent))
                        .is_some()
            }
            _ => false,
        };
        if !valid {
            return Err(FmirImageError::DistributedSectionInvalid {
                detail: "grid reduction has an invalid source domain".to_owned(),
            });
        }
    }
    Ok(KernelUnit {
        function: MirFunctionId(kernel.function),
        entry: kernel.entry.clone(),
        library_operation: wire_library_operation(kernel),
        plan: wire_kernel_plan(&kernel.plan),
        resources: kernel
            .resources
            .iter()
            .map(wire_resource)
            .collect::<Result<Vec<_>, FmirImageError>>()?,
        launch: wire_launch_plan(&kernel.launch),
    })
}

/// Preserve result identity and observation cadence; reject unsupported result element spellings.
#[cfg(feature = "kir")]
fn wire_result(result: &WireResultBuffer) -> Result<ResultBuffer, FmirImageError> {
    Ok(ResultBuffer {
        buffer: wire_buffer_identity(&result.buffer),
        version: wire_buffer_version(&result.version)?,
        role: wire_role_to_role(result.role),
        produced_by: LaunchId(result.produced_by),
        cadence: match result.observation.cadence {
            super::wire::WireObservationCadence::PerStep => ObservationCadence::PerStep,
            super::wire::WireObservationCadence::EndOfRun => ObservationCadence::EndOfRun,
        },
    })
}

/// Reconstruct the program fields consumed by deterministic distributed derivation.
///
/// Resources retain buffer identities, versions, shapes, reduced projections, and access
/// posture. Program-level semantic values, generations, roots, dependencies, relations, and
/// initialization facts stay on the wire and are validated elsewhere. A repeating lifetime
/// retains its kind; no repetition count is part of the wire projection. The result has
/// synthetic element types and placeholder recipe facts and must not be used as a recovered
/// executable program.
///
/// Launch kernel indices are cast to host `usize`; callers must ensure they fit. This helper
/// does not check index bounds, ID uniqueness, or the nested wire version.
///
/// # Errors
///
/// Returns `FmirImageError::DistributedSectionInvalid` for resource or result element
/// spellings other than `f32`. Other structural failures are left to admission.
#[cfg(feature = "kir")]
pub(crate) fn wire_program_to_program(
    wire: &WireDeviceProgram,
) -> Result<DeviceProgram, FmirImageError> {
    Ok(DeviceProgram {
        loop_launches: Default::default(),
        kernels: wire
            .kernels
            .iter()
            .map(wire_kernel)
            .collect::<Result<Vec<_>, FmirImageError>>()?,
        launches: wire
            .launches
            .iter()
            .map(|launch| LaunchUnit {
                id: LaunchId(launch.id),
                kernel_index: launch.kernel_index as usize,
            })
            .collect(),
        lifetime: match wire.lifetime {
            WireProgramLifetime::SingleRun => DeviceProgramLifetime::SingleRun,
            WireProgramLifetime::RepeatingStep => DeviceProgramLifetime::RepeatingStep,
        },
        results: wire
            .results
            .iter()
            .map(wire_result)
            .collect::<Result<Vec<_>, FmirImageError>>()?,
    })
}

/// Wrap partition IDs without sorting or deduplicating the declared replica list.
#[cfg(feature = "kir")]
fn wire_contract(contract: &WirePlacementContract) -> PlacementContract {
    match contract {
        WirePlacementContract::Owned { owner } => PlacementContract::Owned {
            owner: PartitionId(*owner),
        },
        WirePlacementContract::Replicated { primary, replicas } => PlacementContract::Replicated {
            primary: PartitionId(*primary),
            replicas: replicas.iter().map(|id| PartitionId(*id)).collect(),
        },
    }
}

/// Rebuild a value ownership record without consulting the companion program.
#[cfg(feature = "kir")]
fn wire_placement(placement: &WireLogicalPlacement) -> LogicalPlacement {
    LogicalPlacement {
        value: SemanticValueId(placement.value),
        contract: wire_contract(&placement.contract),
    }
}

/// Wrap wire placement IDs into MIR fact IDs, preserving order, contracts, and byte counts.
///
/// No program is consulted and no sorting, deduplication, ownership validation, or positivity
/// check is performed. Empty input yields an empty vector. Callers must admit facts against
/// the same companion program before treating them as a valid derivation input.
#[must_use]
#[cfg(feature = "kir")]
pub fn wire_facts_to_facts(facts: &[WirePlacementFact]) -> Vec<PlacementFact> {
    facts
        .iter()
        .map(|fact| PlacementFact {
            value: SemanticValueId(fact.value),
            buffer: BufferId(fact.buffer),
            contract: wire_contract(&fact.contract),
            byte_count: fact.byte_count,
        })
        .collect()
}

/// Retain declared hard-constraint metadata without choosing a new placement.
#[cfg(feature = "kir")]
fn wire_constraint(constraint: &WirePlacementConstraint) -> PlacementConstraint {
    match constraint {
        WirePlacementConstraint::PartitionBudgetBytes {
            partition,
            budget_bytes,
        } => PlacementConstraint::PartitionBudgetBytes {
            partition: PartitionId(*partition),
            budget_bytes: *budget_bytes,
        },
        WirePlacementConstraint::RequireOwner { value, partition } => {
            PlacementConstraint::RequireOwner {
                value: SemanticValueId(*value),
                partition: PartitionId(*partition),
            }
        }
    }
}

/// Retain objective metadata without optimizing or claiming satisfaction.
#[cfg(feature = "kir")]
fn wire_objective(objective: WirePlacementObjective) -> PlacementObjective {
    match objective {
        WirePlacementObjective::MinimizeTransferBytes => PlacementObjective::MinimizeTransferBytes,
        WirePlacementObjective::MaximizeOwnerAffinity => PlacementObjective::MaximizeOwnerAffinity,
    }
}

/// Copy constraint metadata into both delivered and expected plans.
///
/// Constraints are plan declarations, not inputs to `derive`. Copying preserves the declared
/// policy without claiming to have optimized or independently inferred it.
#[cfg(feature = "kir")]
fn wire_constraints(wire: &WireDeclaredPlacement) -> Vec<PlacementConstraint> {
    wire.constraints.iter().map(wire_constraint).collect()
}

/// Copy delivered objectives into both plan projections because derivation does not consume them.
#[cfg(feature = "kir")]
fn wire_objectives(wire: &WireDeclaredPlacement) -> Vec<PlacementObjective> {
    wire.objectives
        .iter()
        .map(|objective| wire_objective(*objective))
        .collect()
}

/// Preserve the buffer/version/producer triple rather than a result-vector position.
#[cfg(feature = "kir")]
fn wire_result_ref(result: &WireResultRef) -> ResultRef {
    ResultRef {
        buffer: BufferId(result.buffer),
        version: result.version,
        produced_by: LaunchId(result.produced_by),
    }
}

/// Keep barrier and launch dependency namespaces distinct, including empty dependency lists.
#[cfg(feature = "kir")]
fn wire_boundary(boundary: &WireExecutionCommitBoundary) -> ExecutionCommitBoundary {
    ExecutionCommitBoundary {
        barriers: boundary.barriers.iter().map(|id| BarrierId(*id)).collect(),
        launches: boundary.launches.iter().map(|id| LaunchId(*id)).collect(),
    }
}

/// Reconstruct one operation payload; only transfer element spelling can fail this conversion.
#[cfg(feature = "kir")]
fn wire_operation(
    operation: &WireExecutionOperation,
) -> Result<ExecutionOperation, FmirImageError> {
    match operation {
        WireExecutionOperation::Launch(launch) => Ok(ExecutionOperation::Launch(LaunchOperation {
            launch: LaunchId(launch.launch),
            partition: PartitionId(launch.partition),
        })),
        WireExecutionOperation::Transfer(transfer) => {
            Ok(ExecutionOperation::Transfer(TransferOperation {
                id: TransferId(transfer.id),
                value: SemanticValueId(transfer.value),
                source: PartitionId(transfer.source),
                destination: PartitionId(transfer.destination),
                byte_count: transfer.byte_count,
                direction: match transfer.direction {
                    WireTransferDirection::H2D => TransferDirection::H2D,
                    WireTransferDirection::D2H => TransferDirection::D2H,
                    WireTransferDirection::BIDI => TransferDirection::BIDI,
                },
                element_ty: mir_type_from_spelling(&transfer.element_ty)?,
                layout: wire_storage_to_storage(transfer.layout),
                path_label: match transfer.path_label {
                    WireTransportPath::HostStaged => TransportPath::HostStaged,
                },
                producer_generation: transfer.producer_generation,
                consumer_generation: transfer.consumer_generation,
                completion_boundary: wire_boundary(&transfer.completion_boundary),
            }))
        }
        WireExecutionOperation::Collective(collective) => {
            Ok(ExecutionOperation::Collective(CollectiveOperation {
                id: CollectiveId(collective.id),
                value: SemanticValueId(collective.value),
                kind: match collective.kind {
                    WireCollectiveKind::Broadcast => CollectiveKind::Broadcast,
                },
                source: PartitionId(collective.source),
                participants: collective
                    .participants
                    .iter()
                    .map(|id| PartitionId(*id))
                    .collect(),
                byte_count: collective.byte_count,
            }))
        }
        WireExecutionOperation::Barrier(barrier) => {
            Ok(ExecutionOperation::Barrier(BarrierOperation {
                id: BarrierId(barrier.id),
                partitions: barrier
                    .partitions
                    .iter()
                    .map(|id| PartitionId(*id))
                    .collect(),
            }))
        }
    }
}

/// Reconstruct the delivered logical plan without validating or normalizing it.
///
/// Wraps logical IDs and preserves every list order. Unlike a general inverse of
/// `plan_to_wire_plan`, transfer element types become the fixed synthetic `f32` type rather
/// than the original producer-local semantic/layout IDs. `DistributedExecutionPlan::assemble`
/// is only a constructor; admission must still validate and compare the resulting plan.
///
/// # Errors
///
/// Returns `FmirImageError::DistributedSectionInvalid` for a non-`f32` transfer element
/// spelling or a partition kernel index that cannot fit the host's `usize`.
#[cfg(feature = "kir")]
pub(crate) fn wire_plan_to_plan(
    wire: &WireDistributedExecutionPlan,
) -> Result<DistributedExecutionPlan, FmirImageError> {
    let declared_placement = DeclaredPlacement {
        placements: wire
            .declared_placement
            .placements
            .iter()
            .map(wire_placement)
            .collect(),
        constraints: wire_constraints(&wire.declared_placement),
        objectives: wire_objectives(&wire.declared_placement),
    };
    let partitions = wire
        .partitions
        .iter()
        .map(|partition| {
            Ok(DeviceProgramPartition {
                id: PartitionId(partition.id),
                kernels: partition
                    .kernels
                    .iter()
                    .map(|index| {
                        usize::try_from(*index).map_err(|_| {
                            FmirImageError::DistributedSectionInvalid {
                                detail: format!(
                                    "partition {} references kernel index {index}, which does not fit the host kernel-index space",
                                    partition.id
                                ),
                            }
                        })
                    })
                    .collect::<Result<Vec<_>, FmirImageError>>()?,
                launches: partition
                    .launches
                    .iter()
                    .map(|id| LaunchId(*id))
                    .collect(),
                buffers: partition
                    .buffers
                    .iter()
                    .map(|id| BufferId(*id))
                    .collect(),
                results: partition.results.iter().map(wire_result_ref).collect(),
                placements: partition
                    .placements
                    .iter()
                    .map(wire_placement)
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>, FmirImageError>>()?;
    let graph = DistributedExecutionGraph {
        operations: wire
            .graph
            .operations
            .iter()
            .map(wire_operation)
            .collect::<Result<Vec<_>, FmirImageError>>()?,
        commit_boundary: wire_boundary(&wire.graph.commit_boundary),
    };
    Ok(DistributedExecutionPlan::assemble(
        declared_placement,
        partitions,
        graph,
        PlanVersion(wire.version),
    ))
}

// ---------------------------------------------------------------------------
// radix-mir → wire conversion for section producers
// ---------------------------------------------------------------------------

/// Unwrap logical owner/replica IDs without introducing physical device identity.
#[cfg(feature = "kir")]
fn contract_to_wire(contract: &PlacementContract) -> WirePlacementContract {
    match contract {
        PlacementContract::Owned { owner } => WirePlacementContract::Owned { owner: owner.0 },
        PlacementContract::Replicated { primary, replicas } => WirePlacementContract::Replicated {
            primary: primary.0,
            replicas: replicas.iter().map(|id| id.0).collect(),
        },
    }
}

/// Preserve a logical value placement and its explicit contract.
#[cfg(feature = "kir")]
fn placement_to_wire(placement: &LogicalPlacement) -> WireLogicalPlacement {
    WireLogicalPlacement {
        value: placement.value.0,
        contract: contract_to_wire(&placement.contract),
    }
}

/// Preserve hard-constraint metadata in its declared order.
#[cfg(feature = "kir")]
fn constraint_to_wire(constraint: &PlacementConstraint) -> WirePlacementConstraint {
    match constraint {
        PlacementConstraint::PartitionBudgetBytes {
            partition,
            budget_bytes,
        } => WirePlacementConstraint::PartitionBudgetBytes {
            partition: partition.0,
            budget_bytes: *budget_bytes,
        },
        PlacementConstraint::RequireOwner { value, partition } => {
            WirePlacementConstraint::RequireOwner {
                value: value.0,
                partition: partition.0,
            }
        }
    }
}

/// Preserve the declared preference tag without asserting optimization.
#[cfg(feature = "kir")]
fn objective_to_wire(objective: PlacementObjective) -> WirePlacementObjective {
    match objective {
        PlacementObjective::MinimizeTransferBytes => WirePlacementObjective::MinimizeTransferBytes,
        PlacementObjective::MaximizeOwnerAffinity => WirePlacementObjective::MaximizeOwnerAffinity,
    }
}

/// Encode observation identity by its triple, independent of result ordering.
#[cfg(feature = "kir")]
fn result_ref_to_wire(result: &ResultRef) -> WireResultRef {
    WireResultRef {
        buffer: result.buffer.0,
        version: result.version,
        produced_by: result.produced_by.0,
    }
}

/// Unwrap completion references without conflating them with content generations.
#[cfg(feature = "kir")]
fn boundary_to_wire(boundary: &ExecutionCommitBoundary) -> WireExecutionCommitBoundary {
    WireExecutionCommitBoundary {
        barriers: boundary.barriers.iter().map(|id| id.0).collect(),
        launches: boundary.launches.iter().map(|id| id.0).collect(),
    }
}

/// Project operation fields; transfer type IDs are intentionally reduced to the `f32` spelling.
#[cfg(feature = "kir")]
fn operation_to_wire(operation: &ExecutionOperation) -> WireExecutionOperation {
    match operation {
        ExecutionOperation::Launch(launch) => WireExecutionOperation::Launch(WireLaunchOperation {
            launch: launch.launch.0,
            partition: launch.partition.0,
        }),
        ExecutionOperation::Transfer(transfer) => {
            WireExecutionOperation::Transfer(WireTransferOperation {
                id: transfer.id.0,
                value: transfer.value.0,
                source: transfer.source.0,
                destination: transfer.destination.0,
                byte_count: transfer.byte_count,
                direction: match transfer.direction {
                    TransferDirection::H2D => WireTransferDirection::H2D,
                    TransferDirection::D2H => WireTransferDirection::D2H,
                    TransferDirection::BIDI => WireTransferDirection::BIDI,
                },
                element_ty: spelling_from_mir_type(transfer.element_ty),
                layout: match transfer.layout {
                    MirTensorStorageLayout::HostOwned => WireStorageLayout::HostOwned,
                    MirTensorStorageLayout::DeviceHandle => WireStorageLayout::DeviceHandle,
                    // Keep sparse storage visible rather than silently emitting a dense marker.
                    MirTensorStorageLayout::Sparse => WireStorageLayout::Sparse,
                },
                path_label: match transfer.path_label {
                    TransportPath::HostStaged => WireTransportPath::HostStaged,
                },
                producer_generation: transfer.producer_generation,
                consumer_generation: transfer.consumer_generation,
                completion_boundary: boundary_to_wire(&transfer.completion_boundary),
            })
        }
        ExecutionOperation::Collective(collective) => {
            WireExecutionOperation::Collective(WireCollectiveOperation {
                id: collective.id.0,
                value: collective.value.0,
                kind: match collective.kind {
                    CollectiveKind::Broadcast => WireCollectiveKind::Broadcast,
                },
                source: collective.source.0,
                participants: collective.participants.iter().map(|id| id.0).collect(),
                byte_count: collective.byte_count,
            })
        }
        ExecutionOperation::Barrier(barrier) => {
            WireExecutionOperation::Barrier(WireBarrierOperation {
                id: barrier.id.0,
                partitions: barrier.partitions.iter().map(|id| id.0).collect(),
            })
        }
    }
}

/// Project a logical MIR plan to owned portable wire records, preserving list order.
///
/// Converts IDs to integers and kernel indices to `u64`. No version stamping, sorting,
/// validation, hashing, or section construction occurs. All transfer element types are
/// spelled `f32` through `spelling_from_mir_type`, regardless of their original IDs; callers
/// must restrict the plan to that element surface. Consequently reconstruction is not a
/// general lossless inverse for arbitrary producer-local types.
///
/// For a section hash, reconstruct the wire plan first so synthetic type IDs match those
/// used by admission. The result contains no physical device identities or bindings.
#[must_use]
#[cfg(feature = "kir")]
pub fn plan_to_wire_plan(plan: &DistributedExecutionPlan) -> WireDistributedExecutionPlan {
    WireDistributedExecutionPlan {
        declared_placement: WireDeclaredPlacement {
            placements: plan
                .declared_placement
                .placements
                .iter()
                .map(placement_to_wire)
                .collect(),
            constraints: plan
                .declared_placement
                .constraints
                .iter()
                .map(constraint_to_wire)
                .collect(),
            objectives: plan
                .declared_placement
                .objectives
                .iter()
                .map(|objective| objective_to_wire(*objective))
                .collect(),
        },
        partitions: plan
            .partitions
            .iter()
            .map(|partition| WireDeviceProgramPartition {
                id: partition.id.0,
                kernels: partition
                    .kernels
                    .iter()
                    .map(|index| *index as u64)
                    .collect(),
                launches: partition.launches.iter().map(|id| id.0).collect(),
                buffers: partition.buffers.iter().map(|id| id.0).collect(),
                results: partition.results.iter().map(result_ref_to_wire).collect(),
                placements: partition.placements.iter().map(placement_to_wire).collect(),
            })
            .collect(),
        graph: WireDistributedExecutionGraph {
            operations: plan
                .graph
                .operations
                .iter()
                .map(operation_to_wire)
                .collect(),
            commit_boundary: boundary_to_wire(&plan.graph.commit_boundary),
        },
        version: plan.version.0,
    }
}

/// Re-derive the expected plan from the companion program and section placement facts.
///
/// Rebuilds top-level placements from facts and sorts them by value ID instead of trusting
/// the delivered placement list. The partitions and graph come only from `derive`. Version,
/// constraints, and objectives are copied from the delivered plan because they are plan
/// metadata rather than derivation inputs; equivalence does not independently prove them.
/// The caller performs version/structural checks and canonical-byte comparison separately.
///
/// # Errors
///
/// Returns reconstruction errors from `wire_program_to_program`, notably unsupported element
/// spellings. This helper does not itself validate the derived or delivered plan.
#[cfg(feature = "kir")]
pub(crate) fn expected_plan_for_section(
    section: &FmirDistributedExecutionSection,
    wire_program: &WireDeviceProgram,
) -> Result<DistributedExecutionPlan, FmirImageError> {
    let facts = wire_facts_to_facts(&section.declared_placement);
    let program = wire_program_to_program(wire_program)?;
    let (partitions, graph) = radix_kir_lower::distributed::derive(&program, &facts);
    let mut placements: Vec<LogicalPlacement> =
        facts.iter().map(LogicalPlacement::from_fact).collect();
    // Canonical derivation order comes from the input facts, not the possibly tampered
    // delivered placement vector. Policy metadata below is copied, but ownership is rebuilt.
    placements.sort_by_key(|placement| placement.value.0);
    let declared_placement = DeclaredPlacement {
        placements,
        constraints: wire_constraints(&section.logical_plan.declared_placement),
        objectives: wire_objectives(&section.logical_plan.declared_placement),
    };
    Ok(DistributedExecutionPlan::assemble(
        declared_placement,
        partitions,
        graph,
        PlanVersion(section.logical_plan.version),
    ))
}
