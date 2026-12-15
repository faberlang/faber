//! Logical placement, partition membership, and communication records for device programs.
//!
//! These owned records refer to a companion `DeviceProgram` by program-local buffer/launch IDs,
//! kernel vector indices, and result triples. Semantic value and MIR type IDs require their
//! matching side tables; no arena or program is embedded here. Partition IDs locate logical
//! leaves within one plan and are never physical device identities.
//!
//! `distributed::derive` constructs placement-based partitions/operations;
//! `distributed::synthesize` constructs a launch-only single-partition plan with empty placement.
//! Public fields and convenience constructors do not enforce consistency or sort inputs.
//! Producers preserve the documented ordering, unique IDs, and complete ownership/replication
//! declarations, then call the plan-local gate in `distributed::validate`. Acceptance does not
//! prove correspondence with source resources, physical capacity, or an executable device route.
//!
//! Content versions and completion boundaries are separate: transfer versions describe bytes,
//! while barrier/launch sets declare completion. Broadcast and host staging are the only
//! represented collective and transport path. These types describe work but do not allocate
//! device resources, copy data, emit diagnostics, or perform I/O. `distributed::canonical`
//! serializes their stored fields for logical-plan identity without normalizing them.

use crate::device_program::{BufferId, LaunchId};
use crate::device_semantics::SemanticValueId;
use radix_mir::MirType;
use radix_mir::layout::MirTensorStorageLayout;
use std::fmt;

/// Program-unique identity of one logical partition.
///
/// An **ordinal locator only** — never a physical identity. The logical plan
/// never references a physical device; which partition lands on which device
/// is a run-time concern outside this vocabulary. The public `u32` payload is scoped to one
/// plan; zero is an ordinary valid partition ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PartitionId(pub u32);

impl fmt::Display for PartitionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PartitionId({})", self.0)
    }
}

/// Version of the logical distributed plan shape.
///
/// The plan carries its own version so the fail-before-launch validation
/// gate can reject a stale or unknown plan shape before launch. The public `u32` payload is
/// compared with [`LOGICAL_PLAN_VERSION`]; derived `Default` is zero and is not admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct PlanVersion(pub u32);

impl fmt::Display for PlanVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PlanVersion({})", self.0)
    }
}

/// Currently admitted logical-plan model version, distinct from the canonical byte revision.
/// [`DistributedExecutionPlan::validate`] requires an exact match, not a minimum version.
pub const LOGICAL_PLAN_VERSION: u32 = 1;

/// Declared placement contract of one semantic value.
///
/// One declared owner, or an **explicit coherent replication contract**: every
/// replica partition holds a complete copy under a generation-tracked
/// contract. A copy that is neither owned nor covered by a replication
/// contract is outside this declaration. The plan gate checks declared placement records,
/// not actual runtime copies; callers must preserve coherence during execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementContract {
    /// Exactly one declared owner partition (sharded / resident — one owner).
    Owned {
        /// The single owner partition.
        owner: PartitionId,
    },
    /// Explicit coherent replication contract: every listed partition holds a
    /// complete copy.
    Replicated {
        /// The primary replica — the copy that serves as the broadcast
        /// source ("owner partition" of a replicated value).
        primary: PartitionId,
        /// Full replica set, including the primary; must be nonempty and duplicate-free.
        /// Derivation sorts copy lookups but preserves this vector in placement records and bytes.
        replicas: Vec<PartitionId>,
    },
}

/// One declared placement fact consumed by the deterministic derivation.
///
/// Keyed by the stable [`SemanticValueId`], carrying the value→buffer binding
/// and the value's declared byte contract so the pure derivation can resolve
/// the fact against the program's buffer universe — the single-device leaf
/// alone carries no value table. The plan-level [`LogicalPlacement`] record
/// is the fact minus the derivation-only binding/byte fields. Supply one unambiguous fact per
/// value/buffer; construction itself neither checks that binding nor validates the byte count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementFact {
    /// The semantic value this fact declares for (stable key).
    pub value: SemanticValueId,
    /// The device buffer holding the value (the value→buffer binding; a
    /// derivation input, dropped from the plan-level record).
    pub buffer: BufferId,
    /// The declared ownership or explicit replication contract.
    pub contract: PlacementContract,
    /// The declared byte count of the value's content — the byte/shape
    /// contract copied onto transfers and broadcasts. Communication validation requires a
    /// positive count and agreement between movers; it does not compute bytes from type/shape.
    pub byte_count: u64,
}

/// Plan-level record of one declared value placement.
///
/// Keyed by [`SemanticValueId`]: one declared owner or an explicit coherent
/// replication contract. [`LogicalPlacement::from_fact`] drops derivation-only buffer/byte
/// fields; it does not resolve the value or validate the contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalPlacement {
    /// The semantic value this placement declares for.
    pub value: SemanticValueId,
    /// The declared ownership / replication contract.
    pub contract: PlacementContract,
}

impl LogicalPlacement {
    /// Copy the value ID and clone the contract, discarding the buffer binding and byte count.
    ///
    /// No validation, sorting, or ID remapping is performed; replica order is preserved.
    #[must_use]
    pub fn from_fact(fact: &PlacementFact) -> Self {
        Self {
            value: fact.value,
            contract: fact.contract.clone(),
        }
    }
}

/// A declared hard placement constraint.
///
/// Constraints are input facts, not an allocation policy. The plan gate checks referenced
/// partitions, nonzero budgets, and required-owner agreement. It does not account for actual
/// memory use; a physical planner must enforce resource limits separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementConstraint {
    /// Declared memory budget of one partition in bytes.
    PartitionBudgetBytes {
        /// The constrained partition.
        partition: PartitionId,
        /// Positive declared budget in bytes; zero is rejected as an absent budget.
        /// Logical validation does not compare this with the partition's storage footprint.
        budget_bytes: u64,
    },
    /// Require the value's declared owner, or primary replica, to be the named partition.
    RequireOwner {
        /// The constrained semantic value.
        value: SemanticValueId,
        /// The partition that must own it.
        partition: PartitionId,
    },
}

/// A declared placement objective.
///
/// Objectives rank gate-passing plans; this vocabulary carries the declared
/// ones only. Derivation and validation do not evaluate them or guarantee that any ranking
/// occurs. The closed enum prevents naming an unrepresented objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlacementObjective {
    /// Declared objective: minimize cross-partition transfer bytes.
    MinimizeTransferBytes,
    /// Declared objective: prefer serving values at their owner.
    MaximizeOwnerAffinity,
}

/// Plan-level placement declarations, hard constraints, and unevaluated ranking objectives.
///
/// `Default` is empty, as used by single-partition synthesis. An empty placement list does not
/// establish source completeness; the plan gate requires placement for represented movers only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeclaredPlacement {
    /// One record per declared value, conventionally ascending by ID for deterministic output.
    /// The caller assembles this list; constructors do not sort, and the gate rejects duplicates.
    pub placements: Vec<LogicalPlacement>,
    /// Declared hard constraints in caller-supplied order; empty means none declared.
    pub constraints: Vec<PlacementConstraint>,
    /// Unevaluated objectives in caller-supplied order; empty means no declared preference.
    pub objectives: Vec<PlacementObjective>,
}

/// Stable reference to one result row of the semantic program.
///
/// A result row is identified by the observed buffer/version triple and the
/// producing launch — the program's own result identity — never by position
/// in `DeviceProgram::results`. This is a reference to that program, not proof that such a row
/// exists; the plan-only gate has no source result table to consult.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResultRef {
    /// The observed buffer.
    pub buffer: BufferId,
    /// The observed content version.
    pub version: u32,
    /// The launch whose completion makes the observation valid.
    pub produced_by: LaunchId,
}

/// A logical per-device leaf of one semantic program.
///
/// References a subset of the program's kernels/launches/buffers/results by
/// **stable id** — never by name, order, or binding position:
///
/// - kernels by the program's own kernel reference (index into
///   `DeviceProgram::kernels` — the same index space `LaunchUnit` uses);
/// - launches by [`LaunchId`];
/// - buffers by [`BufferId`];
/// - results by the [`ResultRef`] triple.
///
/// Produced by derivation or single-partition synthesis. Public construction is also possible
/// but must preserve source references and the ordering below. Empty membership lists are valid;
/// placement-derived kernels include used kernels only, whereas synthesis includes every kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProgramPartition {
    /// Stable partition identity (ordinal locator only — never a physical
    /// identity).
    pub id: PartitionId,
    /// Kernel subset, by index into `DeviceProgram::kernels` (the program's
    /// own kernel reference space; ascending, deduplicated).
    pub kernels: Vec<usize>,
    /// Launch subset, by stable launch id (program order).
    pub launches: Vec<LaunchId>,
    /// Local-copy buffer subset, ascending by ID, not every remotely accessed buffer.
    /// Kernel accesses can require transfers from buffers outside this list.
    pub buffers: Vec<BufferId>,
    /// Result subset as `(buffer, version, producing launch)` triples in source result order.
    pub results: Vec<ResultRef>,
    /// The declared placement records involving this partition (ascending by
    /// value id).
    pub placements: Vec<LogicalPlacement>,
}

/// Graph-local identity of one transfer operation, stored in the public `u32` payload.
///
/// Zero is valid. Producers must keep these IDs unique; the plan gate does not enforce
/// operation-ID uniqueness, and IDs from another graph require remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TransferId(pub u32);

impl fmt::Display for TransferId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TransferId({})", self.0)
    }
}

/// Direction of a host-staged transfer.
///
/// `H2D` and `D2H` label host-boundary half-moves; `BIDI` labels the combined device-to-device
/// move through host staging. These are descriptive labels, not guarantees of overlap or
/// asynchronous copy support. Derivation emits `BIDI` for every cross-partition transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransferDirection {
    /// Host → device (copy in to the destination partition).
    H2D,
    /// Device → host (copy out from the source partition).
    D2H,
    /// Combined device-to-host and host-to-device legs; execution overlap is not specified.
    BIDI,
}

impl TransferDirection {
    /// Short diagnostic spelling.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::H2D => "h2d",
            Self::D2H => "d2h",
            Self::BIDI => "bidi",
        }
    }
}

/// Transport path label of a transfer.
///
/// The label makes the cost of a move explicit: a plan can never relabel a
/// copy to hide that it is host-staged. `HostStaged` is the only admitted
/// path in this vocabulary — admitting another path means adding a variant,
/// which touches every encoder and validator at once, so it is a deliberate
/// decision rather than a silent default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportPath {
    /// Move via host memory; the record does not establish pinned allocation or a specific bus.
    HostStaged,
}

impl TransportPath {
    /// Short diagnostic spelling.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::HostStaged => "host-staged",
        }
    }
}

/// Graph-local identity of one barrier operation, stored in the public `u32` payload.
///
/// Zero is valid. Producers must keep these IDs unique; the plan gate does not enforce
/// operation-ID uniqueness, and IDs from another graph require remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BarrierId(pub u32);

impl fmt::Display for BarrierId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BarrierId({})", self.0)
    }
}

/// The declared completion boundary of a value.
///
/// References the barrier/launch set that commits a value. This is not a write counter:
/// [`crate::device_semantics::ValueGeneration`] identifies logical writes, while this record
/// identifies completion points in barrier/launch ID namespaces. The executor owns transaction
/// mechanics; the plan carries only the declaration. Empty lists mean no boundary of that kind
/// is declared, not a completed operation. Transfer admission requires at least one launch and
/// resolves referenced IDs; the graph-wide boundary is not checked by the plan gate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionCommitBoundary {
    /// Barriers whose completion commits the value.
    pub barriers: Vec<BarrierId>,
    /// Launches whose completion commits the value.
    pub launches: Vec<LaunchId>,
}

/// Declared cross-partition transfer, not an allocated or completed copy.
///
/// The plan gate requires placement, positive bytes/generations, consumer generation at least
/// producer generation, and a resolvable launch-bearing completion boundary. It does not resolve
/// element types/layouts or prove that the named launches write/read these bytes. Derivation
/// copies resource version numbers into both generation fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferOperation {
    /// Stable transfer identity within the graph.
    pub id: TransferId,
    /// The semantic value whose bytes move (stable key).
    pub value: SemanticValueId,
    /// Source partition (the value's owner for a read move; the producing
    /// partition for a write-back move).
    pub source: PartitionId,
    /// Destination partition.
    pub destination: PartitionId,
    /// Byte count of the transfer (the value's declared byte contract).
    pub byte_count: u64,
    /// Host-boundary direction label; derivation always emits `BIDI` for cross-partition moves.
    pub direction: TransferDirection,
    /// Element type of the transferred content (dtype).
    pub element_ty: MirType,
    /// Storage layout of the transferred content.
    pub layout: MirTensorStorageLayout,
    /// Transport path label — `host-staged` (the only admitted path).
    pub path_label: TransportPath,
    /// Declared producer content version; zero is an absent-generation sentinel and is rejected.
    pub producer_generation: u32,
    /// Declared consumer content version; must be nonzero and at least `producer_generation`.
    pub consumer_generation: u32,
    /// Completion boundary that commits the value (barrier/launch set).
    pub completion_boundary: ExecutionCommitBoundary,
}

/// Graph-local identity of one collective operation, stored in the public `u32` payload.
///
/// Zero is valid. Producers must keep these IDs unique; the plan gate does not enforce
/// operation-ID uniqueness, and IDs from another graph require remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CollectiveId(pub u32);

impl fmt::Display for CollectiveId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CollectiveId({})", self.0)
    }
}

/// Admitted collective kind.
///
/// `Broadcast` is the **only** admitted collective. `AllReduce`,
/// `AllGather`, `AllToAll`, and `ReduceScatter` are **declared unsupported**
/// and cannot be expressed by this enum. A broadcast discriminant alone does not establish a
/// valid broadcast: participant/source/placement and byte checks run in plan validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollectiveKind {
    /// Declare distribution from owner/primary to participants; this record performs no copies.
    Broadcast,
}

impl CollectiveKind {
    /// Short diagnostic spelling.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast",
        }
    }
}

/// Broadcast declaration with a source, participant list, and one value's byte contract.
///
/// Constructors do not check source membership, participant uniqueness/count, or ownership.
/// Derivation sorts/deduplicates participants; the plan gate checks source membership, list
/// length of at least two, owner/primary origin, and positive/agreed bytes, but not uniqueness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectiveOperation {
    /// Stable collective identity within the graph.
    pub id: CollectiveId,
    /// The semantic value the collective moves.
    pub value: SemanticValueId,
    /// The admitted-kind discriminant (currently
    /// [`CollectiveKind::Broadcast`] only).
    pub kind: CollectiveKind,
    /// Source partition (the owner / primary replica).
    pub source: PartitionId,
    /// Participant partitions, including the source; derivation sorts and deduplicates them.
    /// Public construction preserves the supplied order, including duplicates.
    pub participants: Vec<PartitionId>,
    /// Byte count of the value moved (the value's declared byte contract).
    pub byte_count: u64,
}

impl CollectiveOperation {
    /// Construct a broadcast — the only admitted collective.
    ///
    /// Sets the kind to [`CollectiveKind::Broadcast`] and stores all other arguments unchanged.
    /// No validation, sorting, deduplication, or copying of device data occurs. The caller must
    /// supply graph-local IDs, a source included in the participant list, and a positive byte
    /// contract, then validate the assembled plan.
    #[must_use]
    pub fn broadcast(
        id: CollectiveId,
        value: SemanticValueId,
        source: PartitionId,
        participants: Vec<PartitionId>,
        byte_count: u64,
    ) -> Self {
        Self {
            id,
            value,
            kind: CollectiveKind::Broadcast,
            source,
            participants,
            byte_count,
        }
    }
}

/// One launch operation in the execution graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchOperation {
    /// The semantic launch executed (stable launch id).
    pub launch: LaunchId,
    /// The partition that runs the launch.
    pub partition: PartitionId,
}

/// Declared synchronization among participant partitions, not an executor fence handle.
///
/// Derivation emits one per result row with sorted unique participants. Public construction
/// may supply an empty list; the plan gate resolves entries but imposes no minimum count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierOperation {
    /// Stable barrier identity within the graph.
    pub id: BarrierId,
    /// Participant partition set.
    pub partitions: Vec<PartitionId>,
}

/// One logical launch or communication declaration.
///
/// Payload IDs use the accompanying program/plan namespaces. Vector position is representation
/// order, not a dependency edge or evidence that earlier work has completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionOperation {
    /// A launch of the semantic program on one partition.
    Launch(LaunchOperation),
    /// A host-staged cross-partition transfer.
    Transfer(TransferOperation),
    /// A collective ([`CollectiveKind::Broadcast`] is the only admitted kind).
    Collective(CollectiveOperation),
    /// A barrier synchronizing its participant partitions.
    Barrier(BarrierOperation),
}

/// The upper execution graph of a distributed plan.
///
/// Launches, transfers, collectives, and barriers all participate — it is a
/// graph over all four operation kinds, not a communication-only view.
/// Derivation stores launches in program order, then transfers, broadcasts, and barriers in
/// fixed traversal order. This is not execution order: a transfer required by a launch may be
/// stored after that launch. Public assembly preserves any supplied order, and the canonical
/// encoder preserves it as well. Empty operations mean no represented work.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DistributedExecutionGraph {
    /// Operations in deterministic plan order.
    pub operations: Vec<ExecutionOperation>,
    /// The declared commit boundary of the plan — the barrier/launch set
    /// that commits the plan's results (a boundary set, never a generation
    /// number).
    pub commit_boundary: ExecutionCommitBoundary,
}

impl DistributedExecutionGraph {
    /// Collect borrowed launch payloads in stored operation order.
    ///
    /// Allocates a new vector, not copies of the records. Returns an empty vector when there
    /// are no matching operations; no validation or dependency ordering is performed.
    #[must_use]
    pub fn launches(&self) -> Vec<&LaunchOperation> {
        self.operations
            .iter()
            .filter_map(|operation| match operation {
                ExecutionOperation::Launch(launch) => Some(launch),
                _ => None,
            })
            .collect()
    }

    /// Collect borrowed transfer payloads in stored operation order.
    ///
    /// Allocates a new vector, not copies of the records. Returns an empty vector when there
    /// are no matching operations; no validation or dependency ordering is performed.
    #[must_use]
    pub fn transfers(&self) -> Vec<&TransferOperation> {
        self.operations
            .iter()
            .filter_map(|operation| match operation {
                ExecutionOperation::Transfer(transfer) => Some(transfer),
                _ => None,
            })
            .collect()
    }

    /// Collect borrowed collective payloads in stored operation order.
    ///
    /// Allocates a new vector, not copies of the records. Returns an empty vector when there
    /// are no matching operations; no validation or dependency ordering is performed.
    #[must_use]
    pub fn collectives(&self) -> Vec<&CollectiveOperation> {
        self.operations
            .iter()
            .filter_map(|operation| match operation {
                ExecutionOperation::Collective(collective) => Some(collective),
                _ => None,
            })
            .collect()
    }

    /// Collect borrowed barrier payloads in stored operation order.
    ///
    /// Allocates a new vector, not copies of the records. Returns an empty vector when there
    /// are no matching operations; no validation or dependency ordering is performed.
    #[must_use]
    pub fn barriers(&self) -> Vec<&BarrierOperation> {
        self.operations
            .iter()
            .filter_map(|operation| match operation {
                ExecutionOperation::Barrier(barrier) => Some(barrier),
                _ => None,
            })
            .collect()
    }
}

/// A portable, target-neutral distributed execution plan.
///
/// The plan is **portable and target-neutral** — it never references a
/// physical device id. This is the logical plan the FMIR distributed
/// section mirrors on the wire, and the substrate that
/// `logical_distributed_plan_hash` (in `radix-mir-fmir`) digests via
/// [`crate::distributed::encode_logical_plan`]. Public fields and [`Self::assemble`] permit
/// inconsistent records; call [`Self::validate`] before consuming the plan and again after edits.
/// That gate checks logical consistency only, not source completeness or physical feasibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedExecutionPlan {
    /// The declared logical placement (facts + constraints + objectives).
    pub declared_placement: DeclaredPlacement,
    /// Logical leaf partitions, ascending by partition ID when produced by derivation/synthesis.
    /// Public assembly does not sort them; an empty list is representable.
    pub partitions: Vec<DeviceProgramPartition>,
    /// The derived upper execution graph.
    pub graph: DistributedExecutionGraph,
    /// The plan shape version (stale or unknown versions are rejected by
    /// the validation gate before launch).
    pub version: PlanVersion,
}

impl DistributedExecutionPlan {
    /// Take ownership of the supplied plan parts without validation or normalization.
    ///
    /// Lists, duplicates, and version are stored unchanged, including empty lists and unsupported
    /// versions. Successful construction is not admission: call [`Self::validate`] separately and
    /// establish that references belong to the accompanying semantic program.
    #[must_use]
    pub fn assemble(
        declared_placement: DeclaredPlacement,
        partitions: Vec<DeviceProgramPartition>,
        graph: DistributedExecutionGraph,
        version: PlanVersion,
    ) -> Self {
        Self {
            declared_placement,
            partitions,
            graph,
            version,
        }
    }
}
