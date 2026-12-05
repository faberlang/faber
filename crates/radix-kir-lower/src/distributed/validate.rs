//! Structural validation of target-neutral distributed execution plans.
//!
//! [`DistributedExecutionPlan::validate`] borrows the placements, partition records, and execution
//! graph defined in `crate::distributed::types`. Construction lives in `crate::distributed::derive`
//! and `crate::distributed::synthesize`; this module rejects inconsistent declarations rather than
//! repairing or scheduling them. It is separate from core MIR validation in `radix_mir::validate`.
//!
//! The plan is the entire input: no `DeviceProgram`, semantic value table, type arena, or physical
//! device inventory is consulted. Partitions, transfers, collectives, and barriers have plan-local
//! identities; semantic values and launches retain the companion program's identities. Producers
//! must preserve that correspondence and keep operation IDs unique. Actual buffer accesses and
//! device feasibility are not verified here.
//!
//! Checks run in a fixed order: version, topology, placements and launch sharing, communication
//! completeness and agreement, transfer cycles, then collective admission. The first failure is a
//! typed [`ValidateError`]; nothing is logged and no partial result is returned. Success means only
//! these logical checks passed, not that execution resources exist or that every plan field was
//! validated. In particular, the graph-wide commit boundary, kernel/buffer/result references,
//! operation-ID uniqueness, and transfer element types/layouts are not checked here.
//!
//! Validation allocates temporary vectors but neither mutates the plan nor allocates device
//! resources, reads files, or launches work. There is no owned proof token: consumers must reject
//! errors before execution and revalidate after edits. FMIR's `schema/admit.rs` in `radix-mir-fmir`
//! adds companion-program, derivation-equivalence, and hash checks when admitting a delivered plan;
//! passing this gate alone does not establish those properties. The exhaustive [`CollectiveKind`]
//! match forces each added kind to receive an explicit admission policy.

use std::fmt;

use crate::device_program::LaunchId;
use crate::device_semantics::SemanticValueId;
use crate::distributed::types::{
    BarrierId, CollectiveId, CollectiveKind, CollectiveOperation, DistributedExecutionPlan,
    ExecutionOperation, LOGICAL_PLAN_VERSION, LogicalPlacement, PartitionId, PlacementConstraint,
    PlacementContract, PlanVersion, TransferId, TransferOperation,
};

// DIAGNOSTICS

/// Coarse failure category returned by [`ValidateError::class`].
///
/// Use the error variant and its fields for the failing fact; a category alone is not a complete
/// diagnostic. `Display` supplies a lowercase, hyphenated label, also used to prefix error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidateKind {
    /// Missing or inconsistent generation, byte-count, producer/consumer, or boundary facts.
    Completeness,
    /// A transfer is a self-move or one value's generation-sensitive transfer graph has a cycle.
    Cycle,
    /// A value has no declared owner / coherent replication contract.
    MissingOwner,
    /// Placement, launch sharing, byte-count, or repeated-transfer declarations conflict.
    ConflictingReplicas,
    /// A collective violates the supported broadcast form.
    UnsupportedCollective,
    /// Partition references, partition uniqueness, budgets, or required ownership are invalid.
    TopologyMismatch,
    /// The plan shape version is stale or unknown.
    StaleVersion,
}

impl fmt::Display for ValidateKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completeness => write!(f, "completeness"),
            Self::Cycle => write!(f, "cycle"),
            Self::MissingOwner => write!(f, "missing-owner"),
            Self::ConflictingReplicas => write!(f, "conflicting-replicas"),
            Self::UnsupportedCollective => write!(f, "unsupported-collective"),
            Self::TopologyMismatch => write!(f, "topology-mismatch"),
            Self::StaleVersion => write!(f, "stale-version"),
        }
    }
}

/// Plan-local identity of a value-moving operation named by a diagnostic.
///
/// Transfer and collective IDs have separate namespaces; the tag disambiguates equal numbers.
/// Keep the original plan to resolve them: this value neither checks uniqueness nor owns the
/// referenced operation, and it can outlive the plan snapshot that produced the diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpRef {
    /// A transfer ID from the plan's execution operations.
    Transfer(TransferId),
    /// A collective ID from the plan's execution operations.
    Collective(CollectiveId),
}

impl fmt::Display for OpRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transfer(id) => write!(f, "transfer {id}"),
            Self::Collective(id) => write!(f, "collective {id}"),
        }
    }
}

/// A transfer completion reference that failed resolution within the plan.
///
/// Barriers resolve against graph operations; launches resolve against partition launch lists,
/// not against graph launch operations or an external device program. Existence is the only
/// resolution test: it does not prove that the referenced work produces or commits the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryRef {
    /// A barrier ID absent from the execution graph's barrier operations.
    Barrier(BarrierId),
    /// A launch ID absent from every partition's launch list.
    Launch(LaunchId),
}

impl fmt::Display for BoundaryRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Barrier(id) => write!(f, "barrier {id}"),
            Self::Launch(id) => write!(f, "launch {id}"),
        }
    }
}

/// The construct that names a partition in a topology check.
///
/// Operation and placement tags retain an ID, but not the field role or list position; constraints
/// retain no identity at all. For example, a transfer's source and destination both use `Transfer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyRef {
    /// The plan-level owner, primary, or replica declaration for this semantic value ID.
    Placement(SemanticValueId),
    /// A hard placement constraint; the diagnostic does not retain its list position.
    Constraint,
    /// A graph launch operation's assigned partition, identified by launch ID.
    Launch(LaunchId),
    /// A transfer's source or destination, identified by transfer ID.
    Transfer(TransferId),
    /// A collective's source or participant, identified by collective ID.
    Collective(CollectiveId),
    /// A barrier's participant, identified by barrier ID.
    Barrier(BarrierId),
}

impl fmt::Display for TopologyRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Placement(value) => write!(f, "placement of {value}"),
            Self::Constraint => write!(f, "constraint"),
            Self::Launch(id) => write!(f, "launch {id}"),
            Self::Transfer(id) => write!(f, "transfer {id}"),
            Self::Collective(id) => write!(f, "collective {id}"),
            Self::Barrier(id) => write!(f, "barrier {id}"),
        }
    }
}

/// Reason a broadcast fails admission after its placement and byte count have been checked.
///
/// The validator checks source membership, participant-list length, then owner/primary origin,
/// reporting only the first violation. It does not check participant uniqueness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveViolation {
    /// The broadcast source is not a participant.
    SourceNotParticipant {
        /// The offending source partition.
        source: PartitionId,
    },
    /// The participant list has fewer than two entries (counted without deduplication).
    TooFewParticipants {
        /// The declared participant-list length, not the number of distinct partitions.
        count: u64,
    },
    /// The source is not the declared owner / primary replica.
    NotOwnerOriginated {
        /// The declared owner / primary.
        owner: PartitionId,
        /// The offending source partition.
        source: PartitionId,
    },
}

/// Compact placement summary retained when a value is declared more than once.
///
/// This is not a hash or a complete contract identity: replicated contracts retain only the
/// primary and list length, so different replica sets can have equal fingerprints. Consult the
/// original plan to recover their membership; constructing this diagnostic does not clone it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractFingerprint {
    /// One owner.
    Owned {
        /// The single owner partition.
        owner: PartitionId,
    },
    /// An explicit replication contract.
    Replicated {
        /// The primary replica.
        primary: PartitionId,
        /// Replica-list length; replica identities are not retained in the diagnostic.
        replica_count: u64,
    },
}

/// Typed diagnostic of the fail-before-launch gate.
///
/// Each variant carries IDs and counts for the first rejected check; semantic value and launch
/// IDs require the companion program, while partition and communication-operation IDs are local
/// to the plan. [`Self::class`] groups failures for callers; `Display` prefixes readable detail
/// with that class. Matching the variant preserves more information than matching text. Payloads
/// are copied by value without heap allocation; contract fingerprints deliberately omit replica
/// membership. No source span or external program reference is attached.
#[allow(clippy::enum_variant_names)] // variant prefixes ARE the diagnostic vocabulary (the violated class)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidateError {
    /// The plan shape version is stale or unknown.
    StaleVersion {
        /// The plan's declared version.
        plan_version: PlanVersion,
        /// The supported logical plan version.
        supported_version: u32,
    },

    /// The partition set contains a duplicate partition id.
    RepeatedPartition {
        /// The duplicated partition.
        partition: PartitionId,
    },
    /// A construct references a partition outside the plan's partition set.
    TopologyMismatch {
        /// The undeclared partition.
        partition: PartitionId,
        /// The construct referencing it.
        referenced_by: TopologyRef,
    },
    /// A declared partition budget is zero.
    ZeroPartitionBudget {
        /// The constrained partition.
        partition: PartitionId,
    },
    /// A `RequireOwner` constraint disagrees with the declared owner.
    RequireOwnerMismatch {
        /// The constrained value.
        value: SemanticValueId,
        /// The partition the constraint requires.
        required_partition: PartitionId,
        /// The first declared owner or primary replica; `None` means the value has no placement.
        /// This check precedes duplicate-placement rejection.
        actual_owner: Option<PartitionId>,
    },

    /// A cross-partition value has no declared placement.
    AbsentOwner {
        /// The value moved without a placement.
        value: SemanticValueId,
        /// The operation moving it.
        reference: OpRef,
    },
    /// A replicated contract has an empty replica set.
    AbsentReplicaSet {
        /// The value with the empty contract.
        value: SemanticValueId,
        /// The declared primary.
        primary: PartitionId,
    },
    /// A replicated contract's primary is not in its replica set.
    PrimaryOutsideReplicaSet {
        /// The value with the incoherent contract.
        value: SemanticValueId,
        /// The primary missing from the replica set.
        primary: PartitionId,
    },

    /// The same value has two plan-level placement records, even if their contracts are equal.
    ConflictingContracts {
        /// The doubly-declared value.
        value: SemanticValueId,
        /// The first declared contract.
        first: ContractFingerprint,
        /// The second declared contract.
        second: ContractFingerprint,
    },
    /// A replica set repeats a partition id.
    RepeatedReplica {
        /// The replicated value.
        value: SemanticValueId,
        /// The repeated partition.
        partition: PartitionId,
    },
    /// A partition placement is undeclared, unequal to the plan contract, or on a non-holder.
    ///
    /// Contract equality includes replica-list order, not just set membership. This diagnoses a
    /// supplied record; the gate does not require every holder to carry a partition-local record.
    PartitionContractMismatch {
        /// The disputed value.
        value: SemanticValueId,
        /// The partition carrying the disagreeing placement.
        partition: PartitionId,
    },
    /// A launch repeats within one partition list or appears on two partitions.
    SharedLaunch {
        /// The shared launch.
        launch: LaunchId,
        /// The first partition.
        first: PartitionId,
        /// The second partition; equal to `first` for a duplicate within one list.
        second: PartitionId,
    },
    /// A value's transfer/collective operations declare different byte counts.
    ///
    /// This compares counts only, not element types, layouts, or actual shapes.
    ConflictingByteContract {
        /// The value with the conflicting contracts.
        value: SemanticValueId,
        /// The first declared byte count.
        first_byte_count: u64,
        /// The second declared byte count.
        second_byte_count: u64,
        /// The operation carrying the second contract.
        second: OpRef,
    },
    /// Two transfers of one value share source, destination, and both generation numbers.
    ///
    /// Byte counts have already been compared; other transfer metadata is not part of this test.
    RepeatedMove {
        /// The value moved twice.
        value: SemanticValueId,
        /// The original move.
        original: TransferId,
        /// The duplicate move.
        duplicate: TransferId,
    },

    /// At least one transfer generation is zero, the sentinel for an absent generation.
    AbsentGeneration {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
        /// The producer generation; zero if missing.
        producer_generation: u32,
        /// The consumer generation; zero if missing.
        consumer_generation: u32,
    },
    /// The consumer reads a generation older than the producer wrote.
    GenerationOrder {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
        /// The producer generation.
        producer_generation: u32,
        /// The consumer generation.
        consumer_generation: u32,
    },
    /// A transfer or collective has byte count zero, treated as an absent byte contract.
    AbsentByteContract {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
        /// The declared byte count (zero).
        byte_count: u64,
    },
    /// A transfer has a barrier-only boundary with no launch entry.
    ///
    /// An entirely empty boundary instead yields `AbsentCompletionBoundary`. A nonempty launch
    /// list avoids this error even if none of its launches actually writes the moved value.
    AbsentProducer {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
    },
    /// A transfer's destination neither holds a copy nor runs a launch.
    ///
    /// Any entry in the destination's launch list satisfies the launch test; actual reads of this
    /// value are not inspected. Holder membership comes from the plan-level placement contract.
    AbsentConsumer {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
        /// The source partition.
        source: PartitionId,
        /// The destination partition.
        destination: PartitionId,
    },
    /// A transfer has no completion boundary at all.
    AbsentCompletionBoundary {
        /// The moved value.
        value: SemanticValueId,
        /// The operation.
        reference: OpRef,
    },
    /// A completion boundary references a barrier/launch outside the plan.
    DanglingBoundaryReference {
        /// The operation with the dangling reference.
        reference: OpRef,
        /// The dangling barrier/launch.
        boundary_ref: BoundaryRef,
    },

    /// A transfer's source and destination are the same partition, regardless of ownership.
    SelfMove {
        /// The moved value.
        value: SemanticValueId,
        /// The self-move transfer.
        transfer: TransferId,
    },
    /// The per-value move graph contains a directed cycle.
    ///
    /// A producer transfer feeds a consumer when its destination is the consumer's source and
    /// `consumer.producer_generation <= producer.consumer_generation`. This relation is not graph
    /// storage order or the full launch/barrier dependency graph. The two IDs identify the first
    /// depth-first back edge, not every transfer on the cycle.
    ValueMoveCycle {
        /// The value cycling.
        value: SemanticValueId,
        /// The transfer whose outgoing edge closes the cycle.
        first: TransferId,
        /// The active ancestor targeted by that edge, not necessarily a direct predecessor.
        second: TransferId,
    },

    /// A collective violates the supported broadcast form after basic completeness checks.
    UnadmittedCollective {
        /// The moved value.
        value: SemanticValueId,
        /// The collective operation.
        collective: CollectiveId,
        /// Why it is unsupported.
        violation: CollectiveViolation,
    },
}

impl ValidateError {
    /// Return the coarse category for this variant without inspecting or resolving its IDs.
    ///
    /// Categories group related failures, not just missing fields: for example, a missing declared
    /// placement is `MissingOwner`, while a required-owner mismatch is `TopologyMismatch`.
    /// This is infallible even for a diagnostic constructed independently of a plan.
    #[must_use]
    pub fn class(&self) -> ValidateKind {
        match self {
            Self::StaleVersion { .. } => ValidateKind::StaleVersion,
            Self::RepeatedPartition { .. }
            | Self::TopologyMismatch { .. }
            | Self::ZeroPartitionBudget { .. }
            | Self::RequireOwnerMismatch { .. } => ValidateKind::TopologyMismatch,
            Self::AbsentOwner { .. }
            | Self::AbsentReplicaSet { .. }
            | Self::PrimaryOutsideReplicaSet { .. } => ValidateKind::MissingOwner,
            Self::ConflictingContracts { .. }
            | Self::RepeatedReplica { .. }
            | Self::PartitionContractMismatch { .. }
            | Self::SharedLaunch { .. }
            | Self::ConflictingByteContract { .. }
            | Self::RepeatedMove { .. } => ValidateKind::ConflictingReplicas,
            Self::AbsentGeneration { .. }
            | Self::GenerationOrder { .. }
            | Self::AbsentByteContract { .. }
            | Self::AbsentProducer { .. }
            | Self::AbsentConsumer { .. }
            | Self::AbsentCompletionBoundary { .. }
            | Self::DanglingBoundaryReference { .. } => ValidateKind::Completeness,
            Self::SelfMove { .. } | Self::ValueMoveCycle { .. } => ValidateKind::Cycle,
            Self::UnadmittedCollective { .. } => ValidateKind::UnsupportedCollective,
        }
    }
}

/// Render the category prefix and stored failure details without resolving plan references.
///
/// Replicated contract conflicts use the fingerprints' debug form, not the omitted replica lists.
/// Formatting failures come from the supplied formatter; no compiler diagnostic is emitted.
impl fmt::Display for ValidateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleVersion {
                plan_version,
                supported_version,
            } => write!(
                f,
                "{}: plan version {plan_version} != supported logical plan version {supported_version}",
                self.class()
            ),
            Self::RepeatedPartition { partition } => {
                write!(
                    f,
                    "{}: partition set contains {partition} twice",
                    self.class()
                )
            }
            Self::TopologyMismatch {
                partition,
                referenced_by,
            } => write!(
                f,
                "{}: {partition} (referenced by {referenced_by}) is not a declared partition",
                self.class()
            ),
            Self::ZeroPartitionBudget { partition } => write!(
                f,
                "{}: declared budget of {partition} is zero bytes",
                self.class()
            ),
            Self::RequireOwnerMismatch {
                value,
                required_partition,
                actual_owner,
            } => match actual_owner {
                Some(owner) => write!(
                    f,
                    "{}: {value} must be owned by {required_partition} but is owned by {owner}",
                    self.class()
                ),
                None => write!(
                    f,
                    "{}: {value} must be owned by {required_partition} but has no placement",
                    self.class()
                ),
            },
            Self::AbsentOwner { value, reference } => write!(
                f,
                "{}: {value} moved by {reference} has no declared owner or replication contract",
                self.class()
            ),
            Self::AbsentReplicaSet { value, primary } => write!(
                f,
                "{}: {value} declares primary {primary} with an empty replica set",
                self.class()
            ),
            Self::PrimaryOutsideReplicaSet { value, primary } => write!(
                f,
                "{}: {value} declares primary {primary} outside its replica set",
                self.class()
            ),
            Self::ConflictingContracts {
                value,
                first,
                second,
            } => write!(
                f,
                "{}: {value} declared twice — {first:?} vs {second:?}",
                self.class()
            ),
            Self::RepeatedReplica { value, partition } => write!(
                f,
                "{}: replica set of {value} repeats {partition}",
                self.class()
            ),
            Self::PartitionContractMismatch { value, partition } => write!(
                f,
                "{}: {partition} carries a placement for {value} that disagrees with the plan",
                self.class()
            ),
            Self::SharedLaunch {
                launch,
                first,
                second,
            } => write!(
                f,
                "{}: {launch} is placed on both {first} and {second}",
                self.class()
            ),
            Self::ConflictingByteContract {
                value,
                first_byte_count,
                second_byte_count,
                second,
            } => write!(
                f,
                "{}: {value} byte contract {first_byte_count} vs {second_byte_count} on {second}",
                self.class()
            ),
            Self::RepeatedMove {
                value,
                original,
                duplicate,
            } => write!(
                f,
                "{}: {duplicate} repeats the move of {value} already declared by {original}",
                self.class()
            ),
            Self::AbsentGeneration {
                value,
                reference,
                producer_generation,
                consumer_generation,
            } => write!(
                f,
                "{}: {reference} moves {value} without a generation (producer {producer_generation}, consumer {consumer_generation})",
                self.class()
            ),
            Self::GenerationOrder {
                value,
                reference,
                producer_generation,
                consumer_generation,
            } => write!(
                f,
                "{}: {reference} consumes {value} at generation {consumer_generation} before it is produced at {producer_generation}",
                self.class()
            ),
            Self::AbsentByteContract {
                value,
                reference,
                byte_count,
            } => write!(
                f,
                "{}: {reference} moves {value} with byte count {byte_count} — no byte/shape contract",
                self.class()
            ),
            Self::AbsentProducer { value, reference } => write!(
                f,
                "{}: {reference} moves {value} without a producing launch",
                self.class()
            ),
            Self::AbsentConsumer {
                value,
                reference,
                source,
                destination,
            } => write!(
                f,
                "{}: {reference} moves {value} {source} → {destination} but {destination} neither holds a copy nor runs a launch",
                self.class()
            ),
            Self::AbsentCompletionBoundary { value, reference } => write!(
                f,
                "{}: {reference} moves {value} with no completion boundary",
                self.class()
            ),
            Self::DanglingBoundaryReference {
                reference,
                boundary_ref,
            } => write!(
                f,
                "{}: {reference} references {boundary_ref} which does not exist in the plan",
                self.class()
            ),
            Self::SelfMove { value, transfer } => write!(
                f,
                "{}: {transfer} moves {value} to its own partition",
                self.class()
            ),
            Self::ValueMoveCycle {
                value,
                first,
                second,
            } => write!(
                f,
                "{}: {value} moves cycle through {first} and {second}",
                self.class()
            ),
            Self::UnadmittedCollective {
                value,
                collective,
                violation,
            } => match violation {
                CollectiveViolation::SourceNotParticipant { source } => write!(
                    f,
                    "{}: {collective} broadcasts {value} from {source} which is not a participant",
                    self.class()
                ),
                CollectiveViolation::TooFewParticipants { count } => write!(
                    f,
                    "{}: {collective} broadcasts {value} to {count} participant(s) — a broadcast needs the owner plus at least one consumer",
                    self.class()
                ),
                CollectiveViolation::NotOwnerOriginated { owner, source } => write!(
                    f,
                    "{}: {collective} broadcasts {value} from {source}, but the declared owner is {owner}",
                    self.class()
                ),
            },
        }
    }
}

// GATE

impl DistributedExecutionPlan {
    /// Check the plan's logical consistency without changing it or launching device work.
    ///
    /// No sorting or validation token is required. References resolve only within this plan;
    /// callers must separately establish correspondence with their `DeviceProgram` and semantic
    /// value/type tables. Producers must keep operation IDs unique so diagnostic references and
    /// duplicate-move lookups are unambiguous; this gate does not enforce that invariant.
    ///
    /// Temporary host vectors are allocated, but no execution resources or I/O are involved.
    /// An empty plan with the current version passes if it has no invalid constraints or
    /// declarations; this method does not require useful work to exist. Zero-valued IDs are
    /// ordinary identities; transfer generation zero and byte count zero are absence sentinels.
    ///
    /// Validation uses pairwise scans and recursive depth-first search, without a transfer-count
    /// or recursion-depth limit. It is not a resource-exhaustion guard for untrusted large plans.
    ///
    /// `Ok(())` establishes the checks described by this module: declared topology, placement and
    /// launch-list consistency, transfer/collective byte agreement and completeness, acyclic
    /// generation-sensitive transfers, and owner-originated broadcasts. It does not validate the
    /// graph-wide commit boundary, correspondence between graph launches and partition launch
    /// lists, operation-ID uniqueness, physical capacity, or type/layout correctness. Partition
    /// budgets are checked for nonzero declarations, not against resource use; objectives are
    /// carried without evaluation. Passing does not create a proof token or protect later edits.
    ///
    /// # Errors
    ///
    /// Returns the first [`ValidateError`] in fixed check order: version, topology, placement and
    /// launch sharing, completeness, mover agreement, cycles, then collective admission. Within a
    /// check, the pass's scan order selects the first failure, not necessarily the earliest invalid
    /// graph operation: for example, all self-moves are checked before searching for longer cycles.
    /// Failure leaves the plan unchanged and emits no diagnostic itself; callers must stop before
    /// launch rather than use a rejected plan.
    pub fn validate(&self) -> Result<(), ValidateError> {
        validate_plan(self)
    }
}

/// Coordinate checks so later passes can rely on earlier placement and completeness results.
///
/// Linear scans preserve deterministic diagnostics without requiring canonical/sorted input.
/// Several passes compare all pairs; this is a logical gate, not an indexed scheduling analysis.
/// Derivation is not repeated here, so a locally consistent plan need not match its producer's
/// program or declared placement facts.
fn validate_plan(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    if plan.version.0 != LOGICAL_PLAN_VERSION {
        return Err(ValidateError::StaleVersion {
            plan_version: plan.version,
            supported_version: LOGICAL_PLAN_VERSION,
        });
    }

    let partitions = partition_ids(plan);
    let launches = launch_universe(plan);
    let barriers = barrier_universe(plan);

    // Membership checks must precede copy-holder and movement reasoning: a numeric partition
    // reference is meaningful only inside this plan's unique partition namespace.
    check_duplicate_partitions(plan)?;
    check_placement_topology(plan, &partitions)?;
    check_constraint_topology(plan, &partitions)?;
    check_operation_topology(plan, &partitions)?;

    check_declared_placements(plan)?;
    check_partition_placements(plan)?;
    check_shared_launches(plan)?;

    // Completeness makes zero generations/bytes explicit errors before agreement and cycle
    // checks could treat those absent facts as meaningful contracts.
    check_completeness(plan, &launches, &barriers)?;
    check_mover_agreement(plan)?;

    check_cycles(plan)?;
    check_collectives(plan)?;

    Ok(())
}

/// The plan's partition ids, in plan order.
fn partition_ids(plan: &DistributedExecutionPlan) -> Vec<PartitionId> {
    plan.partitions
        .iter()
        .map(|partition| partition.id)
        .collect()
}

/// Every launch ID placed on a partition, deduplicated in first-occurrence order.
///
/// A completion reference can resolve here without a corresponding graph launch operation.
fn launch_universe(plan: &DistributedExecutionPlan) -> Vec<LaunchId> {
    let mut ids: Vec<LaunchId> = Vec::new();
    for partition in &plan.partitions {
        for launch in &partition.launches {
            if !ids.contains(launch) {
                ids.push(*launch);
            }
        }
    }
    ids
}

/// Every barrier ID in graph order; duplicate IDs are not rejected or removed.
fn barrier_universe(plan: &DistributedExecutionPlan) -> Vec<BarrierId> {
    let mut ids: Vec<BarrierId> = Vec::new();
    for operation in &plan.graph.operations {
        if let ExecutionOperation::Barrier(barrier) = operation {
            ids.push(barrier.id);
        }
    }
    ids
}

/// The first plan-level placement of a value, or `None` when undeclared.
///
/// Constraint checks use this before the separate pass that rejects duplicate declarations.
fn placement_for(
    plan: &DistributedExecutionPlan,
    value: SemanticValueId,
) -> Option<&LogicalPlacement> {
    plan.declared_placement
        .placements
        .iter()
        .find(|placement| placement.value == value)
}

/// The first declared owner/primary of a value, or `None` when it has no placement.
fn declared_owner(plan: &DistributedExecutionPlan, value: SemanticValueId) -> Option<PartitionId> {
    placement_for(plan, value).map(|placement| match &placement.contract {
        PlacementContract::Owned { owner } => *owner,
        PlacementContract::Replicated { primary, .. } => *primary,
    })
}

/// Whether a contract holds a complete copy on the partition.
fn copy_holder(contract: &PlacementContract, partition: PartitionId) -> bool {
    match contract {
        PlacementContract::Owned { owner } => *owner == partition,
        PlacementContract::Replicated { replicas, .. } => replicas.contains(&partition),
    }
}

/// Heap-free fingerprint of a contract for conflict diagnostics.
fn contract_fingerprint(contract: &PlacementContract) -> ContractFingerprint {
    match contract {
        PlacementContract::Owned { owner } => ContractFingerprint::Owned { owner: *owner },
        PlacementContract::Replicated { primary, replicas } => ContractFingerprint::Replicated {
            primary: *primary,
            replica_count: replicas.len() as u64,
        },
    }
}

// TOPOLOGY

/// Require a unique partition namespace before any membership-based topology checks.
fn check_duplicate_partitions(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for (index, partition) in plan.partitions.iter().enumerate() {
        if plan.partitions[index + 1..]
            .iter()
            .any(|later| later.id == partition.id)
        {
            return Err(ValidateError::RepeatedPartition {
                partition: partition.id,
            });
        }
    }
    Ok(())
}

/// Resolve only plan-level owner, primary, and replica partition references.
///
/// Replica-set coherence is checked later, after all referenced partitions are known to exist.
fn check_placement_topology(
    plan: &DistributedExecutionPlan,
    partitions: &[PartitionId],
) -> Result<(), ValidateError> {
    for placement in &plan.declared_placement.placements {
        match &placement.contract {
            PlacementContract::Owned { owner } => {
                if !partitions.contains(owner) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: *owner,
                        referenced_by: TopologyRef::Placement(placement.value),
                    });
                }
            }
            PlacementContract::Replicated { primary, replicas } => {
                if !partitions.contains(primary) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: *primary,
                        referenced_by: TopologyRef::Placement(placement.value),
                    });
                }
                for replica in replicas {
                    if !partitions.contains(replica) {
                        return Err(ValidateError::TopologyMismatch {
                            partition: *replica,
                            referenced_by: TopologyRef::Placement(placement.value),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolve constraint partitions, reject zero budgets, and compare required owners/primaries.
///
/// Budgets are declarations here, not accounting limits: transfer byte counts do not establish
/// peak buffer residency or other partition memory use.
fn check_constraint_topology(
    plan: &DistributedExecutionPlan,
    partitions: &[PartitionId],
) -> Result<(), ValidateError> {
    for constraint in &plan.declared_placement.constraints {
        match constraint {
            PlacementConstraint::PartitionBudgetBytes {
                partition,
                budget_bytes,
            } => {
                if !partitions.contains(partition) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: *partition,
                        referenced_by: TopologyRef::Constraint,
                    });
                }
                if *budget_bytes == 0 {
                    return Err(ValidateError::ZeroPartitionBudget {
                        partition: *partition,
                    });
                }
            }
            PlacementConstraint::RequireOwner { value, partition } => {
                if !partitions.contains(partition) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: *partition,
                        referenced_by: TopologyRef::Constraint,
                    });
                }
                let actual_owner = declared_owner(plan, *value);
                if actual_owner != Some(*partition) {
                    return Err(ValidateError::RequireOwnerMismatch {
                        value: *value,
                        required_partition: *partition,
                        actual_owner,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Check the partition references carried by graph operations, not their operation identities.
fn check_operation_topology(
    plan: &DistributedExecutionPlan,
    partitions: &[PartitionId],
) -> Result<(), ValidateError> {
    for operation in &plan.graph.operations {
        match operation {
            ExecutionOperation::Launch(launch) => {
                if !partitions.contains(&launch.partition) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: launch.partition,
                        referenced_by: TopologyRef::Launch(launch.launch),
                    });
                }
            }
            ExecutionOperation::Transfer(transfer) => {
                if !partitions.contains(&transfer.source) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: transfer.source,
                        referenced_by: TopologyRef::Transfer(transfer.id),
                    });
                }
                if !partitions.contains(&transfer.destination) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: transfer.destination,
                        referenced_by: TopologyRef::Transfer(transfer.id),
                    });
                }
            }
            ExecutionOperation::Collective(collective) => {
                if !partitions.contains(&collective.source) {
                    return Err(ValidateError::TopologyMismatch {
                        partition: collective.source,
                        referenced_by: TopologyRef::Collective(collective.id),
                    });
                }
                for participant in &collective.participants {
                    if !partitions.contains(participant) {
                        return Err(ValidateError::TopologyMismatch {
                            partition: *participant,
                            referenced_by: TopologyRef::Collective(collective.id),
                        });
                    }
                }
            }
            ExecutionOperation::Barrier(barrier) => {
                for participant in &barrier.partitions {
                    if !partitions.contains(participant) {
                        return Err(ValidateError::TopologyMismatch {
                            partition: *participant,
                            referenced_by: TopologyRef::Barrier(barrier.id),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

// PLACEMENT

/// Require one placement per value and a nonempty, duplicate-free replica list containing primary.
///
/// Duplicate value declarations fail even when equal, avoiding an ambiguous authoritative record.
fn check_declared_placements(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for (index, placement) in plan.declared_placement.placements.iter().enumerate() {
        let later = &plan.declared_placement.placements[index + 1..];
        if let Some(conflict) = later.iter().find(|p| p.value == placement.value) {
            return Err(ValidateError::ConflictingContracts {
                value: placement.value,
                first: contract_fingerprint(&placement.contract),
                second: contract_fingerprint(&conflict.contract),
            });
        }
        if let PlacementContract::Replicated { primary, replicas } = &placement.contract {
            if replicas.is_empty() {
                return Err(ValidateError::AbsentReplicaSet {
                    value: placement.value,
                    primary: *primary,
                });
            }
            if !replicas.contains(primary) {
                return Err(ValidateError::PrimaryOutsideReplicaSet {
                    value: placement.value,
                    primary: *primary,
                });
            }
            for (position, replica) in replicas.iter().enumerate() {
                if replicas[position + 1..]
                    .iter()
                    .any(|later| later == replica)
                {
                    return Err(ValidateError::RepeatedReplica {
                        value: placement.value,
                        partition: *replica,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Check each supplied partition placement against the full plan contract and copy-holder set.
///
/// Equality includes replica vector order. This is a one-way check: missing per-partition records
/// and repeated equal records within a partition are not rejected here.
fn check_partition_placements(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for partition in &plan.partitions {
        for placement in &partition.placements {
            let declared = placement_for(plan, placement.value);
            let matches_plan = matches!(
                declared,
                Some(declared)
                    if declared.contract == placement.contract
                        && copy_holder(&placement.contract, partition.id)
            );
            if !matches_plan {
                return Err(ValidateError::PartitionContractMismatch {
                    value: placement.value,
                    partition: partition.id,
                });
            }
        }
    }
    Ok(())
}

/// Reject repeated launch IDs within a partition and sharing across partition launch lists.
///
/// This does not compare those lists with graph launch operations or an external launch universe.
fn check_shared_launches(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for (index, partition) in plan.partitions.iter().enumerate() {
        for (position, launch) in partition.launches.iter().enumerate() {
            if partition.launches[position + 1..]
                .iter()
                .any(|later| later == launch)
            {
                return Err(ValidateError::SharedLaunch {
                    launch: *launch,
                    first: partition.id,
                    second: partition.id,
                });
            }
            if let Some(other) = plan.partitions[index + 1..]
                .iter()
                .find(|p| p.launches.contains(launch))
            {
                return Err(ValidateError::SharedLaunch {
                    launch: *launch,
                    first: partition.id,
                    second: other.id,
                });
            }
        }
    }
    Ok(())
}

// COMPLETENESS

/// Check communication declarations; launches and barriers have no value contract to check here.
fn check_completeness(
    plan: &DistributedExecutionPlan,
    launches: &[LaunchId],
    barriers: &[BarrierId],
) -> Result<(), ValidateError> {
    for operation in &plan.graph.operations {
        match operation {
            ExecutionOperation::Transfer(transfer) => {
                check_transfer_completeness(plan, transfer, launches, barriers)?;
            }
            ExecutionOperation::Collective(collective) => {
                check_collective_completeness(plan, collective)?;
            }
            ExecutionOperation::Launch(_) | ExecutionOperation::Barrier(_) => {}
        }
    }
    Ok(())
}

/// Require a declared value placement and positive byte count before collective admission.
fn check_collective_completeness(
    plan: &DistributedExecutionPlan,
    collective: &CollectiveOperation,
) -> Result<(), ValidateError> {
    let reference = OpRef::Collective(collective.id);
    if placement_for(plan, collective.value).is_none() {
        return Err(ValidateError::AbsentOwner {
            value: collective.value,
            reference,
        });
    }
    if collective.byte_count == 0 {
        return Err(ValidateError::AbsentByteContract {
            value: collective.value,
            reference,
            byte_count: 0,
        });
    }
    Ok(())
}

/// Require a placement, ordered nonzero generations, bytes, a consumer, and resolvable boundary.
///
/// Launch IDs come from partition lists and barrier IDs from graph operations. Resolution proves
/// membership only, not that a named launch writes this value or runs on the transfer's source.
/// The source need only be a declared partition; this pass does not prove it holds the value.
/// Equal producer/consumer generations are allowed; only a consumer older than its producer fails.
fn check_transfer_completeness(
    plan: &DistributedExecutionPlan,
    transfer: &TransferOperation,
    launches: &[LaunchId],
    barriers: &[BarrierId],
) -> Result<(), ValidateError> {
    let reference = OpRef::Transfer(transfer.id);

    let Some(placement) = placement_for(plan, transfer.value) else {
        return Err(ValidateError::AbsentOwner {
            value: transfer.value,
            reference,
        });
    };

    if transfer.producer_generation == 0 || transfer.consumer_generation == 0 {
        return Err(ValidateError::AbsentGeneration {
            value: transfer.value,
            reference,
            producer_generation: transfer.producer_generation,
            consumer_generation: transfer.consumer_generation,
        });
    }
    if transfer.consumer_generation < transfer.producer_generation {
        return Err(ValidateError::GenerationOrder {
            value: transfer.value,
            reference,
            producer_generation: transfer.producer_generation,
            consumer_generation: transfer.consumer_generation,
        });
    }

    if transfer.byte_count == 0 {
        return Err(ValidateError::AbsentByteContract {
            value: transfer.value,
            reference,
            byte_count: transfer.byte_count,
        });
    }

    if transfer.completion_boundary.barriers.is_empty()
        && transfer.completion_boundary.launches.is_empty()
    {
        return Err(ValidateError::AbsentCompletionBoundary {
            value: transfer.value,
            reference,
        });
    }

    if transfer.completion_boundary.launches.is_empty() {
        return Err(ValidateError::AbsentProducer {
            value: transfer.value,
            reference,
        });
    }

    // A write-back to a declared holder is useful even if that partition runs no launches.
    // Otherwise the destination needs at least one launch; actual value reads are not inspected.
    let destination_runs_launches = plan
        .partitions
        .iter()
        .any(|partition| partition.id == transfer.destination && !partition.launches.is_empty());
    if !copy_holder(&placement.contract, transfer.destination) && !destination_runs_launches {
        return Err(ValidateError::AbsentConsumer {
            value: transfer.value,
            reference,
            source: transfer.source,
            destination: transfer.destination,
        });
    }

    for barrier in &transfer.completion_boundary.barriers {
        if !barriers.contains(barrier) {
            return Err(ValidateError::DanglingBoundaryReference {
                reference,
                boundary_ref: BoundaryRef::Barrier(*barrier),
            });
        }
    }
    for launch in &transfer.completion_boundary.launches {
        if !launches.contains(launch) {
            return Err(ValidateError::DanglingBoundaryReference {
                reference,
                boundary_ref: BoundaryRef::Launch(*launch),
            });
        }
    }

    Ok(())
}

// MOVE AGREEMENT

/// Compare every pair of movers for one value, including transfer/collective pairs.
///
/// Byte counts must agree across generations. Only transfer pairs are tested for repeated moves;
/// duplicate collectives and equality of element types/layouts are outside this pass.
fn check_mover_agreement(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for (index, operation) in plan.graph.operations.iter().enumerate() {
        let Some((value, byte_count, reference)) = mover(operation) else {
            continue;
        };
        for later in &plan.graph.operations[index + 1..] {
            let Some((later_value, later_byte, later_reference)) = mover(later) else {
                continue;
            };
            if later_value != value {
                continue;
            }
            if later_byte != byte_count {
                return Err(ValidateError::ConflictingByteContract {
                    value,
                    first_byte_count: byte_count,
                    second_byte_count: later_byte,
                    second: later_reference,
                });
            }
            if let (OpRef::Transfer(first), OpRef::Transfer(second)) = (reference, later_reference)
                && identical_move(plan, first, second)
            {
                return Err(ValidateError::RepeatedMove {
                    value,
                    original: first,
                    duplicate: second,
                });
            }
        }
    }
    Ok(())
}

/// Extract value, declared bytes, and tagged identity; launches and barriers return `None`.
fn mover(operation: &ExecutionOperation) -> Option<(SemanticValueId, u64, OpRef)> {
    match operation {
        ExecutionOperation::Transfer(transfer) => Some((
            transfer.value,
            transfer.byte_count,
            OpRef::Transfer(transfer.id),
        )),
        ExecutionOperation::Collective(collective) => Some((
            collective.value,
            collective.byte_count,
            OpRef::Collective(collective.id),
        )),
        ExecutionOperation::Launch(_) | ExecutionOperation::Barrier(_) => None,
    }
}

/// Compare endpoints and generations of the first transfers found under these IDs.
///
/// The caller has already matched values and byte counts. Missing IDs return `false`; other
/// transfer metadata, including completion boundaries, is not compared.
fn identical_move(plan: &DistributedExecutionPlan, first: TransferId, second: TransferId) -> bool {
    let first_transfer = find_transfer(plan, first);
    let second_transfer = find_transfer(plan, second);
    match (first_transfer, second_transfer) {
        (Some(a), Some(b)) => {
            a.source == b.source
                && a.destination == b.destination
                && a.producer_generation == b.producer_generation
                && a.consumer_generation == b.consumer_generation
        }
        _ => false,
    }
}

/// Find the first transfer with this ID in graph order, or `None` if absent.
///
/// Operation-ID uniqueness is assumed by this lookup, not enforced by the gate.
fn find_transfer(plan: &DistributedExecutionPlan, id: TransferId) -> Option<&TransferOperation> {
    plan.graph
        .operations
        .iter()
        .find_map(|operation| match operation {
            ExecutionOperation::Transfer(transfer) if transfer.id == id => Some(transfer),
            _ => None,
        })
}

// CYCLES

/// Reject self-transfers, then search each value's transfer dependency graph independently.
///
/// Graph storage order is not execution order: dependencies come from endpoints and generations,
/// so sorting transfers or inspecting adjacent operations would miss cycles. Collectives do not
/// participate in this cycle relation. Self-moves take precedence over cycles of any length,
/// regardless of which operation appears first in storage.
fn check_cycles(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    let transfers: Vec<&TransferOperation> = plan
        .graph
        .operations
        .iter()
        .filter_map(|operation| match operation {
            ExecutionOperation::Transfer(transfer) => Some(transfer),
            _ => None,
        })
        .collect();

    for transfer in &transfers {
        if transfer.source == transfer.destination {
            return Err(ValidateError::SelfMove {
                value: transfer.value,
                transfer: transfer.id,
            });
        }
    }

    let mut values: Vec<SemanticValueId> = Vec::new();
    for transfer in &transfers {
        if !values.contains(&transfer.value) {
            values.push(transfer.value);
        }
    }
    for value in values {
        let group: Vec<&TransferOperation> = transfers
            .iter()
            .filter(|transfer| transfer.value == value)
            .copied()
            .collect();
        if let Some((first, second)) = directed_cycle(&group) {
            return Err(ValidateError::ValueMoveCycle {
                value,
                first,
                second,
            });
        }
    }
    Ok(())
}

/// Detect a directed cycle in one value's move graph.
///
/// Edge `producer → consumer` when `consumer.source == producer.destination`
/// and `consumer.producer_generation <= producer.consumer_generation`: the copy arrives at the
/// next source with a consumer generation no smaller than that next transfer's producer generation.
/// All transfers must belong to the same value. Returns the first back-edge pair
/// `(active node, active ancestor)`, or `None` if no cycle exists under this relation.
fn directed_cycle(transfers: &[&TransferOperation]) -> Option<(TransferId, TransferId)> {
    let mut colors = vec![0u8; transfers.len()];
    for start in 0..transfers.len() {
        if colors[start] != 0 {
            continue;
        }
        if let Some(back_edge) = visit(start, transfers, &mut colors) {
            return Some(back_edge);
        }
    }
    None
}

/// Depth-first search with colors 0 = unseen, 1 = active, 2 = fully explored.
///
/// `node` and each color index refer to the same transfer slice. Only an edge to an active node
/// closes a cycle; an already explored successor is harmless. Recursion depth can grow with the
/// number of transfers for one value; no explicit depth limit is imposed.
fn visit(
    node: usize,
    transfers: &[&TransferOperation],
    colors: &mut [u8],
) -> Option<(TransferId, TransferId)> {
    colors[node] = 1;
    for (candidate, other) in transfers.iter().enumerate() {
        if colors[candidate] == 2 || !feeds(transfers[node], other) {
            continue;
        }
        if colors[candidate] == 1 {
            return Some((transfers[node].id, other.id));
        }
        if let Some(back_edge) = visit(candidate, transfers, colors) {
            return Some(back_edge);
        }
    }
    colors[node] = 2;
    None
}

/// Potential dependency: delivery reaches the next source at or after its producer generation.
///
/// This comparison is asymmetric, not an intersection test for two generation ranges. A next
/// producer generation beyond the delivered consumer generation breaks this relation, allowing
/// partition reuse at separated generations. The caller groups transfers by value first.
fn feeds(producer: &TransferOperation, consumer: &TransferOperation) -> bool {
    consumer.source == producer.destination
        && consumer.producer_generation <= producer.consumer_generation
}

// COLLECTIVES

/// Admit broadcasts from the declared owner/primary with source membership and list length >= 2.
///
/// Placement existence and positive bytes are guaranteed by the earlier completeness pass.
/// Participant uniqueness is not checked: `[source, source]` meets the length test without naming
/// a distinct consumer. This pass also does not require participants to be declared copy holders.
fn check_collectives(plan: &DistributedExecutionPlan) -> Result<(), ValidateError> {
    for operation in &plan.graph.operations {
        let ExecutionOperation::Collective(collective) = operation else {
            continue;
        };
        // Keep this match exhaustive. A new collective kind must choose its
        // admission policy rather than silently passing.
        match collective.kind {
            CollectiveKind::Broadcast => {
                if !collective.participants.contains(&collective.source) {
                    return Err(ValidateError::UnadmittedCollective {
                        value: collective.value,
                        collective: collective.id,
                        violation: CollectiveViolation::SourceNotParticipant {
                            source: collective.source,
                        },
                    });
                }
                if collective.participants.len() < 2 {
                    return Err(ValidateError::UnadmittedCollective {
                        value: collective.value,
                        collective: collective.id,
                        violation: CollectiveViolation::TooFewParticipants {
                            count: collective.participants.len() as u64,
                        },
                    });
                }
                if let Some(owner) = declared_owner(plan, collective.value)
                    .filter(|owner| *owner != collective.source)
                {
                    return Err(ValidateError::UnadmittedCollective {
                        value: collective.value,
                        collective: collective.id,
                        violation: CollectiveViolation::NotOwnerOriginated {
                            owner,
                            source: collective.source,
                        },
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod validate_tests;
