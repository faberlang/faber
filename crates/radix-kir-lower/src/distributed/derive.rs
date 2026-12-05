//! Deterministic construction of logical partitions and communication declarations.
//!
//! [`derive`] reads a single-device `DeviceProgram` and declared `PlacementFact` rows, returning
//! owned partition records and an execution graph. The caller assembles plan-level placement,
//! constraints, objectives, and version separately. All buffer/value/type IDs must come from the
//! matching program and semantic tables; no physical device identity or capability is consulted.
//!
//! Construction preserves program, registry first-reference, and fact order where relevant;
//! partition IDs and copy sets are sorted. Identical ordered inputs yield identical output, not
//! necessarily identical output after declaration reordering. Launch placement is a fixed
//! first-resource rule, not an optimizer or a physical scheduler.
//!
//! There is no error channel: malformed inputs use documented first-match/default behavior and
//! can produce an inconsistent plan. Validate the source program and declarations, then the
//! assembled plan through `distributed::validate`; plan-local validation cannot reconstruct
//! omitted source facts. Generated operation ordinals must fit `u32`. All work is in host memory,
//! without diagnostic emission, I/O, device allocation, or submission.

use crate::device_program::{BufferId, DeviceProgram, LaunchId, LaunchUnit};
use crate::distributed::types::{
    BarrierId, BarrierOperation, CollectiveId, CollectiveOperation, DeviceProgramPartition,
    DistributedExecutionGraph, ExecutionCommitBoundary, ExecutionOperation, LaunchOperation,
    LogicalPlacement, PartitionId, PlacementContract, PlacementFact, ResultRef, TransferDirection,
    TransferId, TransferOperation, TransportPath,
};
use radix_mir::MirType;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::layout::MirTensorStorageLayout;

/// Deterministically derive the per-device partitions and the upper execution
/// graph for one semantic program + declared placement facts.
///
/// Returns the partition list (ascending by partition id) and the execution
/// graph. The caller wraps them in a `DistributedExecutionPlan` together
/// with the declared placement records (constraints/objectives ride the plan,
/// not the derivation input). The source program is borrowed and unchanged; this function
/// neither validates nor returns evidence of successful validation.
///
/// Supply one coherent fact per declared buffer/value, nonzero byte/version contracts for moves,
/// and replica sets containing their primary. Duplicate buffer facts use the first fact for
/// resource lookup but still contribute partition/placement rows. An invalid kernel index is
/// treated as a resource-less launch, not reported. With no facts the partition list is empty,
/// yet graph launches use `PartitionId(0)`; use `synthesize` for a one-partition wrapper.
///
/// # Derivation rules (deterministic)
///
/// 1. **Partition universe** — owners and listed replicas, ascending and deduplicated. A
///    replicated primary is not added separately: it must occur in the replica list. The
///    smallest partition is the fallback owner for undeclared buffers, or zero if none exist.
/// 2. **Launch placement** — a launch runs on the partition owning its first
///    write resource's buffer; a launch without a write resource runs on the
///    owner of its first resource's buffer; a resource-less launch runs on
///    the default owner.
/// 3. **Cross-partition references** — a launch on a partition that holds
///    **no copy** of a buffer emits one transfer: reads move
///    `owner → launch partition`, writes move `launch partition → owner` (a
///    read-write cross reference emits both). Partitions holding a copy
///    (the owner, or any replica under an explicit replication contract)
///    need no transfer — copies are local by contract. Transfers are
///    deduplicated per `(buffer, version, source, destination)`. The byte
///    count is the value's **declared** byte contract — never invented. A
///    buffer with no declared fact yields no transfer. The plan-only validator cannot detect
///    that omitted move without the source program; callers must establish source completeness.
/// 4. **Replicated values** — for each replicated registry buffer, participants are the union
///    of declared replicas and referencing launch partitions. Two or more distinct participants
///    emit one [`CollectiveOperation`] broadcast from the primary, even if some replicas run
///    no launch. This declares replication; it does not perform the component copies.
/// 5. **Barriers** — one barrier per declared result row at its commit
///    boundary, with the participant partition set (every partition holding
///    or referencing the result's buffer).
/// 6. **Completion boundaries** — a transfer's boundary references the
///    result barriers of the moved `(buffer, version)` and its first writing launch, if any.
///    No matching producer yields an empty launch list. The graph's boundary lists every result
///    barrier and deduplicates result-producing launches in result order.
///
/// Operation storage order is launches, transfers, broadcasts, then barriers. It is a stable
/// representation order, not an executable instruction stream: transfers needed by a launch
/// can appear after that launch record.
///
/// # Panics
///
/// In overflow-checking builds, transfer/collective ordinal increments panic if their `u32`
/// counters overflow. Result indices are cast to `u32` for barrier IDs without a checked error;
/// callers must keep generated operation counts within that identity space.
#[must_use]
pub fn derive(
    program: &DeviceProgram,
    facts: &[PlacementFact],
) -> (Vec<DeviceProgramPartition>, DistributedExecutionGraph) {
    let partition_ids = declared_partition_ids(facts);
    let default_owner = partition_ids.first().copied().unwrap_or(PartitionId(0));

    // Cache resource order once: placement and communication must agree on the same access
    // facts, and each parallel vector is indexed by program launch position, not LaunchId.
    let launch_resources: Vec<Vec<(BufferId, u32, MirType, MirKernelResourceAccess)>> = program
        .launches
        .iter()
        .map(|launch| launch_resources(program, launch))
        .collect();

    // Launch → partition assignment, parallel to `program.launches`.
    let mut launch_partitions: Vec<PartitionId> = Vec::with_capacity(program.launches.len());
    for resources in &launch_resources {
        launch_partitions.push(launch_partition(facts, default_owner, resources));
    }

    // 1. Partitions (ascending partition id).
    let partitions = build_partitions(
        &partition_ids,
        default_owner,
        facts,
        program,
        &launch_partitions,
    );

    // 2. Execution graph.
    let mut operations: Vec<ExecutionOperation> = Vec::new();

    // Result → barrier map, in program result order (barrier ids assigned
    // before the transfers so completion boundaries can reference them).
    let mut result_barrier_ids: Vec<(BufferId, u32, BarrierId)> = Vec::new();
    for (index, result) in program.results.iter().enumerate() {
        result_barrier_ids.push((
            result.buffer.id,
            result.version.version,
            #[expect(
                clippy::cast_possible_truncation,
                reason = "BarrierId is a u32 ordinal by design; result-row indices are far below u32::MAX"
            )]
            BarrierId(index as u32),
        ));
    }

    // Launches, in program order.
    for (index, launch) in program.launches.iter().enumerate() {
        operations.push(ExecutionOperation::Launch(LaunchOperation {
            launch: launch.id,
            partition: launch_partitions[index],
        }));
    }

    // Transfers, in registry order (buffer first-reference order) × program
    // launch order, deduplicated per (buffer, version, source, destination).
    append_transfers(
        facts,
        default_owner,
        program,
        &launch_partitions,
        &launch_resources,
        &result_barrier_ids,
        &mut operations,
    );

    // Collectives (one broadcast per replicated value) and barriers (one per
    // result row at its declared commit boundary).
    append_collectives_and_barriers(
        facts,
        default_owner,
        program,
        &launch_partitions,
        &launch_resources,
        &mut operations,
    );

    // Graph-level declared commit boundary.
    let mut boundary_launches: Vec<LaunchId> = Vec::new();
    for result in &program.results {
        push_launch(&mut boundary_launches, result.produced_by);
    }
    let graph = DistributedExecutionGraph {
        operations,
        commit_boundary: ExecutionCommitBoundary {
            barriers: result_barrier_ids.iter().map(|(_, _, id)| *id).collect(),
            launches: boundary_launches,
        },
    };

    (partitions, graph)
}

/// Build membership for sorted declared IDs using a launch-position-aligned assignment vector.
/// Buffer/result membership describes declared copies, not every remotely referenced buffer;
/// communication operations account for those remote accesses separately.
fn build_partitions(
    partition_ids: &[PartitionId],
    default_owner: PartitionId,
    facts: &[PlacementFact],
    program: &DeviceProgram,
    launch_partitions: &[PartitionId],
) -> Vec<DeviceProgramPartition> {
    let registry = program.buffer_registry();
    let mut partitions: Vec<DeviceProgramPartition> = Vec::with_capacity(partition_ids.len());
    for &id in partition_ids {
        let mut launches: Vec<LaunchId> = Vec::new();
        let mut kernels: Vec<usize> = Vec::new();
        for (index, launch) in program.launches.iter().enumerate() {
            if launch_partitions[index] == id {
                launches.push(launch.id);
                kernels.push(launch.kernel_index);
            }
        }
        kernels.sort_unstable();
        kernels.dedup();

        let mut buffers: Vec<BufferId> = registry
            .buffers
            .iter()
            .filter(|entry| buffer_copies(facts, default_owner, entry.identity.id).contains(&id))
            .map(|entry| entry.identity.id)
            .collect();
        buffers.sort_unstable();

        let results: Vec<ResultRef> = program
            .results
            .iter()
            .filter(|result| buffer_copies(facts, default_owner, result.buffer.id).contains(&id))
            .map(|result| ResultRef {
                buffer: result.buffer.id,
                version: result.version.version,
                produced_by: result.produced_by,
            })
            .collect();

        let mut placements: Vec<LogicalPlacement> = Vec::new();
        for fact in facts {
            let involves = match &fact.contract {
                PlacementContract::Owned { owner } => *owner == id,
                PlacementContract::Replicated { replicas, .. } => replicas.contains(&id),
            };
            if involves {
                placements.push(LogicalPlacement {
                    value: fact.value,
                    contract: fact.contract.clone(),
                });
            }
        }
        placements.sort_by_key(|placement| placement.value.0);

        partitions.push(DeviceProgramPartition {
            id,
            kernels,
            launches,
            buffers,
            results,
            placements,
        });
    }
    partitions
}

/// Append one transfer per cross-partition reference, deduplicated per
/// `(buffer, version, source, destination)`.
fn append_transfers(
    facts: &[PlacementFact],
    default_owner: PartitionId,
    program: &DeviceProgram,
    launch_partitions: &[PartitionId],
    launch_resources: &[Vec<(BufferId, u32, MirType, MirKernelResourceAccess)>],
    result_barrier_ids: &[(BufferId, u32, BarrierId)],
    operations: &mut Vec<ExecutionOperation>,
) {
    let registry = program.buffer_registry();
    let mut next_transfer_id: u32 = 0;
    let mut seen_transfers: Vec<(BufferId, u32, PartitionId, PartitionId)> = Vec::new();
    for entry in &registry.buffers {
        let buffer = entry.identity.id;
        let Some(fact) = fact_for(facts, buffer) else {
            // There is no value identity or byte contract to put on a move. Do not invent
            // either; source completeness must be established outside this constructor.
            continue;
        };
        let owner = buffer_owner(facts, default_owner, buffer);
        let copies = buffer_copies(facts, default_owner, buffer);
        for launch_index in 0..program.launches.len() {
            let launch_partition = launch_partitions[launch_index];
            if copies.contains(&launch_partition) {
                // The partition already holds a copy (owner, or a replica
                // under an explicit replication contract) — no transfer.
                continue;
            }
            for (referenced, version, element_ty, access) in &launch_resources[launch_index] {
                if *referenced != buffer {
                    continue;
                }
                // Reads move owner → reader; writes move writer → owner; a
                // read-write cross reference emits both moves.
                let moves = match access {
                    MirKernelResourceAccess::Read => vec![(owner, launch_partition)],
                    MirKernelResourceAccess::Write => vec![(launch_partition, owner)],
                    MirKernelResourceAccess::ReadWrite => {
                        vec![(owner, launch_partition), (launch_partition, owner)]
                    }
                };
                for (source, destination) in moves {
                    let key = (buffer, *version, source, destination);
                    if seen_transfers.contains(&key) {
                        continue;
                    }
                    seen_transfers.push(key);
                    let completion_boundary = ExecutionCommitBoundary {
                        barriers: barrier_ids_for(result_barrier_ids, buffer, *version),
                        launches: producing_launch(program, launch_resources, buffer, *version)
                            .into_iter()
                            .collect(),
                    };
                    operations.push(ExecutionOperation::Transfer(TransferOperation {
                        id: TransferId(next_transfer_id),
                        value: fact.value,
                        source,
                        destination,
                        byte_count: fact.byte_count,
                        direction: TransferDirection::BIDI,
                        element_ty: *element_ty,
                        layout: MirTensorStorageLayout::DeviceHandle,
                        path_label: TransportPath::HostStaged,
                        producer_generation: *version,
                        consumer_generation: *version,
                        completion_boundary,
                    }));
                    next_transfer_id += 1;
                }
            }
        }
    }
}

/// Append broadcasts for replicated registry buffers with at least two distinct participants,
/// then one barrier per result row. Participants include idle copy holders, so a replica need
/// not be referenced by a launch to participate. Parallel slices use program launch positions.
fn append_collectives_and_barriers(
    facts: &[PlacementFact],
    default_owner: PartitionId,
    program: &DeviceProgram,
    launch_partitions: &[PartitionId],
    launch_resources: &[Vec<(BufferId, u32, MirType, MirKernelResourceAccess)>],
    operations: &mut Vec<ExecutionOperation>,
) {
    let registry = program.buffer_registry();
    let mut next_collective_id: u32 = 0;
    for entry in &registry.buffers {
        let buffer = entry.identity.id;
        let Some(fact) = fact_for(facts, buffer) else {
            continue;
        };
        let PlacementContract::Replicated {
            primary, replicas, ..
        } = &fact.contract
        else {
            continue;
        };
        let mut participants: Vec<PartitionId> = replicas.clone();
        for launch_index in 0..program.launches.len() {
            if launch_resources[launch_index]
                .iter()
                .any(|(referenced, _, _, _)| *referenced == buffer)
            {
                push_partition(&mut participants, launch_partitions[launch_index]);
            }
        }
        participants.sort_unstable();
        participants.dedup();
        if participants.len() < 2 {
            continue;
        }
        operations.push(ExecutionOperation::Collective(
            CollectiveOperation::broadcast(
                CollectiveId(next_collective_id),
                fact.value,
                *primary,
                participants,
                fact.byte_count,
            ),
        ));
        next_collective_id += 1;
    }

    // Barriers: one per result row at its declared commit boundary.
    for (index, result) in program.results.iter().enumerate() {
        let buffer = result.buffer.id;
        let mut participants: Vec<PartitionId> = buffer_copies(facts, default_owner, buffer);
        for launch_index in 0..program.launches.len() {
            if launch_resources[launch_index]
                .iter()
                .any(|(referenced, _, _, _)| *referenced == buffer)
            {
                push_partition(&mut participants, launch_partitions[launch_index]);
            }
        }
        participants.sort_unstable();
        participants.dedup();
        operations.push(ExecutionOperation::Barrier(BarrierOperation {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "BarrierId is a u32 ordinal by design; result-row indices are far below u32::MAX"
            )]
            id: BarrierId(index as u32),
            partitions: participants,
        }));
    }
}

/// Sorted owners and listed replicas; a replicated primary is included only if listed.
/// Empty facts produce no partition, rather than implicitly creating the fallback owner.
fn declared_partition_ids(facts: &[PlacementFact]) -> Vec<PartitionId> {
    let mut ids: Vec<PartitionId> = Vec::new();
    for fact in facts {
        match &fact.contract {
            PlacementContract::Owned { owner } => push_partition(&mut ids, *owner),
            PlacementContract::Replicated { replicas, .. } => {
                for replica in replicas {
                    push_partition(&mut ids, *replica);
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// The first fact bound to `buffer`, or `None` for undeclared storage.
/// This deterministic fallback does not establish that repeated facts agree.
fn fact_for(facts: &[PlacementFact], buffer: BufferId) -> Option<&PlacementFact> {
    facts.iter().find(|fact| fact.buffer == buffer)
}

/// The authoritative owner of a buffer: its declared owner (or the primary
/// replica of a replicated contract), else the default owner.
fn buffer_owner(
    facts: &[PlacementFact],
    default_owner: PartitionId,
    buffer: BufferId,
) -> PartitionId {
    match fact_for(facts, buffer) {
        Some(fact) => match &fact.contract {
            PlacementContract::Owned { owner } => *owner,
            PlacementContract::Replicated { primary, .. } => *primary,
        },
        None => default_owner,
    }
}

/// Every partition holding a complete copy of a buffer (ascending,
/// deduplicated): the replica set for a replicated contract, the owner
/// otherwise, the default owner when undeclared.
fn buffer_copies(
    facts: &[PlacementFact],
    default_owner: PartitionId,
    buffer: BufferId,
) -> Vec<PartitionId> {
    match fact_for(facts, buffer) {
        Some(fact) => match &fact.contract {
            PlacementContract::Owned { owner } => vec![*owner],
            PlacementContract::Replicated { replicas, .. } => {
                let mut sorted = replicas.clone();
                sorted.sort_unstable();
                sorted.dedup();
                sorted
            }
        },
        None => vec![default_owner],
    }
}

/// Resolve the launch's kernel index and retain resource order for first-write placement.
/// An out-of-range kernel index returns an empty list; source validation must catch it.
fn launch_resources(
    program: &DeviceProgram,
    launch: &LaunchUnit,
) -> Vec<(BufferId, u32, MirType, MirKernelResourceAccess)> {
    let Some(kernel) = program.kernels.get(launch.kernel_index) else {
        return Vec::new();
    };
    kernel
        .resources
        .iter()
        .map(|resource| {
            (
                resource.buffer.id,
                resource.version.version,
                resource.version.element_ty,
                resource.access,
            )
        })
        .collect()
}

/// The partition that runs a launch: the owner of its first write resource,
/// else the owner of its first resource, else the default owner.
fn launch_partition(
    facts: &[PlacementFact],
    default_owner: PartitionId,
    resources: &[(BufferId, u32, MirType, MirKernelResourceAccess)],
) -> PartitionId {
    if let Some(&(buffer, _, _, _)) = resources.iter().find(|(_, _, _, access)| {
        matches!(
            access,
            MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
        )
    }) {
        return buffer_owner(facts, default_owner, buffer);
    }
    if let Some(&(buffer, _, _, _)) = resources.first() {
        return buffer_owner(facts, default_owner, buffer);
    }
    default_owner
}

/// First launch with a write/read-write resource for `(buffer, version)`, or `None`.
/// Registry version numbers, not semantic write-generation counters, drive this lookup.
fn producing_launch(
    program: &DeviceProgram,
    launch_resources: &[Vec<(BufferId, u32, MirType, MirKernelResourceAccess)>],
    buffer: BufferId,
    version: u32,
) -> Option<LaunchId> {
    program
        .launches
        .iter()
        .zip(launch_resources)
        .find(|(_, resources)| {
            resources.iter().any(|(referenced, v, _, access)| {
                *referenced == buffer
                    && *v == version
                    && matches!(
                        access,
                        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                    )
            })
        })
        .map(|(launch, _)| launch.id)
}

/// Every result barrier matching `(buffer, version)`, in result order; empty if unobserved.
/// Multiple observations can share that pair, so this is not a single-barrier lookup.
fn barrier_ids_for(
    result_barrier_ids: &[(BufferId, u32, BarrierId)],
    buffer: BufferId,
    version: u32,
) -> Vec<BarrierId> {
    result_barrier_ids
        .iter()
        .filter(|(b, v, _)| *b == buffer && *v == version)
        .map(|(_, _, id)| *id)
        .collect()
}

/// Push a partition id when absent (order-preserving dedup).
fn push_partition(ids: &mut Vec<PartitionId>, id: PartitionId) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

/// Push a launch id when absent (order-preserving dedup).
fn push_launch(ids: &mut Vec<LaunchId>, id: LaunchId) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}
