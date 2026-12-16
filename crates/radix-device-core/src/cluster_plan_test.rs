use super::{
    AllocationGeneration, BufferGeneration, BufferId, BufferIdentity, BufferState, BufferVersion,
    ClusterPlacement, CompletionId, ElementRange, HaloPlan, JobId, OwnershipMap,
    PartitionPlacement, StoreId, VersionedRange, WorkerId, WorkerIdentity, WorkerIncarnation,
    WorkerResourceRef,
};
use crate::partition::VirtualDevicePartitionId;

fn job(value: u8) -> JobId {
    JobId::new([value; 16])
}

fn worker(value: u8) -> WorkerIdentity {
    WorkerIdentity::new(
        WorkerId::new(u64::from(value)),
        WorkerIncarnation::new([value; 16]),
    )
}

fn six_partition_placement(shared_pairs: bool) -> ClusterPlacement {
    let partitions = (0_u64..6)
        .map(|index| {
            let group = u8::try_from(index / 2).expect("three worker groups");
            let partition = VirtualDevicePartitionId::new(index);
            let store = if shared_pairs { index / 2 } else { index };
            PartitionPlacement::new(partition, worker(group), StoreId::new(store))
        })
        .collect();
    ClusterPlacement::new(job(7), partitions).expect("valid placement")
}

fn current_owner_ranges(map: &OwnershipMap, version: BufferVersion) -> Vec<VersionedRange> {
    map.ranges()
        .iter()
        .filter(|owned| !owned.range().is_empty())
        .map(|owned| VersionedRange::new(owned.store(), owned.range(), version))
        .collect()
}

fn state(
    placement: &ClusterPlacement,
    map: OwnershipMap,
    version: BufferVersion,
    version_ready: Option<CompletionId>,
    valid_ranges: Vec<VersionedRange>,
) -> BufferState {
    BufferState::new(
        BufferIdentity::new(placement.job(), BufferId::new(42), BufferGeneration::new(3)),
        4,
        version,
        version_ready,
        map,
        valid_ranges,
        placement,
    )
    .expect("valid buffer state")
}

fn plan_for(placement: &ClusterPlacement, element_count: u64, version: BufferVersion) -> HaloPlan {
    let map = OwnershipMap::contiguous(element_count, placement).expect("ownership map");
    let valid = current_owner_ranges(&map, version);
    state(placement, map, version, None, valid)
        .plan_halos(1)
        .expect("halo plan")
}

#[test]
fn uneven_six_partition_plan_matches_the_pinned_private_store_payload() {
    let placement = six_partition_placement(false);
    let plan = plan_for(&placement, 1031, BufferVersion::new(1));
    let ownership: Vec<_> = plan
        .transfers()
        .iter()
        .map(|transfer| transfer.range())
        .collect();
    assert_eq!(
        ownership,
        [
            ElementRange::new(171, 172).expect("range"),
            ElementRange::new(172, 173).expect("range"),
            ElementRange::new(343, 344).expect("range"),
            ElementRange::new(344, 345).expect("range"),
            ElementRange::new(515, 516).expect("range"),
            ElementRange::new(516, 517).expect("range"),
            ElementRange::new(687, 688).expect("range"),
            ElementRange::new(688, 689).expect("range"),
            ElementRange::new(859, 860).expect("range"),
            ElementRange::new(860, 861).expect("range"),
        ]
    );
    assert_eq!(plan.transfers().len(), 10);
    assert_eq!(
        plan.transfers()
            .iter()
            .map(|transfer| transfer.bytes())
            .sum::<u64>(),
        40
    );
    let cross_worker_bytes: u64 = plan
        .transfers()
        .iter()
        .filter(|transfer| transfer.source().worker() != transfer.destination().worker())
        .map(|transfer| transfer.bytes())
        .sum();
    assert_eq!(cross_worker_bytes, 16);
    assert_eq!(40 - cross_worker_bytes, 24);
    assert!(
        plan.transfers()
            .iter()
            .all(|transfer| transfer.source() != transfer.destination())
    );
}

#[test]
fn quotient_remainder_ownership_is_sorted_and_covers_the_whole_extent() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(1031, &placement).expect("ownership map");
    let ranges: Vec<_> = map
        .ranges()
        .iter()
        .map(|owned| (owned.range().start(), owned.range().end()))
        .collect();
    assert_eq!(
        ranges,
        [
            (0, 172),
            (172, 344),
            (344, 516),
            (516, 688),
            (688, 860),
            (860, 1031),
        ]
    );
    assert_eq!(
        map.owner_at(0).map(|owner| owner.partition()),
        Some(VirtualDevicePartitionId::new(0))
    );
    assert_eq!(
        map.owner_at(1030).map(|owner| owner.partition()),
        Some(VirtualDevicePartitionId::new(5))
    );
    assert!(map.owner_at(1031).is_none());
}

#[test]
fn empty_owners_remain_in_the_map_and_never_source_or_receive_transfers() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(5, &placement).expect("ownership map");
    let ranges: Vec<_> = map
        .ranges()
        .iter()
        .map(|owned| (owned.range().start(), owned.range().end()))
        .collect();
    assert_eq!(ranges, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 5)]);
    let plan = plan_for(&placement, 5, BufferVersion::new(1));
    assert_eq!(plan.transfers().len(), 8);
    assert_eq!(
        plan.transfers()
            .iter()
            .map(|transfer| transfer.bytes())
            .sum::<u64>(),
        32
    );
    assert!(plan.transfers().iter().all(|transfer| {
        !transfer
            .consumers()
            .contains(&VirtualDevicePartitionId::new(5))
    }));
    assert!(
        plan.dependencies_for(VirtualDevicePartitionId::new(5))
            .expect("empty owner has an empty dependency record")
            .is_empty()
    );
}

#[test]
fn shared_store_groups_suppress_their_internal_copies() {
    let placement = six_partition_placement(true);
    let plan = plan_for(&placement, 1031, BufferVersion::new(2));
    assert_eq!(plan.transfers().len(), 4);
    assert_eq!(
        plan.transfers()
            .iter()
            .map(|transfer| transfer.bytes())
            .sum::<u64>(),
        16
    );
    assert!(plan.transfers().iter().all(|transfer| {
        transfer.source().worker() != transfer.destination().worker()
            && transfer.source() != transfer.destination()
    }));
}

#[test]
fn current_halo_versions_are_reused_but_stale_copies_are_refreshed() {
    let placement = ClusterPlacement::new(
        job(4),
        vec![
            PartitionPlacement::new(VirtualDevicePartitionId::new(0), worker(0), StoreId::new(0)),
            PartitionPlacement::new(VirtualDevicePartitionId::new(1), worker(1), StoreId::new(1)),
        ],
    )
    .expect("valid placement");
    let version = BufferVersion::new(8);
    let map = OwnershipMap::contiguous(8, &placement).expect("ownership map");
    let current = current_owner_ranges(&map, version);
    let left_owner = map.ranges()[0];
    let right_owner = map.ranges()[1];
    let mut valid = current;
    valid.push(VersionedRange::new(
        left_owner.store(),
        ElementRange::new(4, 5).expect("range"),
        version,
    ));
    valid.push(VersionedRange::new(
        right_owner.store(),
        ElementRange::new(3, 4).expect("range"),
        BufferVersion::new(7),
    ));
    let buffer = state(&placement, map, version, None, valid);
    let plan = buffer.plan_halos(1).expect("halo plan");
    assert_eq!(plan.transfers().len(), 1);
    assert_eq!(plan.transfers()[0].source(), left_owner.store());
    assert_eq!(plan.transfers()[0].destination(), right_owner.store());
    assert_eq!(
        plan.transfers()[0].range(),
        ElementRange::new(3, 4).expect("range")
    );
}

#[test]
fn transfer_ids_are_partition_dependencies_and_wait_for_the_producer() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(1031, &placement).expect("ownership map");
    let version = BufferVersion::new(9);
    let ready = CompletionId::new(91);
    let valid = current_owner_ranges(&map, version);
    let plan = state(&placement, map, version, Some(ready), valid)
        .plan_halos(1)
        .expect("halo plan");
    assert!(
        plan.transfers()
            .iter()
            .all(|transfer| transfer.after() == [ready])
    );
    assert_eq!(plan.dependencies().len(), 6);
    for (index, dependency) in plan.dependencies().iter().enumerate() {
        assert_eq!(
            dependency.partition(),
            VirtualDevicePartitionId::new(u64::try_from(index).expect("six partitions"))
        );
        assert_eq!(
            dependency.transfers().len(),
            if index == 0 || index == 5 { 1 } else { 2 }
        );
        assert!(dependency.transfers().iter().all(|transfer_id| {
            plan.transfers().iter().any(|transfer| {
                transfer.id() == *transfer_id
                    && transfer.consumers().contains(&dependency.partition())
            })
        }));
    }
}

#[test]
fn stale_owner_version_is_rejected_before_a_plan_is_returned() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(1031, &placement).expect("ownership map");
    let stale_ranges = current_owner_ranges(&map, BufferVersion::new(4));
    let buffer = state(&placement, map, BufferVersion::new(5), None, stale_ranges);
    let error = buffer.plan_halos(1).expect_err("stale owner must fail");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(error.has_arg("version", "5"));
}

#[test]
fn a_reused_buffer_id_with_an_old_generation_is_rejected() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(5, &placement).expect("ownership map");
    let version = BufferVersion::new(1);
    let valid = current_owner_ranges(&map, version);
    let buffer = state(&placement, map, version, None, valid);
    let stale = BufferIdentity::new(placement.job(), BufferId::new(42), BufferGeneration::new(2));
    assert_eq!(
        buffer
            .validate_identity(stale)
            .expect_err("old generation must fail")
            .code,
        "E_DEVICE_INVALID_HANDLE"
    );
}

#[test]
fn buffer_state_rejects_foreign_jobs_invalid_ranges_and_unknown_stores() {
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(1031, &placement).expect("ownership map");
    let valid = current_owner_ranges(&map, BufferVersion::new(1));
    let foreign = BufferIdentity::new(job(8), BufferId::new(42), BufferGeneration::new(3));
    let foreign_error = BufferState::new(
        foreign,
        4,
        BufferVersion::new(1),
        None,
        map.clone(),
        valid.clone(),
        &placement,
    )
    .expect_err("foreign job must fail");
    assert_eq!(foreign_error.code, "E_INVALID_ARGS");

    let bad_range = VersionedRange::new(
        map.ranges()[0].store(),
        ElementRange::new(1030, 1032).expect("well-formed but out of bounds"),
        BufferVersion::new(1),
    );
    let range_error = BufferState::new(
        BufferIdentity::new(job(7), BufferId::new(42), BufferGeneration::new(3)),
        4,
        BufferVersion::new(1),
        None,
        map.clone(),
        vec![bad_range],
        &placement,
    )
    .expect_err("out-of-bounds validity must fail");
    assert_eq!(range_error.code, "E_INVALID_ARGS");

    let foreign_store = VersionedRange::new(
        super::StoreLocation::new(worker(9), StoreId::new(99)),
        map.ranges()[0].range(),
        BufferVersion::new(1),
    );
    let store_error = BufferState::new(
        BufferIdentity::new(job(7), BufferId::new(42), BufferGeneration::new(3)),
        4,
        BufferVersion::new(1),
        None,
        map,
        vec![foreign_store],
        &placement,
    )
    .expect_err("unknown store must fail");
    assert_eq!(store_error.code, "E_DEVICE_INVALID_HANDLE");
}

#[test]
fn placement_rejects_duplicate_partition_ids_and_empty_placements() {
    let duplicate = ClusterPlacement::new(
        job(1),
        vec![
            PartitionPlacement::new(VirtualDevicePartitionId::new(3), worker(0), StoreId::new(0)),
            PartitionPlacement::new(VirtualDevicePartitionId::new(3), worker(1), StoreId::new(1)),
        ],
    )
    .expect_err("duplicate partition must fail");
    assert_eq!(duplicate.code, "E_INVALID_ARGS");
    let empty = ClusterPlacement::new(job(1), Vec::new()).expect_err("empty placement must fail");
    assert_eq!(empty.code, "E_INVALID_ARGS");
}

#[test]
fn resource_refs_reject_foreign_jobs_old_incarnations_and_stale_allocations() {
    let placement = six_partition_placement(false);
    let expected_worker = worker(0);
    let expected_generation = AllocationGeneration::new(12);
    let resource =
        WorkerResourceRef::new(placement.job(), expected_worker, 55, expected_generation);
    placement
        .validate_resource_ref(resource, expected_worker, expected_generation)
        .expect("live resource reference");

    let foreign_job = WorkerResourceRef::new(job(2), expected_worker, 55, expected_generation);
    assert_eq!(
        placement
            .validate_resource_ref(foreign_job, expected_worker, expected_generation)
            .expect_err("foreign job")
            .code,
        "E_DEVICE_INVALID_HANDLE"
    );
    let stale_worker = worker(8);
    let stale_incarnation =
        WorkerIdentity::new(expected_worker.id(), WorkerIncarnation::new([99; 16]));
    let stale_incarnation_ref =
        WorkerResourceRef::new(placement.job(), stale_incarnation, 55, expected_generation);
    assert_ne!(stale_worker, stale_incarnation);
    assert_eq!(
        placement
            .validate_resource_ref(stale_incarnation_ref, expected_worker, expected_generation)
            .expect_err("old process incarnation")
            .code,
        "E_DEVICE_INVALID_HANDLE"
    );
    let stale_allocation = WorkerResourceRef::new(
        placement.job(),
        expected_worker,
        55,
        AllocationGeneration::new(11),
    );
    assert_eq!(
        placement
            .validate_resource_ref(stale_allocation, expected_worker, expected_generation)
            .expect_err("old allocation")
            .code,
        "E_DEVICE_INVALID_HANDLE"
    );
}

#[test]
fn reversed_ranges_and_zero_element_width_are_rejected() {
    assert_eq!(
        ElementRange::new(9, 8).expect_err("reversed range").code,
        "E_INVALID_ARGS"
    );
    let placement = six_partition_placement(false);
    let map = OwnershipMap::contiguous(5, &placement).expect("ownership map");
    let valid = current_owner_ranges(&map, BufferVersion::new(1));
    let error = BufferState::new(
        BufferIdentity::new(job(7), BufferId::new(2), BufferGeneration::new(0)),
        0,
        BufferVersion::new(1),
        None,
        map,
        valid,
        &placement,
    )
    .expect_err("zero element size");
    assert_eq!(error.code, "E_INVALID_ARGS");
}
