use super::*;
use crate::cluster_plan::{StoreId, WorkerId, WorkerIdentity, WorkerIncarnation};

fn fact(partition: u64, store: u64) -> PartitionFacts {
    PartitionFacts {
        partition: VirtualDevicePartitionId::new(partition),
        physical_device: Some(PhysicalDeviceId::cuda("gpu", None)),
        owner: StoreLocation::new(
            WorkerIdentity::new(WorkerId::new(1), WorkerIncarnation::new([0; 16])),
            StoreId::new(store),
        ),
        budget: Some(MemoryBudget::new(100)),
        policy_limit: Some(SafePhysicalLimit::new(80)),
        available_bytes: None,
    }
}

#[test]
fn groups_supplied_owner_facts_advisory_only() {
    let shared = fact(1, 1);
    let mut second = shared.clone();
    second.partition = VirtualDevicePartitionId::new(2);
    let mut private = fact(3, 2);
    private.budget = Some(MemoryBudget::new(40));
    private.policy_limit = Some(SafePhysicalLimit::new(90));
    let mut available = fact(4, 3);
    available.available_bytes = Some(7);
    let mut unknown = fact(5, 4);
    unknown.physical_device = None;
    unknown.budget = None;
    let groups = derive_owner_groups(&[shared, second, private, available, unknown]).unwrap();
    assert_eq!(groups.len(), 4);
    assert_eq!(
        groups[0].partitions,
        [
            VirtualDevicePartitionId::new(1),
            VirtualDevicePartitionId::new(2)
        ]
    );
    assert_eq!(groups[0].memory, MemoryReading::DeclaredLimit(80));
    assert_eq!(groups[1].memory, MemoryReading::DeclaredLimit(40));
    assert_eq!(groups[0].physical_device, groups[1].physical_device);
    assert_eq!(groups[2].memory, MemoryReading::AvailableBytes(7));
    assert_eq!(groups[3].memory, MemoryReading::UnknownPressure);
    assert_eq!(groups[3].physical_device, None);
    assert!(derive_owner_groups(&[]).unwrap().is_empty());
}

#[test]
fn rejects_conflicts_instead_of_guessing() {
    let first = fact(1, 1);
    let mut other = fact(2, 1);
    other.available_bytes = Some(0);
    assert_eq!(
        derive_owner_groups(&[first.clone(), other]),
        Err(GroupingError::ConflictingOwner(first.owner))
    );
    assert_eq!(
        derive_owner_groups(&[first.clone(), first.clone()]),
        Err(GroupingError::DuplicatePartition(first.partition))
    );
}
