//! Pure advisory memory reporting by allocation-store owner.
//!
//! These readings are snapshots or policy facts, not allocation guarantees;
//! this module does not allocate, admit partitions, or query a device.

use std::collections::BTreeMap;

use crate::cluster_plan::StoreLocation;
use crate::device_identity::PhysicalDeviceId;
use crate::partition::{MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId};

/// Caller-supplied facts for one partition. Missing budget means no declared
/// limit is known; missing availability means physical pressure is unknown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionFacts {
    pub partition: VirtualDevicePartitionId,
    pub physical_device: Option<PhysicalDeviceId>,
    pub owner: StoreLocation,
    pub budget: Option<MemoryBudget>,
    pub policy_limit: Option<SafePhysicalLimit>,
    pub available_bytes: Option<u64>,
}

/// A single advisory reading, never a promise that an allocation will succeed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryReading {
    UnknownPressure,
    DeclaredLimit(u64),
    AvailableBytes(u64),
}

/// One allocation owner, counted once regardless of its partition count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerGroup {
    pub owner: StoreLocation,
    pub physical_device: Option<PhysicalDeviceId>,
    pub partitions: Vec<VirtualDevicePartitionId>,
    pub memory: MemoryReading,
}

/// Conflicting facts for a shared owner or a repeated partition cannot be
/// represented as a single reliable owner reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupingError {
    ConflictingOwner(StoreLocation),
    DuplicatePartition(VirtualDevicePartitionId),
}

/// Derive groups in owner-key order, preserving input order within each group.
/// Shared-owner facts must agree, including missing values; conflicting
/// snapshots are rejected rather than silently selecting one.
///
/// # Errors
/// Returns an error for conflicting owner facts or a repeated partition id.
pub fn derive_owner_groups(facts: &[PartitionFacts]) -> Result<Vec<OwnerGroup>, GroupingError> {
    let mut owners: BTreeMap<StoreLocation, (&PartitionFacts, Vec<VirtualDevicePartitionId>)> =
        BTreeMap::new();
    let mut partitions = std::collections::BTreeSet::new();
    for fact in facts {
        if !partitions.insert(fact.partition) {
            return Err(GroupingError::DuplicatePartition(fact.partition));
        }
        let (first, members) = owners.entry(fact.owner).or_insert((fact, Vec::new()));
        if first.physical_device != fact.physical_device
            || first.budget != fact.budget
            || first.policy_limit != fact.policy_limit
            || first.available_bytes != fact.available_bytes
        {
            return Err(GroupingError::ConflictingOwner(fact.owner));
        }
        members.push(fact.partition);
    }
    Ok(owners
        .into_iter()
        .map(|(owner, (fact, partitions))| OwnerGroup {
            owner,
            physical_device: fact.physical_device.clone(),
            partitions,
            memory: match (fact.available_bytes, fact.budget, fact.policy_limit) {
                (Some(bytes), _, _) => MemoryReading::AvailableBytes(bytes),
                (None, Some(budget), Some(limit)) => {
                    MemoryReading::DeclaredLimit(budget.bytes().min(limit.get()))
                }
                (None, Some(budget), None) => MemoryReading::DeclaredLimit(budget.bytes()),
                (None, None, _) => MemoryReading::UnknownPressure,
            },
        })
        .collect())
}

#[cfg(test)]
#[path = "owner_groups_test.rs"]
mod tests;
