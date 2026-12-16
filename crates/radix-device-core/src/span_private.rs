//! Adapters from the local spanning runtime's allocation facts to the shared
//! cluster ownership and halo planner.

use super::Logical;
use crate::cluster_plan::{
    BufferGeneration, BufferId, BufferIdentity, BufferState, BufferVersion, ClusterPlacement,
    ElementRange, JobId, OwnershipMap, PartitionPlacement, StoreId, VersionedRange, WorkerId,
    WorkerIdentity, WorkerIncarnation,
};
use crate::error::{HostError, HostResult};
use crate::partition::VirtualDevicePartitionId;
use crate::runtime::Layout;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// One local spanning-runtime job identity. The sequence is unique within the
/// process; the process id separates jobs created by other local processes.
pub(super) fn fresh_job_id() -> HostResult<JobId> {
    let sequence = NEXT_JOB_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| HostError::internal("local planner job identity space exhausted"))?;
    let mut bytes = [0_u8; 16];
    bytes[..4].copy_from_slice(&std::process::id().to_le_bytes());
    bytes[8..].copy_from_slice(&sequence.to_le_bytes());
    Ok(JobId::new(bytes))
}

/// Stable local placement for the private children of one spanning runtime.
/// Each child is a distinct storage owner in this process.
pub(super) fn local_placement(job: JobId, children: usize) -> HostResult<ClusterPlacement> {
    if children == 0 {
        return Err(HostError::invalid_args(
            "private ownership needs at least one child store",
        ));
    }
    let mut incarnation = [0_u8; 16];
    incarnation[..4].copy_from_slice(&std::process::id().to_le_bytes());
    let worker = WorkerIdentity::new(WorkerId::new(0), WorkerIncarnation::new(incarnation));
    let mut partitions = Vec::with_capacity(children);
    for index in 0..children {
        let partition = u64::try_from(index)
            .map_err(|_| HostError::invalid_args("private partition index overflows"))?;
        let store = partition
            .checked_add(1)
            .ok_or_else(|| HostError::invalid_args("private store id overflows"))?;
        partitions.push(PartitionPlacement::new(
            VirtualDevicePartitionId::new(partition),
            worker,
            StoreId::new(store),
        ));
    }
    ClusterPlacement::new(job, partitions)
}

/// Validate one logical buffer's byte allocation and current-range record
/// against the generic element ownership map.
pub(super) fn buffer_state<H>(
    job: JobId,
    id: u64,
    logical: &Logical<H>,
    element_bytes: u64,
    placement: &ClusterPlacement,
) -> HostResult<BufferState> {
    if element_bytes == 0 || !logical.len_bytes.is_multiple_of(element_bytes) {
        return Err(HostError::invalid_args(
            "private buffer size is not a whole number of elements",
        )
        .with_arg("refusal", "private_buffer_element_extent"));
    }
    if logical.owned.len() != placement.partitions().len()
        || logical.residency.extent.len() != placement.partitions().len()
        || logical.residency.valid.len() != placement.partitions().len()
    {
        return Err(HostError::invalid_args(
            "private buffer ownership does not match the open partitions",
        )
        .with_arg("refusal", "private_buffer_partition_count"));
    }

    let elements = logical.len_bytes / element_bytes;
    let ownership = OwnershipMap::contiguous(elements, placement)?;
    let mut valid = Vec::new();
    for (index, owner) in ownership.ranges().iter().enumerate() {
        let expected = (
            owner
                .range()
                .start()
                .checked_mul(element_bytes)
                .ok_or_else(|| HostError::invalid_args("private owner start overflows"))?,
            owner
                .range()
                .end()
                .checked_mul(element_bytes)
                .ok_or_else(|| HostError::invalid_args("private owner end overflows"))?,
        );
        if matches!(logical.layout, Layout::Slab(_)) && logical.owned[index] != expected {
            return Err(HostError::invalid_args(
                "private allocation owner ranges differ from generic contiguous placement",
            )
            .with_arg("refusal", "private_owner_range_mismatch")
            .with_arg("partition", index.to_string()));
        }
        let (extent_start, extent_end) = logical.residency.extent[index];
        if extent_start > expected.0
            || extent_end < expected.1
            || extent_end > logical.len_bytes
            || !extent_start.is_multiple_of(element_bytes)
            || !extent_end.is_multiple_of(element_bytes)
        {
            return Err(HostError::invalid_args(
                "private allocation extent does not contain its aligned owner range",
            )
            .with_arg("refusal", "private_extent_invalid")
            .with_arg("partition", index.to_string()));
        }
        let store = owner.store();
        for &(start, end) in logical.residency.valid[index].ranges() {
            if start < extent_start
                || end > extent_end
                || !start.is_multiple_of(element_bytes)
                || !end.is_multiple_of(element_bytes)
            {
                return Err(HostError::invalid_args(
                    "private validity range exceeds or misaligns its allocation extent",
                )
                .with_arg("refusal", "private_valid_range_invalid")
                .with_arg("partition", index.to_string()));
            }
            valid.push(VersionedRange::new(
                store,
                ElementRange::new(start / element_bytes, end / element_bytes)?,
                BufferVersion::new(logical.residency.version),
            ));
        }
    }

    BufferState::new(
        BufferIdentity::new(job, BufferId::new(id), BufferGeneration::new(0)),
        element_bytes,
        BufferVersion::new(logical.residency.version),
        None,
        ownership,
        valid,
        placement,
    )
}

/// A generic halo plan expressed as local child indices and global byte ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WindowCopy {
    pub from: usize,
    pub to: usize,
    pub global_offset: u64,
    pub len: u64,
}

/// Ask the shared ownership planner for the missing destination halos.
pub(super) fn plan_halos(
    state: &BufferState,
    element_bytes: u64,
    radius: u64,
) -> HostResult<Vec<WindowCopy>> {
    let plan = state.plan_halos(radius)?;
    plan.transfers()
        .iter()
        .map(|transfer| {
            let from = usize::try_from(
                transfer
                    .source()
                    .store()
                    .get()
                    .checked_sub(1)
                    .ok_or_else(|| HostError::internal("planner source store id is zero"))?,
            )
            .map_err(|_| HostError::invalid_args("planner source store index overflows"))?;
            let to = usize::try_from(
                transfer
                    .destination()
                    .store()
                    .get()
                    .checked_sub(1)
                    .ok_or_else(|| HostError::internal("planner destination store id is zero"))?,
            )
            .map_err(|_| HostError::invalid_args("planner destination store index overflows"))?;
            let range = transfer.range();
            let global_offset = range
                .start()
                .checked_mul(element_bytes)
                .ok_or_else(|| HostError::invalid_args("halo offset overflows"))?;
            let len = range
                .len()
                .checked_mul(element_bytes)
                .ok_or_else(|| HostError::invalid_args("halo length overflows"))?;
            Ok(WindowCopy {
                from,
                to,
                global_offset,
                len,
            })
        })
        .collect()
}

/// Convert one global halo copy to the source and destination allocation
/// offsets after checking both allocations cover the complete range.
pub(super) fn local_copy_offsets(
    copy: WindowCopy,
    source_extent: (u64, u64),
    destination_extent: (u64, u64),
) -> HostResult<(u64, u64)> {
    let end = copy
        .global_offset
        .checked_add(copy.len)
        .ok_or_else(|| HostError::invalid_args("halo copy range overflows"))?;
    let source_offset = copy
        .global_offset
        .checked_sub(source_extent.0)
        .filter(|_| end <= source_extent.1)
        .ok_or_else(|| {
            HostError::invalid_args("halo source allocation does not contain the planned range")
                .with_arg("refusal", "private_halo_source_out_of_extent")
        })?;
    let destination_offset = copy
        .global_offset
        .checked_sub(destination_extent.0)
        .filter(|_| end <= destination_extent.1)
        .ok_or_else(|| {
            HostError::invalid_args(
                "halo destination allocation does not contain the planned range",
            )
            .with_arg("refusal", "private_halo_destination_out_of_extent")
        })?;
    Ok((source_offset, destination_offset))
}

/// A resource read is conservatively covered by the largest absolute fixed
/// offset. Lane bounds still run in the generated kernel.
pub(super) fn read_radius(binding: &crate::runtime::PartitionBinding) -> HostResult<u64> {
    let Some((minimum, maximum)) = binding.read_offsets else {
        return Ok(0);
    };
    if minimum > maximum {
        return Err(
            HostError::invalid_args("private lane read offsets are reversed")
                .with_arg("refusal", "private_read_footprint_invalid"),
        );
    }
    Ok(minimum.unsigned_abs().max(maximum.unsigned_abs()))
}
