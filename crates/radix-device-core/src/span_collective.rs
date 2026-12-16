//! Exact private-owner i32 collective. Arithmetic stays on the devices:
//! each owner emits one i64 partial, only those scalar partials move, and
//! child zero applies the single checked i32 store. No field is gathered.

use super::{LaunchMode, SpanningRuntime, WindowTransfer, lane_range_bytes, private};
use crate::device_handle::DeviceHandle;
use crate::error::{HostError, HostResult};
use crate::runtime::{
    Arg, BufferWindow, DeviceRuntime, LaunchGeometry, LaunchId, LaunchWindow, ModuleId,
    SpanSyncKind,
};

const PARTIAL: &str = "faber_private_sum_i32_partial";
const COMBINE: &str = "faber_private_sum_i32_combine";
const SLOT_BYTES: u64 = 16;

struct SumOwner {
    start: u64,
    end: u64,
    origin_bytes: u64,
    extent_bytes: u64,
}

#[derive(Clone)]
pub(super) struct SumScratch {
    pub(super) partials: DeviceHandle,
    pub(super) status: DeviceHandle,
}

impl SpanningRuntime {
    fn private_sum_owners(
        &self,
        source: u64,
        destination: u64,
        elements: u64,
    ) -> HostResult<Vec<SumOwner>> {
        if source == destination || elements > u64::from(u32::MAX) {
            return Err(
                HostError::invalid_args("private sum exceeds its exact i64 contract")
                    .with_arg("refusal", "private_sum_i32_extent_invalid"),
            );
        }
        let source_id = source;
        let source = self.logical(source_id)?;
        let destination = self.logical(destination)?;
        if source.len_bytes != elements * 4 || destination.len_bytes != 4 {
            return Err(HostError::invalid_args(
                "private sum requires a dense i32 source and one i32 destination",
            )
            .with_arg("refusal", "private_sum_i32_shape_invalid"));
        }
        if destination
            .handles
            .as_slice()
            .first()
            .is_none_or(Option::is_none)
            || destination.residency.extent[0] != (0, 4)
        {
            return Err(HostError::invalid_args(
                "private sum destination is not held by the coordinator",
            )
            .with_arg("refusal", "private_sum_i32_destination_invalid"));
        }
        let placement = private::local_placement(self.planner_job, self.children.len())?;
        let state = private::buffer_state(self.planner_job, source_id, source, 4, &placement)?;
        // The same planner validates current owner versions for a point-read
        // collective and a radius-zero LaneGrid. No separate ownership law.
        private::plan_halos(&state, 4, 0)
            .map_err(|error| error.with_arg("refusal", "private_sum_i32_owner_stale"))?;
        state
            .ownership()
            .ranges()
            .iter()
            .enumerate()
            .map(|(child, owner)| {
                let start = owner.range().start();
                let end = owner.range().end();
                let extent = source.residency.extent[child];
                Ok(SumOwner {
                    start,
                    end,
                    origin_bytes: extent.0,
                    extent_bytes: extent.1 - extent.0,
                })
            })
            .collect()
    }

    pub(super) fn launch_private_sum_i32(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        source_position: usize,
        destination_position: usize,
        elements: u64,
    ) -> HostResult<LaunchId> {
        let launch = self.next_launch_candidate()?;
        let (source, source_offset, source_span) = Self::buffer_arg(args, source_position)?;
        let (destination, destination_offset, destination_span) =
            Self::buffer_arg(args, destination_position)?;
        if source_offset != 0
            || destination_offset != 0
            || source_span
                != elements
                    .checked_mul(4)
                    .ok_or_else(|| HostError::invalid_args("sum source extent overflows"))?
            || destination_span != 4
        {
            return Err(HostError::invalid_args(
                "private sum bindings must be complete dense tensors",
            )
            .with_arg("refusal", "private_sum_i32_binding_invalid"));
        }
        let owners = self.private_sum_owners(source, destination, elements)?;
        for child in 0..self.children.len() {
            self.child_module(module, child)?;
        }
        let count = u32::try_from(owners.len())
            .map_err(|_| HostError::invalid_args("sum owner count exceeds u32"))?;
        let scratch_bytes = u64::from(count) * SLOT_BYTES;
        let scratch = if let Some(scratch) = self.machine.scratch.get(&module.get()) {
            scratch.clone()
        } else {
            let partials = self.alloc(scratch_bytes)?;
            let status = self.children[0].alloc(16);
            if let Err(error) = status.as_ref() {
                self.release(partials)?;
                return Err(error.clone());
            }
            let status = status?;
            let scratch = SumScratch { partials, status };
            self.machine.scratch.insert(module.get(), scratch.clone());
            scratch
        };
        let result = self.encode_private_sum(
            module,
            source,
            destination,
            &owners,
            &scratch.partials,
            &scratch.status,
        );
        if let Err(mut error) = result {
            if !error.launch_ids.is_empty() {
                error.launch_ids = vec![launch];
            }
            self.consume_failed_launch_id(launch);
            return Err(error);
        }
        self.note_written(destination, 0, 0, 4)?;
        self.machine.operations.complete(module, entry);
        self.next_launch_id(entry, LaunchMode::Split)
    }

    fn encode_private_sum(
        &mut self,
        module: ModuleId,
        source: u64,
        destination: u64,
        owners: &[SumOwner],
        scratch: &DeviceHandle,
        status: &DeviceHandle,
    ) -> HostResult<()> {
        let scratch_bytes = scratch
            .len_bytes()
            .ok_or_else(|| HostError::internal("sum scratch is not a buffer"))?;
        let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
        let mut transfers = Vec::new();
        for (child, owner) in owners.iter().enumerate() {
            if owner.start == owner.end {
                continue;
            }
            let range = lane_range_bytes(owner.start, owner.end)?;
            if !owner.origin_bytes.is_multiple_of(4) {
                return Err(HostError::invalid_args(
                    "sum origin is not aligned to i32 elements",
                ));
            }
            // Widen origin and slot to u64 (matching `slab_origin_bytes`) so
            // multi-GPU slabs whose byte origin exceeds 16 GiB do not overflow.
            let origin = owner.origin_bytes / 4;
            let slot = u64::try_from(child)
                .map_err(|_| HostError::invalid_args("sum slot exceeds u64"))?;
            let mut origin_slot = [0u8; 16];
            origin_slot[..8].copy_from_slice(&origin.to_le_bytes());
            origin_slot[8..].copy_from_slice(&slot.to_le_bytes());
            let input = self.replica(source, child)?;
            let partial = self.replica(scratch.id, child)?;
            let args = [
                Arg::Buffer {
                    id: input.id,
                    offset_bytes: 0,
                    span_bytes: owner.extent_bytes,
                },
                Arg::Buffer {
                    id: partial.id,
                    offset_bytes: 0,
                    span_bytes: scratch_bytes,
                },
                Arg::Bytes(&range),
                Arg::Bytes(&origin_slot),
            ];
            let window = LaunchWindow {
                buffers: vec![
                    BufferWindow {
                        binding: 0,
                        logical_bytes: self.logical(source)?.len_bytes,
                        origin_bytes: owner.origin_bytes,
                    },
                    BufferWindow {
                        binding: 1,
                        logical_bytes: scratch_bytes,
                        origin_bytes: 0,
                    },
                ],
                // One collective invocation scans this owner's explicit
                // bounds. This is not a one-invocation-per-element LaneGrid.
                lane_start: 0,
                lane_end: 1,
            };
            let child_module = self.child_module(module, child)?;
            self.children[child].launch_windowed(
                child_module,
                PARTIAL,
                &args,
                geometry,
                &window,
            )?;
            let offset = slot
                .checked_mul(SLOT_BYTES)
                .ok_or_else(|| HostError::invalid_args("sum partial offset overflows"))?;
            self.note_written(scratch.id, child, offset, 8)?;
            if child != 0 {
                transfers.push(WindowTransfer {
                    from: child,
                    to: 0,
                    buffer: scratch.id,
                    global_offset: offset,
                    source_offset: offset,
                    destination_offset: offset,
                    len: 8,
                });
            }
        }
        if !transfers.is_empty() {
            self.synced(SpanSyncKind::CollectivePartials, |runtime| {
                runtime.move_window_transfers(&transfers)
            })?;
        }
        let partials = self.replica(scratch.id, 0)?;
        let destination = self.replica(destination, 0)?;
        // Contiguous ownership gives any nonempty shares first. Empty
        // owners encode no work and contribute the identity by exclusion,
        // so no host zero-fill or per-step scratch initialization is needed.
        let active = owners
            .iter()
            .take_while(|owner| owner.start != owner.end)
            .count();
        if owners[active..]
            .iter()
            .any(|owner| owner.start != owner.end)
        {
            return Err(HostError::internal(
                "contiguous sum ownership has an interior empty share",
            ));
        }
        let count = u32::try_from(active)
            .map_err(|_| HostError::invalid_args("sum owner count exceeds u32"))?
            .to_le_bytes();
        let args = [
            Arg::Buffer {
                id: partials.id,
                offset_bytes: 0,
                span_bytes: scratch_bytes,
            },
            Arg::Buffer {
                id: destination.id,
                offset_bytes: 0,
                span_bytes: 4,
            },
            Arg::Bytes(&count),
            Arg::Buffer {
                id: status.id,
                offset_bytes: 0,
                span_bytes: 16,
            },
        ];
        let child_module = self.child_module(module, 0)?;
        self.children[0].launch(child_module, COMBINE, &args, geometry)?;
        let status = self.children[0].read(status.clone(), 0, 4)?;
        if status.as_slice() != [0; 4] {
            return Err(HostError::device_kernel_fault(
                "private sum result does not fit the i32 destination",
                vec![self.next_launch_candidate()?],
            )
            .with_arg("reason", "numeric_store_overflow")
            .with_arg("dtype", "i32")
            .with_arg("operation", "sum"));
        }
        Ok(())
    }

    pub(super) fn release_collective_scratch(&mut self, module: u64) -> HostResult<()> {
        self.machine.begin_module_teardown(&ModuleId::new(module));
        let Some(scratch) = self.machine.scratch.get(&module).cloned() else {
            return Ok(());
        };
        let status_result = if self.children[0].owns_handle(&scratch.status) {
            self.children[0].release(scratch.status.clone())
        } else {
            Ok(())
        };
        let partial_result = if self
            .machine
            .buffers
            .entries
            .contains_key(&scratch.partials.id)
        {
            self.release(scratch.partials.clone())
        } else {
            Ok(())
        };
        self.machine
            .finish_scratch_teardown(module, status_result.is_ok(), partial_result.is_ok());
        status_result.and(partial_result)
    }
}
