//! Chunked streaming over the window ABI.
//!
//! A tensor larger than one transfer is split into chunks that walk a fixed
//! ring of device slot allocations: upload, launch, download. [`Ring`] is the
//! pure state machine that decides which chunk occupies which slot; it is
//! generic over the backend's event and readback-token types and performs no
//! I/O, so [`stream_proof_test`] can exhaustively check every transition.
//! [`stream_lanes`] drives that ring over a [`DeviceRuntime`] using the same
//! [`BufferWindow`] ABI the private lane split uses: every binding of the
//! `Lanes` operation is windowed per chunk, with a chunk-sized allocation per
//! slot and the chunk's byte start as the window origin.
//!
//! Refusals are typed [`HostError::device_not_yet`] errors carrying a
//! `refusal` argument: an operation that is not `Lanes`, a binding with a halo
//! (nonzero read offsets), a chunk smaller than one element, and a fault
//! record that would need per-chunk fault attribution.

use crate::error::{HostError, HostResult};
use crate::runtime::{
    Arg, AsyncReadback, BufferWindow, DeviceRuntime, InlineWord, LaunchGeometry, LaunchId,
    LaunchWindow, ModuleId, PartitionBinding, PartitionOperation, ReadbackToken, StreamEvent,
};
use std::collections::BTreeMap;

use crate::device_handle::DeviceHandle;
use crate::span::{lane_range_bytes, patch_window_words, slab_origin_bytes};

/// One chunk's pending downloads: argument, destination byte offset, token.
type PendingReadbacks = Vec<(usize, u64, AsyncReadback)>;

/// One ring slot's state. A transition consumes the old value and returns the
/// new one; a slot only reaches `Free` again after its download is submitted
/// and finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotState<E, T> {
    /// The slot holds no chunk.
    Free,
    /// The slot's chunk-sized allocations are receiving host bytes.
    Uploading {
        /// Chunk index being uploaded.
        chunk: u64,
        /// Event that fires when the uploads complete.
        event: E,
    },
    /// The chunk has been launched and is computing.
    Computing {
        /// Chunk index being computed.
        chunk: u64,
    },
    /// The chunk's readback has been submitted.
    Downloading {
        /// Chunk index being downloaded.
        chunk: u64,
        /// The backend's readback token.
        token: T,
    },
}

/// One step a slot can take. The ring applies a step to the slot's current
/// state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotStep<E, T> {
    /// Free -> Uploading.
    BeginUpload {
        /// Chunk index to upload.
        chunk: u64,
        /// Event recorded after the uploads.
        event: E,
    },
    /// Uploading -> Computing.
    BeginCompute {
        /// Chunk index the uploads belong to.
        chunk: u64,
    },
    /// Computing -> Downloading.
    BeginDownload {
        /// Chunk index to read back.
        chunk: u64,
        /// The backend's readback token.
        token: T,
    },
    /// Downloading -> Free.
    FinishDownload {
        /// Chunk index whose readback completed.
        chunk: u64,
    },
}

/// Why a step does not apply to a slot's current state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingFault {
    /// The step needs a free slot and the slot is occupied.
    SlotOccupied,
    /// The step needs an occupied slot and the slot is free.
    SlotFree,
    /// The step names a different chunk than the slot holds.
    ChunkMismatch {
        /// The chunk the slot holds.
        expected: u64,
        /// The chunk the step names.
        got: u64,
    },
    /// The slot index is outside the ring.
    UnknownSlot,
    /// The step would upload or download a chunk out of order.
    ChunkOutOfOrder {
        /// The chunk that is next in order.
        expected: u64,
        /// The chunk the step names.
        got: u64,
    },
}

/// Apply one step to one slot, consuming the old state.
///
/// On refusal the old state is returned unchanged with the fault, so a ring
/// can put it back without cloning or losing a pending event or token.
///
/// # Errors
///
/// [`RingFault`] when the step does not follow the upload, compute, download
/// order the slot is in.
pub fn advance<E, T>(
    state: SlotState<E, T>,
    step: SlotStep<E, T>,
) -> Result<SlotState<E, T>, (SlotState<E, T>, RingFault)> {
    match (state, step) {
        (SlotState::Free, SlotStep::BeginUpload { chunk, event }) => {
            Ok(SlotState::Uploading { chunk, event })
        }
        (
            SlotState::Uploading {
                chunk: expected, ..
            },
            SlotStep::BeginCompute { chunk },
        ) if expected == chunk => Ok(SlotState::Computing { chunk }),
        (SlotState::Computing { chunk: expected }, SlotStep::BeginDownload { chunk, token })
            if expected == chunk =>
        {
            Ok(SlotState::Downloading { chunk, token })
        }
        (
            SlotState::Downloading {
                chunk: expected, ..
            },
            SlotStep::FinishDownload { chunk },
        ) if expected == chunk => Ok(SlotState::Free),
        (state, step) => Err((state, mismatch(&step))),
    }
}

fn mismatch<E, T>(step: &SlotStep<E, T>) -> RingFault {
    match step {
        SlotStep::BeginUpload { .. } => RingFault::SlotOccupied,
        SlotStep::BeginCompute { .. } | SlotStep::BeginDownload { .. } => RingFault::SlotFree,
        SlotStep::FinishDownload { .. } => RingFault::SlotFree,
    }
}

/// A fixed ring of slots over `chunks` chunks.
///
/// Chunks are uploaded in index order and their downloads submitted in index
/// order. A slot is reusable only once its own download has finished, so at
/// most `slots` chunks are ever in flight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ring<E, T> {
    slots: Vec<SlotState<E, T>>,
    chunks: u64,
    next_upload: u64,
    next_submit: u64,
    next_download: u64,
}

impl<E, T> Ring<E, T> {
    /// Create a ring of `slots` empty slots over `chunks` chunks.
    #[must_use]
    pub fn new(slots: usize, chunks: u64) -> Self {
        Self {
            slots: (0..slots).map(|_| SlotState::Free).collect(),
            chunks,
            next_upload: 0,
            next_submit: 0,
            next_download: 0,
        }
    }

    /// Number of slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Number of chunks.
    #[must_use]
    pub fn chunks(&self) -> u64 {
        self.chunks
    }

    /// The next chunk to upload.
    #[must_use]
    pub fn next_upload(&self) -> u64 {
        self.next_upload
    }

    /// The next chunk whose download is due to be submitted.
    #[must_use]
    pub fn next_submit(&self) -> u64 {
        self.next_submit
    }

    /// The next chunk whose submitted download is due to finish.
    #[must_use]
    pub fn next_download(&self) -> u64 {
        self.next_download
    }

    /// The first free slot, if any.
    #[must_use]
    pub fn free_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .position(|state| matches!(state, SlotState::Free))
    }

    /// The slot holding `chunk`, if it is still in the ring.
    #[must_use]
    pub fn slot_of(&self, chunk: u64) -> Option<usize> {
        self.slots.iter().position(|state| match state {
            SlotState::Free => false,
            SlotState::Uploading { chunk: held, .. }
            | SlotState::Computing { chunk: held }
            | SlotState::Downloading { chunk: held, .. } => *held == chunk,
        })
    }

    /// One slot's state.
    #[must_use]
    pub fn state(&self, slot: usize) -> Option<&SlotState<E, T>> {
        self.slots.get(slot)
    }

    /// Apply one step to one slot, enforcing chunk order and the slot's own
    /// upload, compute, download sequence.
    ///
    /// # Errors
    ///
    /// [`RingFault::UnknownSlot`], the state's own [`advance`] fault, or
    /// [`RingFault::ChunkOutOfOrder`] when a step names a chunk other than the
    /// next one in ring order.
    pub fn apply(&mut self, slot: usize, step: SlotStep<E, T>) -> Result<(), RingFault> {
        let Some(_current) = self.slots.get(slot) else {
            return Err(RingFault::UnknownSlot);
        };
        match &step {
            SlotStep::BeginUpload { chunk, .. } if *chunk != self.next_upload => {
                return Err(RingFault::ChunkOutOfOrder {
                    expected: self.next_upload,
                    got: *chunk,
                });
            }
            SlotStep::BeginDownload { chunk, .. } if *chunk != self.next_submit => {
                return Err(RingFault::ChunkOutOfOrder {
                    expected: self.next_submit,
                    got: *chunk,
                });
            }
            SlotStep::FinishDownload { chunk, .. } if *chunk != self.next_download => {
                return Err(RingFault::ChunkOutOfOrder {
                    expected: self.next_download,
                    got: *chunk,
                });
            }
            _ => {}
        }
        let current = std::mem::replace(&mut self.slots[slot], SlotState::Free);
        match advance(current, step) {
            Ok(next) => {
                self.slots[slot] = next;
                if matches!(self.slots[slot], SlotState::Uploading { .. }) {
                    self.next_upload += 1;
                }
                if matches!(self.slots[slot], SlotState::Downloading { .. }) {
                    self.next_submit += 1;
                }
                if matches!(self.slots[slot], SlotState::Free) {
                    self.next_download += 1;
                }
                Ok(())
            }
            Err((old, fault)) => {
                self.slots[slot] = old;
                Err(fault)
            }
        }
    }
}

/// Full host bytes for each buffer argument a streamed launch uploads.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamHostInputs<'a> {
    /// `(argument index, complete logical host bytes)` pairs.
    pub buffers: &'a [(usize, &'a [u8])],
}

/// What one [`stream_lanes`] call did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StreamOutcome {
    /// Physical windowed launches issued.
    pub calls: u64,
    /// Chunks the lane range was cut into.
    pub chunks: u64,
    /// Lane bytes per chunk for the widest binding.
    pub chunk_bytes: u64,
    /// GPU idle time across chunk launches, when all launches were timed.
    pub inter_chunk_idle_ns: Option<u64>,
    /// Host-to-device bytes written for uploaded bindings.
    pub streamed_h2d_bytes: u64,
    /// Device-to-host bytes read back for written bindings.
    pub streamed_d2h_bytes: u64,
    /// One launch id per chunk, in chunk order.
    pub launches: Vec<LaunchId>,
    /// Reassembled bytes of every written binding, in binding order.
    pub outputs: Vec<(usize, Vec<u8>)>,
}

/// Stream a `Lanes` operation over a ring of chunk-sized window allocations.
///
/// Every [`PartitionBinding`] of the operation is windowed per chunk: slot `s`
/// owns one chunk-sized allocation per binding, and each chunk's launch binds
/// it with [`BufferWindow::origin_bytes`] set to the chunk's first byte.
/// Inline words pass through unchanged except the lane-range word and each
/// reflected origin word, which [`patch_window_words`] rewrites per chunk.
///
/// Chunks are cut to whole elements and to `geometry.block[0]`, uploaded with
/// [`DeviceRuntime::write_async`], launched with
/// [`DeviceRuntime::launch_windowed`], and read back with
/// [`DeviceRuntime::read_async`] / [`DeviceRuntime::complete_readback`]. A
/// slot is reused only after its download completed. Every ring allocation is
/// released and every pending readback is completed or abandoned on every
/// exit, before the stream idle window closes. On error the first error is
/// returned with the `chunk` that produced it, and any cleanup failure is
/// attached as `cleanup_error`.
///
/// # Errors
///
/// A typed `device_not_yet` refusal with a `refusal` argument for an
/// operation that is not `Lanes` (`stream_operation_not_lanes`), a binding
/// with a halo (`stream_halo_unproven`), a chunk smaller than one element
/// (`stream_chunk_below_element`), and a fault record
/// (`stream_fault_record_unproven`); otherwise the runtime's own error.
#[allow(clippy::too_many_arguments)]
pub fn stream_lanes(
    rt: &mut dyn DeviceRuntime,
    module: ModuleId,
    entry: &str,
    args: &[Arg<'_>],
    geometry: LaunchGeometry,
    lane_range_arg: InlineWord,
    op: &PartitionOperation,
    chunk_bytes: u64,
    host_inputs: StreamHostInputs<'_>,
    ring: &mut Ring<StreamEvent, Option<ReadbackToken>>,
) -> HostResult<StreamOutcome> {
    let PartitionOperation::Lanes {
        lanes,
        bindings,
        fault_binding,
    } = op
    else {
        return Err(refuse("streamed lanes require a Lanes operation")
            .with_arg("refusal", "stream_operation_not_lanes"));
    };
    if fault_binding.is_some() {
        return Err(refuse(
            "a chunked fault record cannot preserve per-chunk lowest-lane attribution",
        )
        .with_arg("refusal", "stream_fault_record_unproven"));
    }
    for binding in bindings {
        if binding
            .read_offsets
            .is_some_and(|(low, high)| low != 0 || high != 0)
        {
            return Err(refuse("streamed bindings cannot cross a halo")
                .with_arg("refusal", "stream_halo_unproven")
                .with_arg("argument", binding.argument.to_string()));
        }
    }
    if *lanes == 0 {
        return Ok(StreamOutcome::default());
    }
    // Every binding must fit the configured per-allocation limit, including
    // outputs wider than the input that drives the lane domain.
    let element_bytes = bindings
        .iter()
        .map(|binding| binding.element_bytes)
        .filter(|bytes| *bytes != 0)
        .max()
        .ok_or_else(|| {
            refuse("streamed bindings have no element width")
                .with_arg("refusal", "stream_chunk_below_element")
        })?;
    let width = u64::from(geometry.block[0]).max(1);
    let chunk_lanes = (chunk_bytes / element_bytes) / width * width;
    if chunk_lanes == 0 {
        return Err(
            refuse("a streamed chunk must hold at least one aligned element and block")
                .with_arg("refusal", "stream_chunk_below_element")
                .with_arg("chunk_bytes", chunk_bytes.to_string()),
        );
    }
    let chunks = lanes.div_ceil(chunk_lanes);
    let ring_slots = ring.slots();
    if ring_slots == 0 {
        return Err(refuse("a streamed launch needs at least one ring slot")
            .with_arg("refusal", "stream_chunk_below_element"));
    }
    *ring = Ring::new(ring_slots, chunks);

    let mut outcome = StreamOutcome {
        chunk_bytes: chunk_lanes * element_bytes,
        ..StreamOutcome::default()
    };
    let mut allocations: Vec<BTreeMap<usize, DeviceHandle>> =
        (0..ring_slots).map(|_| BTreeMap::new()).collect();
    let mut pending: Vec<Option<PendingReadbacks>> = (0..ring_slots).map(|_| None).collect();
    let mut last_compute: Vec<Option<StreamEvent>> = vec![None; ring_slots];
    let capacity = |binding: &PartitionBinding| chunk_lanes * binding.element_bytes;
    let mut host = BTreeMap::new();
    for &(argument, bytes) in host_inputs.buffers {
        host.insert(argument, bytes);
    }
    let mut outputs: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for binding in bindings.iter().filter(|binding| binding.written) {
        let len = binding
            .elements
            .checked_mul(binding.element_bytes)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| {
                refuse("streamed output extent overflows the address space")
                    .with_arg("argument", binding.argument.to_string())
            })?;
        outputs.insert(binding.argument, vec![0u8; len]);
    }

    rt.begin_stream_idle()?;
    let mut chunk = 0_u64;
    let result = (|| -> HostResult<()> {
        while chunk < chunks {
            if ring.free_slot().is_none() {
                drain_oldest(rt, ring, &mut pending, &mut outputs, &mut outcome)?;
            }
            let slot = ring
                .free_slot()
                .ok_or_else(|| HostError::internal("no stream ring slot became free"))?;
            let first = chunk * chunk_lanes;
            let end = (first + chunk_lanes).min(*lanes);

            // A reused slot must not overwrite bytes its previous compute has
            // not finished reading.
            if let Some(event) = last_compute[slot] {
                rt.wait_event(event)?;
            }

            for binding in bindings {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    allocations[slot].entry(binding.argument)
                {
                    let handle = rt.alloc(capacity(binding))?;
                    entry.insert(handle);
                }
                if let Some(bytes) = host.get(&binding.argument) {
                    let start = usize::try_from(first * binding.element_bytes).map_err(|_| {
                        HostError::invalid_args("streamed host offset exceeds the address space")
                    })?;
                    let stop = usize::try_from(end * binding.element_bytes).map_err(|_| {
                        HostError::invalid_args("streamed host extent exceeds the address space")
                    })?;
                    let bytes = bytes.get(start..stop).ok_or_else(|| {
                        refuse("host input does not cover the streamed chunk")
                            .with_arg("argument", binding.argument.to_string())
                            .with_arg("chunk", chunk.to_string())
                    })?;
                    let handle = allocations[slot]
                        .get(&binding.argument)
                        .ok_or_else(|| HostError::internal("streamed allocation disappeared"))?;
                    rt.write_async(handle.clone(), 0, bytes)?;
                    outcome.streamed_h2d_bytes += bytes.len() as u64;
                }
            }
            let upload = rt.record_event()?;
            ring.apply(
                slot,
                SlotStep::BeginUpload {
                    chunk,
                    event: upload,
                },
            )
            .map_err(ring_error)?;
            rt.wait_event(upload)?;

            let range = lane_range_bytes(first, end)?;
            let mut origin_words = BTreeMap::new();
            for binding in bindings {
                if let Some(word) = binding.origin_argument {
                    origin_words.insert(word, slab_origin_bytes(first, 0));
                }
            }
            let mut patched_bytes = BTreeMap::new();
            patch_window_words(
                args,
                lane_range_arg,
                &range,
                &origin_words,
                &mut patched_bytes,
            )?;
            let mut patched_args = Vec::with_capacity(args.len());
            for (argument, arg) in args.iter().enumerate() {
                match arg {
                    Arg::Bytes(bytes) => {
                        patched_args.push(Arg::Bytes(
                            patched_bytes
                                .get(&argument)
                                .map_or(*bytes, |patched| patched.as_slice()),
                        ));
                    }
                    Arg::Buffer {
                        id,
                        offset_bytes,
                        span_bytes,
                    } => {
                        let windowed = bindings.iter().find(|binding| binding.argument == argument);
                        match windowed {
                            Some(binding) => {
                                let handle =
                                    allocations[slot].get(&binding.argument).ok_or_else(|| {
                                        HostError::internal("streamed binding has no allocation")
                                    })?;
                                patched_args.push(Arg::Buffer {
                                    id: handle.id,
                                    offset_bytes: 0,
                                    span_bytes: (end - first) * binding.element_bytes,
                                });
                            }
                            None => patched_args.push(Arg::Buffer {
                                id: *id,
                                offset_bytes: *offset_bytes,
                                span_bytes: *span_bytes,
                            }),
                        }
                    }
                }
            }
            let window = LaunchWindow {
                buffers: bindings
                    .iter()
                    .map(|binding| {
                        Ok(BufferWindow {
                            binding: u32::try_from(binding.argument).map_err(|_| {
                                HostError::invalid_args("streamed binding index overflows")
                            })?,
                            logical_bytes: binding.elements * binding.element_bytes,
                            origin_bytes: first * binding.element_bytes,
                        })
                    })
                    .collect::<HostResult<Vec<_>>>()?,
                lane_start: first,
                lane_end: end,
            };
            let child_geometry = LaunchGeometry::new(
                [
                    u32::try_from((end - first).div_ceil(width))
                        .map_err(|_| HostError::invalid_args("streamed chunk grid overflows"))?,
                    geometry.grid[1],
                    geometry.grid[2],
                ],
                geometry.block,
            );
            let launch =
                rt.launch_windowed(module, entry, &patched_args, child_geometry, &window)?;
            outcome.launches.push(launch);
            outcome.calls += 1;
            ring.apply(slot, SlotStep::BeginCompute { chunk })
                .map_err(ring_error)?;
            let compute = rt.record_event()?;
            last_compute[slot] = Some(compute);
            rt.wait_event(compute)?;

            let mut readbacks = Vec::new();
            for binding in bindings.iter().filter(|binding| binding.written) {
                let handle = allocations[slot].get(&binding.argument).ok_or_else(|| {
                    HostError::internal("streamed write binding has no allocation")
                })?;
                let readback = rt.read_async(
                    handle.clone(),
                    0,
                    end * binding.element_bytes - first * binding.element_bytes,
                )?;
                // The destination offset is each binding's own element width,
                // not the narrowest binding's, so a wide output is not
                // overwritten by the chunks that follow it.
                readbacks.push((binding.argument, first * binding.element_bytes, readback));
            }
            let token = readbacks
                .iter()
                .find_map(|(_, _, readback)| readback.token());
            ring.apply(slot, SlotStep::BeginDownload { chunk, token })
                .map_err(ring_error)?;
            pending[slot] = Some(readbacks);
            chunk += 1;
            outcome.chunks += 1;
        }
        while ring.next_download() < chunks {
            drain_oldest(rt, ring, &mut pending, &mut outputs, &mut outcome)?;
        }
        Ok(())
    })();

    let chunk_of_failure = chunk.min(chunks.saturating_sub(1));
    // Every exit path releases the ring scratch and closes the idle window, so
    // a successful stream strands no chunk buffer and an idle-end failure
    // reports itself with the same first-error/cleanup shape as a failed
    // chunk.
    let mut cleanup = Vec::new();
    let mut first_error = match result {
        Ok(()) => release_ring(rt, &mut pending, &mut allocations, &mut cleanup),
        Err(error) => {
            release_ring(rt, &mut pending, &mut allocations, &mut cleanup);
            Some(error)
        }
    };
    let idle_ns = match rt.end_stream_idle() {
        Ok(idle_ns) => idle_ns,
        Err(error) => {
            // The idle-end failure is its own first error, or a cleanup failure
            // of the error that already ended the stream.
            if first_error.is_some() {
                cleanup.push(error.code);
            } else {
                first_error = Some(error);
            }
            None
        }
    };
    let Some(mut first_error) = first_error else {
        outcome.inter_chunk_idle_ns = idle_ns;
        outcome.outputs = outputs.into_iter().collect();
        return Ok(outcome);
    };
    if !cleanup.is_empty() {
        first_error = first_error.with_arg("cleanup_error", cleanup.join(","));
    }
    Err(first_error.with_arg("chunk", chunk_of_failure.to_string()))
}

/// Release every ring allocation and complete or abandon every pending
/// readback, pushing each failure's code onto `cleanup` and returning the
/// first failure.
fn release_ring(
    rt: &mut dyn DeviceRuntime,
    pending: &mut [Option<PendingReadbacks>],
    allocations: &mut [BTreeMap<usize, DeviceHandle>],
    cleanup: &mut Vec<String>,
) -> Option<HostError> {
    let mut first_error = None;
    for slot in 0..allocations.len() {
        if let Some(readbacks) = pending[slot].take() {
            for (_, _, readback) in readbacks {
                if let Err(error) = rt.complete_readback(readback) {
                    cleanup.push(error.code.clone());
                    first_error.get_or_insert(error);
                }
            }
        }
        for (_, handle) in std::mem::take(&mut allocations[slot]) {
            if let Err(error) = rt.release(handle) {
                cleanup.push(error.code.clone());
                first_error.get_or_insert(error);
            }
        }
    }
    first_error
}

fn drain_oldest(
    rt: &mut dyn DeviceRuntime,
    ring: &mut Ring<StreamEvent, Option<ReadbackToken>>,
    pending: &mut [Option<PendingReadbacks>],
    outputs: &mut BTreeMap<usize, Vec<u8>>,
    outcome: &mut StreamOutcome,
) -> HostResult<()> {
    let chunk = ring.next_download();
    let slot = ring
        .slot_of(chunk)
        .ok_or_else(|| HostError::internal("streamed chunk is not in the ring"))?;
    let readbacks = pending[slot]
        .take()
        .ok_or_else(|| HostError::internal("streamed chunk has no pending readback"))?;
    for (argument, offset_bytes, readback) in readbacks {
        let bytes = rt.complete_readback(readback)?;
        outcome.streamed_d2h_bytes += bytes.len() as u64;
        let binding = outputs
            .get_mut(&argument)
            .ok_or_else(|| HostError::internal("streamed readback has no output binding"))?;
        let start = usize::try_from(offset_bytes).map_err(|_| {
            HostError::invalid_args("streamed output offset exceeds the address space")
        })?;
        let written = binding.get_mut(start..start + bytes.len()).ok_or_else(|| {
            refuse("streamed readback does not fit its output")
                .with_arg("argument", argument.to_string())
        })?;
        written.copy_from_slice(&bytes);
    }
    ring.apply(slot, SlotStep::FinishDownload { chunk })
        .map_err(ring_error)
}

fn ring_error(fault: RingFault) -> HostError {
    HostError::internal(format!("stream ring transition refused: {fault:?}"))
}

fn refuse(message: impl Into<String>) -> HostError {
    HostError::device_not_yet(message)
}

/// The lane-range and origin words table is shared with the private lane path.

#[cfg(test)]
#[path = "stream_proof_test.rs"]
mod stream_proof_test;
#[cfg(test)]
#[path = "stream_test.rs"]
mod stream_test;
