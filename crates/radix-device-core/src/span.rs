//! One logical device over N partitions with explicit allocation ownership.
//!
//! Shared mode is the default for Metal partitions on one physical GPU.
//! [`SpanningRuntime::shared`] wraps one child [`DeviceRuntime`]: all
//! partitions use its one buffer store, summed budget, and command queue.
//! Split launches encode each nonempty share in order with its global range;
//! no gather, broadcast, or post-split wait is needed. The shared fault record
//! combines on the device. Replicate and First execute exactly once: repeating
//! an in-place stage on shared memory would apply it more than once.
//! Shared-mode span statistics retain logical launch counts and report zero
//! moved bytes, transfers, and replica writes.
//!
//! Private-copy mode wraps one child per partition. Each child has separate
//! buffers and a separate queue. With [`SpanningRuntime::new`], the children
//! share one GPU, standing in for distinct physical memories in transport
//! tests; with [`SpanningRuntime::across_devices`], each partition is bound to
//! its own physical device (CUDA). Every byte that leaves a partition goes
//! through one counted transport (`move_ranges`):
//!
//! - `alloc` allocates a replica in every partition behind one logical handle;
//!   `write` writes every replica (counted once as host-to-device bytes, the
//!   further copies as [`SpanStats::replica_write_bytes`]); `read` reads the
//!   first partition's replica, which is always current.
//! - `alloc_laid_out` with a [`Layout::Slab`] allocates an owned slab instead:
//!   the buffer is cut along its first axis into contiguous shares in
//!   partition order (the lane-share law over alignment units) and each
//!   partition allocates only its share plus a halo margin, so the logical
//!   capacity is the sum of the partition budgets, not the smallest. A host
//!   `write` scatters each partition the intersection of the range with its
//!   extent (including any halo); a host `read` gathers only the intersection
//!   with each owner's share. Before observing any part, it waits on every
//!   child so a sibling's pending failure cannot be hidden by a partial read.
//!   A typed private `Lanes` operation with a reflected window ABI may bind a slab;
//!   untyped launches keep the explicit refusal. A slab needs several
//!   partitions; one refuses it.
//! - Every logical buffer keeps, per partition, the byte ranges that are
//!   current (`valid`). A write by a partition adds its range there and
//!   removes it everywhere else; a transfer adds its range to the
//!   destination. This is the one record of what is stale: a buffer a
//!   [`LaunchSpan::First`] launch writes only locally is current on the first
//!   partition alone over the written range. A launch that runs on every
//!   partition first fetches, from the first partition, the bytes it reads
//!   that a partition lacks: a fetch of the whole read set counts as
//!   [`SpanSyncKind::StaleCoherence`], a fetch of part of it as
//!   [`SpanSyncKind::HaloExchange`].
//! - A plain [`LaunchSpan::Split`] launch splits the lane range into N
//!   contiguous shares (the first ones one more); each partition launches its
//!   share with its `[first, end)` in the lane-range argument. The conservative
//!   replica path gathers each partition's own-lane writes to every other
//!   partition. A typed private `Lanes` launch instead exchanges only stale
//!   owner ranges needed by its proven read footprint and leaves writes with
//!   their owners. The fault-record words stay deferred on each partition:
//!   the launch only notes the record range, and the words combine by the
//!   minimum nonzero word (the lowest faulting lane wins) once, when the host
//!   next reads or overwrites the record or moves it between partitions (the
//!   dispatcher's fault delivery), never per launch. Because the record is
//!   per launch slot, the first fault is the lowest launch, then the lowest
//!   lane, across every partition: the one-partition rule unchanged. A fatal
//!   child error poisons the span and reports its GPU ordinal and partition;
//!   recoverable refusals leave the span usable.
//! - A [`LaunchSpan::SplitWorkgroups`] launch splits the workgroup range
//!   `[0, grid[0])` the same way and launches exactly each share's
//!   workgroups with its `[first, end)` in the range argument. After it, each
//!   partition's own workgroup slots are sent to every other partition (an
//!   all-gather), so every replica holds every slot: a grid reduction's
//!   partials, which its replicated second stage then combines everywhere.
//! - A [`LaunchSpan::Replicate`] launch runs whole on every partition and
//!   moves nothing: the same kernel over the same bytes on the same device
//!   type writes the same bytes.
//! - A [`LaunchSpan::First`] launch, or a plain `launch` with no statement,
//!   runs on the first partition; each declared write range is then
//!   broadcast. A partial range first coheres its buffer so untouched bytes
//!   remain current. Its [`SpanFallback`] is recorded per entry.
//! - `release` frees every child's copy behind one logical handle, clearing
//!   each child's slot as its copy is freed. A child whose release fails
//!   before it freed its copy keeps that slot, and with it the logical
//!   entry, so a retry or a session teardown frees what is left (the child
//!   answers [`DeviceRuntime::owns_handle`]); the entry leaves once no child
//!   still holds a copy.
//!
//! Every ordered pair of children has a transport class, chosen once when the
//! logical device opens ([`PeerLinkClass`], reported per pair in
//! [`SpanStats::links`]):
//!
//! - **Device to device** (`peer`, or `same-device` for children bound to one
//!   GPU): the destination's stream copies straight from the source's buffer.
//!   Nothing waits on the host. Each source records an event after the work
//!   that wrote the range; each destination's stream waits for it, copies,
//!   and records an event after its copies, which every source's stream waits
//!   for before anything later is enqueued (a later launch must not overwrite
//!   bytes a copy has not read yet). A split launch therefore ends with no
//!   host wait; the host waits only where it observes bytes (`read`, `sync`,
//!   `write`, `release`) or combines the fault record.
//! - **Host-staged**: a pair with no peer access, and every child with no peer
//!   operations (Metal and CPU children, the toy children of the span tests).
//!   The host waits on the children, reads the range once from the source
//!   (blocking), and writes it into each destination: the transport this
//!   module had before peer copies, kept as the fallback and counted apart
//!   ([`SpanStats::host_staged_bytes`]). Pinned asynchronous staging is not
//!   offered: its slots could only be reclaimed after a host wait, which is
//!   the cost this path already pays.
//!
//! With one private partition every call delegates to the child unchanged.

use crate::backend::DeviceClass;
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::discovery::DeviceDiscoverySnapshot;
use crate::error::{E_DEVICE_OUT_OF_MEMORY, HostError, HostResult};
use crate::mesh::DeviceMesh;
use crate::partition::VirtualDevice;
use crate::range_set::RangeSet;
use crate::runtime::{
    Arg, AsyncReadback, BUFFER_BINDING_ALIGNMENT_BYTES, BindingWriteRange, BufferWindow,
    DeviceRuntime, FAULT_RECORD_BYTES, InlineWord, LaunchGeometry, LaunchId, LaunchSpan,
    LaunchWindow, Layout, MappedRegion, ModuleCacheKey, ModuleId, ModuleSource, PartitionBinding,
    PartitionOperation, PeerCopyStats, PeerEndpoint, PeerLinkClass, PeerSource, RuntimeStats,
    ShareLaunch, SlabBinding, SlabReadWindow, SlabSpec, SpanCapacity, SpanEntryStats, SpanFallback,
    SpanLinkStats, SpanPlacement, SpanStats, SpanSyncKind, StreamEvent, UnitExtent, UnitWrite,
};
use std::collections::{BTreeMap, BTreeSet};

#[path = "span_clock.rs"]
mod clock;
#[path = "span_collective.rs"]
mod collective;
#[cfg(test)]
#[path = "span_driver_proof_test.rs"]
mod driver_proof_test;
#[path = "span_faults.rs"]
mod faults;
#[path = "span_launch.rs"]
mod launch;
#[path = "span_lifecycle.rs"]
mod lifecycle;
#[path = "span_module_table.rs"]
mod module_table;
#[cfg(test)]
#[path = "span_module_table_proof_test.rs"]
mod module_table_proof_test;
#[path = "span_operation.rs"]
mod operation;
#[path = "span_peer_ledger.rs"]
mod peer_ledger;
#[path = "span_preflight.rs"]
mod preflight;
#[path = "span_private.rs"]
mod private;
#[cfg(test)]
#[path = "span_proof_test.rs"]
mod proof_test;
#[path = "span_residency.rs"]
mod residency;
#[path = "span_sync.rs"]
mod sync;

use self::sync::{EntryFrame, SyncFrame};

/// Builds one child runtime (one per partition), not yet discovered.
pub type ChildFactory = Box<dyn FnMut() -> HostResult<Box<dyn DeviceRuntime>> + Send>;

/// Above this partition count, [`SpanStats::links`] omits zero-transfer pairs
/// so large multi-node topologies (64–256 GPUs) do not emit `O(P^2)` empty rows.
const SPARSE_LINKS_PARTITION_THRESHOLD: usize = 16;

/// One directed cross-worker byte transfer scheduled by [`SpanningRuntime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterTransfer {
    /// Source partition index (`0..children.len()`).
    pub from: usize,
    /// Destination partition index (`0..children.len()`).
    pub to: usize,
    /// Source child buffer handle on partition `from`.
    pub source_handle: DeviceHandle,
    /// Byte offset into `source_handle` on partition `from`.
    pub source_offset: u64,
    /// Destination child buffer handle on partition `to`.
    pub destination_handle: DeviceHandle,
    /// Byte offset into `destination_handle` on partition `to`.
    pub destination_offset: u64,
    /// Byte length to transfer (always nonzero).
    pub len: u64,
}

/// One partition's written slice participating in a multi-writer `AllGather` over one buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterAllGatherSlice {
    /// Source partition index (`0..children.len()`).
    pub from: usize,
    /// Source child buffer handle on partition `from`.
    pub source_handle: DeviceHandle,
    /// Byte offset into the logical buffer (and into each replica).
    pub offset: u64,
    /// Nonzero byte length written by partition `from`.
    pub len: u64,
}

/// Aggregated transfer counters reported back by an `O(P)` [`ClusterFabric`] collective.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterCollectiveStats {
    /// Total intra-node and inter-worker copy operations executed by the collective.
    pub transfers: u64,
    /// Bytes moved over intra-node device-to-device (`Peer` / `SameDevice`) links.
    pub peer_bytes: u64,
    /// Bytes moved over inter-worker (`ClusterPeer`) links.
    pub cluster_peer_bytes: u64,
}

/// Pluggable inter-worker transfer plane for [`PeerLinkClass::ClusterPeer`] links.
///
/// [`SpanningRuntime`] passes an entire synchronization step's cross-worker
/// transfers in one [`Self::transfer_batch`] call so implementations can
/// coalesce broadcasts into single-hop node fan-out, run bidirectional seam
/// transfers concurrently, or invoke grouped NCCL send/recv and collectives.
///
/// # Ordering Contract
///
/// Mirroring the local [`PeerLinkClass::Peer`] event protocol, every
/// implementation must enforce three stream-ordering invariants for each
/// transfer in `transfers`:
/// 1. **Producer-before-read:** reading `source_handle` on `from` waits until
///    all prior work queued on `from` has completed.
/// 2. **Write-before-consumer:** subsequent work queued on `to` waits until the
///    transferred bytes have landed in `destination_handle`.
/// 3. **Read-before-overwrite:** subsequent work or writes queued on `from`
///    wait until the transfer has finished reading `source_handle`, so an
///    asynchronous fabric never observes overwritten source bytes.
pub trait ClusterFabric: Send {
    /// Execute a batch of cross-worker transfers, upholding the producer,
    /// consumer, and source-protection ordering invariants documented on
    /// [`ClusterFabric`].
    ///
    /// # Errors
    ///
    /// Returns a [`HostError`] if any transport or device transfer fails.
    fn transfer_batch(&mut self, transfers: &[ClusterTransfer]) -> HostResult<()>;

    /// Optionally upload and compile `source` across worker nodes in parallel
    /// before per-partition compilation warms each child's local handle table.
    ///
    /// # Errors
    ///
    /// Returns a [`HostError`] if any worker fails to compile `source`.
    fn prepare_module(&mut self, _source: &ModuleSource) -> HostResult<()> {
        Ok(())
    }

    /// Optionally synchronize every worker node in parallel.
    ///
    /// Returns `None` to fall back to sequential per-child `sync()`. On failure,
    /// returns `Some(Err((child, error)))` so [`SpanningRuntime`] attributes and
    /// poisons the failing partition identically to sequential sync.
    fn sync_all(&mut self) -> Option<Result<(), (usize, HostError)>> {
        None
    }

    /// Optionally read multiple `(child, handle, offset_bytes, len_bytes)` slices
    /// across worker nodes in parallel, preserving request order.
    ///
    /// Returns `None` to fall back to sequential per-child reads.
    fn read_batch(
        &mut self,
        _requests: &[(usize, DeviceHandle, u64, u64)],
    ) -> Option<Result<Vec<Vec<u8>>, (usize, HostError)>> {
        None
    }

    /// Optionally release multiple `(child, handle)` buffer allocations across
    /// worker nodes in parallel, returning one `(child, HostResult<()>)` outcome
    /// per input handle in the same order.
    ///
    /// Returns `None` to fall back to sequential per-child release.
    fn release_batch(
        &mut self,
        _handles: &[(usize, DeviceHandle)],
    ) -> Option<Vec<(usize, HostResult<()>)>> {
        None
    }

    /// Optionally execute a multi-writer `AllGather` for one replicated buffer in `O(P)`
    /// host planning work (avoiding `O(P^2)` pairwise [`ClusterTransfer`] expansion),
    /// copying every slice in `slices` to every replica in `all_replicas` (`0..P`).
    ///
    /// Returns `None` to fall back to pairwise [`RangeMovePlan`] + [`Self::transfer_batch`].
    fn all_gather_buffer(
        &mut self,
        _slices: &[ClusterAllGatherSlice],
        _all_replicas: &[DeviceHandle],
    ) -> Option<HostResult<ClusterCollectiveStats>> {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanMemory {
    Private,
    Shared,
}

/// One logical buffer: a replica or a share per partition.
#[derive(Clone, Debug)]
struct Logical<H = DeviceHandle> {
    /// The partition's allocation; absent when its slab share is empty.
    handles: lifecycle::Handles<H>,
    len_bytes: u64,
    layout: Layout,
    residency: residency::Residency,
    /// Per partition, the logical byte range it owns: the whole buffer for a
    /// replica, its share for a slab. Slab shares are contiguous, in
    /// partition order, and cover the buffer.
    owned: Vec<(u64, u64)>,
}

/// Where a layout puts a buffer on each partition.
struct Placement {
    extent: Vec<(u64, u64)>,
    owned: Vec<(u64, u64)>,
}

/// A fault-record range a split launch left deferred on every partition: the
/// words combine at the next read, write or transfer touching it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingFault {
    offset: u64,
    len: u64,
    /// The entry whose launch recorded it, for the sync counters.
    entry: String,
    /// Whether the range holds KIR fault records (whole records, the lowest
    /// lane word wins) and not independent `u32` words (the minimum nonzero).
    records: bool,
}

impl PendingFault {
    fn end(&self) -> u64 {
        self.offset.saturating_add(self.len)
    }

    fn overlaps(&self, offset: u64, end: u64) -> bool {
        self.offset < end && offset < self.end()
    }
}

/// One already-validated range to gather after a split launch.
#[derive(Clone, Copy)]
struct BufferTransfer {
    child: usize,
    buffer: u64,
    offset: u64,
    len: u64,
}

/// One owner-to-halo copy, with separate offsets into the two child
/// allocations and one global offset for validity accounting.
#[derive(Clone, Copy)]
struct WindowTransfer {
    from: usize,
    to: usize,
    buffer: u64,
    global_offset: u64,
    source_offset: u64,
    destination_offset: u64,
    len: u64,
}

/// Prevalidated writes and coherence work for one first-partition launch.
struct FirstWritePlan {
    transfers: Vec<BufferTransfer>,
    partial_buffers: BTreeSet<u64>,
    /// `(buffer, offset, span)` of each binding the launch writes locally.
    local_buffers: Vec<(u64, u64, u64)>,
}

/// The range and output-combine contract for a split workgroup launch.
#[derive(Clone, Copy)]
struct WorkgroupSplit<'a> {
    range_arg: InlineWord,
    workgroups_per_unit: u32,
    writes: &'a [UnitWrite],
    faults: &'a [usize],
    /// Slab-origin bindings, as [`LaunchSpan::Split`]'s: written slabs keep
    /// their owners, read slabs need a proven window.
    slabs: &'a [SlabBinding],
}

#[derive(Clone, Copy)]
struct PrivateLaneLaunch<'args, 'buffer> {
    args: &'args [Arg<'buffer>],
    geometry: LaunchGeometry,
    lane_range_arg: InlineWord,
    lanes: u64,
    bindings: &'args [PartitionBinding],
    fault_binding: Option<usize>,
    own_writes: &'args [UnitWrite],
    min_nonzero_u32: &'args [usize],
}

struct SplitSlabPlan {
    admitted_args: BTreeSet<usize>,
    admitted_buffers: BTreeSet<u64>,
    per_child_origins: Vec<BTreeMap<InlineWord, [u8; 16]>>,
    per_child_local_buffers: Vec<BTreeMap<usize, (u64, u64)>>,
    halo_transfers: Vec<WindowTransfer>,
    explicit_gathers: Vec<(usize, usize, u64, u64)>,
}

struct PrivateBindingFacts {
    typed_args: BTreeMap<usize, (u64, u64, bool)>,
    buffers: BTreeMap<u64, (u64, u64)>,
    writes: Vec<(usize, u64, u64)>,
}

struct PrivateLanePlan {
    shares: Vec<(u64, u64)>,
    windows: Vec<LaunchWindow>,
    origin_words: Vec<BTreeMap<InlineWord, [u8; 16]>>,
    transfers: Vec<WindowTransfer>,
    replica_reads: Vec<u64>,
    writes: Vec<(usize, u64, u64)>,
    fault_ranges: Vec<(u64, u64, u64)>,
}

#[derive(Clone, Copy)]
enum SharedSplit {
    Lanes {
        range_arg: InlineWord,
        lanes: u64,
    },
    Workgroups {
        range_arg: InlineWord,
        units: u64,
        workgroups_per_unit: u64,
    },
}

impl SharedSplit {
    fn range_arg(self) -> InlineWord {
        match self {
            Self::Lanes { range_arg, .. } => range_arg,
            Self::Workgroups { range_arg, .. } => range_arg,
        }
    }

    fn nonempty_partitions(self, partitions: u64) -> u64 {
        let units = match self {
            Self::Lanes { lanes, .. } => lanes,
            Self::Workgroups { units, .. } => units,
        };
        partitions.min(units)
    }

    fn partition_range(self, partition: u64, partitions: u64) -> HostResult<(u64, u64)> {
        match self {
            Self::Lanes { lanes, .. } => lane_share(lanes, partitions, partition),
            Self::Workgroups {
                units,
                workgroups_per_unit,
                ..
            } => {
                let (first, end) = lane_share(units, partitions, partition)?;
                let first = first
                    .checked_mul(workgroups_per_unit)
                    .ok_or_else(|| HostError::invalid_args("shared workgroup range overflows"))?;
                let end = end
                    .checked_mul(workgroups_per_unit)
                    .ok_or_else(|| HostError::invalid_args("shared workgroup range overflows"))?;
                Ok((first, end))
            }
        }
    }

    fn grid(self, first: u64, end: u64, geometry: LaunchGeometry) -> u64 {
        let share = end - first;
        match self {
            Self::Lanes { .. } => {
                let width = u64::from(geometry.block[0]).max(1);
                share.div_ceil(width).min(u64::from(geometry.grid[0]))
            }
            Self::Workgroups { .. } => share,
        }
    }
}

/// Owns stream events until all attempted copies have been ordered back to
/// their sources, including copies whose driver returned an error.
struct PeerEvents<'a> {
    runtime: &'a mut SpanningRuntime,
    ledger: peer_ledger::PeerLedger<StreamEvent>,
}

impl PeerEvents<'_> {
    fn finish(&mut self) -> HostResult<()> {
        let mut result = Ok(());
        let mut frame = peer_ledger::PeerCleanup::new(
            self.ledger.take_dependencies(),
            self.ledger.take_producers(),
        );
        loop {
            match frame.next() {
                peer_ledger::CleanupNext::Record { to, pending } => {
                    let event = self.runtime.children[to].record_event();
                    match self.runtime.child_result(to, event) {
                        Ok(event) => frame = pending.recorded(Some(event)),
                        Err(error) => {
                            result = result.and(Err(error));
                            frame = pending.recorded(None);
                        }
                    }
                }
                peer_ledger::CleanupNext::Wait {
                    from,
                    event,
                    pending,
                } => {
                    let waited = self.runtime.children[from].wait_event(event);
                    let waited = self.runtime.child_result(from, waited);
                    frame = pending.waited(waited.is_ok());
                    result = result.and(waited);
                }
                peer_ledger::CleanupNext::Sync { to, pending } => {
                    // A missing stream dependency requires draining the destination.
                    let synced = self.runtime.children[to].sync();
                    result = result.and(self.runtime.child_result(to, synced));
                    frame = pending.synced();
                }
                peer_ledger::CleanupNext::Release {
                    child,
                    event,
                    pending,
                } => {
                    self.runtime.children[child].release_event(event);
                    frame = pending.released();
                }
                peer_ledger::CleanupNext::Complete => return result,
            }
        }
    }
}

impl Drop for PeerEvents<'_> {
    fn drop(&mut self) {
        // Normal paths call finish explicitly to report cleanup errors.
        drop(self.finish());
    }
}

/// Compact link topology and transfer counter storage.
///
/// Topologies up to [`SPARSE_LINKS_PARTITION_THRESHOLD`] keep a dense `P x P` matrix
/// so small-topology diagnostics emit every ordered pair. Larger topologies (`P > 16`,
/// up to 16k+ virtual GPUs) group partitions by peer context (worker node), probe only
/// same-context pairs plus one cross-context sample, and track counters sparsely for
/// active pairs so memory and startup stay `O(P)` rather than `O(P^2)`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LinkMatrix {
    Empty,
    Dense {
        links: Vec<Vec<PeerLinkClass>>,
        counters: Vec<Vec<(u64, u64)>>,
    },
    Sparse {
        contexts: Vec<Option<u64>>,
        cross_context: PeerLinkClass,
        intra_links: BTreeMap<(usize, usize), PeerLinkClass>,
        counters: BTreeMap<(usize, usize), (u64, u64)>,
    },
    Mesh {
        mesh: DeviceMesh,
        axis_classes: Vec<PeerLinkClass>,
        intra_inner: BTreeMap<(usize, usize), PeerLinkClass>,
        counters: BTreeMap<(usize, usize), (u64, u64)>,
    },
}

impl LinkMatrix {
    fn link_class(&self, from: usize, to: usize) -> PeerLinkClass {
        match self {
            Self::Empty => PeerLinkClass::HostStaged,
            Self::Dense { links, .. } => links
                .get(from)
                .and_then(|row| row.get(to))
                .copied()
                .unwrap_or(PeerLinkClass::HostStaged),
            Self::Sparse {
                contexts,
                cross_context,
                intra_links,
                ..
            } => match (
                contexts.get(from).copied().flatten(),
                contexts.get(to).copied().flatten(),
            ) {
                (Some(a), Some(b)) if a != b => *cross_context,
                (Some(_), Some(_)) => intra_links
                    .get(&(from, to))
                    .copied()
                    .unwrap_or(PeerLinkClass::HostStaged),
                _ => PeerLinkClass::HostStaged,
            },
            Self::Mesh {
                mesh,
                axis_classes,
                intra_inner,
                ..
            } => match mesh.differing_axis(from, to) {
                Ok(None) => PeerLinkClass::SameDevice,
                Ok(Some(axis)) if axis + 1 == mesh.rank() => intra_inner
                    .get(&(from, to))
                    .copied()
                    .or_else(|| axis_classes.get(axis).copied())
                    .unwrap_or(PeerLinkClass::HostStaged),
                Ok(Some(axis)) => axis_classes
                    .get(axis)
                    .copied()
                    .unwrap_or(PeerLinkClass::HostStaged),
                Err(_) => PeerLinkClass::HostStaged,
            },
        }
    }

    fn record(&mut self, from: usize, to: usize, bytes: u64) {
        match self {
            Self::Empty => {}
            Self::Dense { counters, .. } => {
                if let Some((transfers, moved)) =
                    counters.get_mut(from).and_then(|row| row.get_mut(to))
                {
                    *transfers = transfers.saturating_add(1);
                    *moved = moved.saturating_add(bytes);
                }
            }
            Self::Sparse { counters, .. } | Self::Mesh { counters, .. } => {
                let entry = counters.entry((from, to)).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(1);
                entry.1 = entry.1.saturating_add(bytes);
            }
        }
    }

    #[cfg(test)]
    fn counter(&self, from: usize, to: usize) -> (u64, u64) {
        match self {
            Self::Empty => (0, 0),
            Self::Dense { counters, .. } => counters
                .get(from)
                .and_then(|row| row.get(to))
                .copied()
                .unwrap_or((0, 0)),
            Self::Sparse { counters, .. } | Self::Mesh { counters, .. } => {
                counters.get(&(from, to)).copied().unwrap_or((0, 0))
            }
        }
    }

    #[cfg(test)]
    fn set_counter(&mut self, from: usize, to: usize, value: (u64, u64)) {
        match self {
            Self::Empty => {}
            Self::Dense { counters, .. } => {
                if let Some(slot) = counters.get_mut(from).and_then(|row| row.get_mut(to)) {
                    *slot = value;
                }
            }
            Self::Sparse { counters, .. } | Self::Mesh { counters, .. } => {
                counters.insert((from, to), value);
            }
        }
    }

    fn stats(&self) -> Vec<SpanLinkStats> {
        match self {
            Self::Empty => Vec::new(),
            Self::Dense { links, counters } => links
                .iter()
                .enumerate()
                .flat_map(|(from, row)| {
                    row.iter()
                        .enumerate()
                        .filter_map(move |(to, class)| (from != to).then_some((from, to, *class)))
                })
                .map(|(from, to, class)| {
                    let (transfers, bytes) = counters[from][to];
                    SpanLinkStats {
                        from: u32::try_from(from).unwrap_or(u32::MAX),
                        to: u32::try_from(to).unwrap_or(u32::MAX),
                        class,
                        transfers,
                        bytes,
                    }
                })
                .collect(),
            Self::Sparse { counters, .. } => counters
                .iter()
                .filter_map(|(&(from, to), &(transfers, bytes))| {
                    if transfers == 0 || from == to {
                        return None;
                    }
                    Some(SpanLinkStats {
                        from: u32::try_from(from).unwrap_or(u32::MAX),
                        to: u32::try_from(to).unwrap_or(u32::MAX),
                        class: self.link_class(from, to),
                        transfers,
                        bytes,
                    })
                })
                .collect(),
            Self::Mesh { mesh, counters, .. } => {
                let count = mesh.total_partitions();
                if count <= SPARSE_LINKS_PARTITION_THRESHOLD {
                    let mut rows =
                        Vec::with_capacity(count.saturating_mul(count.saturating_sub(1)));
                    for from in 0..count {
                        for to in 0..count {
                            if from == to {
                                continue;
                            }
                            let (transfers, bytes) =
                                counters.get(&(from, to)).copied().unwrap_or((0, 0));
                            rows.push(SpanLinkStats {
                                from: u32::try_from(from).unwrap_or(u32::MAX),
                                to: u32::try_from(to).unwrap_or(u32::MAX),
                                class: self.link_class(from, to),
                                transfers,
                                bytes,
                            });
                        }
                    }
                    rows
                } else {
                    counters
                        .iter()
                        .filter_map(|(&(from, to), &(transfers, bytes))| {
                            if transfers == 0 || from == to {
                                return None;
                            }
                            Some(SpanLinkStats {
                                from: u32::try_from(from).unwrap_or(u32::MAX),
                                to: u32::try_from(to).unwrap_or(u32::MAX),
                                class: self.link_class(from, to),
                                transfers,
                                bytes,
                            })
                        })
                        .collect()
                }
            }
        }
    }
}

/// One logical device over shared or private partition allocation owners.
pub struct SpanningRuntime {
    class: DeviceClass,
    factory: Option<ChildFactory>,
    memory: SpanMemory,
    /// Each partition is a distinct physical device (not one device's
    /// private copies); read by the registry through
    /// [`DeviceRuntime::spans_physical_devices`].
    physical_devices: bool,
    /// Children were supplied pre-built via [`Self::from_children`], so
    /// [`DeviceRuntime::owns_private_partitions`] remains `true` even for a
    /// single remote partition.
    prebuilt_children: bool,
    children: Vec<Box<dyn DeviceRuntime>>,
    partitions: Vec<VirtualDevice>,
    /// Discovery ordinal for each admitted partition.
    gpu_ordinals: Vec<u32>,
    /// Job scope for the shared ownership planner used by private windows.
    planner_job: crate::cluster_plan::JobId,
    /// Pure resource, launch and failure transitions.
    machine: lifecycle::SpanState<
        Logical,
        Vec<PendingFault>,
        ModuleCacheKey,
        ModuleId,
        PartitionOperation,
        collective::SumScratch,
        HostError,
        LaunchId,
    >,
    /// Logical host-to-device bytes (each write once).
    h2d_bytes: u64,
    /// Logical device-to-host bytes (reads of the first partition).
    d2h_bytes: u64,
    span: SpanStats,
    entries: BTreeMap<String, SpanEntryStats>,
    /// The entry the launch in progress belongs to and its sync counters.
    sync: sync::SyncLedger,
    /// How bytes move between partitions and per-pair transfer counters,
    /// chosen once at open (private mode with several children).
    links: LinkMatrix,
    /// Whether any pair moves bytes through host memory, so a launch must
    /// wait on the children before its bytes are read.
    any_host_staged: bool,
    /// Last GPU timing setting requested on the span, forwarded to existing
    /// children and any children created during [`Self::open_partitions`].
    gpu_timing: Option<bool>,
    /// Optional inter-worker transfer fabric used for [`PeerLinkClass::ClusterPeer`]
    /// links when spanning pre-built remote partitions.
    fabric: Option<Box<dyn ClusterFabric>>,
    /// Optional fixed-shape N-dimensional [`DeviceMesh`] describing the partition grid.
    mesh: Option<DeviceMesh>,
    /// Number of leaf partitions owned by each direct child (`1` for flat leaf children;
    /// `mesh.strides()[0]` for nested sub-cluster children created via [`Self::from_nested_mesh`]).
    leaf_stride: usize,
    /// Global `(origin_bytes, global_len_bytes)` for sub-cluster slab windows allocated via
    /// [`DeviceRuntime::alloc_slab_window`]. Empty on top-level/flat spans.
    slab_windows: BTreeMap<u64, (u64, u64)>,
    /// Live buffers allocated on a 1-child pre-built cluster runtime, so `1x1`
    /// control runs report `capacity` and `placement` consistently with `NxM`.
    single_child_buffers: BTreeMap<u64, (u64, Layout)>,
    /// High-water replicated logical bytes across the run, returned after
    /// teardown wipes live buffers.
    peak_replicated_bytes: u64,
    /// High-water slab logical bytes across the run, returned after teardown
    /// wipes live buffers.
    peak_slab_bytes: u64,
    /// Total live logical bytes at which `peak_placement` was captured.
    peak_placement_bytes: u64,
    /// Placement snapshot at peak live logical bytes, returned after teardown
    /// wipes live buffers.
    peak_placement: Vec<SpanPlacement>,
}

/// How one launch ran, for the per-entry counters.
#[derive(Clone, Copy)]
enum LaunchMode {
    Split,
    Replicated,
    First(SpanFallback),
}

impl SpanningRuntime {
    /// A spanning runtime whose first child comes from `factory` now (it
    /// answers discovery); the further children are built at open.
    ///
    /// # Errors
    ///
    /// The factory's error for the first child.
    pub fn new(mut factory: ChildFactory) -> HostResult<Self> {
        let first = factory()?;
        Ok(Self {
            class: first.class(),
            factory: Some(factory),
            memory: SpanMemory::Private,
            physical_devices: false,
            prebuilt_children: false,
            children: vec![first],
            partitions: Vec::new(),
            gpu_ordinals: Vec::new(),
            planner_job: private::fresh_job_id()?,
            machine: lifecycle::SpanState::new(),
            h2d_bytes: 0,
            d2h_bytes: 0,
            span: SpanStats::default(),
            entries: BTreeMap::new(),
            sync: sync::SyncLedger::new(),
            links: LinkMatrix::Empty,
            any_host_staged: false,
            gpu_timing: None,
            fabric: None,
            mesh: None,
            leaf_stride: 1,
            slab_windows: BTreeMap::new(),
            single_child_buffers: BTreeMap::new(),
            peak_replicated_bytes: 0,
            peak_slab_bytes: 0,
            peak_placement_bytes: 0,
            peak_placement: Vec::new(),
        })
    }

    /// A private-copy spanning runtime whose partitions are distinct physical
    /// devices: the registry admits one device per partition (the lowest
    /// healthy ordinals) and each child binds its own partition's device. The
    /// children are built by `factory` exactly as for [`Self::new`].
    ///
    /// # Errors
    ///
    /// The factory's error for the first child.
    pub fn across_devices(factory: ChildFactory) -> HostResult<Self> {
        Self::new(factory).map(|runtime| Self {
            physical_devices: true,
            ..runtime
        })
    }

    /// A private-copy spanning runtime over pre-built child runtimes (such as
    /// remote cluster partition proxies bound to [`VirtualDevice::worker_endpoint`]).
    ///
    /// Children are kept in exact partition order; [`Self::open_partitions`]
    /// validates that the partition slice length matches `children.len()`,
    /// opens each child against its partition, and probes pairwise link classes.
    /// When any pair reports [`PeerLinkClass::ClusterPeer`], `fabric` must be
    /// provided to execute batched inter-worker transfers.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] when `children` is empty or mixes
    /// device classes, or if planner job-id generation fails.
    pub fn from_children(
        children: Vec<Box<dyn DeviceRuntime>>,
        fabric: Option<Box<dyn ClusterFabric>>,
    ) -> HostResult<Self> {
        let Some(first) = children.first() else {
            return Err(HostError::invalid_args(
                "a spanning runtime requires at least one child",
            ));
        };
        let class = first.class();
        if children.iter().any(|child| child.class() != class) {
            return Err(HostError::invalid_args(
                "all children of a spanning runtime must share one device class",
            ));
        }
        Ok(Self {
            class,
            factory: None,
            memory: SpanMemory::Private,
            physical_devices: true,
            prebuilt_children: true,
            children,
            partitions: Vec::new(),
            gpu_ordinals: Vec::new(),
            planner_job: private::fresh_job_id()?,
            machine: lifecycle::SpanState::new(),
            h2d_bytes: 0,
            d2h_bytes: 0,
            span: SpanStats::default(),
            entries: BTreeMap::new(),
            sync: sync::SyncLedger::new(),
            links: LinkMatrix::Empty,
            any_host_staged: false,
            gpu_timing: None,
            fabric,
            mesh: None,
            leaf_stride: 1,
            slab_windows: BTreeMap::new(),
            single_child_buffers: BTreeMap::new(),
            peak_replicated_bytes: 0,
            peak_slab_bytes: 0,
            peak_placement_bytes: 0,
            peak_placement: Vec::new(),
        })
    }

    /// A private-copy spanning runtime over pre-built children organized into a
    /// fixed-shape N-dimensional [`DeviceMesh`].
    ///
    /// When `mesh.is_single()` (`total_partitions == 1`), behaves identically to a
    /// single-partition runtime with zero link probing or fabric overhead. For larger
    /// meshes, [`Self::open_partitions`] probes intra-innermost-axis pairs plus one
    /// representative link per outer axis, keeping link storage and startup `O(P)`
    /// across arbitrary mesh dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] when `children.len() != mesh.total_partitions()`
    /// or children mix device classes.
    pub fn from_mesh(
        mesh: DeviceMesh,
        children: Vec<Box<dyn DeviceRuntime>>,
        fabric: Option<Box<dyn ClusterFabric>>,
    ) -> HostResult<Self> {
        if children.len() != mesh.total_partitions() {
            return Err(HostError::invalid_args(format!(
                "device mesh expects {} partitions, got {} children",
                mesh.total_partitions(),
                children.len()
            )));
        }
        let mut runtime = Self::from_children(children, fabric)?;
        runtime.mesh = Some(mesh);
        Ok(runtime)
    }

    /// A recursive hierarchical spanning runtime whose `D_0` direct children are
    /// themselves spanning runtimes or sub-cluster controllers, each owning one
    /// contiguous `mesh.strides()[0]`-leaf slice along the outermost axis of `mesh`.
    ///
    /// Arbitrary nesting depth (`3D`, `4D`, ...) composes cleanly: each tier splits
    /// lanes, workgroups, and slab windows using [`DeviceMesh::outer_lane_shares`] so
    /// every leaf receives the exact same owned range, global origin, and fault-reduction
    /// semantics as a flat `P`-partition span.
    ///
    /// # Errors
    ///
    /// Returns [`HostError::invalid_args`] if `mesh.rank() < 2`, `children.len()` does
    /// not match `mesh.axes()[0].size()`, any child does not report
    /// [`DeviceRuntime::spans_partitions`], or children mix device classes.
    pub fn from_nested_mesh(
        mesh: DeviceMesh,
        children: Vec<Box<dyn DeviceRuntime>>,
        fabric: Option<Box<dyn ClusterFabric>>,
    ) -> HostResult<Self> {
        let Some((outer, _)) = mesh.split_outer() else {
            return Err(HostError::invalid_args(
                "nested mesh spanning runtime requires a mesh of rank >= 2",
            ));
        };
        let expected = usize::try_from(outer.size())
            .map_err(|_| HostError::invalid_args("nested mesh outer axis overflows usize"))?;
        if children.len() != expected {
            return Err(HostError::invalid_args(format!(
                "nested mesh outer axis `{}` expects {expected} sub-cluster children, got {}",
                outer.name(),
                children.len()
            )));
        }
        if children.iter().any(|child| !child.spans_partitions()) {
            return Err(HostError::invalid_args(
                "all children of a nested mesh spanning runtime must span partitions",
            ));
        }
        let leaf_stride = mesh.strides()[0];
        let mut runtime = Self::from_children(children, fabric)?;
        runtime.mesh = Some(mesh);
        runtime.leaf_stride = leaf_stride;
        Ok(runtime)
    }

    /// The fixed-shape [`DeviceMesh`] attached to this spanning runtime, if constructed
    /// via [`Self::from_mesh`] or [`Self::from_nested_mesh`].
    #[must_use]
    pub const fn mesh(&self) -> Option<&DeviceMesh> {
        self.mesh.as_ref()
    }

    /// Whether this spanning runtime delegates to nested sub-cluster children (`leaf_stride > 1`).
    #[must_use]
    pub const fn is_nested(&self) -> bool {
        self.leaf_stride > 1
    }

    /// Split `unit_count` units starting at `base_unit` across direct children so that
    /// nested tiers produce the exact same leaf ranges as flat `lane_shares`.
    fn split_units(&self, unit_count: u64, base_unit: u64) -> Vec<(u64, u64)> {
        let raw = if self.leaf_stride > 1
            && let Some(mesh) = &self.mesh
        {
            mesh.outer_lane_shares(unit_count)
        } else {
            lane_shares(unit_count, self.children.len() as u64)
        };
        if base_unit == 0 {
            raw
        } else {
            raw.into_iter()
                .map(|(lo, hi)| (base_unit.saturating_add(lo), base_unit.saturating_add(hi)))
                .collect()
        }
    }

    /// Global `(origin_bytes, global_len_bytes)` for logical buffer `buffer`.
    fn slab_window(&self, buffer: u64, logical: &Logical) -> (u64, u64) {
        self.slab_windows
            .get(&buffer)
            .copied()
            .unwrap_or((0, logical.len_bytes))
    }

    /// A spanning runtime that binds every logical partition to one child
    /// allocation owner.
    #[must_use]
    pub fn shared(child: Box<dyn DeviceRuntime>) -> Self {
        Self {
            class: child.class(),
            factory: None,
            memory: SpanMemory::Shared,
            physical_devices: false,
            prebuilt_children: false,
            children: vec![child],
            partitions: Vec::new(),
            gpu_ordinals: Vec::new(),
            planner_job: crate::cluster_plan::JobId::new([0; 16]),
            machine: lifecycle::SpanState::new(),
            h2d_bytes: 0,
            d2h_bytes: 0,
            span: SpanStats::default(),
            entries: BTreeMap::new(),
            sync: sync::SyncLedger::new(),
            links: LinkMatrix::Empty,
            any_host_staged: false,
            gpu_timing: None,
            fabric: None,
            mesh: None,
            leaf_stride: 1,
            slab_windows: BTreeMap::new(),
            single_child_buffers: BTreeMap::new(),
            peak_replicated_bytes: 0,
            peak_slab_bytes: 0,
            peak_placement_bytes: 0,
            peak_placement: Vec::new(),
        }
    }

    fn alloc_laid_out_inner(
        &mut self,
        len_bytes: u64,
        layout: &Layout,
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared && self.partitions.len() > 1 {
            // Validate the logical cut, although the child owns the full buffer.
            if matches!(layout, Layout::Slab(_)) {
                Self::place(len_bytes, layout, self.partitions.len())?;
            }
            return if zeroed {
                self.children[0].alloc_zeroed(len_bytes)
            } else {
                self.children[0].alloc(len_bytes)
            };
        }
        if self.memory == SpanMemory::Shared || self.children.len() == 1 {
            let handle = match (layout, zeroed) {
                (Layout::Replica { .. }, false) => self.children[0].alloc(len_bytes),
                (Layout::Replica { .. }, true) => self.children[0].alloc_zeroed(len_bytes),
                (Layout::Slab(_), false) => self.children[0].alloc_laid_out(len_bytes, layout),
                (Layout::Slab(_), true) => {
                    self.children[0].alloc_laid_out_zeroed(len_bytes, layout)
                }
            }?;
            if self.memory == SpanMemory::Private && self.prebuilt_children {
                self.single_child_buffers
                    .insert(handle.id, (len_bytes, layout.clone()));
                self.record_peak_placement();
            }
            return Ok(handle);
        }
        if let Layout::Slab(spec) = layout {
            return self.alloc_slab_window_inner(
                len_bytes,
                spec,
                (0, len_bytes),
                (0, len_bytes),
                zeroed,
            );
        }
        let count = self.children.len();
        let placement = Self::place(len_bytes, layout, count)?;
        let mut frame = lifecycle::AllocationFrame::new(&placement.extent, false);
        let handles = loop {
            match frame.next() {
                lifecycle::AllocationNext::Complete(handles) => break handles,
                lifecycle::AllocationNext::Request {
                    child,
                    len,
                    pending,
                } => {
                    let allocated = if zeroed {
                        self.children[child].alloc_zeroed(len)
                    } else {
                        self.children[child].alloc(len)
                    };
                    match allocated {
                        Ok(handle) => frame = pending.acquired(handle),
                        Err(error) => {
                            // A rollback failure surfaces its own error.
                            let mut rollback = pending.rollback();
                            loop {
                                match rollback.next() {
                                    lifecycle::AllocationRollbackNext::Request {
                                        child,
                                        handle,
                                        pending,
                                    } => {
                                        self.children[child].release(handle)?;
                                        rollback = pending.released();
                                    }
                                    lifecycle::AllocationRollbackNext::Complete => break,
                                }
                            }
                            return Err(self.allocation_refusal(error, child, layout));
                        }
                    }
                }
            }
        };
        let id = self
            .machine
            .publish_buffer(|| Logical {
                handles,
                len_bytes,
                layout: layout.clone(),
                residency: residency::Residency::new(placement.extent),
                owned: placement.owned,
            })
            .ok_or_else(|| HostError::internal("spanning runtime id space exhausted"))?;
        self.record_peak_placement();
        self.logical_handle(id, DeviceHandleKind::Buffer { len_bytes })
    }

    fn alloc_slab_window_inner(
        &mut self,
        global_len_bytes: u64,
        spec: &SlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        self.check_fatal()?;
        let layout = Layout::Slab(*spec);
        let window_len = extent
            .1
            .checked_sub(extent.0)
            .ok_or_else(|| HostError::invalid_args("slab window extent is inverted"))?;
        if self.memory == SpanMemory::Shared || self.children.len() == 1 {
            let handle = self.children[0].alloc_slab_window(
                global_len_bytes,
                spec,
                owned,
                extent,
                zeroed,
            )?;
            if self.memory == SpanMemory::Private && self.prebuilt_children {
                self.single_child_buffers
                    .insert(handle.id, (window_len, layout));
                self.record_peak_placement();
            }
            return Ok(handle);
        }
        let SlabSpec {
            row_bytes,
            align_rows,
            halo_bytes,
        } = *spec;
        if row_bytes == 0 || align_rows == 0 {
            return Err(HostError::invalid_args(
                "a slab needs a nonzero row size and alignment unit",
            )
            .with_arg("refusal", "slab_spec_zero"));
        }
        if !global_len_bytes.is_multiple_of(row_bytes) {
            return Err(HostError::invalid_args(format!(
                "a slab of {global_len_bytes} B is not a whole number of {row_bytes} B rows"
            ))
            .with_arg("refusal", "slab_len_not_whole_rows"));
        }
        if owned.0 > owned.1
            || owned.0 < extent.0
            || owned.1 > extent.1
            || extent.1 > global_len_bytes
            || !owned.0.is_multiple_of(row_bytes)
            || !owned.1.is_multiple_of(row_bytes)
        {
            return Err(HostError::invalid_args(
                "slab window owned/extent bounds are misaligned or out of range",
            )
            .with_arg("refusal", "slab_window_bounds_invalid"));
        }
        let unit_bytes = row_bytes
            .checked_mul(align_rows)
            .ok_or_else(|| HostError::invalid_args("slab alignment unit overflows"))?;
        if !owned.0.is_multiple_of(unit_bytes) {
            return Err(
                HostError::invalid_args("slab window start is not aligned to align_rows")
                    .with_arg("refusal", "slab_window_bounds_invalid"),
            );
        }
        let total_rows = global_len_bytes / row_bytes;
        let owned_first_unit = owned.0 / unit_bytes;
        let owned_end_unit = (owned.1 / row_bytes).div_ceil(align_rows);
        let sub_units = owned_end_unit.saturating_sub(owned_first_unit);
        let unit_shares = self.split_units(sub_units, owned_first_unit);

        let count = self.children.len();
        let mut global_owned = Vec::with_capacity(count);
        let mut global_extent = Vec::with_capacity(count);
        let mut local_owned = Vec::with_capacity(count);
        let mut local_extent = Vec::with_capacity(count);
        for (first, end) in unit_shares {
            let (g_owned, g_extent) = slab_share(
                row_bytes,
                align_rows,
                halo_bytes,
                global_len_bytes,
                total_rows,
                first,
                end,
            );
            global_owned.push(g_owned);
            global_extent.push(g_extent);
            if g_owned.0 == g_owned.1 {
                let local_pos = g_owned.0.saturating_sub(extent.0).min(window_len);
                local_owned.push((local_pos, local_pos));
                local_extent.push((local_pos, local_pos));
            } else {
                let l_owned_lo = g_owned.0.checked_sub(extent.0).ok_or_else(|| {
                    HostError::invalid_args("child slab owned start precedes window")
                })?;
                let l_owned_hi = g_owned
                    .1
                    .checked_sub(extent.0)
                    .filter(|&hi| hi <= window_len)
                    .ok_or_else(|| {
                        HostError::invalid_args("child slab owned end exceeds window")
                    })?;
                let l_ext_lo = g_extent.0.checked_sub(extent.0).ok_or_else(|| {
                    HostError::invalid_args("child slab extent start precedes window")
                })?;
                let l_ext_hi = g_extent
                    .1
                    .checked_sub(extent.0)
                    .filter(|&hi| hi <= window_len)
                    .ok_or_else(|| {
                        HostError::invalid_args("child slab extent end exceeds window")
                    })?;
                local_owned.push((l_owned_lo, l_owned_hi));
                local_extent.push((l_ext_lo, l_ext_hi));
            }
        }
        let mut frame = lifecycle::AllocationFrame::new(&local_extent, true);
        let handles = loop {
            match frame.next() {
                lifecycle::AllocationNext::Complete(handles) => break handles,
                lifecycle::AllocationNext::Request {
                    child,
                    len: _,
                    pending,
                } => {
                    let allocated = self.children[child].alloc_slab_window(
                        global_len_bytes,
                        spec,
                        global_owned[child],
                        global_extent[child],
                        zeroed,
                    );
                    match allocated {
                        Ok(handle) => frame = pending.acquired(handle),
                        Err(error) => {
                            let mut rollback = pending.rollback();
                            loop {
                                match rollback.next() {
                                    lifecycle::AllocationRollbackNext::Request {
                                        child,
                                        handle,
                                        pending,
                                    } => {
                                        self.children[child].release(handle)?;
                                        rollback = pending.released();
                                    }
                                    lifecycle::AllocationRollbackNext::Complete => break,
                                }
                            }
                            return Err(self.allocation_refusal(error, child, &layout));
                        }
                    }
                }
            }
        };
        let id = self
            .machine
            .publish_buffer(|| Logical {
                handles,
                len_bytes: window_len,
                layout: layout.clone(),
                residency: residency::Residency::new(local_extent),
                owned: local_owned,
            })
            .ok_or_else(|| HostError::internal("spanning runtime id space exhausted"))?;
        if extent.0 != 0 || extent.1 != global_len_bytes {
            self.slab_windows.insert(id, (extent.0, global_len_bytes));
        }
        self.record_peak_placement();
        self.logical_handle(
            id,
            DeviceHandleKind::Buffer {
                len_bytes: window_len,
            },
        )
    }

    fn check_fatal(&self) -> HostResult<()> {
        match self.machine.lifecycle.fatal() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    fn discovered_ordinal(
        snapshot: &DeviceDiscoverySnapshot,
        partition: &VirtualDevice,
        fallback: usize,
    ) -> u32 {
        partition
            .bound_device()
            .and_then(|device| {
                snapshot
                    .devices()
                    .values()
                    .find(|entry| &entry.identity == device)
                    .map(|entry| entry.ordinal.get())
            })
            .unwrap_or_else(|| u32::try_from(fallback).unwrap_or(u32::MAX))
    }

    /// Keep the first fatal child error, attach its physical and partition
    /// attribution, and invalidate every partition still active in the span.
    fn poison_child_error(&mut self, child: usize, error: HostError) -> HostError {
        let recoverable = error.is_recoverable();
        let (attributed, newly_fatal) =
            self.machine
                .lifecycle
                .child_error(error, recoverable, |mut error| {
                    let partition_index = if self.memory == SpanMemory::Shared {
                        0
                    } else {
                        child.saturating_mul(self.leaf_stride)
                    };
                    let partition = self.partitions.get(partition_index);
                    let partition_id = partition.map_or_else(
                        || "unknown".to_owned(),
                        |partition| partition.partition_id().to_string(),
                    );
                    let ordinal = self
                        .gpu_ordinals
                        .get(partition_index)
                        .copied()
                        .unwrap_or_else(|| u32::try_from(partition_index).unwrap_or(u32::MAX));
                    error.message = format!(
                        "{} (GPU ordinal {ordinal}, partition {partition_id})",
                        error.message
                    );
                    error.args.push(("gpu_ordinal", ordinal.to_string()));
                    error.args.push(("partition_id", partition_id));
                    error
                });
        if newly_fatal {
            for partition in &mut self.partitions {
                partition.report_device_loss(attributed.message.clone());
            }
        }
        attributed
    }

    fn child_result<T>(&mut self, child: usize, result: HostResult<T>) -> HostResult<T> {
        result.map_err(|error| self.poison_child_error(child, error))
    }

    fn next_launch_candidate(&self) -> HostResult<LaunchId> {
        self.machine
            .launches
            .candidate()
            .ok_or_else(|| HostError::internal("spanning launch ID space exhausted"))
    }

    fn take_partitioned_operation(
        &mut self,
        module: ModuleId,
        entry: &str,
    ) -> HostResult<Option<PartitionOperation>> {
        match self.machine.operations.take(&module, entry) {
            operation::Take::Unconfigured => Ok(None),
            operation::Take::Stale { configured_entry } => Err(HostError::invalid_args(
                "private partition facts do not match the next physical launch",
            )
            .with_arg("refusal", "private_partition_operation_stale")
            .with_arg("configured_entry", configured_entry)
            .with_arg("launch_entry", entry.to_owned())),
            operation::Take::Ready(operation) => Ok(Some(operation)),
        }
    }

    /// Consume a failed logical launch ID without recording a successful launch.
    fn consume_failed_launch_id(&mut self, launch: LaunchId) {
        self.machine.launches.consume(launch);
    }

    /// Translate a child's pending launch IDs while preserving the error.
    fn translate_shared_error(
        &self,
        mut error: HostError,
        attempted: Option<LaunchId>,
    ) -> HostError {
        error.launch_ids = self
            .machine
            .launches
            .translate(std::mem::take(&mut error.launch_ids), attempted);
        error
    }

    fn finish_shared_child_operation<T>(
        &mut self,
        submits_before: u64,
        result: HostResult<T>,
    ) -> HostResult<T> {
        match result {
            Ok(value) => {
                if self.children[0].command_submit_count() > submits_before {
                    self.machine.launches.retire();
                }
                Ok(value)
            }
            Err(error) => {
                let error = self.poison_child_error(0, error);
                Err(self.translate_shared_error(error, None))
            }
        }
    }

    fn logical_handle(&self, id: u64, kind: DeviceHandleKind) -> HostResult<DeviceHandle> {
        let first = self
            .partitions
            .first()
            .ok_or_else(|| HostError::invalid_args("spanning runtime has no open partition"))?;
        let device = first
            .bound_device()
            .cloned()
            .ok_or_else(|| HostError::invalid_args("partition has no physical identity"))?;
        Ok(DeviceHandle {
            class: self.class,
            kind,
            id,
            device,
            partition: first.partition_id(),
        })
    }

    /// A partition refused its allocation. A replica puts the whole buffer on
    /// every partition, so the logical capacity is the smallest partition
    /// budget; a slab puts a share plus halo on each, so each partition's own
    /// budget bounds its share. The refusal names the partition, the layout
    /// and the rule that bounded it. Other errors pass unchanged.
    fn allocation_refusal(
        &self,
        mut error: HostError,
        partition: usize,
        layout: &Layout,
    ) -> HostError {
        if error.code != E_DEVICE_OUT_OF_MEMORY {
            return error;
        }
        let count = self.children.len();
        match layout {
            Layout::Replica { forced_by } => {
                let forced = forced_by
                    .as_ref()
                    .map(|binding| format!("; kept a replica by binding {binding}"))
                    .unwrap_or_default();
                error.message = format!(
                    "{} [partition {partition} of {count} refused a replica: every partition holds \
                     a full replica of every buffer, so a replicated allocation is bounded by the \
                     smallest partition budget{forced}]",
                    error.message
                );
                let mut error = error
                    .with_arg("partition", partition.to_string())
                    .with_arg("layout", "replica")
                    .with_arg("replica_rule", "full_replica_per_partition");
                if let Some(binding) = forced_by {
                    error = error.with_arg("forced_by", binding.clone());
                }
                error
            }
            Layout::Slab(_) => {
                error.message = format!(
                    "{} [partition {partition} of {count} refused its slab: the share plus halo \
                     exceeds that partition's budget]",
                    error.message
                );
                error
                    .with_arg("partition", partition.to_string())
                    .with_arg("layout", "slab")
                    .with_arg("slab_rule", "share_plus_halo_per_partition")
            }
        }
    }

    /// Where `layout` puts a buffer of `len_bytes` on each of the `count`
    /// partitions.
    fn place(len_bytes: u64, layout: &Layout, count: usize) -> HostResult<Placement> {
        let whole = vec![(0, len_bytes); count];
        let Layout::Slab(SlabSpec {
            row_bytes,
            align_rows,
            halo_bytes,
        }) = layout
        else {
            return Ok(Placement {
                extent: whole.clone(),
                owned: whole,
            });
        };
        if *row_bytes == 0 || *align_rows == 0 {
            return Err(HostError::invalid_args(
                "a slab needs a nonzero row size and alignment unit",
            )
            .with_arg("refusal", "slab_spec_zero"));
        }
        if !len_bytes.is_multiple_of(*row_bytes) {
            return Err(HostError::invalid_args(format!(
                "a slab of {len_bytes} B is not a whole number of {row_bytes} B rows"
            ))
            .with_arg("refusal", "slab_len_not_whole_rows"));
        }
        let rows = len_bytes / row_bytes;
        let units = rows.div_ceil(*align_rows);
        let mut owned = Vec::with_capacity(count);
        let mut extent = Vec::with_capacity(count);
        for (first, end) in lane_shares(units, count as u64) {
            let (share, held) = slab_share(
                *row_bytes,
                *align_rows,
                *halo_bytes,
                len_bytes,
                rows,
                first,
                end,
            );
            owned.push(share);
            extent.push(held);
        }
        Ok(Placement { extent, owned })
    }

    fn logical(&self, buffer: u64) -> HostResult<&Logical> {
        self.machine
            .buffers
            .entries
            .get(&buffer)
            .ok_or_else(|| HostError::device_invalid_handle("unknown or released spanned buffer"))
    }

    fn replica(&self, buffer: u64, child: usize) -> HostResult<DeviceHandle> {
        self.logical(buffer)?.handles.as_slice()[child]
            .clone()
            .ok_or_else(|| {
                HostError::internal("a partition with an empty slab share holds no allocation")
            })
    }

    /// Partition `writer` wrote `[offset, offset + len)` of `buffer`: it holds
    /// those bytes current (inside its extent) and no other partition does.
    fn note_written(
        &mut self,
        buffer: u64,
        writer: usize,
        offset: u64,
        len: u64,
    ) -> HostResult<()> {
        let logical = self
            .machine
            .buffers
            .entries
            .get_mut(&buffer)
            .ok_or_else(|| {
                HostError::device_invalid_handle("written spanned buffer was released")
            })?;
        logical
            .residency
            .written(writer, offset, len)
            .ok_or_else(|| HostError::internal("spanned buffer version space exhausted"))?;
        Ok(())
    }

    fn bump_buffer_version(&mut self, buffer: u64) -> HostResult<()> {
        let logical = self
            .machine
            .buffers
            .entries
            .get_mut(&buffer)
            .ok_or_else(|| {
                HostError::device_invalid_handle("written spanned buffer was released")
            })?;
        logical
            .residency
            .bump_version()
            .ok_or_else(|| HostError::internal("spanned buffer version space exhausted"))?;
        Ok(())
    }

    /// `[offset, offset + len)` of `buffer` was copied into partition `to`.
    fn note_copied(&mut self, buffer: u64, to: usize, offset: u64, len: u64) {
        if let Some(logical) = self.machine.buffers.entries.get_mut(&buffer) {
            logical.residency.copied(to, offset, len);
        }
    }

    /// The child arguments of partition `child`: each logical buffer id is
    /// that partition's replica; `lane_range` replaces one inline argument.
    fn child_args<'a>(
        &self,
        child: usize,
        args: &[Arg<'a>],
        lane_range: Option<(usize, &'a [u8])>,
    ) -> HostResult<Vec<Arg<'a>>> {
        args.iter()
            .enumerate()
            .map(|(index, arg)| match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => Ok(Arg::Buffer {
                    id: self.replica(*id, child)?.id,
                    offset_bytes: *offset_bytes,
                    span_bytes: *span_bytes,
                }),
                Arg::Bytes(bytes) => Ok(match lane_range {
                    Some((position, range)) if position == index => Arg::Bytes(range),
                    Some(_) | None => Arg::Bytes(bytes),
                }),
            })
            .collect()
    }

    fn shared_args_once<'src: 'patched, 'patched>(
        args: &[Arg<'src>],
        lane_range: (InlineWord, &[u8; 8]),
        patched_bytes: &'patched mut BTreeMap<usize, Vec<u8>>,
    ) -> HostResult<Vec<Arg<'patched>>> {
        patch_inline_word(args, patched_bytes, lane_range.0, lane_range.1)?;
        Ok(args
            .iter()
            .enumerate()
            .map(|(index, arg)| match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => Arg::Buffer {
                    id: *id,
                    offset_bytes: *offset_bytes,
                    span_bytes: *span_bytes,
                },
                Arg::Bytes(bytes) => {
                    Arg::Bytes(patched_bytes.get(&index).map_or(*bytes, Vec::as_slice))
                }
            })
            .collect())
    }

    /// The host-staged transport, counted: deliver `bytes` (already read from
    /// another partition's replica by the caller) into partition `to`'s
    /// replica of logical buffer `buffer` at `offset`.
    fn transport(
        &mut self,
        from: usize,
        to: usize,
        buffer: u64,
        offset: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        let target = self.replica(buffer, to)?;
        self.write_child(to, target, offset, bytes)?;
        self.count_transfer(from, to, bytes.len() as u64, PeerLinkClass::HostStaged);
        Ok(())
    }

    /// Count one transport call of `bytes` from partition `from` to `to`
    /// over a link of `class`.
    fn count_transfer(&mut self, from: usize, to: usize, bytes: u64, class: PeerLinkClass) {
        self.span.moved_bytes = self.span.moved_bytes.saturating_add(bytes);
        self.span.transfers = self.span.transfers.saturating_add(1);
        let (peer_bytes, cluster_peer_bytes) = match class {
            PeerLinkClass::Peer | PeerLinkClass::SameDevice => {
                self.span.peer_bytes = self.span.peer_bytes.saturating_add(bytes);
                (bytes, 0)
            }
            PeerLinkClass::ClusterPeer => {
                self.span.cluster_peer_bytes = self.span.cluster_peer_bytes.saturating_add(bytes);
                (0, bytes)
            }
            PeerLinkClass::HostStaged => {
                self.span.host_staged_bytes = self.span.host_staged_bytes.saturating_add(bytes);
                (0, 0)
            }
        };
        self.links.record(from, to, bytes);
        self.sync.transfer(bytes, peer_bytes, cluster_peer_bytes);
    }

    /// Account an aggregated `O(P)` collective returned by [`ClusterFabric::all_gather_buffer`].
    fn count_collective(&mut self, stats: ClusterCollectiveStats) {
        let total_bytes = stats.peer_bytes.saturating_add(stats.cluster_peer_bytes);
        self.span.moved_bytes = self.span.moved_bytes.saturating_add(total_bytes);
        self.span.transfers = self.span.transfers.saturating_add(stats.transfers);
        self.span.peer_bytes = self.span.peer_bytes.saturating_add(stats.peer_bytes);
        self.span.cluster_peer_bytes = self
            .span
            .cluster_peer_bytes
            .saturating_add(stats.cluster_peer_bytes);
        if stats.transfers > 0 || total_bytes > 0 {
            self.sync.collective(
                stats.transfers,
                total_bytes,
                stats.peer_bytes,
                stats.cluster_peer_bytes,
            );
        }
    }

    /// Name the entry whose launch is about to sync, for the counters.
    fn begin_entry(&mut self, entry: &str) {
        self.sync.begin_entry(entry);
    }

    /// Attribute syncs within `body` to `entry`, then restore the enclosing
    /// entry scope so post-launch waits (such as slab readback) are not
    /// misattributed to the last launched kernel.
    fn in_entry<T>(
        &mut self,
        entry: &str,
        body: impl FnOnce(&mut Self) -> HostResult<T>,
    ) -> HostResult<T> {
        let frame = EntryFrame::enter(&self.sync);
        self.begin_entry(entry);
        let result = body(self);
        frame.finish(&mut self.sync);
        result
    }

    /// Run one sync of `kind`: every transfer inside counts into it, and the
    /// host wall time of the whole call is its blocked time. A call that
    /// moves nothing is not a sync and counts nothing.
    fn synced<T>(
        &mut self,
        kind: SpanSyncKind,
        sync: impl FnOnce(&mut Self) -> HostResult<T>,
    ) -> HostResult<T> {
        let frame = SyncFrame::enter(&mut self.sync, kind);
        let (result, blocked) = clock::measure(|| sync(self));
        let completed = frame.finish(&mut self.sync);
        if completed.is_some_and(|sync| sync.moved) {
            self.sync.count(kind, 0, 0, 0, 0, blocked);
        }
        result
    }

    /// Wait on `child` (or every child), counted as one host wait.
    fn host_wait(&mut self, only_first: bool) -> HostResult<()> {
        let (result, blocked) = clock::measure(|| {
            if only_first {
                let result = self.children[0].sync();
                self.child_result(0, result)
            } else {
                self.sync_children(lifecycle::SyncPolicy::DrainAll)
            }
        });
        self.sync
            .count(SpanSyncKind::HostWaitAll, 1, 0, 0, 0, blocked);
        result
    }

    fn sync_children(&mut self, policy: lifecycle::SyncPolicy) -> HostResult<()> {
        if let Some(result) = self.fabric.as_mut().and_then(|fabric| fabric.sync_all()) {
            return match result {
                Ok(()) => Ok(()),
                Err((child, error)) => Err(self.poison_child_error(child, error)),
            };
        }
        let mut frame = lifecycle::ChildSyncFrame::new(self.children.len(), policy);
        loop {
            match frame.next() {
                lifecycle::ChildSyncNext::Request { child, pending } => {
                    let result = self.children[child].sync();
                    let result = self.child_result(child, result);
                    frame = pending.resolved(result);
                }
                lifecycle::ChildSyncNext::Complete(result) => return result,
            }
        }
    }

    /// The span counters with the per-entry and per-kind sync rows joined in.
    fn span_with_syncs(&self, partitions: u64) -> SpanStats {
        let mut total = [sync::Counters::default(); SpanSyncKind::ALL.len()];
        let mut entries: BTreeMap<&str, SpanEntryStats> = self
            .entries
            .iter()
            .map(|(name, stats)| (name.as_str(), stats.clone()))
            .collect();
        for (name, row) in self.sync.rows() {
            for (sum, c) in total.iter_mut().zip(row) {
                sum.count = sum.count.saturating_add(c.count);
                sum.bytes = sum.bytes.saturating_add(c.bytes);
                sum.peer_bytes = sum.peer_bytes.saturating_add(c.peer_bytes);
                sum.cluster_peer_bytes =
                    sum.cluster_peer_bytes.saturating_add(c.cluster_peer_bytes);
                sum.blocked_ns = sum.blocked_ns.saturating_add(c.blocked_ns);
            }
            if !name.is_empty() {
                entries
                    .entry(name)
                    .or_insert_with(|| SpanEntryStats {
                        entry: name.to_owned(),
                        ..SpanEntryStats::default()
                    })
                    .syncs = sync::rows(row);
            }
        }
        let links = self.links.stats();
        SpanStats {
            partitions,
            syncs: sync::rows(&total),
            entries: entries.into_values().collect(),
            links,
            ..self.span.clone()
        }
    }

    /// One logical host write of `len` bytes: counted once, plus the copies
    /// the further partitions' replicas take.
    fn count_write(&mut self, len: u64) {
        let further = (self.children.len() as u64).saturating_sub(1);
        self.h2d_bytes = self.h2d_bytes.saturating_add(len);
        self.span.replica_write_bytes = self
            .span
            .replica_write_bytes
            .saturating_add(len.saturating_mul(further));
    }

    fn read_child(
        &mut self,
        child: usize,
        buffer: u64,
        offset: u64,
        len: u64,
    ) -> HostResult<Vec<u8>> {
        let handle = self.replica(buffer, child)?;
        let result = self.children[child].read(handle, offset, len);
        self.child_result(child, result)
    }

    fn write_child(
        &mut self,
        child: usize,
        handle: DeviceHandle,
        offset: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        let result = self.children[child].write(handle, offset, bytes);
        self.child_result(child, result)
    }

    /// Send each range from its source partition to every other partition,
    /// by the transport chosen for each directed pair.
    ///
    /// A device-to-device pair is ordered by events and never waits for the
    /// host: every source records an event after the work that wrote the
    /// range, each destination's stream waits for it and then copies, and
    /// each destination records an event after its copies that every source
    /// waits for before it enqueues anything else, so a later launch cannot
    /// overwrite bytes a copy has not read yet. A host-staged pair reads the
    /// range once from its source (the caller has already waited on the
    /// children) and writes it into each destination.
    fn move_ranges(&mut self, ranges: &[BufferTransfer]) -> HostResult<()> {
        let ranges: Vec<&BufferTransfer> = ranges.iter().filter(|range| range.len != 0).collect();
        if ranges.is_empty() {
            return Ok(());
        }
        for range in &ranges {
            // A replica holding uncombined fault words would overwrite the others.
            self.flush_faults(range.buffer, range.offset, range.len)?;
        }
        let count = self.children.len();
        let remaining = if self.fabric.is_some() && !self.any_host_staged && count > 1 {
            let mut by_buffer: BTreeMap<u64, Vec<&BufferTransfer>> = BTreeMap::new();
            for &range in &ranges {
                by_buffer.entry(range.buffer).or_default().push(range);
            }
            let mut fallback = Vec::new();
            for (buffer, group) in by_buffer {
                if group.len() > 1 {
                    let mut slices = Vec::with_capacity(group.len());
                    for &range in &group {
                        let source_handle = self.replica(buffer, range.child)?;
                        slices.push(ClusterAllGatherSlice {
                            from: range.child,
                            source_handle,
                            offset: range.offset,
                            len: range.len,
                        });
                    }
                    let mut all_replicas = Vec::with_capacity(count);
                    for child in 0..count {
                        all_replicas.push(self.replica(buffer, child)?);
                    }
                    let collective = self
                        .fabric
                        .as_mut()
                        .and_then(|fabric| fabric.all_gather_buffer(&slices, &all_replicas));
                    match collective {
                        Some(Ok(stats)) => {
                            self.count_collective(stats);
                            continue;
                        }
                        Some(Err(error)) => {
                            return Err(self.poison_child_error(slices[0].from, error));
                        }
                        None => {}
                    }
                }
                fallback.extend(group);
            }
            fallback
        } else {
            ranges.clone()
        };
        if !remaining.is_empty() {
            let plan = peer_ledger::RangeMovePlan::new(
                &remaining,
                count,
                |range| range.child,
                |from, to| self.link_class(from, to),
                |class| class.is_direct(),
            );
            for (range, destinations) in plan.host {
                let from = range.child;
                let bytes = self.read_child(from, range.buffer, range.offset, range.len)?;
                for to in destinations {
                    self.transport(from, to, range.buffer, range.offset, &bytes)?;
                }
            }
            let mut local_peer = Vec::new();
            let mut cluster_peer = Vec::new();
            for pair in plan.peer {
                if pair.3.is_cluster_peer() {
                    cluster_peer.push((pair.0, pair.1, pair.2));
                } else {
                    local_peer.push(pair);
                }
            }
            self.move_peer(&local_peer)?;
            self.move_cluster_ranges(&cluster_peer)?;
        }
        if ranges.len() == 1 {
            let range = ranges[0];
            for to in (0..count).filter(|to| *to != range.child) {
                self.note_copied(range.buffer, to, range.offset, range.len);
            }
        } else {
            let mut merged_by_buffer: BTreeMap<u64, RangeSet> = BTreeMap::new();
            for range in &ranges {
                merged_by_buffer
                    .entry(range.buffer)
                    .or_default()
                    .insert(range.offset, range.offset.saturating_add(range.len));
            }
            for (buffer, merged) in merged_by_buffer {
                for &(start, end) in merged.ranges() {
                    let len = end.saturating_sub(start);
                    if len == 0 {
                        continue;
                    }
                    for to in 0..count {
                        self.note_copied(buffer, to, start, len);
                    }
                }
            }
        }
        Ok(())
    }

    fn move_cluster_ranges(&mut self, pairs: &[(usize, usize, &BufferTransfer)]) -> HostResult<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut batch = Vec::with_capacity(pairs.len());
        for &(from, to, range) in pairs {
            let source_handle = self.replica(range.buffer, from)?;
            let destination_handle = self.replica(range.buffer, to)?;
            batch.push(ClusterTransfer {
                from,
                to,
                source_handle,
                source_offset: range.offset,
                destination_handle,
                destination_offset: range.offset,
                len: range.len,
            });
        }
        self.move_cluster_transfers(&batch)
    }

    fn move_cluster_transfers(&mut self, transfers: &[ClusterTransfer]) -> HostResult<()> {
        if transfers.is_empty() {
            return Ok(());
        }
        let result = match self.fabric.as_mut() {
            Some(fabric) => fabric.transfer_batch(transfers),
            None => Err(HostError::invalid_args(
                "cluster peer transfers require a ClusterFabric",
            )),
        };
        if let Err(error) = result {
            return Err(self.poison_child_error(transfers[0].from, error));
        }
        for transfer in transfers {
            self.count_transfer(
                transfer.from,
                transfer.to,
                transfer.len,
                PeerLinkClass::ClusterPeer,
            );
        }
        Ok(())
    }

    /// The device-to-device half of [`Self::move_ranges`].
    fn move_peer(
        &mut self,
        pairs: &[(usize, usize, &BufferTransfer, PeerLinkClass)],
    ) -> HostResult<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mut sources: BTreeMap<(usize, u64, u64, u64), PeerSource> = BTreeMap::new();
        for &(from, _, range, _) in pairs {
            let key = (from, range.buffer, range.offset, range.len);
            if let std::collections::btree_map::Entry::Vacant(slot) = sources.entry(key) {
                let handle = self.replica(range.buffer, from)?;
                let result = self.children[from].peer_source(&handle, range.offset, range.len);
                let source = self.child_result(from, result)?;
                slot.insert(source);
            }
        }
        let mut events = PeerEvents {
            runtime: self,
            ledger: peer_ledger::PeerLedger::new(),
        };
        let copied = (|| {
            for &(from, ..) in pairs {
                if !events.ledger.contains_producer(from) {
                    let result = events.runtime.children[from].record_event();
                    let event = events.runtime.child_result(from, result)?;
                    events.ledger.record_producer(from, event);
                }
            }
            let mut waited = BTreeSet::new();
            for &(from, to, range, class) in pairs {
                let source = sources[&(from, range.buffer, range.offset, range.len)];
                let after = waited
                    .insert((from, to))
                    .then(|| events.ledger.producer(from));
                let target = events.runtime.replica(range.buffer, to)?;
                // A failed copy may already have enqueued work reading the source.
                events.ledger.attempt_copy(from, to);
                let result = events.runtime.children[to].copy_from_peer(
                    &target,
                    range.offset,
                    &source,
                    after,
                );
                events.runtime.child_result(to, result)?;
                events.runtime.count_transfer(from, to, range.len, class);
            }
            Ok(())
        })();
        let ordered = events.finish();
        copied.and(ordered)
    }

    /// Deliver only the missing owner ranges into their destination windows.
    /// Peer links stay entirely on device streams; host staging reads and
    /// writes the corresponding local allocation offsets.
    fn move_window_transfers(&mut self, transfers: &[WindowTransfer]) -> HostResult<()> {
        let mut peer = Vec::new();
        let mut cluster = Vec::new();
        for transfer in transfers
            .iter()
            .copied()
            .filter(|transfer| transfer.len != 0)
        {
            let class = self.link_class(transfer.from, transfer.to);
            if class.is_device_to_device() {
                peer.push((transfer, class));
                continue;
            }
            if class.is_cluster_peer() {
                cluster.push(transfer);
                continue;
            }
            let bytes = self.read_child(
                transfer.from,
                transfer.buffer,
                transfer.source_offset,
                transfer.len,
            )?;
            let target = self.replica(transfer.buffer, transfer.to)?;
            self.write_child(transfer.to, target, transfer.destination_offset, &bytes)?;
            self.count_transfer(transfer.from, transfer.to, transfer.len, class);
        }

        if !peer.is_empty() {
            let mut sources: BTreeMap<(usize, u64, u64, u64), PeerSource> = BTreeMap::new();
            for &(transfer, _) in &peer {
                let key = (
                    transfer.from,
                    transfer.buffer,
                    transfer.source_offset,
                    transfer.len,
                );
                if let std::collections::btree_map::Entry::Vacant(slot) = sources.entry(key) {
                    let handle = self.replica(transfer.buffer, transfer.from)?;
                    let result = self.children[transfer.from].peer_source(
                        &handle,
                        transfer.source_offset,
                        transfer.len,
                    );
                    let source = self.child_result(transfer.from, result)?;
                    slot.insert(source);
                }
            }
            let mut events = PeerEvents {
                runtime: self,
                ledger: peer_ledger::PeerLedger::new(),
            };
            let copied = (|| {
                for &(transfer, _) in &peer {
                    if !events.ledger.contains_producer(transfer.from) {
                        let result = events.runtime.children[transfer.from].record_event();
                        let event = events.runtime.child_result(transfer.from, result)?;
                        events.ledger.record_producer(transfer.from, event);
                    }
                }
                let mut waited = BTreeSet::new();
                for &(transfer, class) in &peer {
                    let key = (
                        transfer.from,
                        transfer.buffer,
                        transfer.source_offset,
                        transfer.len,
                    );
                    let source = sources[&key];
                    let after = waited
                        .insert((transfer.from, transfer.to))
                        .then(|| events.ledger.producer(transfer.from));
                    let target = events.runtime.replica(transfer.buffer, transfer.to)?;
                    events.ledger.attempt_copy(transfer.from, transfer.to);
                    let result = events.runtime.children[transfer.to].copy_from_peer(
                        &target,
                        transfer.destination_offset,
                        &source,
                        after,
                    );
                    events.runtime.child_result(transfer.to, result)?;
                    events
                        .runtime
                        .count_transfer(transfer.from, transfer.to, transfer.len, class);
                }
                Ok(())
            })();
            let ordered = events.finish();
            copied.and(ordered)?;
        }

        if !cluster.is_empty() {
            let mut batch = Vec::with_capacity(cluster.len());
            for transfer in cluster {
                let source_handle = self.replica(transfer.buffer, transfer.from)?;
                let destination_handle = self.replica(transfer.buffer, transfer.to)?;
                batch.push(ClusterTransfer {
                    from: transfer.from,
                    to: transfer.to,
                    source_handle,
                    source_offset: transfer.source_offset,
                    destination_handle,
                    destination_offset: transfer.destination_offset,
                    len: transfer.len,
                });
            }
            self.move_cluster_transfers(&batch)?;
        }

        for transfer in transfers.iter().filter(|transfer| transfer.len != 0) {
            self.note_copied(
                transfer.buffer,
                transfer.to,
                transfer.global_offset,
                transfer.len,
            );
        }
        Ok(())
    }

    /// How bytes move from partition `from` to partition `to`.
    fn link_class(&self, from: usize, to: usize) -> PeerLinkClass {
        self.links.link_class(from, to)
    }

    /// Choose the transport of every ordered pair of children: ask each
    /// destination how it reaches each source's memory, which enables peer
    /// access where the hardware has it. A child with no peer endpoint, or a
    /// pair with no peer access, is host-staged.
    fn probe_links(&mut self) -> HostResult<()> {
        let count = self.children.len();
        let endpoints: Vec<Option<PeerEndpoint>> = self
            .children
            .iter()
            .map(|child| child.peer_endpoint())
            .collect();
        if let Some(mesh) = self.mesh.clone() {
            let mesh = if self.leaf_stride > 1 {
                DeviceMesh::new(vec![mesh.axes()[0].clone()])?
            } else {
                mesh
            };
            let rank = mesh.rank();
            let last_axis = rank.saturating_sub(1);
            let mut axis_classes = vec![PeerLinkClass::HostStaged; rank];
            let mut intra_inner = BTreeMap::new();
            let mut any_host_staged = false;

            // Innermost axis: probe ordered pairs inside each local group so heterogeneous
            // per-node non-peer GPU pairs remain exact while keeping probes `O(P * K)`.
            if mesh.axes()[last_axis].size() > 1 {
                let mut saw_inner = false;
                for group in mesh.axis_groups(last_axis)? {
                    let members = group.members();
                    for &from in members {
                        for &to in members {
                            if from == to {
                                continue;
                            }
                            let class = match (endpoints[from], endpoints[to]) {
                                (Some(source), Some(_)) => {
                                    let probed = self.children[to].link_to(source)?;
                                    if probed.is_cluster_peer() && self.fabric.is_none() {
                                        return Err(HostError::invalid_args(
                                            "cluster peer links require a ClusterFabric on SpanningRuntime",
                                        ));
                                    }
                                    probed
                                }
                                _ => PeerLinkClass::HostStaged,
                            };
                            if !saw_inner {
                                axis_classes[last_axis] = class;
                                saw_inner = true;
                            }
                            if class == PeerLinkClass::HostStaged {
                                any_host_staged = true;
                            }
                            if class != axis_classes[last_axis] {
                                intra_inner.insert((from, to), class);
                            }
                        }
                    }
                }
            } else {
                axis_classes[last_axis] = PeerLinkClass::SameDevice;
            }

            // Outer axes: probe one representative pair per axis (`0 -> stride[axis]`).
            for axis in 0..last_axis {
                if mesh.axes()[axis].size() <= 1 {
                    axis_classes[axis] = PeerLinkClass::SameDevice;
                    continue;
                }
                let to = mesh.strides()[axis];
                let class = match (endpoints[0], endpoints[to]) {
                    (Some(source), Some(_)) => {
                        let probed = self.children[to].link_to(source)?;
                        if probed.is_cluster_peer() && self.fabric.is_none() {
                            return Err(HostError::invalid_args(
                                "cluster peer links require a ClusterFabric on SpanningRuntime",
                            ));
                        }
                        probed
                    }
                    _ => PeerLinkClass::HostStaged,
                };
                if class == PeerLinkClass::HostStaged {
                    any_host_staged = true;
                }
                axis_classes[axis] = class;
            }

            self.any_host_staged = any_host_staged;
            self.links = LinkMatrix::Mesh {
                mesh,
                axis_classes,
                intra_inner,
                counters: BTreeMap::new(),
            };
            return Ok(());
        }
        if count <= SPARSE_LINKS_PARTITION_THRESHOLD {
            let mut probe = peer_ledger::LinkProbe::new(endpoints, PeerLinkClass::HostStaged);
            let links = loop {
                match probe.next() {
                    peer_ledger::LinkProbeNext::Request {
                        from: _,
                        to,
                        source,
                        pending,
                    } => {
                        let class = self.children[to].link_to(source)?;
                        if class.is_cluster_peer() && self.fabric.is_none() {
                            return Err(HostError::invalid_args(
                                "cluster peer links require a ClusterFabric on SpanningRuntime",
                            ));
                        }
                        probe = pending.resolved(class);
                    }
                    peer_ledger::LinkProbeNext::Complete(links) => break links,
                }
            };
            self.any_host_staged = (0..count).any(|from| {
                (0..count).any(|to| from != to && links[from][to] == PeerLinkClass::HostStaged)
            });
            self.links = LinkMatrix::Dense {
                links,
                counters: vec![vec![(0, 0); count]; count],
            };
            return Ok(());
        }

        // Sparse probing for topologies above `SPARSE_LINKS_PARTITION_THRESHOLD`:
        // group partitions by `endpoint.context` (worker node), probe every same-context
        // pair and one representative cross-context pair so startup and memory stay `O(P)`.
        let contexts: Vec<Option<u64>> = endpoints
            .iter()
            .map(|endpoint| endpoint.map(|ep| ep.context))
            .collect();
        let mut by_context: BTreeMap<u64, Vec<(usize, PeerEndpoint)>> = BTreeMap::new();
        let mut any_missing_endpoint = false;
        for (index, endpoint) in endpoints.into_iter().enumerate() {
            if let Some(ep) = endpoint {
                by_context.entry(ep.context).or_default().push((index, ep));
            } else {
                any_missing_endpoint = true;
            }
        }
        let mut intra_links = BTreeMap::new();
        let mut any_intra_host_staged = false;
        for group in by_context.values() {
            for &(from, source) in group {
                for &(to, _) in group {
                    if from == to {
                        continue;
                    }
                    let class = self.children[to].link_to(source)?;
                    if class.is_cluster_peer() && self.fabric.is_none() {
                        return Err(HostError::invalid_args(
                            "cluster peer links require a ClusterFabric on SpanningRuntime",
                        ));
                    }
                    if class == PeerLinkClass::HostStaged {
                        any_intra_host_staged = true;
                    }
                    intra_links.insert((from, to), class);
                }
            }
        }
        let mut cross_context = PeerLinkClass::HostStaged;
        let has_multiple_contexts = by_context.len() > 1;
        if has_multiple_contexts {
            let mut groups = by_context.values();
            if let (Some(first_group), Some(second_group)) = (groups.next(), groups.next())
                && let (Some(&(_, source)), Some(&(to, _))) =
                    (first_group.first(), second_group.first())
            {
                let class = self.children[to].link_to(source)?;
                if class.is_cluster_peer() && self.fabric.is_none() {
                    return Err(HostError::invalid_args(
                        "cluster peer links require a ClusterFabric on SpanningRuntime",
                    ));
                }
                cross_context = class;
            }
        }
        self.any_host_staged = any_missing_endpoint
            || any_intra_host_staged
            || (has_multiple_contexts && cross_context == PeerLinkClass::HostStaged);
        self.links = LinkMatrix::Sparse {
            contexts,
            cross_context,
            intra_links,
            counters: BTreeMap::new(),
        };
        Ok(())
    }

    /// Fetch into every partition the bytes `args` read that it lacks: per
    /// buffer, the union of the binding windows is the read set.
    fn make_coherent(&mut self, args: &[Arg<'_>]) -> HostResult<()> {
        self.make_coherent_except(args, &BTreeSet::new())
    }

    fn make_coherent_except(
        &mut self,
        args: &[Arg<'_>],
        skip_args: &BTreeSet<usize>,
    ) -> HostResult<()> {
        let mut reads: BTreeMap<u64, RangeSet> = BTreeMap::new();
        for (position, arg) in args.iter().enumerate() {
            if skip_args.contains(&position) {
                continue;
            }
            let Arg::Buffer {
                id,
                offset_bytes,
                span_bytes,
            } = arg
            else {
                continue;
            };
            reads
                .entry(*id)
                .or_default()
                .insert(*offset_bytes, offset_bytes.saturating_add(*span_bytes));
        }
        for (buffer, read) in reads {
            self.fetch_missing(buffer, &read)?;
        }
        Ok(())
    }

    /// Fetch into every partition the part of `read` it does not hold
    /// current, from the first partition. A fetch that moves the whole read
    /// set is a [`SpanSyncKind::StaleCoherence`] sync, one that moves part of
    /// it a [`SpanSyncKind::HaloExchange`] sync. A read set every partition
    /// already holds moves and counts nothing.
    fn fetch_missing(&mut self, buffer: u64, read: &RangeSet) -> HostResult<()> {
        let need = self
            .logical(buffer)?
            .residency
            .missing_from_replicas(read)
            .map_err(|refusal| match refusal {
                residency::FetchRefusal::BeyondExtent(partition) => {
                    HostError::internal("a launch reads beyond a partition's allocation")
                        .with_arg("buffer", buffer.to_string())
                        .with_arg("partition", partition.to_string())
                }
                residency::FetchRefusal::SourceStale => {
                    HostError::internal("the first partition does not hold the bytes a fetch needs")
                        .with_arg("buffer", buffer.to_string())
                }
            })?;
        let transfers: Vec<BufferTransfer> = need
            .ranges()
            .iter()
            .map(|&(from, to)| BufferTransfer {
                child: 0,
                buffer,
                offset: from,
                len: to - from,
            })
            .collect();
        if transfers.is_empty() {
            return Ok(());
        }
        let kind = if need == *read {
            SpanSyncKind::StaleCoherence
        } else {
            SpanSyncKind::HaloExchange
        };
        self.synced(kind, |this| this.move_ranges(&transfers))
    }

    fn validate_binding(&self, args: &[Arg<'_>], position: usize) -> HostResult<(u64, u64, u64)> {
        let (buffer, offset, span) = Self::buffer_arg(args, position)?;
        let logical = self.logical(buffer)?;
        if matches!(logical.layout, Layout::Slab(_)) {
            // Untyped launch forms have no per-binding origin or ownership
            // proof: binding the slab would use the wrong address or need an
            // unplanned gather. Typed private lane windows bypass this path.
            return Err(HostError::device_not_yet(format!(
                "argument {position} binds spanned buffer {buffer}, which is held as a slab: no \
                 typed window proof addresses its partition's share, and a slab is never \
                 gathered silently"
            ))
            .with_arg("refusal", "slab_buffer_in_launch")
            .with_arg("buffer", buffer.to_string())
            .with_arg("argument", position.to_string())
            .with_arg("layout", "slab"));
        }
        if logical.handles.as_slice().len() != self.children.len() {
            return Err(HostError::invalid_args(
                "spanned buffer does not have one replica per partition",
            ));
        }
        let end = offset
            .checked_add(span)
            .ok_or_else(|| HostError::invalid_args("spanned buffer binding range overflows"))?;
        if end > logical.len_bytes {
            return Err(HostError::invalid_args(
                "spanned buffer binding exceeds its allocation",
            ));
        }
        Ok((buffer, offset, span))
    }

    fn validate_all_bindings(&self, args: &[Arg<'_>]) -> HostResult<()> {
        self.validate_all_bindings_except(args, &BTreeSet::new())
    }

    fn validate_all_bindings_except(
        &self,
        args: &[Arg<'_>],
        skip_args: &BTreeSet<usize>,
    ) -> HostResult<()> {
        for (position, arg) in args.iter().enumerate() {
            if skip_args.contains(&position) {
                continue;
            }
            if matches!(arg, Arg::Buffer { .. }) {
                self.validate_binding(args, position)?;
            }
        }
        Ok(())
    }

    fn checked_write_range(
        &self,
        args: &[Arg<'_>],
        position: usize,
        relative_offset: u64,
        len: u64,
    ) -> HostResult<(u64, u64, u64)> {
        let (buffer, binding_offset, binding_span) = self.validate_binding(args, position)?;
        let relative_end = relative_offset
            .checked_add(len)
            .ok_or_else(|| HostError::invalid_args("spanned write range overflows"))?;
        if relative_end > binding_span {
            return Err(
                HostError::invalid_args("spanned write range exceeds its binding")
                    .with_arg("refusal", "write_range_exceeds_binding"),
            );
        }
        let offset = binding_offset
            .checked_add(relative_offset)
            .ok_or_else(|| HostError::invalid_args("spanned write offset overflows"))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| HostError::invalid_args("spanned write range overflows"))?;
        if end > self.logical(buffer)?.len_bytes {
            return Err(HostError::invalid_args(
                "spanned write range exceeds its allocation",
            ));
        }
        Ok((buffer, offset, len))
    }

    fn preflight_first_writes(
        &self,
        args: &[Arg<'_>],
        written: &[BindingWriteRange],
        local: &[usize],
    ) -> HostResult<FirstWritePlan> {
        self.validate_all_bindings(args)?;
        let mut transfers = Vec::with_capacity(written.len());
        let mut partial_buffers = BTreeSet::new();
        for write in written {
            let (_, _, binding_span) = self.validate_binding(args, write.argument)?;
            let transfer = self.checked_write_range(
                args,
                write.argument,
                write.offset_bytes,
                write.len_bytes,
            )?;
            if write.offset_bytes != 0 || write.len_bytes != binding_span {
                partial_buffers.insert(transfer.0);
            }
            transfers.push(BufferTransfer {
                child: 0,
                buffer: transfer.0,
                offset: transfer.1,
                len: transfer.2,
            });
        }
        let mut local_buffers = Vec::with_capacity(local.len());
        for &position in local {
            local_buffers.push(self.validate_binding(args, position)?);
        }
        Ok(FirstWritePlan {
            transfers,
            partial_buffers,
            local_buffers,
        })
    }

    fn preflight_unit_writes_with_slabs(
        &self,
        args: &[Arg<'_>],
        own_writes: &[UnitWrite],
        shares: &[(u64, u64)],
        units: u64,
        admitted_slabs: &BTreeSet<usize>,
    ) -> HostResult<Vec<BufferTransfer>> {
        self.validate_all_bindings_except(args, admitted_slabs)?;
        let capacity = own_writes.len().saturating_mul(shares.len());
        let mut transfers = Vec::with_capacity(capacity);
        for write in own_writes {
            let (buffer, binding_offset, binding_span) = if admitted_slabs.contains(&write.argument)
            {
                Self::buffer_arg(args, write.argument)?
            } else {
                self.validate_binding(args, write.argument)?
            };
            let is_slab = admitted_slabs.contains(&write.argument);
            let (slab_global_origin, effective_binding_span) = if is_slab {
                let logical = self.logical(buffer)?;
                let (origin, global_len) = self.slab_window(buffer, logical);
                (origin, global_len)
            } else {
                (0, binding_span)
            };
            let unit_bytes_total = units
                .checked_mul(write.bytes_per_unit)
                .ok_or_else(|| HostError::invalid_args("spanned own write size overflows"))?;
            let total_bytes = match write.extent {
                UnitExtent::Whole => unit_bytes_total,
                UnitExtent::Clipped(total) => {
                    if total > unit_bytes_total {
                        return Err(HostError::invalid_args(
                            "spanned own write units do not cover its total bytes",
                        )
                        .with_arg("refusal", "own_write_units_short_of_total"));
                    }
                    total
                }
                UnitExtent::Mirrored(span) => span,
                UnitExtent::Tiled {
                    rows,
                    columns,
                    stride_bytes,
                    total,
                } => {
                    if is_slab {
                        return Err(HostError::invalid_args(
                            "tiled own writes do not support slabs",
                        ));
                    }
                    TiledWriteGeometry {
                        rows,
                        columns,
                        stride: stride_bytes,
                        bytes_per_unit: write.bytes_per_unit,
                        total,
                        units,
                    }
                    .ranges(0, 0)?;
                    total
                }
            };
            let end = write
                .base_bytes
                .checked_add(total_bytes)
                .ok_or_else(|| HostError::invalid_args("spanned own write range overflows"))
                .map_err(|error| error.with_arg("refusal", "own_write_range_overflows"))?;
            if end > effective_binding_span {
                return Err(
                    HostError::invalid_args("spanned own write range exceeds its binding")
                        .with_arg("refusal", "own_write_range_exceeds_binding"),
                );
            }
            for (child, &(first, end_unit)) in shares.iter().enumerate() {
                if first > end_unit || end_unit > units {
                    return Err(HostError::invalid_args(
                        "spanned own write share exceeds its unit range",
                    ));
                }
                if let UnitExtent::Tiled {
                    rows,
                    columns,
                    stride_bytes,
                    total,
                } = write.extent
                {
                    let ranges = TiledWriteGeometry {
                        rows,
                        columns,
                        stride: stride_bytes,
                        bytes_per_unit: write.bytes_per_unit,
                        total,
                        units,
                    }
                    .ranges(first, end_unit)?;
                    for (low, high) in ranges {
                        let offset = write.base_bytes.checked_add(low).ok_or_else(|| {
                            HostError::invalid_args("spanned own write offset overflows")
                        })?;
                        let (buffer, offset, len) =
                            self.checked_write_range(args, write.argument, offset, high - low)?;
                        transfers.push(BufferTransfer {
                            child,
                            buffer,
                            offset,
                            len,
                        });
                    }
                    continue;
                }
                let unit_bytes = |unit: u64| {
                    unit.checked_mul(write.bytes_per_unit).ok_or_else(|| {
                        HostError::invalid_args("spanned own write offset overflows")
                    })
                };
                let (unit_offset, len) = match write.extent {
                    UnitExtent::Whole => (unit_bytes(first)?, unit_bytes(end_unit - first)?),
                    // A forward share ends where the units end: a partly
                    // full last unit owns only the bytes before `total`.
                    UnitExtent::Clipped(total) => {
                        let low = unit_bytes(first)?.min(total);
                        (low, unit_bytes(end_unit)?.min(total) - low)
                    }
                    // Units count down from `span`: the share's last unit
                    // sets the low bound, its first unit the high bound.
                    UnitExtent::Tiled { .. } => {
                        return Err(HostError::internal(
                            "tiled write escaped its range handling",
                        ));
                    }
                    UnitExtent::Mirrored(span) => {
                        let low = span.saturating_sub(unit_bytes(end_unit)?);
                        (low, span.saturating_sub(unit_bytes(first)?) - low)
                    }
                };
                let offset = write
                    .base_bytes
                    .checked_add(unit_offset)
                    .ok_or_else(|| HostError::invalid_args("spanned own write offset overflows"))?;
                let (buffer, absolute_offset, len) = if is_slab {
                    let end = offset
                        .checked_add(len)
                        .ok_or_else(|| HostError::invalid_args("spanned write range overflows"))?;
                    if end > effective_binding_span {
                        return Err(HostError::invalid_args(
                            "spanned write range exceeds its binding",
                        ));
                    }
                    let abs_global = binding_offset
                        .checked_add(offset)
                        .ok_or_else(|| HostError::invalid_args("spanned write offset overflows"))?;
                    let abs = if len == 0 {
                        0
                    } else {
                        let abs = abs_global.checked_sub(slab_global_origin).ok_or_else(|| {
                            HostError::device_not_yet(format!(
                                "partition {child} write [{abs_global}, {}) of slab buffer {buffer} \
                                 precedes its sub-cluster window origin {slab_global_origin}",
                                abs_global.saturating_add(len)
                            ))
                            .with_arg("refusal", "slab_write_outside_owned")
                            .with_arg("buffer", buffer.to_string())
                            .with_arg("partition", child.to_string())
                        })?;
                        let logical = self.logical(buffer)?;
                        let (owned_lo, owned_hi) = logical.owned[child];
                        if logical.handles.as_slice()[child].is_none()
                            || abs < owned_lo
                            || abs
                                .checked_add(len)
                                .is_none_or(|write_end| write_end > owned_hi)
                        {
                            return Err(HostError::device_not_yet(format!(
                                "partition {child} write [{abs}, {}) of slab buffer {buffer} lies \
                                 outside its owned range [{owned_lo}, {owned_hi})",
                                abs.saturating_add(len)
                            ))
                            .with_arg("refusal", "slab_write_outside_owned")
                            .with_arg("buffer", buffer.to_string())
                            .with_arg("partition", child.to_string()));
                        }
                        abs
                    };
                    (buffer, abs, len)
                } else {
                    self.checked_write_range(args, write.argument, offset, len)?
                };
                transfers.push(BufferTransfer {
                    child,
                    buffer,
                    offset: absolute_offset,
                    len,
                });
            }
        }
        Ok(transfers)
    }

    fn preflight_min_nonzero(
        &self,
        args: &[Arg<'_>],
        positions: &[usize],
    ) -> HostResult<Vec<(u64, u64, u64)>> {
        let mut ranges = Vec::with_capacity(positions.len());
        for &position in positions {
            let (buffer, offset, span) = self.validate_binding(args, position)?;
            if span % 4 != 0 {
                return Err(HostError::invalid_args(
                    "spanned minimum-nonzero range is not a whole number of u32 words",
                ));
            }
            ranges.push((buffer, offset, span));
        }
        Ok(ranges)
    }

    /// Each partition wrote its own range of each written binding.
    fn note_own_writes(&mut self, transfers: &[BufferTransfer]) -> HostResult<()> {
        let mut by_buffer: BTreeMap<u64, Vec<(usize, u64, u64)>> = BTreeMap::new();
        for transfer in transfers {
            by_buffer.entry(transfer.buffer).or_default().push((
                transfer.child,
                transfer.offset,
                transfer.len,
            ));
        }
        for (buffer, writes) in by_buffer {
            let logical = self
                .machine
                .buffers
                .entries
                .get_mut(&buffer)
                .ok_or_else(|| {
                    HostError::device_invalid_handle("written spanned buffer was released")
                })?;
            logical
                .residency
                .written_batch(&writes)
                .ok_or_else(|| HostError::internal("spanned buffer version space exhausted"))?;
        }
        Ok(())
    }

    fn gather_own_writes(
        &mut self,
        kind: SpanSyncKind,
        transfers: &[BufferTransfer],
    ) -> HostResult<()> {
        self.synced(kind, |this| this.move_ranges(transfers))
    }

    /// Note each fault record range a split launch left on the partitions.
    /// Nothing is read: the combine waits for the host to observe the record.
    /// A range that continues the previous one (the dispatcher bump-allocates
    /// its records) extends it, so a delivery combines one run per buffer.
    fn defer_faults(&mut self, ranges: &[(u64, u64, u64)]) {
        self.defer_fault_ranges(ranges, false);
    }

    /// As [`Self::defer_faults`] for ranges of KIR fault records.
    fn defer_fault_records(&mut self, ranges: &[(u64, u64, u64)]) {
        self.defer_fault_ranges(ranges, true);
    }

    fn defer_fault_ranges(&mut self, ranges: &[(u64, u64, u64)], records: bool) {
        self.machine
            .buffers
            .defer_faults(ranges, records, self.sync.entry());
    }

    /// Combine the deferred fault words of `buffer` that overlap
    /// `[offset, offset + len)`, so the first partition's replica holds the
    /// minimum nonzero word of every partition there. One sync for the whole
    /// call; a call with nothing deferred there touches no device.
    fn flush_faults(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        let plan = self.machine.buffers.prepare_faults(buffer, offset, len);
        if plan.is_empty() {
            return Ok(());
        }
        let frame = EntryFrame::enter(&self.sync);
        let combined = self.synced(SpanSyncKind::FaultCombine, |this| {
            for run in plan.runs() {
                this.sync.set_entry(&run.entry);
                if run.records {
                    this.combine_lowest_lane(buffer, run.offset, run.len)?;
                } else {
                    this.combine_min_nonzero(buffer, run.offset, run.len)?;
                }
            }
            Ok(())
        });
        frame.finish(&mut self.sync);
        // A failed combine is idempotent and retains every selected range.
        self.machine.buffers.finish_faults(plan, combined.is_ok());
        combined
    }

    /// A host write of `[offset, offset + len)` to every replica: a deferred
    /// fault range it covers is overwritten on every partition (nothing left
    /// to combine); one it only partly covers combines first.
    fn settle_faults_for_write(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        self.machine.buffers.overwrite_faults(buffer, offset, len);
        self.flush_faults(buffer, offset, len)
    }

    fn read_all_children(
        &mut self,
        buffer: u64,
        offset: u64,
        len: u64,
    ) -> HostResult<Vec<Vec<u8>>> {
        let count = self.children.len();
        if count > 1 && self.fabric.is_some() {
            let mut requests = Vec::with_capacity(count);
            for child in 0..count {
                let handle = self.replica(buffer, child)?;
                requests.push((child, handle, offset, len));
            }
            if let Some(result) = self
                .fabric
                .as_mut()
                .and_then(|fabric| fabric.read_batch(&requests))
            {
                return match result {
                    Ok(slices) => Ok(slices),
                    Err((child, error)) => Err(self.poison_child_error(child, error)),
                };
            }
        }
        let mut slices = Vec::with_capacity(count);
        for child in 0..count {
            slices.push(self.read_child(child, buffer, offset, len)?);
        }
        Ok(slices)
    }

    /// Combine the `u32` words of `[offset, offset + len)` by the minimum
    /// nonzero word across the partitions, gathered into the first
    /// partition's replica (the one every host read comes from).
    fn combine_min_nonzero(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        if len == 0 {
            return Ok(());
        }
        let mut slices = self.read_all_children(buffer, offset, len)?.into_iter();
        let Some(mut combined) = slices.next() else {
            return Ok(());
        };
        for (idx, words) in slices.enumerate() {
            let from = idx + 1;
            // Gathering partition `from`'s record to the first partition is
            // traffic too.
            self.count_transfer(from, 0, len, PeerLinkClass::HostStaged);
            let (into_words, _) = combined.as_chunks_mut::<4>();
            let (from_words, _) = words.as_chunks::<4>();
            for (into, word) in into_words.iter_mut().zip(from_words) {
                let a = u32::from_le_bytes(*into);
                let b = u32::from_le_bytes(*word);
                let min = match (a, b) {
                    (0, b) => b,
                    (a, 0) => a,
                    (a, b) => a.min(b),
                };
                *into = min.to_le_bytes();
            }
        }
        let first = self.replica(buffer, 0)?;
        self.write_child(0, first, offset, &combined)
    }

    /// Combine the KIR fault records of `[offset, offset + len)` across the
    /// partitions, gathered into the first partition's replica (the one every
    /// host read comes from): each record is the whole record of the lowest
    /// nonzero lane word, so the code, lane and detail always belong to one
    /// lane. The lane word's top bit is the lock a winning lane holds while it
    /// writes the other words; a settled record has it clear.
    fn combine_lowest_lane(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        if len == 0 {
            return Ok(());
        }
        let record = FAULT_RECORD_BYTES as usize;
        let mut slices = self.read_all_children(buffer, offset, len)?.into_iter();
        let Some(mut combined) = slices.next() else {
            return Ok(());
        };
        for (idx, theirs) in slices.enumerate() {
            let from = idx + 1;
            self.count_transfer(from, 0, len, PeerLinkClass::HostStaged);
            for (into, other) in combined
                .chunks_exact_mut(record)
                .zip(theirs.chunks_exact(record))
            {
                let lane = crate::runtime::fault_lane_word;
                let (a, b) = (lane(into).unwrap_or(0), lane(other).unwrap_or(0));
                if b != 0 && (a == 0 || b < a) {
                    into.copy_from_slice(other);
                }
            }
        }
        let first = self.replica(buffer, 0)?;
        self.write_child(0, first, offset, &combined)
    }

    /// The positions of fault records a split launch combines, validated as
    /// whole-record ranges of bound buffers.
    fn preflight_fault_records(
        &self,
        args: &[Arg<'_>],
        positions: &[usize],
    ) -> HostResult<Vec<(u64, u64, u64)>> {
        let mut ranges = Vec::with_capacity(positions.len());
        for &position in positions {
            let (buffer, offset, span) = self.validate_binding(args, position)?;
            if span % FAULT_RECORD_BYTES != 0 {
                return Err(HostError::invalid_args(
                    "spanned fault record range is not a whole number of records",
                ));
            }
            ranges.push((buffer, offset, span));
        }
        Ok(ranges)
    }

    fn buffer_arg(args: &[Arg<'_>], position: usize) -> HostResult<(u64, u64, u64)> {
        match args.get(position) {
            Some(Arg::Buffer {
                id,
                offset_bytes,
                span_bytes,
            }) => Ok((*id, *offset_bytes, *span_bytes)),
            Some(Arg::Bytes(_)) | None => Err(HostError::invalid_args(format!(
                "spanned launch names argument {position}, which is not a buffer"
            ))),
        }
    }

    fn next_launch_id(&mut self, entry: &str, mode: LaunchMode) -> HostResult<LaunchId> {
        self.machine
            .launches
            .complete(&mut self.entries, &mut self.span, entry, mode)
            .ok_or_else(|| HostError::internal("spanning launch id space exhausted"))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_first(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        written: &[BindingWriteRange],
        local: &[usize],
        reason: SpanFallback,
    ) -> HostResult<LaunchId> {
        let _next_launch = self.next_launch_candidate()?;
        let write_plan = self.preflight_first_writes(args, written, local)?;
        let child_module = self.child_module(module, 0)?;
        let child_args = self.child_args(0, args, None)?;
        for &buffer in &write_plan.partial_buffers {
            // The untouched bytes stay current: fetch the whole buffer.
            let len = self.logical(buffer)?.len_bytes;
            self.fetch_missing(buffer, &RangeSet::of(0, len))?;
        }
        let result = if self.leaf_stride > 1 {
            self.children[0].launch_spanned(
                child_module,
                entry,
                &child_args,
                geometry,
                &LaunchSpan::First {
                    written: written.to_vec(),
                    local: local.to_vec(),
                    reason,
                },
            )
        } else {
            self.children[0].launch(child_module, entry, &child_args, geometry)
        };
        self.child_result(0, result)?;
        for transfer in &write_plan.transfers {
            self.note_written(transfer.buffer, 0, transfer.offset, transfer.len)?;
        }
        // Only a host-staged pair reads the bytes on the host: a
        // device-to-device broadcast is ordered by events.
        if !written.is_empty() && self.any_host_staged {
            self.host_wait(true)?;
        }
        self.synced(SpanSyncKind::FirstBroadcast, |this| {
            this.move_ranges(&write_plan.transfers)
        })?;
        for (buffer, offset, span) in write_plan.local_buffers {
            self.note_written(buffer, 0, offset, span)?;
        }
        self.next_launch_id(entry, LaunchMode::First(reason))
    }

    fn launch_replicated(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let candidate = self.next_launch_candidate()?;
        self.validate_all_bindings(args)?;
        self.make_coherent(args)?;
        let mut frame = launch::ReplicatedLaunch::new(candidate, self.children.len());
        let completed = loop {
            match frame.next() {
                launch::ReplicatedNext::Request { child, pending } => {
                    let child_module = self.child_module(module, child)?;
                    let child_args = self.child_args(child, args, None)?;
                    let result = if self.leaf_stride > 1 {
                        self.children[child].launch_spanned(
                            child_module,
                            entry,
                            &child_args,
                            geometry,
                            &LaunchSpan::Replicate,
                        )
                    } else {
                        self.children[child].launch(child_module, entry, &child_args, geometry)
                    };
                    self.child_result(child, result)?;
                    frame = pending.encoded();
                }
                launch::ReplicatedNext::Complete(completed) => break completed,
            }
        };
        completed
            .commit(
                &mut self.machine.launches,
                &mut self.entries,
                &mut self.span,
                entry,
            )
            .ok_or_else(|| HostError::internal("spanning launch id space exhausted"))
    }

    fn launch_shared_once(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        mode: LaunchMode,
    ) -> HostResult<LaunchId> {
        let logical_id = self.next_launch_candidate()?;
        let result = self.children[0].launch(module, entry, args, geometry);
        match self.child_result(0, result) {
            Ok(child_id) => {
                self.machine.launches.record(child_id, logical_id);
                self.next_launch_id(entry, mode)
            }
            Err(error) => {
                let mut error = error;
                error.launch_ids = self.machine.launches.failed_shared(
                    logical_id,
                    [],
                    std::mem::take(&mut error.launch_ids),
                );
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_split(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        lane_range_arg: InlineWord,
        lanes: u64,
        own_writes: &[UnitWrite],
        min_nonzero_u32: &[usize],
        fault_records: &[usize],
        slab_bindings: &[SlabBinding],
        unit_range: Option<(u64, u64)>,
    ) -> HostResult<LaunchId> {
        let count = match self.memory {
            SpanMemory::Shared => self.partitions.len() as u64,
            SpanMemory::Private => self.children.len() as u64,
        };
        if count == 0 {
            return Err(HostError::invalid_args(
                "spanning runtime has no open partition",
            ));
        }
        if self.memory == SpanMemory::Shared {
            let logical_id = self.next_launch_candidate()?;
            self.launch_shared_shares(
                module,
                entry,
                args,
                geometry,
                SharedSplit::Lanes {
                    range_arg: lane_range_arg,
                    lanes,
                },
                logical_id,
            )?;
            return self.next_launch_id(entry, LaunchMode::Split);
        }
        let _next_launch = self.next_launch_candidate()?;
        let (base_unit, active_units) = match unit_range {
            Some((first, end)) => {
                if first > end || end > lanes {
                    return Err(HostError::invalid_args(
                        "sub-span lane range exceeds global lane count",
                    ));
                }
                (first, end - first)
            }
            None => (0, lanes),
        };
        let shares = self.split_units(active_units, base_unit);
        let slab_plan =
            self.preflight_split_slabs(args, lane_range_arg, own_writes, slab_bindings, &shares)?;
        let transfers = self.preflight_unit_writes_with_slabs(
            args,
            own_writes,
            &shares,
            lanes,
            &slab_plan.admitted_args,
        )?;
        let fault_ranges = self.preflight_min_nonzero(args, min_nonzero_u32)?;
        let record_ranges = self.preflight_fault_records(args, fault_records)?;
        let nested_span = (self.leaf_stride > 1).then(|| LaunchSpan::Split {
            lane_range_arg,
            lanes,
            own_writes: own_writes.to_vec(),
            min_nonzero_u32: min_nonzero_u32.to_vec(),
            fault_records: fault_records.to_vec(),
            slab_bindings: slab_bindings.to_vec(),
        });
        let LaunchGeometry { grid, block } = geometry;
        let width = u64::from(block[0]).max(1);
        // Just enough workgroups to cover each share.
        self.launch_shares_with_slabs(
            module,
            entry,
            args,
            geometry,
            lane_range_arg,
            &shares,
            &slab_plan,
            nested_span.as_ref().map(|span| (span, shares.as_slice())),
            |share| share.div_ceil(width).min(u64::from(grid[0])),
        )?;
        self.note_own_writes(&transfers)?;
        let replica_transfers: Vec<BufferTransfer> = transfers
            .into_iter()
            .filter(|transfer| !slab_plan.admitted_buffers.contains(&transfer.buffer))
            .collect();
        if !replica_transfers.is_empty() {
            self.gather_own_writes(SpanSyncKind::OwnWriteGather, &replica_transfers)?;
        }
        self.defer_faults(&fault_ranges);
        self.defer_fault_records(&record_ranges);
        self.next_launch_id(entry, LaunchMode::Split)
    }

    fn launch_private_lanes(
        &mut self,
        module: ModuleId,
        entry: &str,
        launch: PrivateLaneLaunch<'_, '_>,
    ) -> HostResult<LaunchId> {
        let _next_launch = self.next_launch_candidate()?;
        let plan = self.preflight_private_lanes(launch)?;
        let PrivateLaneLaunch {
            args,
            geometry,
            lane_range_arg,
            lanes: _,
            bindings: _,
            fault_binding,
            own_writes: _,
            min_nonzero_u32: _,
        } = launch;
        for &(buffer, offset, len) in &plan.fault_ranges {
            self.settle_faults_for_write(buffer, offset, len)?;
        }
        for buffer in &plan.replica_reads {
            let len = self.logical(*buffer)?.len_bytes;
            self.fetch_missing(*buffer, &RangeSet::of(0, len))?;
        }
        if !plan.transfers.is_empty() {
            self.synced(SpanSyncKind::HaloExchange, |this| {
                this.move_window_transfers(&plan.transfers)
            })?;
        }

        let block = geometry.block;
        let width = u64::from(block[0]).max(1);
        let mut sequence = launch::ShareSequence::new(&plan.shares);
        loop {
            let (child, first, end, pending) = match sequence.next() {
                launch::ShareNext::Request {
                    child,
                    first,
                    end,
                    pending,
                } => (child, first, end, pending),
                launch::ShareNext::Complete => break,
            };
            let child_module = self.child_module(module, child)?;
            let range = lane_range_bytes(first, end)?;
            let mut patched_bytes = BTreeMap::new();
            let child_args = self.private_window_args(
                child,
                args,
                lane_range_arg,
                &range,
                &plan.origin_words[child],
                &mut patched_bytes,
                fault_binding,
            )?;
            let window = &plan.windows[child];
            let child_geometry = LaunchGeometry::new(
                [
                    u32::try_from(
                        (end - first)
                            .div_ceil(width)
                            .min(u64::from(geometry.grid[0])),
                    )
                    .map_err(|_| {
                        HostError::invalid_args("private lane share exceeds launch grid")
                    })?,
                    1,
                    1,
                ],
                block,
            );
            let result = self.children[child].launch_windowed(
                child_module,
                entry,
                &child_args,
                child_geometry,
                window,
            );
            self.child_result(child, result)?;
            for &(_, buffer, element_bytes) in &plan.writes {
                let offset = first.checked_mul(element_bytes).ok_or_else(|| {
                    HostError::invalid_args("private owned write offset overflows")
                })?;
                let len = (end - first).checked_mul(element_bytes).ok_or_else(|| {
                    HostError::invalid_args("private owned write length overflows")
                })?;
                self.note_written(buffer, child, offset, len)?;
            }
            sequence = pending.encoded();
        }
        self.defer_faults(&plan.fault_ranges);
        self.next_launch_id(entry, LaunchMode::Split)
    }

    #[allow(clippy::too_many_arguments)]
    fn private_window_args<'src: 'patched, 'patched>(
        &self,
        child: usize,
        args: &[Arg<'src>],
        lane_range_arg: InlineWord,
        lane_range: &[u8; 8],
        origin_words: &BTreeMap<InlineWord, [u8; 16]>,
        patched_bytes: &'patched mut BTreeMap<usize, Vec<u8>>,
        fault_binding: Option<usize>,
    ) -> HostResult<Vec<Arg<'patched>>> {
        patch_window_words(
            args,
            lane_range_arg,
            lane_range,
            origin_words,
            patched_bytes,
        )?;
        args.iter()
            .enumerate()
            .map(|(index, arg)| match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let logical = self.logical(*id)?;
                    let handle = self.replica(*id, child)?;
                    if fault_binding == Some(index) {
                        return Ok(Arg::Buffer {
                            id: handle.id,
                            offset_bytes: *offset_bytes,
                            span_bytes: *span_bytes,
                        });
                    }
                    let extent = logical.residency.extent[child];
                    if *offset_bytes != 0 || *span_bytes != logical.len_bytes {
                        return Err(HostError::invalid_args(
                            "private window argument is not the complete logical buffer",
                        )
                        .with_arg("refusal", "private_binding_not_full_dense_tensor")
                        .with_arg("argument", index.to_string()));
                    }
                    Ok(Arg::Buffer {
                        id: handle.id,
                        offset_bytes: 0,
                        span_bytes: extent.1 - extent.0,
                    })
                }
                Arg::Bytes(bytes) => Ok(Arg::Bytes(
                    patched_bytes.get(&index).map_or(*bytes, Vec::as_slice),
                )),
            })
            .collect()
    }

    fn launch_split_workgroups(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        split: WorkgroupSplit<'_>,
        unit_range: Option<(u64, u64)>,
    ) -> HostResult<LaunchId> {
        let workgroups = u64::from(geometry.grid[0]);
        let per_unit = u64::from(split.workgroups_per_unit);
        if per_unit == 0 || !workgroups.is_multiple_of(per_unit) {
            return Err(HostError::invalid_args(
                "workgroup range does not cover whole output units",
            ));
        }
        let units = workgroups / per_unit;
        let count = match self.memory {
            SpanMemory::Shared => self.partitions.len() as u64,
            SpanMemory::Private => self.children.len() as u64,
        };
        if count == 0 {
            return Err(HostError::invalid_args(
                "spanning runtime has no open partition",
            ));
        }
        if self.memory == SpanMemory::Shared {
            let logical_id = self.next_launch_candidate()?;
            self.launch_shared_shares(
                module,
                entry,
                args,
                geometry,
                SharedSplit::Workgroups {
                    range_arg: split.range_arg,
                    units,
                    workgroups_per_unit: per_unit,
                },
                logical_id,
            )?;
            return self.next_launch_id(entry, LaunchMode::Split);
        }
        let _next_launch = self.next_launch_candidate()?;
        let (base_unit, active_units) = match unit_range {
            Some((first, end)) => {
                if first > end || end > units {
                    return Err(HostError::invalid_args(
                        "sub-span workgroup unit range exceeds global unit count",
                    ));
                }
                (first, end - first)
            }
            None => (0, units),
        };
        let shares = self.split_units(active_units, base_unit);
        let groups: Vec<_> = shares
            .iter()
            .map(|(first, end)| (first * per_unit, end * per_unit))
            .collect();
        let range_word = split.range_arg;
        let slab_plan =
            self.preflight_split_slabs(args, range_word, split.writes, split.slabs, &shares)?;
        let transfers = self.preflight_unit_writes_with_slabs(
            args,
            split.writes,
            &shares,
            units,
            &slab_plan.admitted_args,
        )?;
        // A slab-owned write's share must cover exactly the partition's owned
        // bytes: the share's units × bytes per unit. A share that over- or
        // under-covers leaves the owned rows half-written or written twice.
        for write in split.writes {
            if !slab_plan.admitted_args.contains(&write.argument) {
                continue;
            }
            let (buffer, _, _) = Self::buffer_arg(args, write.argument)?;
            let logical = self.logical(buffer)?;
            let (slab_origin, _) = self.slab_window(buffer, logical);
            for (child, &(first, end)) in shares.iter().enumerate() {
                if first == end {
                    continue;
                }
                let (owned_lo, owned_hi) = logical.owned[child];
                let global_owned_lo = slab_origin.saturating_add(owned_lo);
                let global_owned_hi = slab_origin.saturating_add(owned_hi);
                let share_lo = first.saturating_mul(write.bytes_per_unit);
                let share_hi = end.saturating_mul(write.bytes_per_unit);
                let covers = share_lo == global_owned_lo
                    && share_hi - global_owned_lo == global_owned_hi - global_owned_lo;
                if !covers {
                    return Err(HostError::device_not_yet(format!(
                        "partition {child} workgroup share [{first}, {end}) × {} bytes does not \
                         equal its owned rows of slab buffer {buffer}",
                        write.bytes_per_unit
                    ))
                    .with_arg("refusal", "workgroup_share_rows_mismatch")
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", child.to_string()));
                }
            }
        }
        let fault_ranges = self.preflight_min_nonzero(args, split.faults)?;
        let nested_span = (self.leaf_stride > 1).then(|| LaunchSpan::SplitWorkgroups {
            range_arg: split.range_arg,
            workgroups_per_unit: split.workgroups_per_unit,
            own_writes: split.writes.to_vec(),
            min_nonzero_u32: split.faults.to_vec(),
            slab_bindings: split.slabs.to_vec(),
        });
        // Exactly the share's workgroups: the range input offsets them.
        self.launch_shares_with_slabs(
            module,
            entry,
            args,
            geometry,
            range_word,
            &groups,
            &slab_plan,
            nested_span.as_ref().map(|span| (span, shares.as_slice())),
            |share| share,
        )?;
        self.note_own_writes(&transfers)?;
        // A slab output's writes stay with their owners: its validity ranges
        // were updated per share above, so only replica writes all-gather.
        let replica_transfers: Vec<BufferTransfer> = transfers
            .into_iter()
            .filter(|transfer| !slab_plan.admitted_buffers.contains(&transfer.buffer))
            .collect();
        if !replica_transfers.is_empty() {
            self.gather_own_writes(SpanSyncKind::PartialsAllGather, &replica_transfers)?;
        }
        self.defer_faults(&fault_ranges);
        self.next_launch_id(entry, LaunchMode::Split)
    }

    /// Encode the physical shares of one logical shared-memory launch.
    ///
    /// The first pass validates every range and grid without encoding. Empty
    /// and single-share launches keep their direct no-op/[`DeviceRuntime::launch`]
    /// paths. Multiple shares use one [`DeviceRuntime::launch_same_entry`] call:
    /// the default still encodes the same ordered physical launches, while an
    /// override may batch their encoding. Every physical ID returned in the
    /// successful prefix is mapped to `logical_id` before the result is handled,
    /// including when a later share fails. Thus later fault translation and
    /// retirement see all queued work, while the logical launch and span stats
    /// are committed only after the whole batch succeeds.
    fn launch_shared_shares(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        split: SharedSplit,
        logical_id: LaunchId,
    ) -> HostResult<()> {
        let partitions = self.partitions.len() as u64;
        if partitions == 0 {
            return Err(HostError::invalid_args(
                "spanning runtime has no open partition",
            ));
        }
        let LaunchGeometry { grid, block } = geometry;
        if grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1 {
            return Err(
                HostError::invalid_args("a split launch needs a linear workgroup range")
                    .with_arg("refusal", "workgroup_range_not_linear"),
            );
        }
        let range_word = split.range_arg();
        if inline_word_bytes(args, range_word).is_none() {
            return Err(HostError::invalid_args(
                "spanned launch range is not an aligned 8-byte inline word",
            ));
        }

        let nonempty = split.nonempty_partitions(partitions);
        for partition in 0..nonempty {
            let (first, end) = split.partition_range(partition, partitions)?;
            lane_range_bytes(first, end)?;
            u32::try_from(split.grid(first, end, geometry)).map_err(|_| {
                HostError::invalid_args("spanned launch share exceeds the grid range")
            })?;
        }

        let share = |partition| {
            let (first, end) = split.partition_range(partition, partitions)?;
            let range = lane_range_bytes(first, end)?;
            let span_grid = [
                u32::try_from(split.grid(first, end, geometry)).map_err(|_| {
                    HostError::invalid_args("spanned launch share exceeds the grid range")
                })?,
                1,
                1,
            ];
            Ok((range, span_grid))
        };
        if nonempty == 0 {
            return Ok(());
        }
        if nonempty == 1 {
            let (range, span_grid) = share(0)?;
            let mut patched_bytes = BTreeMap::new();
            let child_args =
                Self::shared_args_once(args, (range_word, &range), &mut patched_bytes)?;
            let result = self.children[0].launch(
                module,
                entry,
                &child_args,
                LaunchGeometry::new(span_grid, block),
            );
            return match self.child_result(0, result) {
                Ok(child_id) => {
                    self.machine.launches.record(child_id, logical_id);
                    Ok(())
                }
                Err(error) => {
                    let mut error = error;
                    error.launch_ids = self.machine.launches.failed_shared(
                        logical_id,
                        [],
                        std::mem::take(&mut error.launch_ids),
                    );
                    Err(error)
                }
            };
        }

        let shares = (0..nonempty)
            .map(|partition| share(partition).map(|(range, grid)| ShareLaunch { range, grid }))
            .collect::<HostResult<Vec<_>>>()?;
        let mut encoded = Vec::with_capacity(shares.len());
        let result = if range_word.offset_bytes == 0
            && matches!(args.get(range_word.argument), Some(Arg::Bytes(bytes)) if bytes.len() == 8)
        {
            self.children[0].launch_same_entry(
                module,
                entry,
                args,
                range_word.argument,
                block,
                &shares,
                &mut encoded,
            )
        } else {
            let mut result = Ok(());
            for share in &shares {
                let mut patched_bytes = BTreeMap::new();
                let child_args =
                    Self::shared_args_once(args, (range_word, &share.range), &mut patched_bytes)?;
                match self.children[0].launch(
                    module,
                    entry,
                    &child_args,
                    LaunchGeometry::new(share.grid, block),
                ) {
                    Ok(id) => encoded.push(id),
                    Err(error) => {
                        result = Err(error);
                        break;
                    }
                }
            }
            result
        };
        let result = self.child_result(0, result);
        match result {
            Ok(()) => {
                for child_id in encoded {
                    self.machine.launches.record(child_id, logical_id);
                }
                Ok(())
            }
            Err(mut error) => {
                error.launch_ids = self.machine.launches.failed_shared(
                    logical_id,
                    encoded,
                    std::mem::take(&mut error.launch_ids),
                );
                Err(error)
            }
        }
    }

    /// Launch every private partition's precomputed share. The host waits
    /// for them before transport only when a pair is host-staged.
    #[allow(clippy::too_many_arguments)]
    fn launch_shares_with_slabs(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        range_arg: InlineWord,
        shares: &[(u64, u64)],
        slab_plan: &SplitSlabPlan,
        nested_dispatch: Option<(&LaunchSpan, &[(u64, u64)])>,
        groups: impl Fn(u64) -> u64,
    ) -> HostResult<()> {
        let LaunchGeometry { grid, block } = geometry;
        if grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1 {
            return Err(
                HostError::invalid_args("a split launch needs a linear workgroup range")
                    .with_arg("refusal", "workgroup_range_not_linear"),
            );
        }
        if inline_word_bytes(args, range_arg).is_none() {
            return Err(HostError::invalid_args(
                "spanned launch range is not an aligned 8-byte inline word",
            ));
        }
        let bounds: Vec<[u8; 8]> = shares
            .iter()
            .map(|(first, end)| lane_range_bytes(*first, *end))
            .collect::<HostResult<_>>()?;
        let child_modules = (0..self.children.len())
            .map(|child| self.child_module(module, child))
            .collect::<HostResult<Vec<_>>>()?;
        let span_grids = shares
            .iter()
            .map(|(first, end)| {
                if first == end {
                    return Ok(0);
                }
                u32::try_from(groups(end - first)).map_err(|_| {
                    HostError::invalid_args("spanned launch share exceeds the grid range")
                })
            })
            .collect::<HostResult<Vec<_>>>()?;
        self.validate_all_bindings_except(args, &slab_plan.admitted_args)?;
        self.make_coherent_except(args, &slab_plan.admitted_args)?;
        if !slab_plan.halo_transfers.is_empty() {
            if self.any_host_staged {
                self.host_wait(false)?;
            }
            self.synced(SpanSyncKind::HaloExchange, |this| {
                this.move_window_transfers(&slab_plan.halo_transfers)
            })?;
        }
        let mut gathered_temps: BTreeMap<(usize, usize), (DeviceHandle, u64)> = BTreeMap::new();
        if !slab_plan.explicit_gathers.is_empty() {
            if self.any_host_staged {
                self.host_wait(false)?;
            }
            let gathered = self.synced(SpanSyncKind::SlabGather, |this| {
                let mut temps: BTreeMap<(usize, usize), (DeviceHandle, u64)> = BTreeMap::new();
                for &(dest_child, arg_pos, buffer, len_bytes) in &slab_plan.explicit_gathers {
                    let temp = match this.children[dest_child].alloc(len_bytes) {
                        Ok(handle) => handle,
                        Err(error) => {
                            let error =
                                this.child_result::<()>(dest_child, Err(error)).unwrap_err();
                            for ((child, _), (handle, _)) in temps {
                                let release = this.children[child].release(handle);
                                // A failed rollback surfaces its own error: the
                                // child may still hold the gathered temporary.
                                this.child_result::<()>(child, release)?;
                            }
                            return Err(error);
                        }
                    };
                    let owners: Vec<(usize, u64, u64, u64)> = {
                        let logical = this.logical(buffer)?;
                        logical
                            .owned
                            .iter()
                            .enumerate()
                            .filter(|&(_, &(lo, hi))| lo < hi)
                            .map(|(owner, &(lo, hi))| {
                                (owner, lo, hi, logical.residency.extent[owner].0)
                            })
                            .collect()
                    };
                    for (owner, lo, hi, src_ext_lo) in owners {
                        let len = hi - lo;
                        let bytes = this.read_child(owner, buffer, lo - src_ext_lo, len)?;
                        this.write_child(dest_child, temp.clone(), lo, &bytes)?;
                        if owner != dest_child {
                            this.count_transfer(owner, dest_child, len, PeerLinkClass::HostStaged);
                        }
                    }
                    temps.insert((dest_child, arg_pos), (temp, len_bytes));
                }
                Ok(temps)
            })?;
            gathered_temps = gathered;
        }
        let empty_origins = BTreeMap::new();
        let mut launch_result = (|| -> HostResult<()> {
            let mut sequence = launch::ShareSequence::new(shares);
            loop {
                let (partition, pending) = match sequence.next() {
                    launch::ShareNext::Request {
                        child,
                        first: _,
                        end: _,
                        pending,
                    } => (child, pending),
                    launch::ShareNext::Complete => break,
                };
                let child_module = child_modules[partition];
                let mut patched_bytes = BTreeMap::new();
                let result = if let Some((span, unit_shares)) = nested_dispatch {
                    let child_args = self.child_args_with_slabs(
                        partition,
                        args,
                        None,
                        &empty_origins,
                        &slab_plan.per_child_local_buffers[partition],
                        &gathered_temps,
                        &mut patched_bytes,
                    )?;
                    self.children[partition].launch_sub_span(
                        child_module,
                        entry,
                        &child_args,
                        geometry,
                        span,
                        unit_shares[partition],
                    )
                } else {
                    let child_args = self.child_args_with_slabs(
                        partition,
                        args,
                        Some((range_arg, &bounds[partition])),
                        &slab_plan.per_child_origins[partition],
                        &slab_plan.per_child_local_buffers[partition],
                        &gathered_temps,
                        &mut patched_bytes,
                    )?;
                    let span_grid = [span_grids[partition], 1, 1];
                    self.children[partition].launch(
                        child_module,
                        entry,
                        &child_args,
                        LaunchGeometry::new(span_grid, block),
                    )
                };
                self.child_result(partition, result)?;
                sequence = pending.encoded();
            }
            // The share launches are ordered against the gather by events; only a
            // host-staged pair needs the host to see them finish first.
            if self.any_host_staged || !gathered_temps.is_empty() {
                self.host_wait(false)?;
            }
            Ok(())
        })();
        for ((child, _), (handle, _)) in gathered_temps {
            let release = self.children[child].release(handle);
            let release = self.child_result(child, release);
            // A failed release matters only when the launch itself succeeded;
            // the launch error is the one that explains the failure.
            if launch_result.is_ok() {
                launch_result = release;
            }
        }
        launch_result
    }

    #[allow(clippy::too_many_arguments)]
    fn child_args_with_slabs<'src: 'patched, 'patched>(
        &self,
        child: usize,
        args: &[Arg<'src>],
        lane_range: Option<(InlineWord, &[u8; 8])>,
        slab_origins: &BTreeMap<InlineWord, [u8; 16]>,
        slab_buffers: &BTreeMap<usize, (u64, u64)>,
        gathered_temps: &BTreeMap<(usize, usize), (DeviceHandle, u64)>,
        patched_bytes: &'patched mut BTreeMap<usize, Vec<u8>>,
    ) -> HostResult<Vec<Arg<'patched>>> {
        if let Some((word, bytes)) = lane_range {
            patch_inline_word(args, patched_bytes, word, bytes)?;
        }
        for (&word, bytes) in slab_origins {
            patch_inline_word(args, patched_bytes, word, bytes)?;
        }
        args.iter()
            .enumerate()
            .map(|(index, arg)| match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    if let Some((temp, len_bytes)) = gathered_temps.get(&(child, index)) {
                        Ok(Arg::Buffer {
                            id: temp.id,
                            offset_bytes: 0,
                            span_bytes: *len_bytes,
                        })
                    } else if let Some(&(local_id, local_span)) = slab_buffers.get(&index) {
                        Ok(Arg::Buffer {
                            id: local_id,
                            offset_bytes: 0,
                            span_bytes: local_span,
                        })
                    } else {
                        Ok(Arg::Buffer {
                            id: self.replica(*id, child)?.id,
                            offset_bytes: *offset_bytes,
                            span_bytes: *span_bytes,
                        })
                    }
                }
                Arg::Bytes(bytes) => Ok(Arg::Bytes(
                    patched_bytes.get(&index).map_or(*bytes, Vec::as_slice),
                )),
            })
            .collect()
    }

    fn is_slab(&self, buffer: u64) -> HostResult<bool> {
        Ok(matches!(self.logical(buffer)?.layout, Layout::Slab(_)))
    }

    /// Check `[offset, offset + len)` lies inside the logical buffer; the
    /// children can only check their own extent.
    fn slab_range(&self, buffer: u64, offset: u64, len: u64) -> HostResult<u64> {
        let logical = self.logical(buffer)?;
        offset
            .checked_add(len)
            .filter(|end| *end <= logical.len_bytes)
            .ok_or_else(|| {
                HostError::invalid_args("a slab range exceeds its buffer")
                    .with_arg("buffer", buffer.to_string())
            })
    }

    /// A host write into a slab: each partition takes the intersection of the
    /// range with its extent (its share and the halo copies around it).
    /// Counted once as host-to-device bytes; the halo copies are replica
    /// write bytes.
    fn slab_write(
        &mut self,
        buffer: u64,
        offset: u64,
        bytes: &[u8],
        asynchronous: bool,
    ) -> HostResult<()> {
        let len = bytes.len() as u64;
        let end = self.slab_range(buffer, offset, len)?;
        self.bump_buffer_version(buffer)?;
        let mut scatter = residency::SlabScatter::new(offset, end, self.children.len());
        let pieces = loop {
            match scatter.next(&self.logical(buffer)?.residency.extent) {
                residency::ScatterNext::Write {
                    child,
                    from,
                    to,
                    local,
                    pending,
                } => {
                    let handle = self.replica(buffer, child)?;
                    let piece_start = usize::try_from(from - offset).map_err(|_| {
                        HostError::invalid_args("a slab range exceeds addressable memory")
                    })?;
                    let piece_end = usize::try_from(to - offset).map_err(|_| {
                        HostError::invalid_args("a slab range exceeds addressable memory")
                    })?;
                    let piece = &bytes[piece_start..piece_end];
                    let result = if asynchronous {
                        self.children[child].write_async(handle, local, piece)
                    } else {
                        self.children[child].write(handle, local, piece)
                    };
                    self.child_result(child, result)?;
                    scatter = pending.written(
                        self.machine
                            .buffers
                            .entries
                            .get_mut(&buffer)
                            .map(|logical| &mut logical.residency),
                    );
                }
                residency::ScatterNext::Complete { pieces } => break pieces,
            }
        };
        self.h2d_bytes = self.h2d_bytes.saturating_add(len);
        self.span.replica_write_bytes = self
            .span
            .replica_write_bytes
            .saturating_add(pieces.saturating_sub(len));
        self.span.host_scatters += 1;
        Ok(())
    }

    /// Publish host residency only after every replica has accepted the write.
    fn write_replicas(
        &mut self,
        buffer: u64,
        offset: u64,
        bytes: &[u8],
        asynchronous: bool,
    ) -> HostResult<()> {
        self.settle_faults_for_write(buffer, offset, bytes.len() as u64)?;
        let handles = self.logical(buffer)?.handles.as_slice().to_vec();
        // PERF: On a multi-node cluster fabric, uploading a large replica slice (>= 128 KiB)
        // once to child 0 and fanning it out over the direct peer/binomial-tree fabric avoids
        // O(P * bytes) serial host-to-worker upload fan-out at every tier of a hierarchical mesh
        // while keeping smaller writes on the lower-latency direct pipelined path.
        if self.fabric.is_some()
            && !self.any_host_staged
            && handles.len() > 2
            && bytes.len() >= 128 * 1024
        {
            let first_handle = handles[0]
                .clone()
                .ok_or_else(|| HostError::internal("replica has no allocation"))?;
            let result = if asynchronous {
                self.children[0].write_async(first_handle, offset, bytes)
            } else {
                self.children[0].write(first_handle, offset, bytes)
            };
            self.child_result(0, result)?;
            let len = bytes.len() as u64;
            self.note_written(buffer, 0, offset, len)?;
            self.move_ranges(&[BufferTransfer {
                buffer,
                child: 0,
                offset,
                len,
            }])?;
            self.count_write(len);
            return Ok(());
        }
        let mut frame = lifecycle::ReplicaWriteFrame::new(handles, offset, bytes.len() as u64);
        let completed = loop {
            match frame.next() {
                lifecycle::ReplicaWriteNext::Request {
                    child,
                    handle,
                    pending,
                } => {
                    let handle =
                        handle.ok_or_else(|| HostError::internal("replica has no allocation"))?;
                    let result = if asynchronous {
                        self.children[child].write_async(handle, offset, bytes)
                    } else {
                        self.children[child].write(handle, offset, bytes)
                    };
                    self.child_result(child, result)?;
                    frame = pending.written();
                }
                lifecycle::ReplicaWriteNext::Complete(completed) => break completed,
            }
        };
        let logical = self
            .machine
            .buffers
            .entries
            .get_mut(&buffer)
            .ok_or_else(|| {
                HostError::device_invalid_handle("written spanned buffer was released")
            })?;
        completed
            .commit(&mut logical.residency)
            .ok_or_else(|| HostError::internal("spanned buffer version space exhausted"))?;
        self.count_write(bytes.len() as u64);
        Ok(())
    }

    /// Clear `[offset, offset + len)` on every slab partition whose extent
    /// intersects the range, moving zero host bytes.
    fn slab_clear_range(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        let end = self.slab_range(buffer, offset, len)?;
        if len == 0 {
            return Ok(());
        }
        self.bump_buffer_version(buffer)?;
        let mut scatter = residency::SlabScatter::new(offset, end, self.children.len());
        loop {
            match scatter.next(&self.logical(buffer)?.residency.extent) {
                residency::ScatterNext::Write {
                    child,
                    from,
                    to,
                    local,
                    pending,
                } => {
                    let handle = self.replica(buffer, child)?;
                    let result = self.children[child].clear_range(handle, local, to - from);
                    self.child_result(child, result)?;
                    scatter = pending.written(
                        self.machine
                            .buffers
                            .entries
                            .get_mut(&buffer)
                            .map(|logical| &mut logical.residency),
                    );
                }
                residency::ScatterNext::Complete { .. } => return Ok(()),
            }
        }
    }

    /// Clear `[offset, offset + len)` on every replica directly on-device,
    /// settling any overlapping deferred faults and updating residency with
    /// zero host bytes moved.
    fn clear_range_replicas(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<()> {
        let logical = self.logical(buffer)?;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > logical.len_bytes)
        {
            return Err(HostError::invalid_args("clear range exceeds its buffer")
                .with_arg("buffer", buffer.to_string()));
        }
        if len == 0 {
            return Ok(());
        }
        self.settle_faults_for_write(buffer, offset, len)?;
        let handles = self.logical(buffer)?.handles.as_slice().to_vec();
        let mut frame = lifecycle::ReplicaWriteFrame::new(handles, offset, len);
        let completed = loop {
            match frame.next() {
                lifecycle::ReplicaWriteNext::Request {
                    child,
                    handle,
                    pending,
                } => {
                    let handle =
                        handle.ok_or_else(|| HostError::internal("replica has no allocation"))?;
                    let result = self.children[child].clear_range(handle, offset, len);
                    self.child_result(child, result)?;
                    frame = pending.written();
                }
                lifecycle::ReplicaWriteNext::Complete(completed) => break completed,
            }
        };
        let logical = self
            .machine
            .buffers
            .entries
            .get_mut(&buffer)
            .ok_or_else(|| {
                HostError::device_invalid_handle("cleared spanned buffer was released")
            })?;
        completed
            .commit(&mut logical.residency)
            .ok_or_else(|| HostError::internal("spanned buffer version space exhausted"))?;
        Ok(())
    }

    fn drain_slab_readbacks(
        &mut self,
        pending: impl IntoIterator<Item = (usize, u64, u64, AsyncReadback)>,
        mut first_error: HostError,
    ) -> HostError {
        for (child, _, _, readback) in pending {
            let drained = self.children[child].complete_readback(readback);
            if let Err(drain_error) = self.child_result(child, drained)
                && first_error.is_recoverable()
                && !drain_error.is_recoverable()
            {
                first_error = drain_error;
            }
        }
        first_error
    }

    /// A host read of a slab: each owner contributes the intersection of the
    /// range with its share, assembled in logical order. No bytes are gathered
    /// from partitions whose shares do not meet the range, but every child is
    /// waited before any bytes are observed so sibling failures are surfaced.
    ///
    /// Issues [`DeviceRuntime::read_async`] across every participating owner
    /// before completing readbacks so remote workers overlap in one round trip.
    fn slab_read(&mut self, buffer: u64, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        let end = self.slab_range(buffer, offset, len)?;
        let logical = self.logical(buffer)?;
        let chunks = logical
            .residency
            .slab_read_plan(&logical.owned, offset, end, self.children.len())
            .map_err(|child| {
                HostError::internal("a slab share is not current on its owner at a host read")
                    .with_arg("buffer", buffer.to_string())
                    .with_arg("partition", child.to_string())
            })?;
        if !chunks.is_empty() {
            self.host_wait(false)?;
        }
        if chunks.len() > 1 && self.fabric.is_some() {
            let mut requests = Vec::with_capacity(chunks.len());
            for &(child, local, chunk_len) in &chunks {
                let handle = self.replica(buffer, child)?;
                requests.push((child, handle, local, chunk_len));
            }
            if let Some(result) = self
                .fabric
                .as_mut()
                .and_then(|fabric| fabric.read_batch(&requests))
            {
                let pieces = match result {
                    Ok(pieces) => pieces,
                    Err((child, error)) => return Err(self.poison_child_error(child, error)),
                };
                let mut out = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
                for piece in pieces {
                    out.extend_from_slice(&piece);
                }
                self.d2h_bytes = self.d2h_bytes.saturating_add(len);
                self.span.host_gathers += 1;
                return Ok(out);
            }
        }
        let mut pending: Vec<(usize, u64, u64, AsyncReadback)> = Vec::with_capacity(chunks.len());
        for &(child, local, chunk_len) in &chunks {
            let handle = self.replica(buffer, child)?;
            let submitted = self.children[child].read_async(handle, local, chunk_len);
            match self.child_result(child, submitted) {
                Ok(readback) => pending.push((child, local, chunk_len, readback)),
                Err(error) => {
                    return Err(self.drain_slab_readbacks(pending, error));
                }
            }
        }
        let mut iter = pending.into_iter();
        let mut frame = residency::SlabGather::new(chunks, len);
        let out = loop {
            match frame.next() {
                residency::GatherNext::Read {
                    child,
                    local,
                    len: chunk_len,
                    pending: next,
                } => {
                    let Some((submitted_child, submitted_local, submitted_len, readback)) =
                        iter.next()
                    else {
                        return Err(HostError::internal(
                            "slab gather lost a submitted async readback",
                        ));
                    };
                    if (submitted_child, submitted_local, submitted_len)
                        != (child, local, chunk_len)
                    {
                        let error = HostError::internal(
                            "slab gather order diverged from submitted async readbacks",
                        );
                        let remaining = std::iter::once((
                            submitted_child,
                            submitted_local,
                            submitted_len,
                            readback,
                        ))
                        .chain(iter);
                        return Err(self.drain_slab_readbacks(remaining, error));
                    }
                    let completed = self.children[child].complete_readback(readback);
                    match self.child_result(child, completed) {
                        Ok(bytes) => frame = next.read(&bytes),
                        Err(error) => {
                            return Err(self.drain_slab_readbacks(iter, error));
                        }
                    }
                }
                residency::GatherNext::Complete(bytes) => break bytes,
            }
        };
        self.d2h_bytes = self.d2h_bytes.saturating_add(len);
        self.span.host_gathers += 1;
        Ok(out)
    }

    fn has_live_buffers(&self) -> bool {
        if self.children.len() == 1 && self.prebuilt_children {
            !self.single_child_buffers.is_empty()
        } else {
            !self.machine.buffers.entries.is_empty()
        }
    }

    fn live_capacity_bytes(&self) -> (u64, u64) {
        let (mut replicated_bytes, mut slab_bytes) = (0u64, 0u64);
        if self.children.len() == 1 && self.prebuilt_children {
            for (len_bytes, layout) in self.single_child_buffers.values() {
                match layout {
                    Layout::Replica { .. } => {
                        replicated_bytes = replicated_bytes.saturating_add(*len_bytes);
                    }
                    Layout::Slab(_) => slab_bytes = slab_bytes.saturating_add(*len_bytes),
                }
            }
        } else {
            for logical in self.machine.buffers.entries.values() {
                match logical.layout {
                    Layout::Replica { .. } => {
                        replicated_bytes = replicated_bytes.saturating_add(logical.len_bytes);
                    }
                    Layout::Slab(_) => slab_bytes = slab_bytes.saturating_add(logical.len_bytes),
                }
            }
        }
        (replicated_bytes, slab_bytes)
    }

    fn live_placement(&self) -> Vec<SpanPlacement> {
        if self.children.len() == 1 && self.prebuilt_children {
            return self
                .single_child_buffers
                .iter()
                .map(|(id, (len_bytes, layout))| {
                    let (axis, align_rows, halo_bytes, forced_by) = match layout {
                        Layout::Replica { forced_by } => (None, None, 0, forced_by.clone()),
                        Layout::Slab(spec) => {
                            (Some(0), Some(spec.align_rows), spec.halo_bytes, None)
                        }
                    };
                    SpanPlacement {
                        buffer: *id,
                        bytes: *len_bytes,
                        layout: layout.kind(),
                        axis,
                        align_rows,
                        shares: vec![*len_bytes],
                        halo_bytes,
                        forced_by,
                    }
                })
                .collect();
        }
        self.machine
            .buffers
            .entries
            .iter()
            .map(|(id, logical)| {
                let (axis, align_rows, halo_bytes, forced_by) = match &logical.layout {
                    Layout::Replica { forced_by } => (None, None, 0, forced_by.clone()),
                    Layout::Slab(spec) => (Some(0), Some(spec.align_rows), spec.halo_bytes, None),
                };
                SpanPlacement {
                    buffer: *id,
                    bytes: logical.len_bytes,
                    layout: logical.layout.kind(),
                    axis,
                    align_rows,
                    shares: logical.owned.iter().map(|(lo, hi)| hi - lo).collect(),
                    halo_bytes,
                    forced_by,
                }
            })
            .collect()
    }

    fn record_peak_placement(&mut self) {
        let (replicated_bytes, slab_bytes) = self.live_capacity_bytes();
        self.peak_replicated_bytes = self.peak_replicated_bytes.max(replicated_bytes);
        self.peak_slab_bytes = self.peak_slab_bytes.max(slab_bytes);
        let total = replicated_bytes.saturating_add(slab_bytes);
        if total > 0 && total >= self.peak_placement_bytes {
            self.peak_placement_bytes = total;
            self.peak_placement = self.live_placement();
        }
    }

    /// The capacity rule's numbers: what the partitions can hold, and what
    /// they held live (or at peak once teardown has released all buffers).
    fn capacity(&self, peak_per_partition: Vec<u64>) -> SpanCapacity {
        let budgets: Vec<u64> = self
            .partitions
            .iter()
            .map(|partition| partition.budget().bytes())
            .collect();
        let (replicated_bytes, slab_bytes) = if self.has_live_buffers() {
            self.live_capacity_bytes()
        } else {
            (self.peak_replicated_bytes, self.peak_slab_bytes)
        };
        SpanCapacity {
            sum_budget: budgets.iter().fold(0, |sum, b| sum.saturating_add(*b)),
            min_budget: budgets.iter().copied().min().unwrap_or(0),
            replicated_bytes,
            slab_bytes,
            peak_per_partition,
        }
    }

    /// One row per live logical buffer, by logical id (falling back to the
    /// peak placement snapshot once teardown has released all live buffers).
    fn placement(&self) -> Vec<SpanPlacement> {
        if self.has_live_buffers() {
            self.live_placement()
        } else {
            self.peak_placement.clone()
        }
    }

    fn child_module(&self, module: ModuleId, child: usize) -> HostResult<ModuleId> {
        self.machine
            .modules
            .child_live(module.get(), child)
            .ok_or_else(|| HostError::device_invalid_handle("unknown spanned module"))
    }
}

/// Geometry for deriving the exact byte ranges owned by tiled units.
#[derive(Clone, Copy)]
struct TiledWriteGeometry {
    rows: u64,
    columns: u64,
    stride: u64,
    bytes_per_unit: u64,
    total: u64,
    units: u64,
}

impl TiledWriteGeometry {
    /// Return sorted, adjacent-merged ranges for a contiguous unit share.
    fn ranges(self, first: u64, end: u64) -> HostResult<Vec<(u64, u64)>> {
        let invalid = || HostError::invalid_args("invalid tiled own write geometry");
        let Self {
            rows,
            columns,
            stride,
            bytes_per_unit: bpu,
            total,
            units,
        } = self;
        if rows == 0
            || columns == 0
            || stride == 0
            || bpu == 0
            || first > end
            || end > units
            || units % columns != 0
        {
            return Err(invalid());
        }
        let covered_row = columns.checked_mul(bpu).ok_or_else(invalid)?;
        let last_column = (columns - 1).checked_mul(bpu).ok_or_else(invalid)?;
        let covered = (units / columns)
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(stride))
            .ok_or_else(invalid)?;
        if covered_row < stride || last_column >= stride || covered < total {
            return Err(invalid());
        }
        let mut ranges = Vec::new();
        // Traverse tile rows, then physical rows, then columns: this gives
        // sorted ranges without ever merging across a sibling's bytes.
        if first == end {
            return Ok(ranges);
        }
        for tile in first / columns..=(end - 1) / columns {
            let tile_first = tile.checked_mul(columns).ok_or_else(invalid)?;
            let lo_col = first.saturating_sub(tile_first).min(columns);
            let hi_col = end.saturating_sub(tile_first).min(columns);
            for row in 0..rows {
                let row_index = tile
                    .checked_mul(rows)
                    .and_then(|v| v.checked_add(row))
                    .ok_or_else(invalid)?;
                let row_start = row_index.checked_mul(stride).ok_or_else(invalid)?;
                let row_end = row_start
                    .checked_add(stride)
                    .ok_or_else(invalid)?
                    .min(total);
                let low = row_start
                    .checked_add(lo_col.checked_mul(bpu).ok_or_else(invalid)?)
                    .ok_or_else(invalid)?
                    .min(row_end);
                let high = row_start
                    .checked_add(hi_col.checked_mul(bpu).ok_or_else(invalid)?)
                    .ok_or_else(invalid)?
                    .min(row_end);
                if low < high {
                    if let Some((_, previous_end)) = ranges.last_mut() {
                        if *previous_end == low {
                            *previous_end = high;
                            continue;
                        }
                    }
                    ranges.push((low, high));
                }
            }
        }
        Ok(ranges)
    }
}

/// Contiguous even shares of the lane range `[0, lanes)` over `count`
/// partitions, in partition order (the first `lanes % count` take one more).
fn lane_shares(lanes: u64, count: u64) -> Vec<(u64, u64)> {
    let mut ranges = Vec::new();
    let mut start = 0u64;
    for index in 0..count {
        let share = lanes / count + u64::from(index < lanes % count);
        ranges.push((start, start + share));
        start += share;
    }
    ranges
}

/// One partition's share of a slab: the rows it owns, in bytes, and the extent it allocates.
///
/// `first`/`end` are alignment units as [`lane_shares`] deals them over the buffer's units.
/// The owned range is the aligned rows of those units; the extent holds `halo_bytes` past
/// each edge of the owned range, clamped to the buffer. An empty share owns and allocates
/// nothing at either end. This is the one arithmetic [`SpanningRuntime::place`] and
/// [`slab_widest_extent_bytes`] share, so a planning verdict and the allocation it predicts
/// cannot drift apart.
fn slab_share(
    row_bytes: u64,
    align_rows: u64,
    halo_bytes: u64,
    len_bytes: u64,
    rows: u64,
    first: u64,
    end: u64,
) -> ((u64, u64), (u64, u64)) {
    let lo = first
        .saturating_mul(align_rows)
        .min(rows)
        .saturating_mul(row_bytes);
    let hi = end
        .saturating_mul(align_rows)
        .min(rows)
        .saturating_mul(row_bytes);
    if lo == hi {
        return ((lo, hi), (lo, lo));
    }
    (
        (lo, hi),
        (
            lo.saturating_sub(halo_bytes),
            hi.saturating_add(halo_bytes).min(len_bytes),
        ),
    )
}

/// The bytes the widest partition allocates for an axis-0 slab of `len_bytes` cut by `spec`
/// over `partitions` partitions: its aligned share of whole alignment units plus the halo
/// held past each of the share's edges, clamped to the buffer. A partition with an empty
/// share allocates nothing. A zero row size or alignment unit is read as one, which only
/// keeps the arithmetic defined: the runtime refuses such a cut before it allocates.
#[must_use]
pub fn slab_widest_extent_bytes(spec: SlabSpec, len_bytes: u64, partitions: u64) -> u64 {
    let row_bytes = spec.row_bytes.max(1);
    let align_rows = spec.align_rows.max(1);
    let rows = len_bytes / row_bytes;
    let units = rows.div_ceil(align_rows);
    lane_shares(units, partitions.max(1))
        .into_iter()
        .map(|(first, end)| {
            let (_, (lo, hi)) = slab_share(
                row_bytes,
                align_rows,
                spec.halo_bytes,
                len_bytes,
                rows,
                first,
                end,
            );
            hi.saturating_sub(lo)
        })
        .max()
        .unwrap_or(0)
}

/// One contiguous even share, computed without materializing its siblings.
fn lane_share(units: u64, count: u64, index: u64) -> HostResult<(u64, u64)> {
    if count == 0 || index >= count {
        return Err(HostError::internal(
            "shared partition index is out of range",
        ));
    }
    let base = units / count;
    let remainder = units % count;
    let first = index
        .checked_mul(base)
        .and_then(|start| start.checked_add(index.min(remainder)))
        .ok_or_else(|| HostError::internal("shared partition start overflows"))?;
    let share = base + u64::from(index < remainder);
    let end = first
        .checked_add(share)
        .ok_or_else(|| HostError::internal("shared partition end overflows"))?;
    Ok((first, end))
}

/// Return one aligned inline word, if its complete range is in an `Arg::Bytes`.
fn inline_word_bytes<'a>(args: &'a [Arg<'_>], word: InlineWord) -> Option<&'a [u8]> {
    inline_bytes(args, word, 8)
}

fn inline_bytes<'a>(args: &'a [Arg<'_>], word: InlineWord, size: usize) -> Option<&'a [u8]> {
    if !word.offset_bytes.is_multiple_of(8) {
        return None;
    }
    let end = word.offset_bytes.checked_add(size)?;
    match args.get(word.argument)? {
        Arg::Bytes(bytes) => bytes.get(word.offset_bytes..end),
        Arg::Buffer { .. } => None,
    }
}

fn inline_words_overlap(
    left: InlineWord,
    left_size: usize,
    right: InlineWord,
    right_size: usize,
) -> bool {
    if left.argument != right.argument {
        return false;
    }
    let left_end = left.offset_bytes.saturating_add(left_size);
    let right_end = right.offset_bytes.saturating_add(right_size);
    left.offset_bytes < right_end && right.offset_bytes < left_end
}

fn patch_inline_word(
    args: &[Arg<'_>],
    patched_bytes: &mut BTreeMap<usize, Vec<u8>>,
    word: InlineWord,
    replacement: &[u8],
) -> HostResult<()> {
    if inline_bytes(args, word, replacement.len()).is_none() {
        return Err(HostError::invalid_args(format!(
            "inline word at argument {} offset {} is malformed",
            word.argument, word.offset_bytes
        )));
    }
    let Some(Arg::Bytes(original)) = args.get(word.argument) else {
        return Err(HostError::internal("validated inline word disappeared"));
    };
    let patched = patched_bytes
        .entry(word.argument)
        .or_insert_with(|| original.to_vec());
    let end = word.offset_bytes + replacement.len();
    patched[word.offset_bytes..end].copy_from_slice(replacement);
    Ok(())
}

/// Patch a chunk's lane-range word and reflected origin words into owned
/// inline argument bytes. Both the private lane split and the chunked stream
/// path window a launch this way.
pub(crate) fn patch_window_words(
    args: &[Arg<'_>],
    lane_range_arg: InlineWord,
    lane_range: &[u8; 8],
    origin_words: &BTreeMap<InlineWord, [u8; 16]>,
    patched_bytes: &mut BTreeMap<usize, Vec<u8>>,
) -> HostResult<()> {
    patch_inline_word(args, patched_bytes, lane_range_arg, lane_range)?;
    for (&word, bytes) in origin_words {
        patch_inline_word(args, patched_bytes, word, bytes)?;
    }
    Ok(())
}

/// A slab's element origin and stride: two little-endian `u64` words.
pub(crate) fn slab_origin_bytes(origin: u64, stride: u64) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&origin.to_le_bytes());
    bytes[8..].copy_from_slice(&stride.to_le_bytes());
    bytes
}

/// The lane-range argument `[first, end)`: two little-endian `u32` words.
pub(crate) fn lane_range_bytes(first: u64, end: u64) -> HostResult<[u8; 8]> {
    match (u32::try_from(first), u32::try_from(end)) {
        (Ok(first), Ok(end)) => {
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&first.to_le_bytes());
            bytes[4..].copy_from_slice(&end.to_le_bytes());
            Ok(bytes)
        }
        _ => Err(HostError::invalid_args(
            "spanned lane range exceeds 32 bits",
        )),
    }
}

/// Sum two children's peer-copy counters.
fn merge_peer(a: PeerCopyStats, b: PeerCopyStats) -> PeerCopyStats {
    PeerCopyStats {
        copies: a.copies.saturating_add(b.copies),
        bytes: a.bytes.saturating_add(b.bytes),
        timed: a.timed.saturating_add(b.timed),
        dependency_us: a.dependency_us.saturating_add(b.dependency_us),
        max_dependency_us: a.max_dependency_us.max(b.max_dependency_us),
    }
}

#[path = "span_entry_gpu.rs"]
mod span_entry_gpu;
use span_entry_gpu::merge_entry_gpu;

impl DeviceRuntime for SpanningRuntime {
    fn class(&self) -> DeviceClass {
        self.class
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = Some(enabled);
        for child in &mut self.children {
            child.set_gpu_timing(enabled);
        }
    }

    fn owns_private_partitions(&self) -> bool {
        self.memory == SpanMemory::Private && (self.children.len() > 1 || self.prebuilt_children)
    }

    fn configure_partitioned_launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        operation: PartitionOperation,
    ) -> HostResult<()> {
        if !self.owns_private_partitions() {
            return Ok(());
        }
        if self.children.len() == 1 {
            let result = self.children[0].configure_partitioned_launch(module, entry, operation);
            return self.child_result(0, result);
        }
        self.machine
            .operations
            .configure(module, entry, operation)
            .map_err(|()| {
                HostError::invalid_args(
                    "a private partition operation is already awaiting its launch",
                )
                .with_arg("refusal", "private_partition_operation_pending")
            })
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.children[0].discover()
    }

    fn spans_partitions(&self) -> bool {
        true
    }

    fn spans_physical_devices(&self) -> bool {
        self.physical_devices
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.open_partitions(std::slice::from_ref(partition))
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if partitions.is_empty() {
            return Err(HostError::invalid_args(
                "a logical device binds at least one partition",
            ));
        }
        if !self.partitions.is_empty() {
            return Err(HostError::internal("spanning runtime is already open"));
        }
        if self.memory == SpanMemory::Shared {
            let snapshot = self.children[0].discover()?;
            self.children[0].open_partitions(partitions)?;
            self.gpu_ordinals = partitions
                .iter()
                .enumerate()
                .map(|(index, partition)| Self::discovered_ordinal(&snapshot, partition, index))
                .collect();
            self.partitions = partitions.to_vec();
            return Ok(());
        }
        if self.factory.is_none() {
            let expected_partitions = self.children.len().saturating_mul(self.leaf_stride);
            if partitions.len() != expected_partitions {
                return Err(HostError::invalid_args(format!(
                    "pre-built spanning runtime expected {expected_partitions} partitions, got {}",
                    partitions.len()
                )));
            }
            let mut gpu_ordinals = Vec::with_capacity(partitions.len());
            if self.leaf_stride > 1 {
                for (index, slice) in partitions.chunks_exact(self.leaf_stride).enumerate() {
                    if let Some(enabled) = self.gpu_timing {
                        self.children[index].set_gpu_timing(enabled);
                    }
                    let snapshot = self.children[index].discover()?;
                    self.children[index].open_partitions(slice)?;
                    for (local_idx, partition) in slice.iter().enumerate() {
                        let global_idx = index * self.leaf_stride + local_idx;
                        gpu_ordinals
                            .push(Self::discovered_ordinal(&snapshot, partition, global_idx));
                    }
                }
            } else {
                for (index, partition) in partitions.iter().enumerate() {
                    if let Some(enabled) = self.gpu_timing {
                        self.children[index].set_gpu_timing(enabled);
                    }
                    let snapshot = self.children[index].discover()?;
                    let ordinal = Self::discovered_ordinal(&snapshot, partition, index);
                    self.children[index].open_partition(partition)?;
                    gpu_ordinals.push(ordinal);
                }
            }
            self.partitions = partitions.to_vec();
            self.gpu_ordinals = gpu_ordinals;
            if self.children.len() > 1 {
                self.probe_links()?;
            }
            return Ok(());
        }
        let mut frame: lifecycle::OpenFrame<u32, Box<dyn DeviceRuntime>> =
            lifecycle::OpenFrame::new(partitions.len());
        let gpu_ordinals = loop {
            match frame.next() {
                lifecycle::OpenNext::Create {
                    child: index,
                    pending,
                } => {
                    debug_assert!(index < partitions.len());
                    let child = match self.factory.as_mut() {
                        Some(factory) => factory()?,
                        None => {
                            return Err(HostError::internal(
                                "private spanning runtime has no child factory",
                            ));
                        }
                    };
                    frame = pending.created(child);
                }
                lifecycle::OpenNext::DiscoverFirst { pending } => {
                    let snapshot = self.children[0].discover()?;
                    let ordinal = Self::discovered_ordinal(&snapshot, &partitions[0], 0);
                    frame = pending.discovered(ordinal);
                }
                lifecycle::OpenNext::DiscoverNew {
                    child: index,
                    mut runtime,
                    pending,
                } => {
                    let snapshot = runtime.discover()?;
                    let ordinal = Self::discovered_ordinal(&snapshot, &partitions[index], index);
                    frame = pending.discovered(runtime, ordinal);
                }
                lifecycle::OpenNext::OpenFirst { pending } => {
                    self.children[0].open_partition(&partitions[0])?;
                    frame = pending.opened();
                }
                lifecycle::OpenNext::OpenNew {
                    child: index,
                    mut runtime,
                    pending,
                } => {
                    if let Some(enabled) = self.gpu_timing {
                        runtime.set_gpu_timing(enabled);
                    }
                    runtime.open_partition(&partitions[index])?;
                    self.children.push(runtime);
                    frame = pending.opened();
                }
                lifecycle::OpenNext::Complete(ordinals) => break ordinals,
            }
        };
        self.partitions = partitions.to_vec();
        self.gpu_ordinals = gpu_ordinals;
        if self.children.len() > 1 {
            self.probe_links()?;
        }
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared || self.children.len() == 1 {
            return self.children[0].compile(source);
        }
        let key = source.cache_key();
        if let Some(id) = self.machine.modules.lookup_cached(&key) {
            return Ok(ModuleId::new(id));
        }
        if let Some(fabric) = self.fabric.as_mut() {
            fabric.prepare_module(source)?;
        }
        let mut frame = lifecycle::CompilationFrame::new(self.children.len());
        let ids = loop {
            match frame.next() {
                lifecycle::CompilationNext::Request { child, pending } => {
                    let module = self.children[child].compile(source)?;
                    frame = pending.compiled(module);
                }
                lifecycle::CompilationNext::Complete(ids) => break ids,
            }
        };
        let id = self
            .machine
            .publish_module(key, ids)
            .ok_or_else(|| HostError::internal("spanning runtime id space exhausted"))?;
        Ok(ModuleId::new(id))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.check_fatal()?;
        self.alloc_laid_out(len_bytes, &Layout::replica())
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.check_fatal()?;
        self.alloc_laid_out_zeroed(len_bytes, &Layout::replica())
    }

    fn alloc_laid_out(&mut self, len_bytes: u64, layout: &Layout) -> HostResult<DeviceHandle> {
        self.alloc_laid_out_inner(len_bytes, layout, false)
    }

    fn alloc_laid_out_zeroed(
        &mut self,
        len_bytes: u64,
        layout: &Layout,
    ) -> HostResult<DeviceHandle> {
        self.alloc_laid_out_inner(len_bytes, layout, true)
    }

    fn alloc_slab_window(
        &mut self,
        global_len_bytes: u64,
        spec: &SlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        self.alloc_slab_window_inner(global_len_bytes, spec, owned, extent, zeroed)
    }

    fn wrap_mapped(&mut self, region: &MappedRegion) -> HostResult<DeviceHandle> {
        if self.memory == SpanMemory::Shared || self.children.len() == 1 {
            return self.children[0].wrap_mapped(region);
        }
        Err(HostError::device_not_yet(
            "a spanned logical device does not wrap mapped regions",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            let submits_before = self.children[0].command_submit_count();
            let result = self.children[0].write(buffer, offset_bytes, bytes);
            return self.finish_shared_child_operation(submits_before, result);
        }
        if self.children.len() == 1 {
            let result = self.children[0].write(buffer, offset_bytes, bytes);
            self.child_result(0, result)?;
            self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
            return Ok(());
        }
        if self.is_slab(buffer.id)? {
            return self.slab_write(buffer.id, offset_bytes, bytes, false);
        }
        self.write_replicas(buffer.id, offset_bytes, bytes, false)
    }

    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            let submits_before = self.children[0].command_submit_count();
            let result = self.children[0].write_async(buffer, offset_bytes, bytes);
            return self.finish_shared_child_operation(submits_before, result);
        }
        if self.children.len() == 1 {
            let result = self.children[0].write_async(buffer, offset_bytes, bytes);
            self.child_result(0, result)?;
            self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
            return Ok(());
        }
        if self.is_slab(buffer.id)? {
            return self.slab_write(buffer.id, offset_bytes, bytes, true);
        }
        self.write_replicas(buffer.id, offset_bytes, bytes, true)
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            let submits_before = self.children[0].command_submit_count();
            let result = self.children[0].clear_range(buffer, offset_bytes, len_bytes);
            return self.finish_shared_child_operation(submits_before, result);
        }
        if self.children.len() == 1 {
            let result = self.children[0].clear_range(buffer, offset_bytes, len_bytes);
            return self.child_result(0, result);
        }
        if self.is_slab(buffer.id)? {
            return self.slab_clear_range(buffer.id, offset_bytes, len_bytes);
        }
        self.clear_range_replicas(buffer.id, offset_bytes, len_bytes)
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            let result = self.children[0].read(buffer, offset_bytes, len_bytes);
            return match self.child_result(0, result) {
                Ok(bytes) => {
                    self.machine.launches.retire();
                    Ok(bytes)
                }
                Err(error) => Err(self.translate_shared_error(error, None)),
            };
        }
        if self.children.len() == 1 {
            let result = self.children[0].read(buffer, offset_bytes, len_bytes);
            let bytes = self.child_result(0, result)?;
            self.d2h_bytes = self.d2h_bytes.saturating_add(len_bytes);
            return Ok(bytes);
        }
        if self.is_slab(buffer.id)? {
            return self.slab_read(buffer.id, offset_bytes, len_bytes);
        }
        self.flush_faults(buffer.id, offset_bytes, len_bytes)?;
        let first = self.replica(buffer.id, 0)?;
        let result = self.children[0].read(first, offset_bytes, len_bytes);
        let bytes = self.child_result(0, result)?;
        self.d2h_bytes = self.d2h_bytes.saturating_add(len_bytes);
        Ok(bytes)
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            return self.launch_shared_once(
                module,
                entry,
                args,
                geometry,
                LaunchMode::First(SpanFallback::Unstated),
            );
        }
        if self.children.len() == 1 {
            let result = self.children[0].launch(module, entry, args, geometry);
            return self.child_result(0, result);
        }
        if self.take_partitioned_operation(module, entry)?.is_some() {
            return Err(HostError::device_unsupported(
                "typed private lane facts require a split launch with global lane ranges",
            )
            .with_arg("refusal", "private_partition_requires_spanned_launch"));
        }
        self.in_entry(entry, |this| {
            // No proof of what the launch writes: every buffer binding may be
            // written, so every one is broadcast.
            let written: Vec<BindingWriteRange> = args
                .iter()
                .enumerate()
                .filter_map(|(argument, arg)| match arg {
                    Arg::Buffer { span_bytes, .. } => Some(BindingWriteRange {
                        argument,
                        offset_bytes: 0,
                        len_bytes: *span_bytes,
                    }),
                    Arg::Bytes(_) => None,
                })
                .collect();
            this.launch_first(
                module,
                entry,
                args,
                geometry,
                &written,
                &[],
                SpanFallback::Unstated,
            )
        })
    }

    fn launch_spanned(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: &LaunchSpan,
    ) -> HostResult<LaunchId> {
        self.check_fatal()?;
        match span {
            LaunchSpan::Split { own_writes, .. }
                if own_writes
                    .iter()
                    .any(|write| matches!(write.extent, UnitExtent::Tiled { .. })) =>
            {
                return Err(HostError::invalid_args(
                    "tiled own writes require a workgroup split",
                ));
            }
            LaunchSpan::SplitWorkgroups {
                workgroups_per_unit,
                own_writes,
                ..
            } => {
                let groups = u64::from(geometry.grid[0]);
                let per_unit = u64::from(*workgroups_per_unit);
                for write in own_writes {
                    if let UnitExtent::Tiled {
                        rows,
                        columns,
                        stride_bytes,
                        total,
                    } = write.extent
                    {
                        if per_unit == 0 || !groups.is_multiple_of(per_unit) {
                            return Err(HostError::invalid_args(
                                "workgroup range does not cover whole output units",
                            ));
                        }
                        TiledWriteGeometry {
                            rows,
                            columns,
                            stride: stride_bytes,
                            bytes_per_unit: write.bytes_per_unit,
                            total,
                            units: groups / per_unit,
                        }
                        .ranges(0, 0)?;
                        let (_, _, binding_span) = Self::buffer_arg(args, write.argument)?;
                        if write
                            .base_bytes
                            .checked_add(total)
                            .is_none_or(|end| end > binding_span)
                        {
                            return Err(HostError::invalid_args(
                                "spanned own write range exceeds its binding",
                            ));
                        }
                    }
                }
            }
            LaunchSpan::Split { .. } | LaunchSpan::Replicate | LaunchSpan::First { .. } => {}
        }
        if self.memory == SpanMemory::Shared {
            return match span {
                LaunchSpan::First { reason, .. } => self.launch_shared_once(
                    module,
                    entry,
                    args,
                    geometry,
                    LaunchMode::First(*reason),
                ),
                LaunchSpan::Replicate => {
                    self.launch_shared_once(module, entry, args, geometry, LaunchMode::Replicated)
                }
                LaunchSpan::Split {
                    lane_range_arg,
                    lanes,
                    ..
                } => self.launch_split(
                    module,
                    entry,
                    args,
                    geometry,
                    *lane_range_arg,
                    *lanes,
                    &[],
                    &[],
                    &[],
                    &[],
                    None,
                ),
                LaunchSpan::SplitWorkgroups {
                    range_arg,
                    workgroups_per_unit,
                    ..
                } => self.launch_split_workgroups(
                    module,
                    entry,
                    args,
                    geometry,
                    WorkgroupSplit {
                        range_arg: *range_arg,
                        workgroups_per_unit: *workgroups_per_unit,
                        writes: &[],
                        faults: &[],
                        slabs: &[],
                    },
                    None,
                ),
            };
        }
        if self.children.len() == 1 {
            let result = self.children[0].launch_spanned(module, entry, args, geometry, span);
            return self.child_result(0, result);
        }
        let operation = self.take_partitioned_operation(module, entry)?;
        self.in_entry(entry, |this| {
            if let Some(operation) = operation {
                return match (operation, span) {
                    (
                        PartitionOperation::Lanes {
                            lanes: proven_lanes,
                            bindings,
                            fault_binding,
                        },
                        LaunchSpan::Split {
                            lane_range_arg,
                            lanes,
                            own_writes,
                            min_nonzero_u32,
                            fault_records: _,
                            slab_bindings: _,
                        },
                    ) if proven_lanes == *lanes => this.launch_private_lanes(
                        module,
                        entry,
                        PrivateLaneLaunch {
                            args,
                            geometry,
                            lane_range_arg: *lane_range_arg,
                            lanes: *lanes,
                            bindings: &bindings,
                            fault_binding,
                            own_writes,
                            min_nonzero_u32,
                        },
                    ),
                    (PartitionOperation::Lanes { .. }, LaunchSpan::Split { .. }) => {
                        Err(HostError::invalid_args(
                            "private partition lane count differs from its launch range",
                        )
                        .with_arg("refusal", "private_lane_count_mismatch"))
                    }
                    (PartitionOperation::Lanes { .. }, _) => Err(HostError::device_unsupported(
                        "typed private lane facts cannot justify this launch span",
                    )
                    .with_arg("refusal", "private_lane_span_unproven")),
                    (
                        PartitionOperation::SumI32 {
                            source,
                            destination,
                            elements,
                        },
                        _,
                    ) => this.launch_private_sum_i32(
                        module,
                        entry,
                        args,
                        source,
                        destination,
                        elements,
                    ),
                    (PartitionOperation::CompletedStage { producer_entry }, _) => {
                        if !this
                            .machine
                            .operations
                            .consume_completion(&module, &producer_entry)
                        {
                            return Err(HostError::invalid_args(
                                "private collective completion token does not match this stage",
                            )
                            .with_arg("refusal", "private_completed_stage_unproven"));
                        }
                        this.next_launch_id(entry, LaunchMode::Replicated)
                    }
                };
            }
            match span {
                LaunchSpan::First {
                    written,
                    local,
                    reason,
                } => this.launch_first(module, entry, args, geometry, written, local, *reason),
                LaunchSpan::Replicate => this.launch_replicated(module, entry, args, geometry),
                LaunchSpan::Split {
                    lane_range_arg,
                    lanes,
                    own_writes,
                    min_nonzero_u32,
                    fault_records,
                    slab_bindings,
                } => this.launch_split(
                    module,
                    entry,
                    args,
                    geometry,
                    *lane_range_arg,
                    *lanes,
                    own_writes,
                    min_nonzero_u32,
                    fault_records,
                    slab_bindings,
                    None,
                ),
                LaunchSpan::SplitWorkgroups {
                    range_arg,
                    workgroups_per_unit,
                    own_writes,
                    min_nonzero_u32,
                    slab_bindings,
                } => this.launch_split_workgroups(
                    module,
                    entry,
                    args,
                    geometry,
                    WorkgroupSplit {
                        range_arg: *range_arg,
                        workgroups_per_unit: *workgroups_per_unit,
                        writes: own_writes,
                        faults: min_nonzero_u32,
                        slabs: slab_bindings,
                    },
                    None,
                ),
            }
        })
    }

    fn launch_sub_span(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: &LaunchSpan,
        unit_range: (u64, u64),
    ) -> HostResult<LaunchId> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            return self.launch_spanned(module, entry, args, geometry, span);
        }
        if self.children.len() == 1 && self.children[0].spans_partitions() {
            let result =
                self.children[0].launch_sub_span(module, entry, args, geometry, span, unit_range);
            return self.child_result(0, result);
        }
        self.in_entry(entry, |this| match span {
            LaunchSpan::Split {
                lane_range_arg,
                lanes,
                own_writes,
                min_nonzero_u32,
                fault_records,
                slab_bindings,
            } => this.launch_split(
                module,
                entry,
                args,
                geometry,
                *lane_range_arg,
                *lanes,
                own_writes,
                min_nonzero_u32,
                fault_records,
                slab_bindings,
                Some(unit_range),
            ),
            LaunchSpan::SplitWorkgroups {
                range_arg,
                workgroups_per_unit,
                own_writes,
                min_nonzero_u32,
                slab_bindings,
            } => this.launch_split_workgroups(
                module,
                entry,
                args,
                geometry,
                WorkgroupSplit {
                    range_arg: *range_arg,
                    workgroups_per_unit: *workgroups_per_unit,
                    writes: own_writes,
                    faults: min_nonzero_u32,
                    slabs: slab_bindings,
                },
                Some(unit_range),
            ),
            LaunchSpan::Replicate => this.launch_replicated(module, entry, args, geometry),
            LaunchSpan::First {
                written,
                local,
                reason,
            } => this.launch_first(module, entry, args, geometry, written, local, *reason),
        })
    }

    fn sync(&mut self) -> HostResult<()> {
        self.check_fatal()?;
        if self.memory == SpanMemory::Shared {
            return match self.children[0].sync() {
                Ok(()) => {
                    self.machine.launches.retire();
                    Ok(())
                }
                Err(error) => {
                    let error = self.poison_child_error(0, error);
                    Err(self.translate_shared_error(error, None))
                }
            };
        }
        self.sync_children(lifecycle::SyncPolicy::StopOnError)
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        if self.memory == SpanMemory::Shared {
            let submits_before = self.children[0].command_submit_count();
            let result = self.children[0].release(handle);
            return self.finish_shared_child_operation(submits_before, result);
        }
        if self.children.len() == 1 {
            let id = handle.id;
            let is_buffer = matches!(handle.kind, DeviceHandleKind::Buffer { .. });
            let result = self.children[0].release(handle);
            if self.prebuilt_children && is_buffer && result.is_ok() {
                self.single_child_buffers.remove(&id);
            }
            return result;
        }
        let mut errors = lifecycle::ReleaseErrors::new();
        match handle.kind {
            DeviceHandleKind::Buffer { .. } => {
                let Some(logical) = self.machine.buffers.entries.get_mut(&handle.id) else {
                    return Err(HostError::device_invalid_handle(
                        "unknown or released spanned buffer",
                    ));
                };
                let mut batched_done = false;
                if self.fabric.is_some() {
                    let targets: Vec<(usize, DeviceHandle)> = logical
                        .handles
                        .as_slice()
                        .iter()
                        .enumerate()
                        .filter_map(|(child, slot)| slot.as_ref().map(|h| (child, h.clone())))
                        .collect();
                    if targets.len() > 1
                        && let Some(fabric) = self.fabric.as_mut()
                        && let Some(outcomes) = fabric.release_batch(&targets)
                    {
                        for ((_, target_handle), (child, result)) in targets.iter().zip(outcomes) {
                            match result {
                                Ok(()) => logical.handles.finish_release(child, false),
                                Err(error) => {
                                    let still_owned =
                                        self.children[child].owns_handle(target_handle);
                                    logical.handles.finish_release(child, still_owned);
                                    errors.record(lifecycle::ReleaseError::Child { child, error });
                                }
                            }
                        }
                        batched_done = true;
                    }
                }
                if !batched_done {
                    let mut frame = lifecycle::BufferReleaseFrame::new();
                    loop {
                        match frame.next(&logical.handles) {
                            lifecycle::BufferReleaseNext::Request {
                                child,
                                handle,
                                pending,
                            } => {
                                let result = self.children[child].release(handle.clone());
                                // A failed release may have consumed its handle already.
                                let still_owned =
                                    result.is_err() && self.children[child].owns_handle(&handle);
                                frame = pending.finished(&mut logical.handles, result, still_owned);
                            }
                            lifecycle::BufferReleaseNext::Complete(error) => {
                                if let Some(error) = error {
                                    errors.record(error);
                                }
                                break;
                            }
                        }
                    }
                }
                self.machine
                    .buffers
                    .finish_release(handle.id, |logical| logical.handles.all_released());
                if !self.machine.buffers.entries.contains_key(&handle.id) {
                    self.slab_windows.remove(&handle.id);
                }
            }
            DeviceHandleKind::Module => {
                self.release_collective_scratch(handle.id)?;
                let Some(pending) = self.machine.modules.begin_release(handle.id) else {
                    return Err(HostError::device_invalid_handle(
                        "unknown or released spanned module",
                    ));
                };
                let mut frame = lifecycle::ModuleReleaseFrame::new(pending);
                loop {
                    match frame.next() {
                        lifecycle::ModuleReleaseNext::Request {
                            child,
                            module: id,
                            pending,
                        } => {
                            // Each child validates its own physical identity.
                            let partition =
                                &self.partitions[child.saturating_mul(self.leaf_stride)];
                            let Some(child_handle) =
                                partition
                                    .bound_device()
                                    .cloned()
                                    .map(|device| DeviceHandle {
                                        id: id.get(),
                                        device,
                                        partition: partition.partition_id(),
                                        ..handle.clone()
                                    })
                            else {
                                frame = pending.identity_failed(HostError::invalid_args(
                                    "partition has no physical identity",
                                ));
                                continue;
                            };
                            let result = self.children[child].release(child_handle.clone());
                            let still_owned =
                                result.is_err() && self.children[child].owns_handle(&child_handle);
                            frame = pending.released(
                                &mut self.machine.modules,
                                handle.id,
                                result,
                                still_owned,
                            );
                        }
                        lifecycle::ModuleReleaseNext::Complete(error) => {
                            if let Some(error) = error {
                                errors.record(error);
                            }
                            break;
                        }
                    }
                }
            }
        }
        match errors.finish() {
            None => Ok(()),
            Some(lifecycle::ReleaseError::Child { child, error }) => {
                Err(self.poison_child_error(child, error))
            }
            Some(lifecycle::ReleaseError::Unattributed(error)) => Err(error),
        }
    }

    fn blocking_wait_ns(&self) -> u64 {
        // Mirrors `stats`: shared memory reports the first child only.
        if self.memory == SpanMemory::Shared {
            return self.children[0].blocking_wait_ns();
        }
        self.children
            .iter()
            .map(|child| child.blocking_wait_ns())
            .sum()
    }

    fn module_compile_timing(&self) -> crate::runtime::ModuleCompileTiming {
        if self.memory == SpanMemory::Shared {
            return self.children[0].module_compile_timing();
        }
        self.children.iter().fold(
            crate::runtime::ModuleCompileTiming::default(),
            |mut total, child| {
                let timing = child.module_compile_timing();
                total.library_compile_ns = total
                    .library_compile_ns
                    .saturating_add(timing.library_compile_ns);
                total.pipeline_compile_ns = total
                    .pipeline_compile_ns
                    .saturating_add(timing.pipeline_compile_ns);
                total.driver_module_load_ns = total
                    .driver_module_load_ns
                    .saturating_add(timing.driver_module_load_ns);
                total
            },
        )
    }

    fn stats(&self) -> RuntimeStats {
        let mut stats = self.children[0].stats();
        // A spanning logical device is not the CPU runtime's one shared
        // store; whatever a child reported describes one physical child, not
        // the span, so the CPU coverage block never rides a span through.
        stats.cpu_partitions = None;
        let first_child_span = if self.leaf_stride > 1 {
            stats.span.take()
        } else {
            None
        };
        let mut peaks = if let Some(ref child_span) = first_child_span
            && let Some(ref cap) = child_span.capacity
            && !cap.peak_per_partition.is_empty()
        {
            cap.peak_per_partition.clone()
        } else {
            vec![stats.peak_allocated_bytes]
        };
        let mut child_moved_bytes = first_child_span.as_ref().map_or(0, |s| s.moved_bytes);
        let mut child_transfers = first_child_span.as_ref().map_or(0, |s| s.transfers);
        let mut child_peer_bytes = first_child_span.as_ref().map_or(0, |s| s.peer_bytes);
        let mut child_cluster_peer_bytes = first_child_span
            .as_ref()
            .map_or(0, |s| s.cluster_peer_bytes);
        let mut child_host_staged_bytes =
            first_child_span.as_ref().map_or(0, |s| s.host_staged_bytes);
        if self.memory == SpanMemory::Shared {
            stats.span = Some(self.span_with_syncs(self.partitions.len() as u64));
            return stats;
        }
        if self.children.len() == 1 && !self.prebuilt_children {
            return stats;
        }
        let mut entry_index = std::collections::HashMap::new();
        for (i, entry) in stats.entry_gpu.iter().enumerate() {
            entry_index.entry(entry.entry.clone()).or_insert(i);
        }
        for child in &self.children[1..] {
            let other = child.stats();
            if self.leaf_stride > 1
                && let Some(ref child_span) = other.span
            {
                child_moved_bytes = child_moved_bytes.saturating_add(child_span.moved_bytes);
                child_transfers = child_transfers.saturating_add(child_span.transfers);
                child_peer_bytes = child_peer_bytes.saturating_add(child_span.peer_bytes);
                child_cluster_peer_bytes =
                    child_cluster_peer_bytes.saturating_add(child_span.cluster_peer_bytes);
                child_host_staged_bytes =
                    child_host_staged_bytes.saturating_add(child_span.host_staged_bytes);
                if let Some(ref cap) = child_span.capacity
                    && !cap.peak_per_partition.is_empty()
                {
                    peaks.extend_from_slice(&cap.peak_per_partition);
                } else {
                    peaks.push(other.peak_allocated_bytes);
                }
            } else {
                peaks.push(other.peak_allocated_bytes);
            }
            if self.leaf_stride > 1
                && let (Some(dst), Some(src)) = (stats.cluster.as_mut(), other.cluster)
            {
                dst.completed_logical_calls =
                    dst.completed_logical_calls.max(src.completed_logical_calls);
                dst.field_bytes = dst.field_bytes.saturating_add(src.field_bytes);
                dst.network_field_bytes = dst
                    .network_field_bytes
                    .saturating_add(src.network_field_bytes);
                dst.configured_workers = dst
                    .configured_workers
                    .saturating_add(src.configured_workers);
                dst.global_partitions = dst.global_partitions.saturating_add(src.global_partitions);
                dst.global_threads = dst.global_threads.saturating_add(src.global_threads);
                dst.workers.extend(src.workers);
            }
            stats.command_submit_count = stats
                .command_submit_count
                .saturating_add(other.command_submit_count);
            stats.blocking_wait_count = stats
                .blocking_wait_count
                .saturating_add(other.blocking_wait_count);
            stats.cpu_launch_count = stats
                .cpu_launch_count
                .saturating_add(other.cpu_launch_count);
            stats.gpu_launch_count = stats
                .gpu_launch_count
                .saturating_add(other.gpu_launch_count);
            stats.launch_count = stats.launch_count.saturating_add(other.launch_count);
            stats.blocking_wait_ns = stats
                .blocking_wait_ns
                .saturating_add(other.blocking_wait_ns);
            stats.gpu_busy_ns = stats.gpu_busy_ns.saturating_add(other.gpu_busy_ns);
            stats.live_modules = stats.live_modules.saturating_add(other.live_modules);
            stats.live_buffers = stats.live_buffers.saturating_add(other.live_buffers);
            stats.allocated_bytes = stats.allocated_bytes.saturating_add(other.allocated_bytes);
            stats.peak_allocated_bytes = stats
                .peak_allocated_bytes
                .saturating_add(other.peak_allocated_bytes);
            stats.buffer_alloc_count = stats
                .buffer_alloc_count
                .saturating_add(other.buffer_alloc_count);
            stats.buffer_release_count = stats
                .buffer_release_count
                .saturating_add(other.buffer_release_count);
            stats.buffer_pool_hits = stats
                .buffer_pool_hits
                .saturating_add(other.buffer_pool_hits);
            stats.buffer_pool_buffers = stats
                .buffer_pool_buffers
                .saturating_add(other.buffer_pool_buffers);
            stats.buffer_pool_bytes = stats
                .buffer_pool_bytes
                .saturating_add(other.buffer_pool_bytes);
            stats.timed_launch_count = stats
                .timed_launch_count
                .saturating_add(other.timed_launch_count);
            stats.untimed_launch_count = stats
                .untimed_launch_count
                .saturating_add(other.untimed_launch_count);
            if stats.gpu_timer_available != other.gpu_timer_available {
                stats.gpu_timer_available = None;
            }
            if stats.gpu_sample_launch_capacity != other.gpu_sample_launch_capacity {
                stats.gpu_sample_launch_capacity = None;
            }
            merge_entry_gpu(&mut stats.entry_gpu, &mut entry_index, other.entry_gpu);
            stats.peer = merge_peer(stats.peer, other.peer);
        }
        // Multiple partitions do not share a common per-step event-time
        // origin, so their idle windows and single-child encoder timings cannot
        // be merged without claiming overlap that was not measured. Keep the
        // additive busy total above.
        if self.children.len() > 1 {
            stats.gpu_steps.clear();
            stats.last_encoder_gpu_us.clear();
            stats.last_encoder_gpu_start_us.clear();
        }
        // The children count every replica write and every transport read
        // and write as host traffic; the logical device counts each host
        // write and read once.
        stats.host_to_device_bytes = self.h2d_bytes;
        stats.device_to_host_bytes = self.d2h_bytes;
        let reported_partitions = self.partitions.len().max(self.children.len()) as u64;
        let mut span = self.span_with_syncs(reported_partitions);
        if self.leaf_stride > 1 {
            span.moved_bytes = span.moved_bytes.saturating_add(child_moved_bytes);
            span.transfers = span.transfers.saturating_add(child_transfers);
            span.peer_bytes = span.peer_bytes.saturating_add(child_peer_bytes);
            span.cluster_peer_bytes = span
                .cluster_peer_bytes
                .saturating_add(child_cluster_peer_bytes);
            span.host_staged_bytes = span
                .host_staged_bytes
                .saturating_add(child_host_staged_bytes);
        }
        span.peer = stats.peer;
        span.capacity = Some(self.capacity(peaks));
        span.placement = self.placement();
        stats.span = Some(span);
        stats
    }
}

#[cfg(test)]
#[path = "span_test.rs"]
mod tests;

#[cfg(test)]
#[path = "span_peer_test.rs"]
mod peer_tests;

#[cfg(test)]
#[path = "span_slab_test.rs"]
mod slab_tests;

#[cfg(test)]
#[path = "span_private_test.rs"]
mod private_tests;

#[cfg(test)]
#[path = "span_cluster_test.rs"]
mod cluster_tests;
