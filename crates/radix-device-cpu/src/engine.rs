//! The kernel engine seam: what runs inside one chunk of a launch.
//!
//! A kernel is an opaque `Fn(&mut LaunchContext)`. The runtime owns chunking
//! (a chunk is a contiguous range of workgroups in linear order, x fastest;
//! see [`chunk_workgroups`]) and the worker pool; the engine owns only what a
//! chunk does.
//! [`ClosureEngine`] is the in-process stand-in for tests; the FMIR engine is
//! a later unit behind the same trait.

use radix_device_core::runtime::{
    BufferWindow, CpuChunkObservation, LaunchGeometry, LaunchId, LaunchWindow, ModuleSource,
};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

/// The outcome of one chunk: `Err` is a kernel fault message.
pub type KernelResult = Result<(), String>;

/// One resolved kernel entry, shared by every worker.
pub type Kernel = Arc<dyn Fn(&mut LaunchContext) -> KernelResult + Send + Sync>;

/// Resolves the entries of a module image to kernels.
pub trait KernelEngine: Send + Sync {
    /// The kernel named `entry` in `source`, or `None` when the image does
    /// not provide it. Called once per declared entry at compile time.
    fn resolve(&self, source: &ModuleSource, entry: &str) -> Option<Kernel>;

    /// Candidate buffer argument slots whose writes are proven disjoint across
    /// chunks and whose kernels do not report recoverable faults.
    ///
    /// This metadata alone does not authorize direct access: the runtime must
    /// additionally establish exclusive ownership and reject aliased bindings.
    fn direct_write_slots(&self, _source: &ModuleSource, _entry: &str) -> Vec<usize> {
        Vec::new()
    }

    /// Whether the kernel `entry` runs any lane interval of the launch grid
    /// ([`LaunchContext::lanes`]) and not only whole workgroups
    /// ([`LaunchContext::workgroups`]). The runtime splits a launch below its
    /// workgroups only for such kernels, and only when the split pays for
    /// itself. Called once per declared entry at compile time.
    fn lane_granular(&self, _source: &ModuleSource, _entry: &str) -> bool {
        false
    }
}

/// A closure engine: kernels registered by entry name; the module source
/// bytes are not interpreted.
#[derive(Default)]
pub struct ClosureEngine {
    kernels: BTreeMap<String, Kernel>,
    /// The entries whose launches may lend the listed bindings direct; a
    /// test helper for the direct-write path.
    direct_slots: BTreeMap<String, Vec<usize>>,
}

impl ClosureEngine {
    /// An engine with no kernels.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `kernel` under `entry`.
    #[must_use]
    pub fn with_kernel<F>(mut self, entry: &str, kernel: F) -> Self
    where
        F: Fn(&mut LaunchContext) -> KernelResult + Send + Sync + 'static,
    {
        self.kernels.insert(entry.to_owned(), Arc::new(kernel));
        self
    }

    /// Declare candidate direct-write slots for an entry.
    ///
    /// The caller must only name slots whose writes are disjoint across
    /// chunks and whose kernel cannot report a recoverable fault. The runtime
    /// must still check ownership and aliases before using this metadata.
    #[must_use]
    pub fn with_direct_slots(mut self, entry: &str, slots: Vec<usize>) -> Self {
        self.direct_slots.insert(entry.to_owned(), slots);
        self
    }
}

impl KernelEngine for ClosureEngine {
    fn resolve(&self, _source: &ModuleSource, entry: &str) -> Option<Kernel> {
        self.kernels.get(entry).cloned()
    }

    fn direct_write_slots(&self, _source: &ModuleSource, entry: &str) -> Vec<usize> {
        self.direct_slots.get(entry).cloned().unwrap_or_default()
    }
}

fn add_observation(total: &mut Option<u64>, sample: Option<u64>) {
    if let Some(sample) = sample {
        *total = Some(total.unwrap_or_default().saturating_add(sample));
    }
}

/// A raw pointer to the base of a buffer a launch borrowed from the store
/// for direct writing.
///
/// # Safety
///
/// `base` points into the heap allocation of a `Vec<u8>` the runtime's
/// buffer store unwrapped and handed to one launch: the store's `Arc` was
/// the last strong reference, and the vector returns to the store only
/// after the launch's worker pool has joined, so the pointer is valid for
/// reads and writes exactly while the launch runs. The launch defines the
/// concurrent access: chunks may store `base..base + span` bytes at once
/// because the engine's proof makes their element ranges disjoint — one
/// writer per byte, which is no data race — and nothing else reads or
/// writes the buffer in that window.
#[derive(Clone, Copy)]
pub(crate) struct DirectPtr {
    pub(crate) base: *mut u8,
}

// SAFETY: a `DirectPtr` crosses threads only inside a launch that solely
// owns the lent buffer for the launch's whole run (see the type's safety
// doc), where the chunks' concurrent stores are the proven-disjoint writes
// the launch exists to run.
unsafe impl Send for DirectPtr {}
unsafe impl Sync for DirectPtr {}

impl DirectPtr {
    /// The pointer `bytes` into the lent view.
    fn at(&self, bytes: usize) -> *mut u8 {
        self.base.wrapping_add(bytes)
    }
}

/// One bound launch argument, as a chunk sees it.
pub(crate) enum Binding {
    /// A view of a buffer snapshot taken when the launch started.
    Buffer {
        id: u64,
        data: Arc<Vec<u8>>,
        offset: usize,
        span: usize,
    },
    /// The live buffer itself, lent to a launch whose engine proved this
    /// slot's writes disjoint across chunks and its kernel non-failable.
    /// No snapshot exists: the body reads and writes the runtime's memory
    /// in place, and a fault cannot roll its writes back.
    Direct {
        id: u64,
        base: DirectPtr,
        offset: usize,
        span: usize,
    },
    /// Inline uniform bytes.
    Bytes(Vec<u8>),
}

/// A write a chunk made, applied after the launch in chunk order.
pub(crate) struct PendingWrite {
    pub(crate) buffer: u64,
    pub(crate) start: usize,
    pub(crate) bytes: Vec<u8>,
}

/// The most chunks a launch is split into per worker when nothing is known of
/// what its lanes cost.
pub(crate) const CHUNKS_PER_WORKER: u64 = 4;

/// The most chunks a launch is split into per worker once a lane of its entry
/// has been priced: a launch whose chunks each run long enough balances
/// better over finer chunks (workers differ in speed, and lanes in cost), and
/// a cheap launch never asks for them.
pub(crate) const PRICED_CHUNKS_PER_WORKER: u64 = 16;

/// The number of chunks for `total` workgroups on `workers` workers:
/// `min(total, 4 * workers)`, at least 1.
pub(crate) fn chunk_total(total: u64, workers: usize) -> u64 {
    let workers = u64::try_from(workers).unwrap_or(u64::MAX).max(1);
    total.min(workers.saturating_mul(CHUNKS_PER_WORKER)).max(1)
}

/// The most chunks a launch of a priced entry is split into on `workers`
/// workers.
pub(crate) fn priced_chunk_budget(workers: usize) -> u64 {
    let workers = u64::try_from(workers).unwrap_or(u64::MAX).max(1);
    workers.saturating_mul(PRICED_CHUNKS_PER_WORKER)
}

/// The linear workgroup range of chunk `chunk` out of `chunk_count` over
/// `total` workgroups: contiguous, in order, as even as possible (the first
/// `total % chunk_count` chunks take one extra workgroup).
#[must_use]
pub fn chunk_workgroups(total: u64, chunk: u64, chunk_count: u64) -> Range<u64> {
    let count = chunk_count.max(1);
    let (base, extra) = (total / count, total % count);
    let start = chunk * base + chunk.min(extra);
    start..start + base + u64::from(chunk < extra)
}

/// Where a chunk sits in its launch: its global chunk index and count, and
/// the partition that runs it.
pub(crate) struct ChunkPlace {
    pub(crate) chunk: u64,
    pub(crate) chunk_count: u64,
    pub(crate) partition: u64,
    pub(crate) partition_count: u64,
}

/// What one chunk of a launch can see and do.
///
/// A chunk owns a contiguous range of the launch's workgroups
/// ([`LaunchContext::workgroups`]). Reads observe the buffers as they were when the launch started; writes are
/// recorded and applied after every chunk of the launch has run, in chunk
/// order. A kernel therefore cannot observe another chunk's write, and the
/// outcome cannot depend on how many workers ran the chunks. Two different
/// chunks writing overlapping bytes of one buffer fail the launch (lanes are
/// independent); writes within one chunk may overlap, the last one winning.
///
/// A chunk that stops at a fault site the launch recovers from
/// ([`LaunchContext::stop_launch`]) ends that order: its own writes land and
/// every later chunk's are dropped, the outcome of the sequential run that
/// never reaches a later lane.
///
/// One exception: a slot the launch lent its live buffer for direct writes
/// ([`Binding::Direct`]) has no snapshot and publishes nothing — the body
/// writes the runtime's memory in place, so a fault cannot roll its writes
/// back and later launches observe them as they landed. [`LaunchContext::buffer`]
/// refuses such a slot (no shared slice may be built over memory a body is
/// writing); [`LaunchContext::direct_target`] hands out its view.
///
/// On a logical device spanning several partitions (rule 18) the chunk
/// indices are global across the launch: partition 0's chunks come first,
/// and [`LaunchContext::partition_index`] names the partition running this
/// one. Kernels never need it; it is there for diagnostics and tests.
pub struct LaunchContext {
    launch: LaunchId,
    snapshot_id: u64,
    place: ChunkPlace,
    workgroups: Range<u64>,
    lanes: Range<u64>,
    geometry: LaunchGeometry,
    bindings: Arc<[Binding]>,
    window: Option<Arc<LaunchWindow>>,
    writes: Vec<PendingWrite>,
    stopped: bool,
    fault_facts: Vec<(&'static str, String)>,
    cpu_observation: CpuChunkObservation,
}

impl LaunchContext {
    pub(crate) fn new(
        launch: LaunchId,
        snapshot_id: u64,
        place: ChunkPlace,
        workgroups: Range<u64>,
        lanes: Range<u64>,
        geometry: LaunchGeometry,
        bindings: Arc<[Binding]>,
    ) -> Self {
        Self {
            launch,
            snapshot_id,
            place,
            workgroups,
            lanes,
            geometry,
            bindings,
            window: None,
            writes: Vec::new(),
            stopped: false,
            fault_facts: Vec::new(),
            cpu_observation: CpuChunkObservation::default(),
        }
    }

    pub(crate) fn with_window(mut self, window: Option<Arc<LaunchWindow>>) -> Self {
        self.window = window;
        self
    }

    /// The global lane range and buffer origins for this private launch.
    #[must_use]
    pub fn window(&self) -> Option<&LaunchWindow> {
        self.window.as_deref()
    }

    /// The global origin of one private buffer binding.
    #[must_use]
    pub fn buffer_window(&self, binding: usize) -> Option<&BufferWindow> {
        self.window()?
            .buffers
            .iter()
            .find(|window| usize::try_from(window.binding).ok() == Some(binding))
    }

    pub(crate) fn into_writes(self) -> Vec<PendingWrite> {
        self.writes
    }

    /// Record CPU-engine evaluator invocations and their elapsed wall interval.
    /// The interval is worker elapsed time, not thread CPU time.
    pub fn record_cpu_evaluation(&mut self, invocations: u64, elapsed_ns: u64) {
        self.cpu_observation.evaluator_invocations = self
            .cpu_observation
            .evaluator_invocations
            .saturating_add(invocations);
        add_observation(&mut self.cpu_observation.evaluation_ns, Some(elapsed_ns));
    }

    /// Record lanes a compiled native executor ran for this chunk; they also
    /// count as evaluator invocations, so `--stats` can split engines.
    pub fn record_cpu_native_lanes(&mut self, lanes: u64) {
        self.cpu_observation.native_evaluations = self
            .cpu_observation
            .native_evaluations
            .saturating_add(lanes);
    }

    /// Record an empty/no-op CPU stage that required no evaluator invocation.
    pub fn record_cpu_idle(&mut self) {
        self.cpu_observation.idle = true;
    }

    /// Add measured binding decode time for this chunk.
    pub fn record_cpu_binding_decode(&mut self, elapsed_ns: u64) {
        add_observation(
            &mut self.cpu_observation.binding_decode_ns,
            Some(elapsed_ns),
        );
    }

    /// Add measured worker program/workspace setup time for this chunk.
    pub fn record_cpu_workspace_setup(&mut self, elapsed_ns: u64) {
        add_observation(
            &mut self.cpu_observation.workspace_setup_ns,
            Some(elapsed_ns),
        );
    }

    /// Add measured CPU output/write capture time for this chunk.
    pub fn record_cpu_write_encode(&mut self, elapsed_ns: u64) {
        add_observation(&mut self.cpu_observation.write_encode_ns, Some(elapsed_ns));
    }

    /// Snapshot worker-local observations for aggregation by the CPU runtime.
    pub fn cpu_observation(&self) -> CpuChunkObservation {
        self.cpu_observation
    }

    /// Record that this chunk stopped at a fault site its launch recovers
    /// from.
    ///
    /// A launch commits its chunks in chunk order, so a stopping chunk is the
    /// launch's last to commit: its own writes land and no later chunk's do,
    /// which is what the sequential run produces — it never reaches a later
    /// lane. A chunk that never calls this commits as usual.
    pub fn stop_launch(&mut self) {
        self.stopped = true;
    }

    /// Whether this chunk ended its launch's commit order
    /// ([`LaunchContext::stop_launch`]).
    #[must_use]
    pub fn launch_stopped(&self) -> bool {
        self.stopped
    }

    /// Attach one named fact of the kernel fault this chunk is about to
    /// return (entry, lane, reason, …). The fault message stays prose; the
    /// runtime lifts these facts into the host error's named args, so tests
    /// and tooling identify a fault by code and args, never by parsing the
    /// message.
    pub fn record_fault_fact(&mut self, name: &'static str, value: impl Into<String>) {
        self.fault_facts.push((name, value.into()));
    }

    /// Take the fault facts recorded so far (the runtime reads them once,
    /// beside the fault message the kernel returns).
    pub(crate) fn take_fault_facts(&mut self) -> Vec<(&'static str, String)> {
        std::mem::take(&mut self.fault_facts)
    }

    /// The launch this chunk belongs to.
    #[must_use]
    pub fn launch_id(&self) -> LaunchId {
        self.launch
    }

    /// A process-unique key for this launch's immutable argument snapshot.
    /// Every chunk of one launch shares the key; keys are distinct across runtimes.
    #[must_use]
    pub fn launch_snapshot_id(&self) -> u64 {
        self.snapshot_id
    }

    /// This chunk's index among the launch's chunks (global across the
    /// partitions, in partition order).
    #[must_use]
    pub fn chunk_index(&self) -> u64 {
        self.place.chunk
    }

    /// The number of chunks in the launch across all partitions. The global
    /// worker budget targets four chunks per worker (sixteen once a lane of the
    /// entry is priced and the launch is worth cutting), with one chunk per
    /// nonempty partition when the partition count is higher.
    #[must_use]
    pub fn chunk_count(&self) -> u64 {
        self.place.chunk_count
    }

    /// The index of the partition running this chunk, in partition order
    /// (always 0 on a one-partition device).
    #[must_use]
    pub fn partition_index(&self) -> u64 {
        self.place.partition
    }

    /// The number of partitions the logical device spans (at least 1).
    #[must_use]
    pub fn partition_count(&self) -> u64 {
        self.place.partition_count
    }

    /// The launch geometry.
    #[must_use]
    pub fn geometry(&self) -> LaunchGeometry {
        self.geometry
    }

    /// The linear indices (x fastest) of the workgroups this chunk owns, or
    /// touches when it owns a lane interval inside one: contiguous, and the
    /// chunks' ranges cover the grid in order. A chunk of a kernel that is not
    /// [`lane_granular`](KernelEngine::lane_granular) owns exactly these
    /// workgroups.
    #[must_use]
    pub fn workgroups(&self) -> Range<u64> {
        self.workgroups.clone()
    }

    /// The launch-grid lanes (workgroup times block size plus the lane within
    /// the block, x fastest) this chunk owns, before any clamp to the lane
    /// domain: contiguous, and the chunks' intervals partition the grid in
    /// order. They are the whole workgroups' lanes unless the kernel is
    /// [`lane_granular`](KernelEngine::lane_granular) and the runtime split the
    /// launch below its workgroups, in which case the interval may begin and end
    /// inside a workgroup.
    #[must_use]
    pub fn lanes(&self) -> Range<u64> {
        self.lanes.clone()
    }

    /// The grid coordinates of the linear workgroup index `linear`.
    #[must_use]
    pub fn workgroup_coordinates(&self, linear: u64) -> [u32; 3] {
        let [gx, gy, _] = self.geometry.grid;
        let (gx, gy) = (u64::from(gx.max(1)), u64::from(gy.max(1)));
        let coordinate = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
        [
            coordinate(linear % gx),
            coordinate((linear / gx) % gy),
            coordinate(linear / (gx * gy)),
        ]
    }

    /// The number of launch arguments.
    #[must_use]
    pub fn arg_count(&self) -> usize {
        self.bindings.len()
    }

    /// The bytes of buffer argument `index`, as of launch start.
    ///
    /// # Errors
    ///
    /// The argument is missing, is not a buffer binding, or is lent for
    /// direct writes: a direct slot has no snapshot view, and no shared
    /// slice may be built over memory a body is writing in place.
    pub fn buffer(&self, index: usize) -> Result<&[u8], String> {
        match self.bindings.get(index) {
            Some(Binding::Buffer {
                data, offset, span, ..
            }) => offset
                .checked_add(*span)
                .and_then(|end| data.get(*offset..end))
                .ok_or_else(|| format!("argument {index} view is out of range")),
            Some(Binding::Direct { id, .. }) => Err(format!(
                "argument {index} (buffer {id}) is lent for direct writes and has no snapshot view"
            )),
            _ => Err(format!("argument {index} is not a buffer binding")),
        }
    }

    /// The length of buffer argument `index`'s view in bytes.
    ///
    /// # Errors
    ///
    /// The argument is missing, is not a buffer, or its view is out of range.
    pub fn buffer_len(&self, index: usize) -> Result<usize, String> {
        match self.bindings.get(index) {
            Some(Binding::Buffer {
                data, offset, span, ..
            }) => offset
                .checked_add(*span)
                .filter(|end| *end <= data.len())
                .map(|_| *span)
                .ok_or_else(|| format!("argument {index} view is out of range")),
            Some(Binding::Direct { offset, span, .. }) => offset
                .checked_add(*span)
                .map(|_| *span)
                .ok_or_else(|| format!("argument {index} view length overflows")),
            _ => Err(format!("argument {index} is not a buffer binding")),
        }
    }

    /// Whether buffer argument `index` is lent for direct writes: the body
    /// writes the live buffer in place and no snapshot exists.
    #[must_use]
    pub fn is_direct(&self, index: usize) -> bool {
        matches!(self.bindings.get(index), Some(Binding::Direct { .. }))
    }

    /// The live view of direct write target `index`: the view's start
    /// pointer and byte length. Reads and writes through it land in the
    /// runtime's memory; the launch's engine has proved this slot's stores
    /// disjoint across chunks, so only stores within the lane stripe the
    /// body's own proof names may go through it.
    ///
    /// # Safety
    /// The pointer is valid only while the launch runs and exclusively its
    /// own while every chunk executes. The caller must not hold it past the
    /// chunk call, must dereference it only within the view's `span` bytes
    /// and only within this chunk's proven disjoint stripe, including reads,
    /// and must not build any shared slice over it (see
    /// [`LaunchContext::buffer`]).
    pub unsafe fn direct_target(&self, index: usize) -> Option<(*mut u8, usize)> {
        match self.bindings.get(index) {
            Some(Binding::Direct {
                base, offset, span, ..
            }) => Some((base.at(*offset), *span)),
            _ => None,
        }
    }

    /// The inline bytes of uniform argument `index`.
    ///
    /// # Errors
    ///
    /// The argument is missing or is not an inline-bytes binding.
    pub fn bytes(&self, index: usize) -> Result<&[u8], String> {
        match self.bindings.get(index) {
            Some(Binding::Bytes(bytes)) => Ok(bytes),
            _ => Err(format!("argument {index} is not an inline-bytes binding")),
        }
    }

    /// Record a write of `bytes` at `offset` inside buffer argument `index`.
    ///
    /// # Errors
    ///
    /// The argument is not a buffer binding or the range leaves its view.
    pub fn write(&mut self, index: usize, offset: usize, bytes: &[u8]) -> KernelResult {
        let Some(Binding::Buffer {
            id,
            offset: base,
            span,
            ..
        }) = self.bindings.get(index)
        else {
            return Err(if self.is_direct(index) {
                format!(
                    "argument {index} is lent for direct writes; its writes land in place and \n                    are never published"
                )
            } else {
                format!("argument {index} is not a buffer binding")
            });
        };
        offset
            .checked_add(bytes.len())
            .filter(|end| end <= span)
            .ok_or_else(|| {
                format!(
                    "write of {} B at {offset} leaves the {span} B view of argument {index}",
                    bytes.len()
                )
            })?;
        let start = base.checked_add(offset).ok_or_else(|| {
            format!("write offset overflows the view origin for argument {index}")
        })?;
        self.writes.push(PendingWrite {
            buffer: *id,
            start,
            bytes: bytes.to_vec(),
        });
        Ok(())
    }
}
