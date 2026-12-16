//! [`CpuRuntime`]: the CPU `DeviceRuntime` over byte buffers and a worker pool.

use crate::engine::{
    Binding, ChunkPlace, DirectPtr, Kernel, KernelEngine, LaunchContext, PendingWrite, chunk_total,
    chunk_workgroups, priced_chunk_budget,
};
use crate::overlap::{Overlap, find_cross_chunk_overlap};
use crate::pool::{WorkerPool, WorkerPriority};
use radix_device_core::backend::DeviceClass;
use radix_device_core::buffer_pool::BufferPool;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId};
use radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceDiscoverySnapshot,
    DeviceHealth, DeviceMemory, DtypeSurface, ProbeProvenance,
};
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::VirtualDevice;
use radix_device_core::runtime::StreamEvent;
use radix_device_core::runtime::{
    Arg, CpuChunkObservation, CpuEntryCoverage, CpuLaunchCoverage, CpuLaunchPartitionCoverage,
    CpuMemoryModel, CpuPartitionStats, CpuWorkStats, DeviceRuntime, LaunchGeometry, LaunchId,
    LaunchWindow, MappedRegion, ModuleCacheKey, ModuleId, ModuleSource, PeerCopyStats,
    RuntimeStats,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static NEXT_LAUNCH_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

/// How many launches the coverage log keeps in full. Launches past the bound
/// are still counted in the per-entry totals, so the per-launch record stays
/// bounded however long the run.
const LAUNCH_COVERAGE_LOG_BOUND: usize = 64;

/// The CPU runtime's coverage ledger: one bounded per-launch log plus
/// per-entry totals that never drop a launch.
#[derive(Default)]
struct CoverageLog {
    launches: Vec<CpuLaunchCoverage>,
    unlogged_launches: u64,
    entries: BTreeMap<String, CpuEntryCoverage>,
    /// Every dispatch this runtime executed or attempted, beyond the bounded
    /// per-launch log: the runtime-level launch count the run stats report.
    total_launches: u64,
}

impl CoverageLog {
    /// Record one launch's scheduled and completed coverage.
    fn record(&mut self, coverage: CpuLaunchCoverage, body_ns: u64) {
        self.total_launches += 1;
        let scheduled: u64 = coverage
            .partitions
            .iter()
            .map(|row| row.scheduled.end - row.scheduled.start)
            .sum();
        let completed: u64 = coverage
            .partitions
            .iter()
            .map(|row| row.completed.end - row.completed.start)
            .sum();
        let tally = match self.entries.get_mut(&coverage.entry) {
            // An entry seen before: the hot path clones nothing.
            Some(tally) => tally,
            None => {
                let name = coverage.entry.clone();
                let fresh = CpuEntryCoverage {
                    entry: name.clone(),
                    ..CpuEntryCoverage::default()
                };
                self.entries.entry(name).or_insert(fresh)
            }
        };
        tally.evaluation_ns = Some(tally.evaluation_ns.unwrap_or(0).saturating_add(body_ns));
        tally.launches += 1;
        tally.scheduled_workgroups += scheduled;
        tally.completed_workgroups += completed;
        if coverage.complete {
            tally.complete_launches += 1;
        }
        if coverage.faulted {
            tally.faulted_launches += 1;
        }
        if self.launches.len() < LAUNCH_COVERAGE_LOG_BOUND {
            tally.logged_launches += 1;
            self.launches.push(coverage);
        } else {
            self.unlogged_launches += 1;
        }
    }

    /// The machine-readable coverage block; the scheduled and completed
    /// ranges are exactly what was recorded, never more.
    fn stats(&self, partitions: u64, workers: u64) -> CpuPartitionStats {
        CpuPartitionStats {
            partitions,
            workers,
            memory_model: CpuMemoryModel::SharedStore,
            worker_priorities: Vec::new(),
            launch_log_bound: LAUNCH_COVERAGE_LOG_BOUND as u64,
            logged_launches: self.launches.len() as u64,
            unlogged_launches: self.unlogged_launches,
            entries: self.entries.values().cloned().collect(),
            launches: self.launches.clone(),
            work: CpuWorkStats::default(),
        }
    }
}

/// A compiled module: every declared entry resolved to a kernel.
struct ResolvedModule {
    kernels: BTreeMap<String, Kernel>,
    /// The entries that run any lane interval of the grid, not only whole
    /// workgroups ([`KernelEngine::lane_granular`]).
    lane_granular: BTreeSet<String>,
    /// The launch bindings each entry may run direct
    /// ([`KernelEngine::direct_write_slots`]), when the engine proves the
    /// slots' stores disjoint and non-failable.
    direct_write_slots: BTreeMap<String, Vec<usize>>,
}

type ModuleKernels = Arc<ResolvedModule>;

/// When a launch is split into chunks smaller than a workgroup.
///
/// A chunk is a range of workgroups, so a launch with fewer workgroups than
/// workers leaves workers idle however long each lane runs. For a kernel that
/// is [`lane_granular`](KernelEngine::lane_granular) the runtime then cuts
/// chunks between lanes — but only once it has measured what a lane of that
/// entry costs, and only into chunks that each run at least
/// [`min_chunk_ns`](Self::min_chunk_ns), so a cheap launch keeps the chunks
/// it had. Results do not depend on the split: lanes are independent and
/// chunks commit in lane order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneSplitPolicy {
    /// The least estimated run time of a chunk cut below a workgroup, in
    /// nanoseconds. Below this a chunk's hand-off and publication are a
    /// visible share of its work. Zero lifts the floor altogether: once a lane
    /// of the entry is priced at all, every launch is cut into the whole
    /// priced budget, whatever it costs — for tests and tools that want the
    /// cut itself.
    pub min_chunk_ns: u64,
}

impl Default for LaneSplitPolicy {
    fn default() -> Self {
        Self {
            min_chunk_ns: 100_000,
        }
    }
}

/// A chunk's own overhead is held to about a tenth of its run time.
const OVERHEAD_SHARE: u64 = 10;

/// Thousandths of a nanosecond per lane are kept, so a lane that costs a
/// fraction of a nanosecond still prices.
const LANE_NS_SCALE: u128 = 1000;

/// What one launch of an entry cost, summed over its observed chunks.
#[derive(Clone, Copy, Default)]
struct LaunchTimes {
    /// What the engines report as surrounding their lanes: decoding bindings,
    /// setting up workspace, capturing writes.
    overhead_ns: u64,
    /// What they report as running lanes.
    body_ns: u64,
    /// The lanes the bodies ran.
    lanes: u64,
    chunks: u64,
}

/// The measured cost of an entry: what a lane costs, and what a chunk costs
/// beyond its lanes (seeding, publication, decoding — whatever surrounds the
/// body). Each is a running mean over the entry's launches that takes half of
/// the newest launch, so a changed workload is followed within a few launches
/// and a noisy launch does not decide.
#[derive(Clone, Copy)]
struct LaneCost {
    /// Nanoseconds per lane, in [`LANE_NS_SCALE`]ths.
    lane_ns_scaled: u128,
    chunk_ns: u64,
}

impl LaneCost {
    fn observe(previous: Option<Self>, launch: LaunchTimes) -> Option<Self> {
        if launch.lanes == 0 || launch.chunks == 0 {
            return previous;
        }
        let sample = Self {
            lane_ns_scaled: u128::from(launch.body_ns) * LANE_NS_SCALE / u128::from(launch.lanes),
            chunk_ns: launch.overhead_ns / launch.chunks,
        };
        Some(previous.map_or(sample, |known| Self {
            lane_ns_scaled: u128::midpoint(known.lane_ns_scaled, sample.lane_ns_scaled),
            chunk_ns: u64::midpoint(known.chunk_ns, sample.chunk_ns),
        }))
    }

    /// The estimated run time of `lanes` lanes, in nanoseconds.
    fn estimate_ns(self, lanes: u64) -> u128 {
        u128::from(lanes) * self.lane_ns_scaled / LANE_NS_SCALE
    }
}

/// One encoded launch waiting for a sync point.
struct PendingLaunch {
    id: LaunchId,
    snapshot_id: u64,
    kernels: ModuleKernels,
    entry: String,
    args: Vec<PendingArg>,
    geometry: LaunchGeometry,
    window: Option<Arc<LaunchWindow>>,
    queued_at: Instant,
}

enum PendingArg {
    Buffer { id: u64, offset: u64, span: u64 },
    Bytes(Vec<u8>),
}

/// The immutable metadata shared by all chunks of one launch.
#[derive(Clone, Copy)]
struct ChunkLaunchMetadata {
    id: LaunchId,
    snapshot_id: u64,
    geometry: LaunchGeometry,
}

/// A refused launch: the text the fault renders, plus the chunk that raised
/// it when a chunk fault is what refused the launch.
struct LaunchFault {
    chunk: Option<usize>,
    message: String,
    /// Named facts the faulting chunk's wrapper recorded on its launch
    /// context (entry, lane, reason, …); lifted into the host error's args.
    facts: Vec<(&'static str, String)>,
}

impl From<String> for LaunchFault {
    fn from(message: String) -> Self {
        Self {
            chunk: None,
            message,
            facts: Vec::new(),
        }
    }
}

/// The CPU device runtime: one logical device over one or more partitions
/// (rule 18), byte buffers under the device's byte budget, a FIFO launch
/// queue and one worker pool shared across partitions.
///
/// Partitions are core sets of the one host CPU package (rule 16.3): they
/// share one buffer store (no transfers, no partitioned buffers) and one
/// budget, the sum of their shares. A launch splits its workgroups into one
/// contiguous range per partition, in partition order; the shared pool runs
/// globally ordered chunks while each chunk retains its partition identity.
pub struct CpuRuntime {
    engine: Arc<dyn KernelEngine>,
    priority: WorkerPriority,
    worker_budget: NonZeroUsize,
    host: HostFacts,
    /// The open partitions in partition order; empty until opened.
    partitions: Vec<VirtualDevice>,
    /// One persistent pool for the logical CPU device.
    pool: Option<WorkerPool>,
    budget_bytes: u64,
    allocated_bytes: u64,
    /// High-water mark of `allocated_bytes`; a release never lowers it.
    peak_allocated_bytes: u64,
    buffers: BTreeMap<u64, Arc<Vec<u8>>>,
    /// Released buffers parked for reuse by exact byte length (the
    /// steady-loop allocation promise; see
    /// `docs/design/allocation-and-memory-lifecycle.md`).
    buffer_pool: BufferPool<Arc<Vec<u8>>>,
    /// Real backing allocations this runtime made (a pooled reuse is not one).
    alloc_calls: u64,
    /// Real backing frees this runtime made (parking a released buffer is
    /// not one; evicting a parked buffer is).
    release_calls: u64,
    modules: BTreeMap<u64, ModuleKernels>,
    module_cache: BTreeMap<ModuleCacheKey, u64>,
    queue: Vec<PendingLaunch>,
    lane_split: LaneSplitPolicy,
    /// What a lane of each entry costs, as the launches so far measured it.
    lane_costs: BTreeMap<String, LaneCost>,
    /// Entries whose costs are fixed by a test rather than learned from timing.
    #[cfg(test)]
    fixed_lane_costs: BTreeSet<String>,
    /// The coverage ledger: bounded per-launch records plus per-entry totals.
    coverage: CoverageLog,
    /// CPU-only work and elapsed phase observations.
    cpu_work: CpuWorkStats,
    fault: Option<HostError>,
    next_id: u64,
    next_launch: u64,
    submit_count: u64,
    wait_count: u64,
    /// Live stream events: markers of how far this runtime's stream has
    /// progressed. The streamed lane ring records and waits on them (see
    /// `radix_device_core::stream`).
    stream_events: BTreeSet<u64>,
    next_stream_event: u64,
}

impl CpuRuntime {
    /// A runtime that resolves kernels through `engine` with one global
    /// worker budget and the reduced worker priority class.
    #[must_use]
    pub fn new(engine: Arc<dyn KernelEngine>, worker_budget: NonZeroUsize) -> Self {
        Self {
            engine,
            priority: WorkerPriority::Reduced,
            worker_budget,
            host: HostFacts::probe(),
            partitions: Vec::new(),
            pool: None,
            budget_bytes: 0,
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            buffers: BTreeMap::new(),
            buffer_pool: BufferPool::default(),
            alloc_calls: 0,
            release_calls: 0,
            modules: BTreeMap::new(),
            module_cache: BTreeMap::new(),
            queue: Vec::new(),
            lane_split: LaneSplitPolicy::default(),
            lane_costs: BTreeMap::new(),
            #[cfg(test)]
            fixed_lane_costs: BTreeSet::new(),
            coverage: CoverageLog::default(),
            cpu_work: CpuWorkStats::default(),
            fault: None,
            next_id: 1,
            next_launch: 1,
            submit_count: 0,
            wait_count: 0,
            stream_events: BTreeSet::new(),
            next_stream_event: 0,
        }
    }

    /// Replace the policy that decides when a launch is cut below its
    /// workgroups.
    #[must_use]
    pub fn with_lane_split(mut self, policy: LaneSplitPolicy) -> Self {
        self.lane_split = policy;
        self
    }

    /// Fix an entry's lane and per-chunk prices for deterministic pricing tests.
    /// Production runtimes have no fixed prices and continue learning from
    /// launch observations exactly as before.
    #[cfg(test)]
    pub(crate) fn with_test_lane_cost(
        mut self,
        entry: impl Into<String>,
        lane_ns: u64,
        chunk_ns: u64,
    ) -> Self {
        let entry = entry.into();
        self.lane_costs.insert(
            entry.clone(),
            LaneCost {
                lane_ns_scaled: u128::from(lane_ns) * LANE_NS_SCALE,
                chunk_ns,
            },
        );
        self.fixed_lane_costs.insert(entry);
        self
    }

    pub(crate) fn checked_workgroups(geometry: LaunchGeometry) -> Option<u64> {
        geometry
            .grid
            .into_iter()
            .try_fold(1u64, |total, axis| total.checked_mul(u64::from(axis)))
            .filter(|workgroups| {
                workgroups
                    .checked_mul(u64::from(geometry.block[0]).max(1))
                    .is_some()
            })
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// The first open partition: handles name it (the buffer store is one
    /// across every partition).
    fn open_partition_ref(&self) -> HostResult<&VirtualDevice> {
        self.partitions
            .first()
            .ok_or_else(|| HostError::internal("no partition open"))
    }

    fn handle(&self, kind: DeviceHandleKind, id: u64) -> HostResult<DeviceHandle> {
        let partition = self.open_partition_ref()?;
        let device = partition
            .bound_device()
            .cloned()
            .ok_or_else(|| HostError::internal("partition binds no physical device"))?;
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind,
            id,
            device,
            partition: partition.partition_id(),
        })
    }

    fn live_buffer(&self, id: u64) -> HostResult<&Arc<Vec<u8>>> {
        self.buffers.get(&id).ok_or_else(|| {
            HostError::device_invalid_handle(format!(
                "buffer id {id} is unknown or released; a released id can never launch or be read back"
            ))
        })
    }

    /// The `[start, start + len)` byte range of `buffer_len`, refusing a range
    /// that overflows or leaves the buffer.
    fn checked_range(
        what: &str,
        offset_bytes: u64,
        len: u64,
        buffer_len: usize,
    ) -> HostResult<std::ops::Range<usize>> {
        let end = offset_bytes
            .checked_add(len)
            .ok_or_else(|| HostError::invalid_args(format!("{what} range overflows")))?;
        let buffer_len = u64::try_from(buffer_len).unwrap_or(u64::MAX);
        if end > buffer_len {
            return Err(HostError::invalid_args(format!(
                "{what} [{offset_bytes}, {end}) is out of range for a buffer of {buffer_len} B"
            )));
        }
        let start = usize::try_from(offset_bytes)
            .map_err(|_| HostError::invalid_args(format!("{what} offset overflows")))?;
        let stop = usize::try_from(end)
            .map_err(|_| HostError::invalid_args(format!("{what} range overflows")))?;
        Ok(start..stop)
    }

    /// Whether a queued launch still names buffer `id` as a binding: only
    /// such a launch was encoded before a host write or release, so only it
    /// has to run first.
    fn queue_references(&self, id: u64) -> bool {
        self.queue.iter().any(|launch| {
            launch
                .args
                .iter()
                .any(|arg| matches!(arg, PendingArg::Buffer { id: bound, .. } if *bound == id))
        })
    }

    /// Run every queued launch in FIFO order (a sync point). A fault is
    /// attributed to its launch and parked in `self.fault`; the faulting
    /// launch's scratch writes are dropped and the later launches still run.
    /// A faulting launch's direct writes are the exception: they already
    /// landed in the live buffers, so later launches observe them before the
    /// fault is delivered at sync.
    fn execute_queue(&mut self) {
        if self.queue.is_empty() {
            return;
        }
        self.submit_count += 1;
        self.wait_count += 1;
        self.cpu_work.submissions = self.cpu_work.submissions.saturating_add(1);
        let queue = std::mem::take(&mut self.queue);
        for launch in queue {
            let id = launch.id;
            if let Err(fault) = self.execute_launch(launch) {
                self.record_fault(id, fault);
            }
        }
    }

    fn execute_launch(&mut self, launch: PendingLaunch) -> Result<(), LaunchFault> {
        let [gx, gy, gz] = launch.geometry.grid.map(u64::from);
        let workgroups = gx * gy * gz;
        let (id, entry) = (launch.id, launch.entry.clone());
        add_timing(
            &mut self.cpu_work.queue_residence_ns,
            elapsed_ns(launch.queued_at.elapsed()),
        );
        // A launch refused before it planned schedules no workgroup range: it
        // is recorded faulted with no coverage rows, so the log counts it and
        // certifies nothing as executed.
        let refused = || CpuLaunchCoverage {
            launch: id.get(),
            entry: entry.clone(),
            workgroups,
            partitions: Vec::new(),
            complete: false,
            faulted: true,
        };
        if self.pool.is_none() {
            self.coverage.record(refused(), 0);
            return Err("no worker pool: no partition open".to_owned().into());
        }
        let Some(kernel) = launch.kernels.kernels.get(&launch.entry).cloned() else {
            self.coverage.record(refused(), 0);
            return Err(format!("entry `{}` is not in the module", launch.entry).into());
        };
        let mut bindings = Vec::with_capacity(launch.args.len());
        let decode_started = Instant::now();
        for arg in &launch.args {
            bindings.push(match self.resolve_binding(arg) {
                Ok(binding) => binding,
                Err(message) => {
                    add_timing(
                        &mut self.cpu_work.runtime_binding_decode_ns,
                        elapsed_ns(decode_started.elapsed()),
                    );
                    self.coverage.record(refused(), 0);
                    return Err(message.into());
                }
            });
        }
        add_timing(
            &mut self.cpu_work.runtime_binding_decode_ns,
            elapsed_ns(decode_started.elapsed()),
        );
        if workgroups == 0 {
            // Bindings have been resolved, but no kernel body may run for an empty grid.
            let plan = LaunchPlan::new(0, self.partitions.len(), self.worker_budget, 1, None);
            self.record_coverage(id, entry, 0, plan.coverage(), false, 0);
            return Ok(());
        }
        let mut lent = self.lend_direct_slots(&launch, &mut bindings);
        let bindings: Arc<[Binding]> = bindings.into();
        let lane_cut = lane_cut_allowed(
            &launch.kernels,
            &launch.entry,
            launch.geometry,
            launch.window.is_some(),
        );
        let lane_chunks = if lane_cut {
            self.lane_chunks(&launch.entry, launch.geometry, workgroups)
        } else {
            None
        };
        let plan = LaunchPlan::new(
            workgroups,
            self.partitions.len(),
            self.worker_budget,
            u64::from(launch.geometry.block[0]).max(1),
            lane_chunks,
        );
        self.cpu_work.planned_chunks = self
            .cpu_work
            .planned_chunks
            .saturating_add(plan.chunk_count);
        let pool_started = Instant::now();
        let batch = self.run_chunks(
            &plan,
            &kernel,
            ChunkLaunchMetadata {
                id: launch.id,
                snapshot_id: launch.snapshot_id,
                geometry: launch.geometry,
            },
            &bindings,
            launch.window,
        );
        // The pool has joined, so the launch's direct pointers are dead:
        // every lent buffer returns to the store here, carrying what the
        // chunks stored into it. This one restore precedes every exit path
        // below — the commit-order checks, the overlap check, the write
        // application and the fault returns — so no exit leaves the store
        // short of a buffer, and a faulting launch's direct writes are in
        // the buffer the later launches read.
        self.restore_lent(&mut lent);
        self.cpu_work.started_chunks = self
            .cpu_work
            .started_chunks
            .saturating_add(batch.started_chunks);
        self.cpu_work.completed_chunks = self
            .cpu_work
            .completed_chunks
            .saturating_add(batch.completed_chunks);
        // Aggregate every worker result before commit-order validation can return early.
        // Speculative chunks still ran and must contribute their execution observations.
        let mut times = LaunchTimes::default();
        for result in &batch.outcomes {
            match result {
                Ok(result) => {
                    self.cpu_work.observed_chunks = self.cpu_work.observed_chunks.saturating_add(1);
                    let observation = result.observation;
                    times.overhead_ns = times.overhead_ns.saturating_add(
                        observation
                            .binding_decode_ns
                            .unwrap_or(0)
                            .saturating_add(observation.workspace_setup_ns.unwrap_or(0))
                            .saturating_add(observation.write_encode_ns.unwrap_or(0)),
                    );
                    times.body_ns = times
                        .body_ns
                        .saturating_add(observation.evaluation_ns.unwrap_or(0));
                    times.lanes = times
                        .lanes
                        .saturating_add(observation.evaluator_invocations);
                    times.chunks += 1;
                    self.cpu_work.evaluator_invocations = self
                        .cpu_work
                        .evaluator_invocations
                        .saturating_add(observation.evaluator_invocations);
                    self.cpu_work.native_evaluations = self
                        .cpu_work
                        .native_evaluations
                        .saturating_add(observation.native_evaluations);
                    self.cpu_work.idle_chunks = self
                        .cpu_work
                        .idle_chunks
                        .saturating_add(u64::from(observation.idle));
                    add_timing_option(
                        &mut self.cpu_work.binding_decode_ns,
                        observation.binding_decode_ns,
                    );
                    add_timing_option(
                        &mut self.cpu_work.workspace_setup_ns,
                        observation.workspace_setup_ns,
                    );
                    add_timing_option(&mut self.cpu_work.evaluation_ns, observation.evaluation_ns);
                    add_timing_option(
                        &mut self.cpu_work.write_encode_ns,
                        observation.write_encode_ns,
                    );
                }
                Err(_) => {
                    self.cpu_work.unobserved_chunks =
                        self.cpu_work.unobserved_chunks.saturating_add(1);
                }
            }
        }
        if lane_cut {
            #[cfg(test)]
            let fixed = self.fixed_lane_costs.contains(&entry);
            #[cfg(not(test))]
            let fixed = false;
            if !fixed {
                match self.lane_costs.get_mut(&entry) {
                    Some(known) => {
                        *known = LaneCost::observe(Some(*known), times).unwrap_or(*known)
                    }
                    None => {
                        if let Some(cost) = LaneCost::observe(None, times) {
                            self.lane_costs.insert(entry.clone(), cost);
                        }
                    }
                }
            }
        }
        let outcomes = batch.outcomes;
        add_timing(
            &mut self.cpu_work.pool_wall_ns,
            elapsed_ns(pool_started.elapsed()),
        );
        // The snapshots must be gone before the writes land, so a write never
        // copies the buffer.
        drop(bindings);
        // The coverage rows start as the plan's scheduled ranges and grow by
        // the chunks that committed; a fault below freezes them at what the
        // launch actually finished.
        let mut rows = plan.coverage();
        let mut faulted = false;
        // Chunk order is (partition, chunk) order, which is linear workgroup
        // order: the result is the same at any partition and worker count. A
        // chunk that stopped at a recoverable site ends the commit order
        // here — it keeps its own writes and every later chunk's are dropped,
        // the outcome of the sequential run that never reaches a later lane.
        let mut chunk_writes: Vec<Vec<PendingWrite>> = Vec::with_capacity(outcomes.len());
        let mut committed = true;
        let mut row_index = 0usize;
        for (chunk, outcome) in outcomes.into_iter().enumerate() {
            let outcome = outcome.map(|result| result.outcome);
            let partition = plan.partition_of(chunk);
            while rows
                .get(row_index)
                .is_some_and(|row| row.partition != partition)
            {
                row_index += 1;
            }
            match outcome {
                // A recoverable stop defines the observable prefix of the
                // launch. Later workers may have completed with faults (or
                // executor errors) speculatively, but the sequential run
                // never reaches those chunks, so discard their entire
                // outcomes just like their writes.
                _ if !committed => {}
                Ok(Ok(outcome)) => {
                    committed = !outcome.stopped;
                    chunk_writes.push(outcome.writes);
                    // A chunk that ran its whole range and had its writes
                    // committed certifies that range as completed; a
                    // chunk that stopped at a recoverable site does not,
                    // and neither does any later chunk of the launch.
                    if !outcome.stopped
                        && let Some(row) = rows.get_mut(row_index)
                    {
                        row.completed.end = plan.completed_end(chunk);
                    }
                }
                Ok(Err(fault)) => {
                    faulted = true;
                    self.record_coverage(id, entry, workgroups, rows, faulted, times.body_ns);
                    return Err(LaunchFault {
                        chunk: Some(chunk),
                        message: format!("{}: {}", plan.chunk_label(chunk), fault.message),
                        facts: fault.facts,
                    });
                }
                Err(message) => {
                    faulted = true;
                    self.record_coverage(id, entry, workgroups, rows, faulted, times.body_ns);
                    return Err(LaunchFault {
                        chunk: Some(chunk),
                        message: format!("{}: {message}", plan.chunk_label(chunk)),
                        facts: Vec::new(),
                    });
                }
            }
        }
        // Every chunk of every partition is checked together, so a write
        // overlap across partitions is refused like one within a partition,
        // before any write lands: a refused launch leaves every buffer
        // unchanged.
        let validation_started = Instant::now();
        if let Some(overlap) = find_cross_chunk_overlap(&chunk_writes) {
            add_timing(
                &mut self.cpu_work.validation_writeback_ns,
                elapsed_ns(validation_started.elapsed()),
            );
            faulted = true;
            self.record_coverage(id, entry, workgroups, rows, faulted, times.body_ns);
            return Err(LaunchFault {
                chunk: None,
                message: plan.overlap_message(&overlap),
                facts: Vec::new(),
            });
        }
        if let Err(message) = self.apply_writes(chunk_writes.into_iter().flatten().collect()) {
            add_timing(
                &mut self.cpu_work.validation_writeback_ns,
                elapsed_ns(validation_started.elapsed()),
            );
            faulted = true;
            self.record_coverage(id, entry, workgroups, rows, faulted, times.body_ns);
            return Err(message.into());
        }
        add_timing(
            &mut self.cpu_work.validation_writeback_ns,
            elapsed_ns(validation_started.elapsed()),
        );
        self.record_coverage(id, entry, workgroups, rows, faulted, times.body_ns);
        Ok(())
    }

    /// How many chunks to cut a launch of `entry` into when that goes below its
    /// workgroups ([`lane_cut_allowed`]), or `None` to keep the workgroup
    /// chunks because no lane of the entry has been measured yet. The count is
    /// the launch's estimated run time over the policy's least chunk time,
    /// within the priced chunk budget and the launch's lanes; the plan takes it
    /// only when it exceeds the workgroup plan's count, so a launch too cheap
    /// for that many chunks keeps the workgroup chunks.
    fn lane_chunks(&self, entry: &str, geometry: LaunchGeometry, workgroups: u64) -> Option<u64> {
        let cost = self.lane_costs.get(entry)?;
        let lanes = workgroups.saturating_mul(u64::from(geometry.block[0]).max(1));
        if self.lane_split.min_chunk_ns == 0 {
            return Some(priced_chunk_budget(self.worker_budget.get()).min(lanes));
        }
        // A chunk must run long enough to hide what surrounds its lanes: the
        // policy's least time, and a multiple of the entry's own per-chunk
        // overhead (an entry bound to large buffers pays more to start a chunk).
        let least_chunk_ns = self
            .lane_split
            .min_chunk_ns
            .max(cost.chunk_ns.saturating_mul(OVERHEAD_SHARE))
            .max(1);
        let by_time =
            u64::try_from(cost.estimate_ns(lanes) / u128::from(least_chunk_ns)).unwrap_or(u64::MAX);
        Some(
            by_time
                .min(priced_chunk_budget(self.worker_budget.get()))
                .min(lanes),
        )
    }

    /// Record one finished launch's coverage: `complete` only when every
    /// scheduled workgroup of every partition completed and committed. A
    /// faulted launch leaves the buffers unchanged (or, on a mid-apply
    /// failure, unattributably partial), so nothing it ran is certified.
    fn record_coverage(
        &mut self,
        id: LaunchId,
        entry: String,
        workgroups: u64,
        mut rows: Vec<CpuLaunchPartitionCoverage>,
        faulted: bool,
        body_ns: u64,
    ) {
        if faulted {
            for row in &mut rows {
                row.completed.end = row.scheduled.start;
            }
        }
        let complete = !faulted && rows.iter().all(|row| row.completed == row.scheduled);
        self.coverage.record(
            CpuLaunchCoverage {
                launch: id.get(),
                entry,
                workgroups,
                partitions: rows,
                complete,
                faulted,
            },
            body_ns,
        );
    }

    /// Run globally ordered chunks on the persistent pool and return their
    /// outcomes in global chunk order. Each chunk carries the partition that
    /// owns its workgroup range.
    fn run_chunks(
        &self,
        plan: &LaunchPlan,
        kernel: &Kernel,
        launch: ChunkLaunchMetadata,
        bindings: &Arc<[Binding]>,
        window: Option<Arc<LaunchWindow>>,
    ) -> ChunkBatch {
        let Some(pool) = self.pool.as_ref() else {
            return ChunkBatch {
                outcomes: vec![Err("no worker pool: no partition open".to_owned())],
                started_chunks: 0,
                completed_chunks: 0,
            };
        };
        let started = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let started_worker = Arc::clone(&started);
        let completed_worker = Arc::clone(&completed);
        let chunks = Arc::clone(&plan.chunks);
        let (kernel, bindings) = (Arc::clone(kernel), Arc::clone(bindings));
        let (chunk_count, partition_count) = (plan.chunk_count, plan.partition_count());
        let outcomes = pool.run_chunks(plan.chunk_count, move |chunk| {
            started_worker.fetch_add(1, Ordering::Relaxed);
            let _completion = CompletionCounter(Arc::clone(&completed_worker));
            let Some(own) = usize::try_from(chunk)
                .ok()
                .and_then(|index| chunks.get(index))
            else {
                return ChunkRunResult {
                    outcome: Err(ChunkFault {
                        message: "chunk index is outside the launch plan".to_owned(),
                        facts: Vec::new(),
                    }),
                    observation: CpuChunkObservation::default(),
                };
            };
            let mut context = LaunchContext::new(
                launch.id,
                launch.snapshot_id,
                ChunkPlace {
                    chunk,
                    chunk_count,
                    partition: own.partition,
                    partition_count,
                },
                own.workgroups.clone(),
                own.lanes.clone(),
                launch.geometry,
                Arc::clone(&bindings),
            )
            .with_window(window.clone());
            let kernel_result = kernel(&mut context);
            let observation = context.cpu_observation();
            let outcome = match kernel_result {
                Ok(()) => Ok(ChunkOutcome {
                    stopped: context.launch_stopped(),
                    writes: context.into_writes(),
                }),
                // The fault message stays prose; the facts the wrapper
                // recorded on the context ride beside it into the host
                // error's args.
                Err(message) => Err(ChunkFault {
                    message,
                    facts: context.take_fault_facts(),
                }),
            };
            ChunkRunResult {
                outcome,
                observation,
            }
        });
        ChunkBatch {
            outcomes,
            started_chunks: started.load(Ordering::Relaxed),
            completed_chunks: completed.load(Ordering::Relaxed),
        }
    }

    /// Snapshot one encoded argument as a chunk binding. A buffer released
    /// between encode and run is a hard error for its launch.
    fn resolve_binding(&self, arg: &PendingArg) -> Result<Binding, String> {
        match arg {
            PendingArg::Bytes(bytes) => Ok(Binding::Bytes(bytes.clone())),
            PendingArg::Buffer { id, offset, span } => {
                let data = self
                    .buffers
                    .get(id)
                    .cloned()
                    .ok_or_else(|| format!("buffer {id} was released before its launch ran"))?;
                Ok(Binding::Buffer {
                    id: *id,
                    data,
                    offset: usize::try_from(*offset).map_err(|e| e.to_string())?,
                    span: usize::try_from(*span).map_err(|e| e.to_string())?,
                })
            }
        }
    }

    /// Lend the launch's proven-disjoint direct-write slots their whole
    /// buffers: each listed binding whose buffer the launch binds exactly
    /// once borrows the store's vector, and the chunks store through the
    /// live bytes instead of seeding, diffing and publishing a snapshot
    /// copy. A slot that fails a check — a private-window launch, an inline
    /// binding, a buffer the launch binds twice, a view that does not cover its
    /// whole buffer — keeps its snapshot binding. The lent buffers must go back
    /// through [`CpuRuntime::restore_lent`] once the pool has joined; until
    /// then the store is missing them, so this launch must run to
    /// completion before any host call touches the store.
    fn lend_direct_slots(
        &mut self,
        launch: &PendingLaunch,
        bindings: &mut [Binding],
    ) -> Vec<(u64, Vec<u8>)> {
        let mut lent = Vec::new();
        // A private-window launch renumbers its lanes from the window
        // origin, which the engine's stripe proof does not cover.
        if launch.window.is_some() {
            return lent;
        }
        let Some(slots) = launch.kernels.direct_write_slots.get(&launch.entry) else {
            return lent;
        };
        for &slot in slots {
            let Some(Binding::Buffer {
                id, offset, span, ..
            }) = bindings.get(slot)
            else {
                continue;
            };
            let (id, offset, span) = (*id, *offset, *span);
            // One binding per buffer: a second view of the same buffer could
            // store bytes the overlap check would have refused through
            // snapshots it cannot see.
            let bound = bindings
                .iter()
                .filter(
                    |binding| matches!(binding, Binding::Buffer { id: bound, .. } if *bound == id),
                )
                .count();
            if bound != 1 {
                continue;
            }
            // Only lend the entire allocation; subviews retain snapshot semantics.
            let Some(live) = self.buffers.get(&id) else {
                continue;
            };
            if offset != 0 || span != live.len() {
                continue;
            }
            let Some(arc) = self.buffers.remove(&id) else {
                continue;
            };
            // Drop the binding's snapshot clone, so the store's Arc is the
            // only strong one and unwraps to the vector without copying:
            // the bytes never move, the ownership does.
            drop(std::mem::replace(
                &mut bindings[slot],
                Binding::Bytes(Vec::new()),
            ));
            let mut bytes = match Arc::try_unwrap(arc) {
                Ok(bytes) => bytes,
                // Another holder kept the vector alive; the launch pays a
                // copy rather than lending shared bytes.
                Err(mut arc) => std::mem::take(Arc::make_mut(&mut arc)),
            };
            let base = DirectPtr {
                base: bytes.as_mut_ptr(),
            };
            lent.push((id, bytes));
            bindings[slot] = Binding::Direct {
                id,
                base,
                offset,
                span,
            };
        }
        lent
    }

    /// Return lent direct-write buffers to the store, carrying what the
    /// chunks stored into them. Called once the launch's pool has joined,
    /// before the commit-order checks, the overlap check, the write
    /// application and any fault return; every exit path of the launch is
    /// behind it.
    fn restore_lent(&mut self, lent: &mut Vec<(u64, Vec<u8>)>) {
        for (id, bytes) in lent.drain(..) {
            self.buffers.insert(id, Arc::new(bytes));
        }
    }

    /// Apply a launch's recorded writes to the live buffers, in chunk order.
    fn apply_writes(&mut self, writes: Vec<PendingWrite>) -> Result<(), String> {
        for write in writes {
            let buffer = self
                .buffers
                .get_mut(&write.buffer)
                .ok_or_else(|| format!("buffer {} was released during its launch", write.buffer))?;
            let bytes = Arc::make_mut(buffer);
            let end = write.start + write.bytes.len();
            bytes
                .get_mut(write.start..end)
                .ok_or_else(|| "write left its buffer".to_owned())?
                .copy_from_slice(&write.bytes);
        }
        Ok(())
    }

    fn record_fault(&mut self, launch: LaunchId, fault: LaunchFault) {
        let text = format!("{launch}: {}", fault.message);
        let mut error = match self.fault.take() {
            None => HostError::device_kernel_fault(text, vec![launch]),
            Some(previous) => {
                let mut ids = previous.launch_ids;
                ids.push(launch);
                let mut error =
                    HostError::device_kernel_fault(format!("{}; {text}", previous.message), ids);
                error.args = previous.args;
                error
            }
        };
        // The message above renders the fault; the chunk that raised it and
        // the facts its wrapper recorded (entry, lane, reason, …) are what
        // tooling identifies, the same structured-facts rule the faber
        // device fault path follows.
        if let Some(chunk) = fault.chunk {
            error = error.with_arg("chunk", chunk.to_string());
        }
        for (name, value) in fault.facts {
            error = error.with_arg(name, value);
        }
        self.fault = Some(error);
    }

    /// Execute the queue and deliver any parked fault (the sync point).
    fn sync_point(&mut self) -> HostResult<()> {
        self.execute_queue();
        self.fault.take().map_or(Ok(()), Err)
    }
}

impl DeviceRuntime for CpuRuntime {
    fn record_cpu_logical_call(&mut self) {
        self.cpu_work.logical_calls = self.cpu_work.logical_calls.saturating_add(1);
    }

    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(self.host.snapshot())
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.open_partitions(std::slice::from_ref(partition))
    }

    /// Bind one logical device over `partitions` (rule 18): every partition
    /// is a cpu partition on the discovered host package with a distinct id.
    /// One shared pool uses the global worker budget; the one buffer store
    /// draws the summed budget (rule 16.3: shared memory, no transfers).
    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if !self.partitions.is_empty() {
            return Err(HostError::internal(
                "the runtime's logical device is already bound (rule 18)",
            ));
        }
        if partitions.is_empty() {
            return Err(HostError::invalid_args("zero partitions requested"));
        }
        let mut ids = std::collections::BTreeSet::new();
        let mut budget_bytes: u64 = 0;
        for partition in partitions {
            if partition.class() != DeviceClass::Cpu {
                return Err(HostError::invalid_args(format!(
                    "partition is a {} partition, not cpu",
                    partition.class()
                )));
            }
            let identity = partition
                .bound_device()
                .ok_or_else(|| HostError::invalid_args("partition binds no physical device"))?;
            if *identity != self.host.identity {
                return Err(HostError::invalid_args(format!(
                    "partition binds {identity}, which this runtime did not discover (rule 16: explicit identity)"
                )));
            }
            if !ids.insert(partition.partition_id()) {
                return Err(HostError::invalid_args(format!(
                    "partition {} is named twice",
                    partition.partition_id()
                )));
            }
            budget_bytes = budget_bytes
                .checked_add(partition.budget().bytes())
                .ok_or_else(|| HostError::invalid_args("the partition budgets overflow"))?;
        }
        self.pool = Some(WorkerPool::new(self.worker_budget, self.priority));
        self.budget_bytes = budget_bytes;
        self.partitions = partitions.to_vec();
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.open_partition_ref()?;
        let key = source.cache_key();
        if let Some(id) = self.module_cache.get(&key) {
            return Ok(ModuleId::new(*id));
        }
        let mut kernels = BTreeMap::new();
        let mut lane_granular = BTreeSet::new();
        let mut direct_write_slots = BTreeMap::new();
        for entry in source.entries() {
            let kernel = self.engine.resolve(source, entry).ok_or_else(|| {
                HostError::invalid_args(format!("the engine has no kernel for entry `{entry}`"))
            })?;
            if self.engine.lane_granular(source, entry) {
                lane_granular.insert(entry.clone());
            }
            let slots = self.engine.direct_write_slots(source, entry);
            if !slots.is_empty() {
                direct_write_slots.insert(entry.clone(), slots);
            }
            kernels.insert(entry.clone(), kernel);
        }
        let id = self.next_id();
        self.modules.insert(
            id,
            Arc::new(ResolvedModule {
                kernels,
                lane_granular,
                direct_write_slots,
            }),
        );
        self.module_cache.insert(key, id);
        Ok(ModuleId::new(id))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.open_partition_ref()?;
        let out_of_memory = || HostError::device_out_of_memory(len_bytes, self.budget_bytes);
        // A parked buffer of this exact length backs no live handle and holds
        // its memory already, so handing it out moves no backing allocation —
        // the steady kernel loop lives on this path. It is parked as it was
        // released, so zero it here: a reuse must read like a fresh one.
        if let Some(mut bytes) = self.buffer_pool.take(len_bytes) {
            Arc::make_mut(&mut bytes).fill(0);
            let id = self.next_id();
            let handle = self.handle(DeviceHandleKind::Buffer { len_bytes }, id)?;
            self.allocated_bytes += len_bytes;
            self.peak_allocated_bytes = self.peak_allocated_bytes.max(self.allocated_bytes);
            self.buffers.insert(id, bytes);
            return Ok(handle);
        }
        // New memory is needed: give parked buffers back (largest first, as
        // real frees) until the demand fits the budget.
        let live_plus_need = self.allocated_bytes.saturating_add(len_bytes);
        self.buffer_pool
            .evict_for(live_plus_need, self.budget_bytes, &mut |_len, bytes| {
                drop(bytes);
                self.release_calls += 1;
                Ok(())
            })?;
        let total = self
            .allocated_bytes
            .checked_add(len_bytes)
            .filter(|total| *total <= self.budget_bytes)
            .ok_or_else(out_of_memory)?;
        let len = usize::try_from(len_bytes).map_err(|_| out_of_memory())?;
        let mut bytes: Vec<u8> = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| out_of_memory())?;
        bytes.resize(len, 0);
        self.alloc_calls += 1;
        let id = self.next_id();
        let handle = self.handle(DeviceHandleKind::Buffer { len_bytes }, id)?;
        self.allocated_bytes = total;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(total);
        self.buffers.insert(id, Arc::new(bytes));
        Ok(handle)
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        // Both fresh allocations and pooled buffers are already zeroed by alloc.
        self.alloc(len_bytes)
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_not_yet(
            "wrap_mapped is unsupported until the core-norma fs leaf lands (decision 1)",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        // A queued launch naming this buffer was encoded before this write:
        // it runs first. One that does not name it cannot observe the write,
        // so it stays queued.
        if self.queue_references(buffer.id) {
            self.execute_queue();
        }
        let len =
            u64::try_from(bytes.len()).map_err(|_| HostError::invalid_args("write too large"))?;
        let range = Self::checked_range(
            "write",
            offset_bytes,
            len,
            self.live_buffer(buffer.id)?.len(),
        )?;
        let target = self
            .buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::internal("live buffer vanished"))?;
        Arc::make_mut(target)[range].copy_from_slice(bytes);
        Ok(())
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        // Queued launches were encoded before this clear: they run first.
        self.execute_queue();
        let range = Self::checked_range(
            "clear",
            offset_bytes,
            len_bytes,
            self.live_buffer(buffer.id)?.len(),
        )?;
        let target = self
            .buffers
            .get_mut(&buffer.id)
            .ok_or_else(|| HostError::internal("live buffer vanished"))?;
        Arc::make_mut(target)[range].fill(0);
        Ok(())
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        // The readback is the sync point: the queue runs, faults arrive.
        self.sync_point()?;
        let target = self.live_buffer(buffer.id)?;
        let range = Self::checked_range("read", offset_bytes, len_bytes, target.len())?;
        Ok(target[range].to_vec())
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        Self::checked_workgroups(geometry).ok_or_else(|| {
            HostError::invalid_args("launch geometry exceeds the supported range")
        })?;
        let kernels = self.modules.get(&module.get()).cloned().ok_or_else(|| {
            HostError::device_invalid_handle(format!("module {module} is unknown or released"))
        })?;
        if !kernels.kernels.contains_key(entry) {
            return Err(HostError::invalid_args(format!(
                "entry `{entry}` is not declared by module {module}"
            )));
        }
        let mut pending = Vec::with_capacity(args.len());
        for arg in args {
            pending.push(match arg {
                Arg::Bytes(bytes) => PendingArg::Bytes(bytes.to_vec()),
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let buffer = self.live_buffer(*id)?;
                    Self::checked_range("binding", *offset_bytes, *span_bytes, buffer.len())?;
                    PendingArg::Buffer {
                        id: *id,
                        offset: *offset_bytes,
                        span: *span_bytes,
                    }
                }
            });
        }
        let id = LaunchId::new(self.next_launch);
        let snapshot_id = NEXT_LAUNCH_SNAPSHOT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| HostError::internal("launch snapshot id space exhausted"))?;
        self.next_launch += 1;
        // Encode only: the queue runs at the next sync point.
        self.queue.push(PendingLaunch {
            id,
            snapshot_id,
            kernels,
            entry: entry.to_owned(),
            args: pending,
            geometry,
            window: None,
            queued_at: Instant::now(),
        });
        self.cpu_work.stage_launches = self.cpu_work.stage_launches.saturating_add(1);
        Ok(id)
    }

    fn launch_windowed(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        window: &LaunchWindow,
    ) -> HostResult<LaunchId> {
        if window.lane_start > window.lane_end
            || window.lane_end > u64::from(u32::MAX) + 1
            || geometry.grid[1..] != [1, 1]
            || geometry.block[1..] != [1, 1]
            || u64::from(geometry.grid[0]).saturating_mul(u64::from(geometry.block[0]))
                < window.lane_end - window.lane_start
        {
            return Err(HostError::invalid_args("invalid private launch lane range"));
        }
        let mut bindings = std::collections::BTreeSet::new();
        for descriptor in &window.buffers {
            let Some(Arg::Buffer { span_bytes, .. }) = args.get(descriptor.binding as usize) else {
                return Err(HostError::invalid_args(
                    "private window is not a buffer binding",
                ));
            };
            if !bindings.insert(descriptor.binding)
                || descriptor
                    .origin_bytes
                    .checked_add(*span_bytes)
                    .is_none_or(|end| end > descriptor.logical_bytes)
            {
                return Err(HostError::invalid_args(
                    "private buffer window exceeds logical extent",
                ));
            }
        }
        let id = self.launch(module, entry, args, geometry)?;
        let pending = self
            .queue
            .last_mut()
            .ok_or_else(|| HostError::internal("encoded launch is absent"))?;
        pending.window = Some(Arc::new(window.clone()));
        Ok(id)
    }

    fn sync(&mut self) -> HostResult<()> {
        self.sync_point()
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        let event = StreamEvent(
            self.next_stream_event
                .checked_add(1)
                .ok_or_else(|| HostError::internal("stream event id space exhausted"))?,
        );
        self.next_stream_event = event.0;
        self.stream_events.insert(event.0);
        Ok(event)
    }

    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        if !self.stream_events.contains(&event.0) {
            return Err(HostError::device_invalid_handle(format!(
                "stream event {} is unknown or released",
                event.0
            )));
        }
        // The stream is FIFO: everything recorded before this wait is queued
        // or already retired, so draining the queue retires it all before
        // anything enqueued later starts.
        self.execute_queue();
        Ok(())
    }

    fn release_event(&mut self, event: StreamEvent) {
        self.stream_events.remove(&event.0);
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        match handle.kind {
            DeviceHandleKind::Module => {
                // Queued launches may still name the module: they run first.
                self.execute_queue();
                if self.modules.remove(&handle.id).is_some() {
                    self.module_cache.retain(|_, id| *id != handle.id);
                    Ok(())
                } else {
                    Err(HostError::device_invalid_handle(format!(
                        "module handle {} is unknown or released",
                        handle.id
                    )))
                }
            }
            DeviceHandleKind::Buffer { .. } => {
                // A queued launch naming this buffer runs first; nothing else
                // can observe it leaving the store.
                if self.queue_references(handle.id) {
                    self.execute_queue();
                }
                let buffer = self.buffers.remove(&handle.id).ok_or_else(|| {
                    HostError::device_invalid_handle(format!(
                        "buffer handle {} is unknown or released",
                        handle.id
                    ))
                })?;
                let len_bytes = u64::try_from(buffer.len()).unwrap_or(0);
                self.allocated_bytes -= len_bytes;
                // Park for reuse instead of freeing: the pool zeroes a parked
                // buffer when it is handed out again, and the budget evicts it
                // for real if its memory is later needed. Whatever the queue
                // flushed above has finished, so no snapshot shares the Arc.
                self.buffer_pool.park(len_bytes, buffer);
                Ok(())
            }
        }
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        match handle.kind {
            DeviceHandleKind::Module => self.modules.contains_key(&handle.id),
            DeviceHandleKind::Buffer { .. } => self.buffers.contains_key(&handle.id),
        }
    }

    fn blocking_wait_ns(&self) -> u64 {
        0
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats {
            command_submit_count: self.submit_count,
            blocking_wait_count: self.wait_count,
            live_modules: self.modules.len() as u64,
            live_buffers: self.buffers.len() as u64,
            last_encoder_gpu_us: Vec::new(),
            last_encoder_gpu_start_us: Vec::new(),
            entry_gpu: Vec::new(),
            timed_launch_count: 0,
            untimed_launch_count: 0,
            gpu_steps: Vec::new(),
            gpu_timer_available: None,
            gpu_sample_launch_capacity: None,
            // The CPU runtime runs on host memory, so it pushes or pulls no
            // device traffic and carries no GPU launch timer (the timed and
            // untimed counts stay zero). Its launches are real dispatches
            // over the worker pool, so the runtime-level CPU and total launch
            // counts follow the coverage log.
            cpu_launch_count: self.coverage.total_launches,
            gpu_launch_count: 0,
            launch_count: self.coverage.total_launches,
            blocking_wait_ns: 0,
            gpu_busy_ns: 0,
            allocated_bytes: self.allocated_bytes,
            peak_allocated_bytes: self.peak_allocated_bytes,
            buffer_alloc_count: self.alloc_calls,
            buffer_release_count: self.release_calls,
            buffer_pool_hits: self.buffer_pool.hits(),
            buffer_pool_buffers: self.buffer_pool.parked_buffers(),
            buffer_pool_bytes: self.buffer_pool.parked_bytes(),
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            span: None,
            // The CPU runtime's own partition evidence: what its launches
            // scheduled over the one shared buffer store's partitions and
            // what actually completed, bounded per launch. It is local
            // shared-memory execution coverage — never slab, physical-device
            // or GPU launch-mode evidence.
            cpu_partitions: Some({
                let mut coverage = self.coverage.stats(
                    self.partitions.len() as u64,
                    self.worker_budget.get() as u64,
                );
                coverage.worker_priorities = self
                    .pool
                    .as_ref()
                    .map_or_else(Vec::new, WorkerPool::priority_observations);
                coverage.work = self.cpu_work.clone();
                coverage
            }),
            cluster: None,
            peer: PeerCopyStats::default(),
        }
    }
}

/// Whether a launch may be cut below its workgroups: the entry must run lane
/// intervals, and the launch must be an ordinary one-dimensional lane grid
/// (a private window addresses lanes by its own origins).
fn lane_cut_allowed(
    kernels: &ModuleKernels,
    entry: &str,
    geometry: LaunchGeometry,
    windowed: bool,
) -> bool {
    !windowed
        && kernels.lane_granular.contains(entry)
        && geometry.grid[1..] == [1, 1]
        && geometry.block[1..] == [1, 1]
}

/// Worker callback completion is counted even when its body unwinds.
struct CompletionCounter(Arc<AtomicU64>);

impl Drop for CompletionCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct ChunkRunResult {
    outcome: KernelOutcome,
    observation: CpuChunkObservation,
}

struct ChunkBatch {
    outcomes: Vec<Result<ChunkRunResult, String>>,
    started_chunks: u64,
    completed_chunks: u64,
}

fn add_timing(total: &mut Option<u64>, sample: u64) {
    *total = Some(total.unwrap_or_default().saturating_add(sample));
}

fn add_timing_option(total: &mut Option<u64>, sample: Option<u64>) {
    if let Some(sample) = sample {
        add_timing(total, sample);
    }
}

fn elapsed_ns(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// What one chunk returns: its recorded writes, and whether it stopped at a
/// fault site its launch recovers from, so no later chunk commits.
struct ChunkOutcome {
    writes: Vec<PendingWrite>,
    stopped: bool,
}

/// One kernel fault as the runtime carries it: the message plus the named
/// facts the faulting chunk's wrapper recorded on its launch context
/// (empty when the kernel returned a plain message).
struct ChunkFault {
    message: String,
    facts: Vec<(&'static str, String)>,
}

type KernelOutcome = Result<ChunkOutcome, ChunkFault>;

#[derive(Clone)]
struct PlannedChunk {
    partition: u64,
    /// The workgroups the chunk owns, or touches when it owns a lane interval
    /// inside one.
    workgroups: std::ops::Range<u64>,
    /// The launch-grid lanes the chunk owns: whole workgroups' lanes unless
    /// the launch was cut below its workgroups.
    lanes: std::ops::Range<u64>,
}

/// How a launch splits over one logical CPU device. Workgroups first divide
/// into contiguous partition ranges, then the global chunk budget is shared
/// across those ranges. Each nonempty partition gets at least one chunk;
/// total chunks stay at `4 * workers` when that covers every active partition.
/// An empty grid keeps one empty chunk on the first partition.
///
/// A launch of a lane-granular entry whose lanes run long enough may ask for
/// more chunks than it has workgroups; the surplus cuts workgroups between
/// lanes, so every worker has a chunk. A partition cuts below its workgroups
/// only when it has more chunks than workgroups; otherwise its chunks are
/// whole workgroups.
struct LaunchPlan {
    chunks: Arc<[PlannedChunk]>,
    chunk_count: u64,
    partition_count: u64,
    /// Lanes per workgroup: converts lane intervals to the workgroups they
    /// complete.
    block: u64,
}

impl LaunchPlan {
    /// `lane_chunks` is the chunk count a lane-granular launch asks for, if
    /// it is eligible; it takes effect only when it exceeds the workgroup
    /// plan's count.
    fn new(
        total: u64,
        partitions: usize,
        worker_budget: NonZeroUsize,
        block: u64,
        lane_chunks: Option<u64>,
    ) -> Self {
        let count = u64::try_from(partitions).unwrap_or(u64::MAX).max(1);
        let active_partitions = total.min(count).max(1);
        let by_workgroup = if total == 0 {
            1
        } else {
            chunk_total(total, worker_budget.get()).max(active_partitions)
        };
        let target_chunks = lane_chunks.map_or(by_workgroup, |asked| asked.max(by_workgroup));
        let mut chunks = Vec::with_capacity(usize::try_from(target_chunks).unwrap_or(usize::MAX));
        for index in 0..count {
            let workgroups = chunk_workgroups(total, index, count);
            let len = workgroups.end - workgroups.start;
            let part_chunk_count = if total == 0 {
                u64::from(index == 0)
            } else if index < active_partitions {
                let range = chunk_workgroups(target_chunks, index, active_partitions);
                range.end - range.start
            } else {
                0
            };
            let base = workgroups.start;
            for local in 0..part_chunk_count {
                if part_chunk_count <= len {
                    let own = chunk_workgroups(len, local, part_chunk_count);
                    chunks.push(PlannedChunk {
                        partition: index,
                        workgroups: base + own.start..base + own.end,
                        lanes: (base + own.start).saturating_mul(block)
                            ..(base + own.end).saturating_mul(block),
                    });
                } else {
                    // More chunks than workgroups: cut between lanes.
                    let own = chunk_workgroups(len * block, local, part_chunk_count);
                    let lanes = base * block + own.start..base * block + own.end;
                    let first = lanes.start / block;
                    let touched = if lanes.is_empty() {
                        first
                    } else {
                        lanes.end.div_ceil(block)
                    };
                    chunks.push(PlannedChunk {
                        partition: index,
                        workgroups: first..touched,
                        lanes,
                    });
                }
            }
        }
        let chunk_count = u64::try_from(chunks.len()).unwrap_or(u64::MAX);
        debug_assert_eq!(chunk_count, target_chunks);
        Self {
            chunks: chunks.into(),
            chunk_count,
            partition_count: count,
            block,
        }
    }

    fn partition_count(&self) -> u64 {
        self.partition_count
    }

    /// The workgroup before which everything is complete once global chunk
    /// `chunk` and every chunk before it committed: the end of its lanes in
    /// whole workgroups. A chunk that ends inside a workgroup completes none
    /// of it.
    fn completed_end(&self, chunk: usize) -> u64 {
        self.chunks
            .get(chunk)
            .map_or(0, |planned| planned.lanes.end / self.block)
    }

    /// The scheduled coverage rows: one per partition that owns at least one
    /// chunk, in partition order (a partition with no workgroups — more
    /// partitions than the grid has — has no row). Completed starts empty:
    /// only chunks that actually ran and committed grow it.
    fn coverage(&self) -> Vec<CpuLaunchPartitionCoverage> {
        let mut rows: Vec<CpuLaunchPartitionCoverage> = Vec::new();
        for planned in self.chunks.iter() {
            match rows.last_mut() {
                Some(row) if row.partition == planned.partition => {
                    row.scheduled = row.scheduled.start..planned.workgroups.end;
                }
                _ => rows.push(CpuLaunchPartitionCoverage {
                    partition: planned.partition,
                    scheduled: planned.workgroups.clone(),
                    completed: planned.workgroups.start..planned.workgroups.start,
                }),
            }
        }
        rows
    }

    /// The partition that runs global chunk `chunk`.
    fn partition_of(&self, chunk: usize) -> u64 {
        self.chunks
            .get(chunk)
            .map_or(0, |planned| planned.partition)
    }

    /// The chunk index, plus its partition when the device spans several.
    fn place(&self, chunk: usize) -> String {
        if self.partition_count == 1 {
            chunk.to_string()
        } else {
            format!("{chunk} (partition {})", self.partition_of(chunk))
        }
    }

    fn chunk_label(&self, chunk: usize) -> String {
        format!("chunk {}", self.place(chunk))
    }

    fn overlap_message(&self, overlap: &Overlap) -> String {
        format!(
            "buffer {}: chunks {} and {} both write bytes {}..{} (lanes must write disjoint ranges)",
            overlap.buffer,
            self.place(overlap.first_chunk),
            self.place(overlap.second_chunk),
            overlap.start,
            overlap.end,
        )
    }
}

/// What discovery reports about the host, probed once.
struct HostFacts {
    identity: PhysicalDeviceId,
    host_name: String,
    cores: u32,
    memory_bytes: u64,
}

impl HostFacts {
    fn probe() -> Self {
        let host_name = host_name();
        Self {
            identity: PhysicalDeviceId::cpu(host_name.clone()),
            cores: std::thread::available_parallelism()
                .map_or(1, |cores| u32::try_from(cores.get()).unwrap_or(u32::MAX)),
            memory_bytes: host_memory_bytes(),
            host_name,
        }
    }

    fn snapshot(&self) -> DeviceDiscoverySnapshot {
        let probe_utc_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
            });
        DeviceDiscoverySnapshot::from_enumerated(
            probe_utc_nanos,
            [DeviceDiscoveryEntry {
                ordinal: DeviceOrdinal::new(0),
                identity: self.identity.clone(),
                device_model: Some(self.host_name.clone()),
                capabilities: DeviceCapabilities {
                    compute_capability: ComputeCapability { major: 0, minor: 0 },
                    sm_count: 0,
                    dtype_surface: DtypeSurface {
                        f32: true,
                        f64: true,
                        f16: false,
                        bf16: false,
                        i8: true,
                        i32: true,
                    },
                    // The worker capacity: the registry's default worker count.
                    max_threads_per_workgroup: self.cores,
                    workgroup_shared_memory_min_bytes: 0,
                    workgroup_shared_memory_max_bytes: 0,
                    collective_width: 1,
                    unified_memory: true,
                },
                memory: DeviceMemory {
                    tool_report_total_mib: None,
                    api_total_bytes: self.memory_bytes,
                    available_bytes: None,
                },
                health: DeviceHealth::Healthy,
                health_generation: DeviceHealthGeneration::initial(),
                probe_provenance: ProbeProvenance {
                    probe: "std::thread::available_parallelism + host name".to_owned(),
                    tool_versions: format!("radix-device-cpu {}", env!("CARGO_PKG_VERSION")),
                },
            }],
        )
    }
}

/// The host name: the environment, then `/etc/hostname`, then `hostname(1)`.
fn host_name() -> String {
    // WHY: the sources are chained lazily so a later one only runs when every
    // earlier one came back empty.
    let candidates = ["HOSTNAME", "HOST"]
        .into_iter()
        .map(|name| std::env::var(name).ok())
        .chain(std::iter::once_with(|| {
            std::fs::read_to_string("/etc/hostname").ok()
        }))
        .chain(std::iter::once_with(|| {
            let output = std::process::Command::new("hostname").output().ok()?;
            String::from_utf8(output.stdout).ok()
        }));
    first_non_empty_trimmed(candidates).unwrap_or_else(|| "unknown-host".to_owned())
}

/// The first candidate that is non-empty after trimming, trimmed.
///
/// WHY: a set-but-empty or whitespace-only source must fall through to the
/// next one; counting it as present would hide every later fallback.
pub(crate) fn first_non_empty_trimmed(
    candidates: impl IntoIterator<Item = Option<String>>,
) -> Option<String> {
    candidates
        .into_iter()
        .flatten()
        .map(|candidate| candidate.trim().to_owned())
        .find(|candidate| !candidate.is_empty())
}

/// Total host memory in bytes, best effort; `0` when it cannot be read.
fn host_memory_bytes() -> u64 {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let kib = meminfo
            .lines()
            .find_map(|line| line.strip_prefix("MemTotal:"))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok());
        return kib.map_or(0, |kib| kib.saturating_mul(1024));
    }
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "window_test.rs"]
mod window_tests;

#[cfg(test)]
#[path = "lane_split_test.rs"]
mod lane_split_tests;
