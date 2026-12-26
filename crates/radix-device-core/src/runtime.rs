//! The device runtime facade trait (gpu-reset C1-b, the C1 review surface).
//!
//! One implementation per device class (`radix-device-metal` in this
//! port; the CPU runtime lands with its own crate — the trait is shaped so
//! it can implement it). The trait is the rip-out surface rule
//! 3 warns about, so it is anchored to the review's C1 surface:
//!
//! - `compile` — a runtime-shaped module image, cached by source hash +
//!   entry-signature ([`ModuleSource::cache_key`]);
//! - `alloc` — budget-enforcing with a **recoverable** out-of-memory error
//!   (rule 13.3);
//! - `wrap_mapped` — an explicit zero-copy import over [`MappedRegion`]
//!   (opaque until core-norma's fs leaf lands);
//! - `write` / `read` — a read is the **sync point** and is range-limited;
//! - `launch` — per-launch ids attribute faults to the launching call
//!   (rules 9, 12); encoding never commits — the pending command buffer
//!   commits once at a `sync` or readback (rule 9's invisible laziness);
//! - `sync` / `release` / `stats`.
//!
//! `discover` and `open_partition` carry the rule-16 fixes: discovery
//! returns a coordinator snapshot and binds nothing, and a partition is
//! opened against an **explicit** identity — never an implicit
//! first-device pick.

use crate::backend::DeviceClass;
use crate::device_handle::DeviceHandle;
use crate::discovery::{DeviceDiscoverySnapshot, Sha256};
use crate::error::{HostError, HostResult};
use crate::partition::VirtualDevice;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Location of one 8-aligned inline value in a launch argument.
///
/// `offset_bytes` is relative to the selected [`Arg::Bytes`] and must be
/// 8-byte aligned. The word must lie entirely within that argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InlineWord {
    pub argument: usize,
    pub offset_bytes: usize,
}

/// Opaque id of one compiled module within a runtime.
///
/// Ids are session-local and live in the owning session's handle registry;
/// [`DeviceRuntime::release`] frees the module through its
/// [`DeviceHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModuleId(u64);

impl ModuleId {
    /// Build a module id from its raw session-local value.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// The raw session-local id value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for ModuleId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "module:{}", self.0)
    }
}

/// Opaque id of one launch within a runtime.
///
/// Per-launch (per pending command buffer) so faults and lane errors are
/// attributed to the launching call (rules 9, 12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LaunchId(u64);

impl LaunchId {
    /// Build a launch id from its raw session-local value.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// The raw session-local id value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for LaunchId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "launch:{}", self.0)
    }
}

/// Process-unique identity of one pending asynchronous readback.
///
/// A token is minted from a process-wide counter, so it names at most one
/// pending read across every runtime in the process. There is no public
/// constructor: a caller holds one only by receiving the readback that
/// carries it, and a runtime can refuse a token it never minted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadbackToken(u64);

/// Next readback token, shared by every runtime in the process.
static NEXT_READBACK: AtomicU64 = AtomicU64::new(1);

/// Mint the next process-unique readback token.
fn mint_readback_token() -> HostResult<ReadbackToken> {
    let raw = NEXT_READBACK.fetch_add(1, Ordering::Relaxed);
    if raw == u64::MAX {
        return Err(HostError::internal("readback token space exhausted"));
    }
    Ok(ReadbackToken(raw))
}

/// An owned readback that is either already available or queued for completion.
///
/// Runtimes without asynchronous read support return a ready value from
/// [`DeviceRuntime::read_async`]. Async runtimes keep the completion token
/// opaque to callers and return the bytes from
/// [`DeviceRuntime::complete_readback`]. A session that receives the readback
/// stamps it with a session-local trace id, so a completed fallback (which
/// carries no runtime token) still correlates its submission with its
/// completion.
#[derive(Debug)]
pub struct AsyncReadback {
    token: Option<ReadbackToken>,
    session_trace: Option<u64>,
    bytes: Option<Vec<u8>>,
}

impl AsyncReadback {
    /// Construct an already-completed readback for a synchronous fallback.
    #[must_use]
    pub fn completed(bytes: Vec<u8>) -> Self {
        Self {
            token: None,
            session_trace: None,
            bytes: Some(bytes),
        }
    }

    /// Construct a pending readback with a newly minted process-unique
    /// completion token.
    ///
    /// # Errors
    ///
    /// Returns an internal error if the process-wide token space is exhausted.
    pub fn pending() -> HostResult<Self> {
        Ok(Self {
            token: Some(mint_readback_token()?),
            session_trace: None,
            bytes: None,
        })
    }

    /// Pending process-unique completion token, if this readback is queued.
    #[must_use]
    pub const fn token(&self) -> Option<ReadbackToken> {
        self.token
    }

    /// Stamp the session-local trace id that names this readback's submission.
    ///
    /// Sessions assign it; runtimes ignore it. It is not a completion token:
    /// a fallback readback carries an id and no token.
    pub const fn set_session_trace(&mut self, trace: u64) {
        self.session_trace = Some(trace);
    }

    /// Session-local trace id stamped at submission, if the readback came
    /// through a session.
    #[must_use]
    pub const fn session_trace(&self) -> Option<u64> {
        self.session_trace
    }

    /// Consume an already-completed readback, if available.
    #[must_use]
    pub fn into_completed(self) -> Option<Vec<u8>> {
        self.bytes
    }
}

/// A runtime-shaped module image: source bytes plus declared entry names.
///
/// **Never a compiler type** — this is the image a device runtime consumes
/// (MSL or PTX source in this port). Entry names are the launch surface:
/// [`DeviceRuntime::launch`] resolves an entry inside the module and fails
/// closed on an unknown name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModuleSource {
    source: Vec<u8>,
    entries: Vec<String>,
}

impl ModuleSource {
    /// Build a module image from source bytes and declared entry names.
    #[must_use]
    pub fn new(source: impl Into<Vec<u8>>, entries: Vec<String>) -> Self {
        Self {
            source: source.into(),
            entries,
        }
    }

    /// The module source bytes (MSL/PTX text in this port).
    #[must_use]
    pub fn source(&self) -> &[u8] {
        &self.source
    }

    /// The declared entry (kernel) names.
    #[must_use]
    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    /// The compile cache key: source hash + entry signature.
    ///
    /// SHA-256 over the canonical encoding of the source bytes and the
    /// declared entries, so identical images share a compiled module and any
    /// change to source or signature misses the cache.
    #[must_use]
    pub fn cache_key(&self) -> ModuleCacheKey {
        let mut bytes = Vec::new();
        crate::device_identity::push_u64(&mut bytes, self.source.len() as u64);
        bytes.extend_from_slice(&self.source);
        crate::device_identity::push_u64(&mut bytes, self.entries.len() as u64);
        for entry in &self.entries {
            crate::device_identity::push_u64(&mut bytes, entry.len() as u64);
            bytes.extend_from_slice(entry.as_bytes());
        }
        ModuleCacheKey(Sha256::digest(&bytes))
    }
}

/// Content-addressed compile cache key (source hash + entry signature).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModuleCacheKey([u8; 32]);

impl ModuleCacheKey {
    /// Build a key from a raw digest.
    #[must_use]
    pub const fn from_digest(digest: [u8; 32]) -> Self {
        Self(digest)
    }

    /// Raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hex digest.
    #[must_use]
    pub fn hex(&self) -> String {
        self.0.iter().fold(String::new(), |mut out, b| {
            write!(out, "{b:02x}").ok();
            out
        })
    }
}

impl std::fmt::Display for ModuleCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.hex())
    }
}

impl std::fmt::Debug for ModuleCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ModuleCacheKey({})", self.hex())
    }
}

/// The alignment, in bytes, of every buffer binding: `base + offset_bytes` is a
/// multiple of this for every [`Arg::Buffer`] a launch carries.
///
/// A kernel may assume it. It is what lets an emitted body load 16 bytes at a
/// time (`ld.global.v4`), and a misaligned access on CUDA is an asynchronous
/// fault that loses the context, so [`DeviceSession::launch`][crate::session::DeviceSession::launch]
/// refuses a violating binding with a typed error before encoding anything.
/// Allocation bases meet it by contract ([`DeviceRuntime::alloc`]); the check is
/// on the offset. A producer whose view starts off this alignment binds the
/// aligned base and passes the residual element delta as an [`Arg::Bytes`]
/// uniform, never as an offset.
pub const BUFFER_BINDING_ALIGNMENT_BYTES: u64 = 16;

/// One launch argument.
///
/// `Buffer` binds a live device buffer at a byte offset with a bounded view
/// span (the composed range is validated; the offset adds to any mmap page
/// remainder, never replaces it). The offset is a multiple of
/// [`BUFFER_BINDING_ALIGNMENT_BYTES`]. `Bytes` carries runtime extents inline —
/// bound through `setBytes` on Metal — so a launch never needs a
/// pre-allocated extent buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Arg<'a> {
    /// Bind a live buffer: id, byte offset into the allocation, view span.
    Buffer {
        /// Session-local buffer id.
        id: u64,
        /// Byte offset into the allocation; a multiple of
        /// [`BUFFER_BINDING_ALIGNMENT_BYTES`].
        offset_bytes: u64,
        /// View span in bytes for this binding.
        span_bytes: u64,
    },
    /// Inline bytes bound through `setBytes` (runtime extents).
    Bytes(&'a [u8]),
}

/// One binding written at a fixed byte range for each lane or workgroup.
///
/// `base_bytes` is relative to the start of the bound `Arg::Buffer` view;
/// unit `u` writes `bytes_per_unit` bytes laid out as `extent` says. The
/// spanning runtime gathers each partition's owned units after validating
/// the entire range against the binding before launching any child.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitWrite {
    /// Position of the buffer binding in the launch arguments.
    pub argument: usize,
    /// Byte offset from the bound view's start to unit zero.
    pub base_bytes: u64,
    /// Bytes written for each lane or workgroup.
    pub bytes_per_unit: u64,
    /// Where the units lie and where they end.
    pub extent: UnitExtent,
}

/// How a [`UnitWrite`]'s units lie within its binding. Every bound is
/// relative to `base_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum UnitExtent {
    /// Unit `u` writes `[u * bytes_per_unit, (u + 1) * bytes_per_unit)`, and
    /// the units cover `units * bytes_per_unit` bytes.
    Whole,
    /// The units are laid out forward but end at `total` bytes: unit `u`
    /// writes `[u * bytes_per_unit, (u + 1) * bytes_per_unit)`, each bound
    /// clipped at `total`, so a last unit that is only partly full (rows
    /// that do not fill their last workgroup) owns only its share. The units
    /// must cover all `total` bytes.
    Clipped(u64),
    /// The units count down from the end of the first `span` bytes: unit `u`
    /// writes `[span - (u + 1) * bytes_per_unit, span - u * bytes_per_unit)`,
    /// each bound clipped at zero (a reverse scan's chunks).
    Mirrored(u64),
    /// Row-clipped tiled units, ordered by tile row then column.
    Tiled {
        rows: u64,
        columns: u64,
        stride_bytes: u64,
        total: u64,
    },
}

/// One byte range a first-partition launch writes and broadcasts.
///
/// `offset_bytes` is relative to the start of the bound `Arg::Buffer` view.
/// It lets a fallback kernel update one row while preserving the rest of a
/// larger binding on every partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingWriteRange {
    /// Position of the buffer binding in the launch arguments.
    pub argument: usize,
    /// Byte offset from the bound view's start.
    pub offset_bytes: u64,
    /// Number of bytes the launch writes.
    pub len_bytes: u64,
}

/// 3D launch geometry: grid (threadgroups / CUDA blocks) and block (threads
/// per workgroup / CUDA threads per block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchGeometry {
    /// Grid (number of workgroups) per axis.
    pub grid: [u32; 3],
    /// Block (threads per workgroup) per axis.
    pub block: [u32; 3],
}

impl LaunchGeometry {
    /// Build a geometry from grid and block shapes.
    #[must_use]
    pub const fn new(grid: [u32; 3], block: [u32; 3]) -> Self {
        Self { grid, block }
    }
}

/// One physical launch in a batch sharing a module entry and arguments.
///
/// A logical split launch can comprise several physical launches over disjoint
/// ranges. Each share supplies its replacement eight-byte range argument and
/// grid; the batch retains the common block geometry and every other argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShareLaunch {
    /// Two little-endian `u32` words describing this share's `[first, end)` range.
    pub range: [u8; 8],
    /// Grid (number of workgroups) for this physical share.
    pub grid: [u32; 3],
}

/// The stride of one KIR fault record, including binding-alignment padding.
/// The code is a `u32` at byte 0, lane word a `u64` at byte 8, and detail a
/// `u64` at byte 16.
pub const FAULT_RECORD_BYTES: u64 = 32;

/// Decode the winning lane plus one (zero means no fault). The high bit is
/// reserved for the writer's lock and is not part of the lane identity.
pub fn fault_lane_word(record: &[u8]) -> Option<u64> {
    let bytes = record.get(8..16)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes) & (i64::MAX as u64))
}

/// A private allocation containing a window of a logical buffer. Coordinates
/// remain global; byte zero of the allocation represents `origin_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferWindow {
    /// Position of the buffer in the physical launch argument list.
    pub binding: u32,
    /// Byte extent of the complete logical tensor.
    pub logical_bytes: u64,
    /// Global byte position of this allocation's first element.
    pub origin_bytes: u64,
}

/// Physical work for one owned range without constructing a full replica.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchWindow {
    pub buffers: Vec<BufferWindow>,
    pub lane_start: u64,
    pub lane_end: u64,
}

/// Compiler-projected access for a contiguous rank-one resource. Offsets
/// describe a conservative footprint; they never replace index guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionBinding {
    pub argument: usize,
    /// Reflected inline value for this allocation's two `u64` origin/stride words.
    /// CPU workers receive an explicit window descriptor instead.
    pub origin_argument: Option<InlineWord>,
    pub element_bytes: u64,
    pub elements: u64,
    pub read_offsets: Option<(i64, i64)>,
    pub written: bool,
}

/// The physical operation justified by the product's typed kernel facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionOperation {
    Lanes {
        lanes: u64,
        bindings: Vec<PartitionBinding>,
        fault_binding: Option<usize>,
    },
    /// Exact `i32` sum; the number of elements is at most `u32::MAX`, making
    /// signed `i64` partials exact. The destination store is applied once.
    SumI32 {
        source: usize,
        destination: usize,
        elements: u64,
    },
    /// A staged collective already completed by its first physical stage.
    CompletedStage { producer_entry: String },
}

/// Opaque read-only mapped-region contract (review bucket (b)).
///
/// Nothing in radix constructs a region in this port — core-norma's fs leaf
/// (`fs.map_read` / `region.slice`) is the named successor and will own the
/// constructor ([`DeviceRuntime::wrap_mapped`] decides the interface now,
/// per rule 8's rip-out prevention). Implementations that cannot wrap yet
/// return the typed [`HostError::device_unsupported`] error.
#[derive(Debug, Clone, Copy)]
pub struct MappedRegion {
    _private: (),
}

/// GPU work attributed to one device entry across committed steps.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryGpuStats {
    /// Entry name used to attribute launches.
    pub entry: String,
    /// Number of launches attributed to this entry.
    pub launches: u64,
    /// Number of launches of this entry with a measured GPU duration.
    pub timed_launches: u64,
    /// Cumulative GPU execution time for this entry, in nanoseconds.
    pub gpu_ns: u64,
    /// Cumulative GPU execution time for this entry, in µs.
    pub gpu_us: u64,
}

/// Device timing for one retired CUDA launch batch. Busy time is the sum of
/// timed launch durations; idle is present only when every launch and the
/// event-time boundaries were measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuStepStats {
    /// Launches in the retired batch.
    pub launches: u64,
    /// Launches whose start/end event pair produced a duration.
    pub timed_launches: u64,
    /// Sum of measured GPU launch durations, in nanoseconds.
    pub gpu_busy_ns: u64,
    /// First launch start through final launch completion, including GPU-idle
    /// gaps, when both boundary events were available.
    pub wall_ns: Option<u64>,
    /// `wall_ns - gpu_busy_ns`, only when every launch duration was measured.
    pub idle_ns: Option<u64>,
}

/// How a CPU logical device's partitions own memory. The CPU runtime has
/// exactly one model: a single buffer store shared by every partition
/// (rule 16.3 — no transfers, no per-partition shares, no slabs), so the
/// stats never fabricate partitioned buffer ownership.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CpuMemoryModel {
    /// One buffer store (and one summed budget) shared by every partition.
    #[default]
    SharedStore,
}

impl CpuMemoryModel {
    /// The model's stable spelling in the stats artifact.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharedStore => "shared-store",
        }
    }
}

/// One partition's share of one launch's workgroups: the contiguous range
/// the launch plan scheduled for it, and the contiguous prefix of that range
/// whose chunks ran to completion and had their writes committed. A range
/// the plan scheduled but the launch did not finish (a chunk fault, a
/// recoverable stop, a refused write set) stays outside `completed`, so
/// planned coverage alone can never certify execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuLaunchPartitionCoverage {
    /// The partition's index in partition order.
    pub partition: u64,
    /// The workgroup range the plan scheduled for this partition.
    pub scheduled: std::ops::Range<u64>,
    /// The prefix of `scheduled` that completed and committed.
    pub completed: std::ops::Range<u64>,
}

/// One CPU launch's partition coverage: what the plan split over the
/// logical device's partitions, and how much of that split actually
/// completed. Local execution evidence for the CPU device only; it says
/// nothing about physical multi-device execution or buffer slabs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuLaunchCoverage {
    /// The launch id.
    pub launch: u64,
    /// The entry the launch ran.
    pub entry: String,
    /// The launch's total workgroups (the grid product).
    pub workgroups: u64,
    /// Every partition the plan gave work to, in partition order. A
    /// partition with no workgroups (more partitions than workgroups) has
    /// no row.
    pub partitions: Vec<CpuLaunchPartitionCoverage>,
    /// Every scheduled workgroup completed and committed.
    pub complete: bool,
    /// A chunk faulted, stopped at a recoverable site, or the launch was
    /// refused before its writes landed.
    pub faulted: bool,
}

/// Per-entry CPU coverage totals over a whole run (never bounded: one row
/// per distinct entry name).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuEntryCoverage {
    /// The entry name.
    pub entry: String,
    /// Launches of this entry, logged or not.
    pub launches: u64,
    /// Launches of this entry retained in the bounded per-launch log.
    pub logged_launches: u64,
    /// Scheduled workgroups across every launch of this entry.
    pub scheduled_workgroups: u64,
    /// Completed workgroups across every launch of this entry; equal to
    /// `scheduled_workgroups` only when every launch completed.
    pub completed_workgroups: u64,
    /// Launches of this entry that completed.
    pub complete_launches: u64,
    /// Launches of this entry that faulted.
    pub faulted_launches: u64,
    /// Sum of observed worker evaluation windows for this entry.
    pub evaluation_ns: Option<u64>,
}

/// The CPU runtime's partition coverage report: how its launches split
/// workgroups over the one shared buffer store's partitions, how much of
/// each split actually completed, and the worker pool that ran it.
/// `None` on every other runtime.
///
/// This is local shared-memory execution coverage. It is not particle-state
/// slab readiness, not per-partition buffer ownership (the store is shared)
/// and not physical multi-device or GPU launch-mode evidence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuPartitionStats {
    /// Partitions of the logical CPU device (0 before one opened).
    pub partitions: u64,
    /// Total workers of the one shared worker pool.
    pub workers: u64,
    /// Priority classes observed on the actual pool threads after applying policy.
    pub worker_priorities: Vec<String>,
    /// How the partitions own memory (one shared store).
    pub memory_model: CpuMemoryModel,
    /// The per-launch log's bound: launches beyond it are counted in
    /// `unlogged_launches` and the per-entry totals only.
    pub launch_log_bound: u64,
    /// Launches retained in the bounded per-launch log.
    pub logged_launches: u64,
    /// Launches dropped by the bound (their coverage is in the per-entry
    /// totals only, so they cannot be certified per-launch).
    pub unlogged_launches: u64,
    /// Per-entry coverage totals, by entry name.
    pub entries: Vec<CpuEntryCoverage>,
    /// The bounded per-launch coverage log, in launch order.
    pub launches: Vec<CpuLaunchCoverage>,
    /// CPU-specific logical/stage/chunk counts and host timing phases.
    pub work: CpuWorkStats,
}

/// Runtime facts collected from admitted private worker endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterStats {
    /// Logical operations whose effects completed, independent of physical stages.
    pub completed_logical_calls: u64,
    pub workers: Vec<ClusterWorkerStats>,
    pub worker_image_sha256: [u8; 32],
    /// Logical field payload delivered once per source-to-destination range.
    pub field_bytes: u64,
    /// The subset of field payload crossing process worker endpoints.
    pub network_field_bytes: u64,
    pub configured_workers: u64,
    pub global_partitions: u64,
    pub global_threads: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterWorkerStats {
    pub command_submit_count: u64,
    pub blocking_wait_count: u64,
    pub blocking_wait_ns: u64,
    /// Generic partial reductions acknowledged by this worker.
    pub completed_reductions: u64,
    pub worker_id: u64,
    pub incarnation: [u8; 16],
    pub process_id: u32,
    pub threads: u64,
    pub configured_threads: u64,
    pub partitions: Vec<ClusterPartitionStats>,
    pub entries: Vec<ClusterEntryStats>,
    pub launches: Vec<ClusterLaunchStats>,
    pub completed_launches: u64,
    pub unlogged_launches: u64,
    pub allocated_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub allocation_calls: u64,
    pub module_uploads: u64,
    pub artifact_bytes: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub peer_sent_bytes: u64,
    pub peer_received_bytes: u64,
    pub local_transfer_bytes: u64,
    pub reduction_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterPartitionStats {
    pub id: u32,
    pub threads: u64,
    pub worker_priorities: Vec<String>,
    pub configured_threads: u64,
    pub allocated_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub allocation_calls: u64,
    pub release_calls: u64,
    pub completed_launches: u64,
    pub gpu_busy_ns: u64,
}

/// A range is recorded only after the owning runtime completed and synchronized it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterLaunchStats {
    pub partition: u32,
    pub entry: String,
    pub logical_call: u64,
    pub start: u64,
    pub len: u64,
    pub completion: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterEntryStats {
    pub partition: u32,
    pub entry: String,
    pub completed_launches: u64,
    pub completed_lanes: u64,
}

/// Worker-local CPU-engine measurements returned with one chunk. The runtime
/// aggregates these after workers finish rather than updating shared counters in hot loops.
/// Phase `None` means no sample; `Some(0)` is a measured zero-duration interval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuChunkObservation {
    pub evaluator_invocations: u64,
    pub idle: bool,
    pub binding_decode_ns: Option<u64>,
    pub workspace_setup_ns: Option<u64>,
    pub evaluation_ns: Option<u64>,
    pub write_encode_ns: Option<u64>,
    /// Lanes this chunk ran through a compiled (native) executor; the rest of
    /// `evaluator_invocations` ran through the interpreted engine.
    pub native_evaluations: u64,
}

/// CPU runtime work and host-wall phase timings. Timing fields are sums of elapsed
/// intervals, not thread CPU time: worker evaluation intervals can overlap each
/// other and the enclosing `pool_wall_ns`. `workspace_setup_ns` includes workspace
/// preparation, which can contain binding decode on a cache miss; these values are
/// overlapping observations and must not be subtracted to infer another phase. `None` means
/// no interval was sampled; `Some(0)` is a measured zero-duration sample.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CpuWorkStats {
    /// Calls entering the CPU-backed logical dispatcher; distinct from device stages.
    pub logical_calls: u64,
    /// Successfully encoded CPU runtime stages, including generated no-op stages.
    pub stage_launches: u64,
    /// Chunks in launch plans, including speculative chunks later discarded.
    pub planned_chunks: u64,
    /// Chunks that began executing on a pool worker.
    pub started_chunks: u64,
    /// Chunks whose worker callbacks returned or unwound, including faults.
    pub completed_chunks: u64,
    /// Chunks that returned their worker-local observation record.
    pub observed_chunks: u64,
    /// Pool chunk results that did not return a worker observation (for example, panics or loss).
    pub unobserved_chunks: u64,
    /// CPU-engine MIR lane/call bodies actually entered, not runtime callbacks or chunks.
    pub evaluator_invocations: u64,
    /// Lanes executed by compiled native chunk executors (`--stats` engine split).
    pub native_evaluations: u64,
    /// Chunks identified by the CPU engine as having no evaluator work.
    pub idle_chunks: u64,
    /// Nonempty FIFO queue drains submitted to the worker pool.
    pub submissions: u64,
    /// Sum of enqueue-to-execution-start wall intervals; queued stages can overlap each other and
    /// earlier pool execution windows.
    pub queue_residence_ns: Option<u64>,
    /// Wall time in pool dispatch and result collection; worker intervals overlap it.
    pub pool_wall_ns: Option<u64>,
    /// CPU runtime resolution of encoded argument descriptors; separate from engine decode.
    pub runtime_binding_decode_ns: Option<u64>,
    /// CPU-engine argument binding decode wall-time sum.
    pub binding_decode_ns: Option<u64>,
    /// Worker program, runner-index, and reusable workspace setup wall-time sum.
    pub workspace_setup_ns: Option<u64>,
    /// Prepared-runner call wall time, including setup internal to that call; concurrent chunks overlap.
    pub evaluation_ns: Option<u64>,
    /// Output and buffer write capture/encoding wall-time sum.
    pub write_encode_ns: Option<u64>,
    /// Runtime overlap validation and committed buffer writeback wall time.
    pub validation_writeback_ns: Option<u64>,
}

/// Cumulative host wall time inside backend module loading, library compilation, and
/// pipeline creation.
///
/// These are sub-windows of module compilation, not GPU execution time; the driver-load
/// window overlaps the others on backends that JIT inside their load call. Backends
/// without an observation return zeros; a module-cache hit adds no time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModuleCompileTiming {
    /// Backend source-to-library compilation wall nanoseconds.
    pub library_compile_ns: u64,
    /// Compute-pipeline creation wall nanoseconds, summed over entries.
    pub pipeline_compile_ns: u64,
    /// Host wall time inside the driver's module load (CUDA `cuModuleLoadDataEx` JIT
    /// plus entry resolution); a module-cache hit adds nothing.
    pub driver_module_load_ns: u64,
}

/// Runtime-level observability (review surface: `stats`).
///
/// `command_submit_count` counts **committed** command buffers — one per
/// sync/readback flush, never one per launch (rule 9's invisible laziness).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RuntimeStats {
    /// Command buffers actually submitted (one per committed flush).
    pub command_submit_count: u64,
    /// Blocking waits actually performed.
    pub blocking_wait_count: u64,
    /// CPU-device dispatches, cumulative (zero on GPU runtimes).
    pub cpu_launch_count: u64,
    /// GPU kernel launches, cumulative (zero on CPU runtimes).
    pub gpu_launch_count: u64,
    /// Sum of CPU dispatches and GPU kernel launches, cumulative.
    pub launch_count: u64,
    /// Host wall nanoseconds spent blocked in committing waits.
    pub blocking_wait_ns: u64,
    /// GPU nanoseconds spent executing completed device work, as the driver
    /// reports it: command-buffer time on Metal, summed per-launch event time
    /// on CUDA. 0 when the driver cannot read a device clock.
    ///
    /// This is device time only: it excludes host interpretation, argument
    /// encoding, and the gaps between command buffers.
    pub gpu_busy_ns: u64,
    /// Live compiled modules.
    pub live_modules: u64,
    /// Live device buffers.
    pub live_buffers: u64,
    /// Live device buffer bytes.
    pub allocated_bytes: u64,
    /// High-water mark of `allocated_bytes`; a release never lowers it.
    pub peak_allocated_bytes: u64,
    /// Cumulative device buffer allocation **calls that reached the driver**.
    /// Counted by the runtime adapters at the driver boundary, never from
    /// logical session receipts; an allocation served from the adapter's
    /// buffer pool is not one (it is [`Self::buffer_pool_hits`]).
    ///
    /// This is the steady-loop allocation promise's counter: a steady kernel
    /// loop (the same kernels, the same shapes) leaves it unchanged once it has
    /// warmed up. See `docs/design/allocation-and-memory-lifecycle.md`.
    pub buffer_alloc_count: u64,
    /// Cumulative device buffer release **calls that reached the driver**;
    /// parking a released buffer for reuse is not one, while evicting a
    /// parked buffer under budget pressure is.
    pub buffer_release_count: u64,
    /// Allocations served from the adapter's buffer pool: no driver call.
    pub buffer_pool_hits: u64,
    /// Buffers parked in the adapter's buffer pool now.
    pub buffer_pool_buffers: u64,
    /// Bytes parked in the adapter's buffer pool now. They hold device memory
    /// — they count against the partition budget until evicted — but back no
    /// live buffer: [`Self::allocated_bytes`] counts live buffers only.
    pub buffer_pool_bytes: u64,
    /// Cumulative bytes pushed to the device by `write`.
    pub host_to_device_bytes: u64,
    /// Cumulative bytes pulled from the device by `read`.
    pub device_to_host_bytes: u64,
    /// Per-encoder GPU times from the last committed step, in µs.
    pub last_encoder_gpu_us: Vec<u64>,
    /// Per-encoder GPU start times from the last committed step, in µs
    /// relative to the first encoder start.
    pub last_encoder_gpu_start_us: Vec<u64>,
    /// Cumulative GPU launch counts and times attributed to each entry across
    /// every committed step.
    pub entry_gpu: Vec<EntryGpuStats>,
    /// Launches with a measured GPU duration.
    pub timed_launch_count: u64,
    /// Launches without a measured GPU duration.
    pub untimed_launch_count: u64,
    /// Per-batch device busy and idle accounting for runtimes that expose GPU
    /// launch timing. CUDA has one row for every retired batch containing work.
    pub gpu_steps: Vec<GpuStepStats>,
    /// GPU timer availability: unknown before probing, then available or unavailable.
    pub gpu_timer_available: Option<bool>,
    /// Maximum sampled launches in one command buffer, not across a run.
    pub gpu_sample_launch_capacity: Option<u64>,
    /// Partition traffic and launch modes of a logical device spanning
    /// several partitions (rule 18); `None` on a runtime that binds one.
    pub span: Option<SpanStats>,
    /// Completed-launch partition coverage of the CPU runtime (its own
    /// shared-store model); `None` on every other runtime.
    pub cpu_partitions: Option<CpuPartitionStats>,
    /// Private worker ownership and actual completed ranges; absent outside cluster placement.
    pub cluster: Option<ClusterStats>,
    /// Device-to-device copies this runtime enqueued into its own buffers
    /// (see [`DeviceRuntime::copy_from_peer`]); zero on a runtime with no peer
    /// operations.
    pub peer: PeerCopyStats,
}

/// The device-to-device copies a runtime enqueued, and what the device time
/// between the consumer reaching a dependency and holding its bytes came to.
///
/// A peer copy is ordered by events, so the host never waits for it and the
/// host wall time of a transfer says nothing about the dependency. The
/// consumer's own stream is timed instead: from the point it reaches the
/// dependency (before it waits for the producer's event) to the copy's
/// completion, so the stall on the producer and the copy itself are both in it.
/// A copy past the runtime's timing budget between two blocking calls is
/// counted but not timed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PeerCopyStats {
    /// Copies enqueued.
    pub copies: u64,
    /// Bytes those copies moved.
    pub bytes: u64,
    /// Copies whose dependency latency was measured.
    pub timed: u64,
    /// Sum of the measured latencies, in microseconds.
    pub dependency_us: u64,
    /// The longest measured latency, in microseconds.
    pub max_dependency_us: u64,
}

/// Where one runtime's memory lives, as another runtime can name it: the
/// physical device and the opaque driver context its buffers belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PeerEndpoint {
    /// The device ordinal.
    pub device: u32,
    /// The driver context token; two endpoints with the same token reach the
    /// same memory without a peer link.
    pub context: u64,
}

/// How bytes reach one runtime's buffers from another's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PeerLinkClass {
    /// A direct device-to-device copy over a peer link, ordered by events.
    Peer,
    /// Both runtimes are bound to one device: a device-to-device copy inside
    /// it, ordered by events.
    SameDevice,
    /// A direct worker-to-worker transfer over the cluster fabric (persistent
    /// mTLS TCP or RDMA/NCCL), avoiding coordinator-side host staging.
    ClusterPeer,
    /// Through host memory: a blocking read from the source and a write into
    /// the destination, the host waiting on the source first. The fallback
    /// for a pair without peer access and for a runtime with no peer
    /// operations.
    HostStaged,
}

impl PeerLinkClass {
    /// The class's stable spelling in the stats artifact.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Peer => "peer",
            Self::SameDevice => "same-device",
            Self::ClusterPeer => "cluster-peer",
            Self::HostStaged => "host-staged",
        }
    }

    /// Whether bytes move directly between local devices via driver peer copies
    /// (`Peer` or `SameDevice`, ordered by stream events).
    #[must_use]
    pub const fn is_device_to_device(self) -> bool {
        matches!(self, Self::Peer | Self::SameDevice)
    }

    /// Whether bytes move directly between workers over a cluster fabric.
    #[must_use]
    pub const fn is_cluster_peer(self) -> bool {
        matches!(self, Self::ClusterPeer)
    }

    /// Whether bytes bypass coordinator host staging (local peer or cluster peer).
    #[must_use]
    pub const fn is_direct(self) -> bool {
        !matches!(self, Self::HostStaged)
    }
}

/// A byte range of one runtime's buffer, named so another runtime can copy
/// from it: the owner's endpoint and the device address of the range's first
/// byte. Opaque outside the runtimes that issue and consume it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerSource {
    /// The runtime that owns the bytes.
    pub endpoint: PeerEndpoint,
    /// The device address of the first byte.
    pub address: u64,
    /// The range's length in bytes.
    pub len: u64,
}

/// An event recorded in a runtime's stream order, valid to wait on from any
/// runtime in the process until its owner releases it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamEvent(pub u64);

/// Partition-to-partition traffic and launch modes of a logical device that
/// spans several partitions (rule 18).
///
/// [`RuntimeStats::host_to_device_bytes`] counts each logical write once; the
/// copies of it the further partitions' replicas take are
/// [`Self::replica_write_bytes`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpanStats {
    /// Partitions the logical device spans.
    pub partitions: u64,
    /// Bytes moved from one partition's replica to another's.
    pub moved_bytes: u64,
    /// Transport calls (one per source range per destination partition).
    pub transfers: u64,
    /// Host-to-device bytes written into the replicas past the first.
    pub replica_write_bytes: u64,
    /// Launches split over the partitions by lane range.
    pub split_launches: u64,
    /// Launches run whole on every partition over coherent replicas.
    pub replicated_launches: u64,
    /// Launches run on the first partition only, their writes broadcast.
    pub first_launches: u64,
    /// Every cross-partition sync of the run, totalled per kind (kinds with
    /// no sync are absent). The sum of the transfer kinds' `count` and `bytes`
    /// is [`Self::transfers`] and [`Self::moved_bytes`].
    pub syncs: Vec<SpanSyncStats>,
    /// Per launched entry, by entry name.
    pub entries: Vec<SpanEntryStats>,
    /// Bytes that moved device to device ([`PeerLinkClass::Peer`] and
    /// [`PeerLinkClass::SameDevice`] pairs). With [`Self::cluster_peer_bytes`]
    /// and [`Self::host_staged_bytes`] they are [`Self::moved_bytes`].
    pub peer_bytes: u64,
    /// Bytes that moved directly between cluster workers over a
    /// [`PeerLinkClass::ClusterPeer`] fabric without coordinator host staging.
    pub cluster_peer_bytes: u64,
    /// Bytes that moved through host memory ([`PeerLinkClass::HostStaged`]
    /// pairs, and every fault-record word the combine gathers).
    pub host_staged_bytes: u64,
    /// How each ordered pair of partitions moves bytes, chosen once when the
    /// logical device opened.
    pub links: Vec<SpanLinkStats>,
    /// The device-to-device copies the children enqueued, summed, with the
    /// dependency latency they could measure.
    pub peer: PeerCopyStats,
    /// Host writes into a slab, each counted once however many partitions it
    /// reached (the bytes are in [`RuntimeStats::host_to_device_bytes`]).
    pub host_scatters: u64,
    /// Host reads of a slab, each counted once however many partitions it
    /// gathered from (the bytes are in [`RuntimeStats::device_to_host_bytes`]).
    pub host_gathers: u64,
    /// What the partitions can hold and what they held. Absent on a logical
    /// device that does not allocate per partition (shared memory).
    pub capacity: Option<SpanCapacity>,
    /// How every live logical buffer is held, by logical buffer id.
    pub placement: Vec<SpanPlacement>,
}

/// How one logical buffer is held across the partitions of a spanned
/// logical device (axis 0 only today).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Every partition holds the whole buffer. `forced_by` names the binding
    /// that kept a slab-eligible buffer a replica, when the caller knows one;
    /// a refusal and the placement row carry it.
    Replica {
        /// The binding that forced the replica, if any.
        forced_by: Option<String>,
    },
    /// The buffer is cut along its first axis into contiguous shares in
    /// partition order; no partition holds the whole buffer.
    Slab(SlabSpec),
}

impl Layout {
    /// A replica with nothing forcing it.
    #[must_use]
    pub const fn replica() -> Self {
        Self::Replica { forced_by: None }
    }

    /// Whether a first-use backing in this layout that still reads as untouched
    /// `{}` zeros is cleared by the device (`alloc_zeroed` / `alloc_laid_out_zeroed`,
    /// no host bytes sent) instead of being host-written whole. Every layout clears
    /// each partition's share or replica copy on-device so every partition starts
    /// from identical zero bytes without streaming zeros over the host bus.
    #[must_use]
    pub const fn clears_deferred_zeros(&self) -> bool {
        matches!(self, Self::Replica { .. } | Self::Slab(_))
    }

    /// The layout's kind.
    #[must_use]
    pub const fn kind(&self) -> LayoutKind {
        match self {
            Self::Replica { .. } => LayoutKind::Replica,
            Self::Slab(_) => LayoutKind::Slab,
        }
    }
}

/// The kind of a [`Layout`], with the stable spelling the stats artifact uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LayoutKind {
    /// A whole copy on every partition.
    Replica,
    /// One share per partition.
    Slab,
}

impl LayoutKind {
    /// The kind's stable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Replica => "replica",
            Self::Slab => "slab",
        }
    }
}

/// The cut of an axis-0 slab.
///
/// The buffer is `len_bytes / row_bytes` rows. The rows are grouped into
/// alignment units of `align_rows` (the last unit may be short) and the units
/// are dealt over the partitions by the lane-share law: contiguous, the first
/// `units % partitions` partitions one unit longer. So a share's edges are
/// multiples of `align_rows` and no launch range that respects the unit
/// straddles two partitions. With one partition the share is the whole
/// buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlabSpec {
    /// Bytes in one row (the cut axis's stride). The buffer length is a whole
    /// number of rows.
    pub row_bytes: u64,
    /// Rows in one alignment unit (at least 1).
    pub align_rows: u64,
    /// Bytes held past each edge of a partition's share (clamped to the
    /// buffer): the margin readers with a finite radius need.
    pub halo_bytes: u64,
}

/// What the partitions can hold and what they held, for the capacity rule.
///
/// A replica is bounded by the smallest partition budget; a slab by each
/// partition's own budget, so the sum bounds a working set made of slabs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanCapacity {
    /// The sum of the partitions' budgets.
    pub sum_budget: u64,
    /// The smallest partition budget: the bound on any one replica.
    pub min_budget: u64,
    /// Logical bytes of the live buffers held as replicas (each partition
    /// holds all of them).
    pub replicated_bytes: u64,
    /// Logical bytes of the live buffers held as slabs (halos not counted).
    pub slab_bytes: u64,
    /// Each partition's peak allocated bytes, in partition order. One above
    /// `min_budget` proves a slab did the work.
    pub peak_per_partition: Vec<u64>,
}

/// One live logical buffer's placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanPlacement {
    /// The logical buffer id (the id of the handle `alloc` returned).
    pub buffer: u64,
    /// The logical length in bytes.
    pub bytes: u64,
    /// Replica or slab.
    pub layout: LayoutKind,
    /// The cut axis of a slab.
    pub axis: Option<u32>,
    /// A slab's alignment unit, in rows.
    pub align_rows: Option<u64>,
    /// The bytes each partition owns, in partition order (a replica: the
    /// whole length on each).
    pub shares: Vec<u64>,
    /// A slab's margin on each side of a share, as requested.
    pub halo_bytes: u64,
    /// The binding that forced a replica, when the allocator was told one.
    pub forced_by: Option<String>,
}

/// How bytes move from one partition to another, and what moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanLinkStats {
    /// The source partition.
    pub from: u32,
    /// The destination partition.
    pub to: u32,
    /// The transport chosen for the pair.
    pub class: PeerLinkClass,
    /// Transport calls over the pair.
    pub transfers: u64,
    /// Bytes moved over the pair.
    pub bytes: u64,
}

/// The cross-partition syncs of one kind: the planner audit's runtime half.
///
/// The runtime only counts. Whether a sync was avoidable is a dispatcher fact
/// (`span_plan.rs`), joined to these counters per entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpanSyncKind {
    /// A split launch's own-write ranges sent to every other partition.
    OwnWriteGather,
    /// A split workgroup launch's partial slots all-gathered.
    PartialsAllGather,
    /// Exact owner scalar partials gathered to the collective coordinator.
    CollectivePartials,
    /// A first-partition launch's declared writes broadcast.
    FirstBroadcast,
    /// A stale buffer sent from the first partition before a launch that
    /// runs on every partition binds it (or before a partial first write).
    StaleCoherence,
    /// The pieces of a slab's halo a reader needs, fetched from the owners.
    HaloExchange,
    /// A slab copied whole into a replica, or a whole read of a slab served
    /// by copying every owner's share (always a named gather, never silent).
    SlabGather,
    /// A buffer moved from one layout to another because a later binding
    /// asked for a different one.
    Relayout,
    /// The fault-record words combined by the minimum nonzero word.
    FaultCombine,
    /// The host waiting on the children before it reads bytes a host-staged
    /// pair moves. A device-to-device pair is ordered by events and counts
    /// none: a run whose every pair is device to device has no such row.
    HostWaitAll,
}

impl SpanSyncKind {
    /// Every kind, in report order.
    pub const ALL: [Self; 10] = [
        Self::OwnWriteGather,
        Self::PartialsAllGather,
        Self::CollectivePartials,
        Self::FirstBroadcast,
        Self::StaleCoherence,
        Self::HaloExchange,
        Self::SlabGather,
        Self::Relayout,
        Self::FaultCombine,
        Self::HostWaitAll,
    ];

    /// The kind's stable spelling in the stats artifact.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OwnWriteGather => "own-write-gather",
            Self::PartialsAllGather => "partials-all-gather",
            Self::CollectivePartials => "collective-partials",
            Self::FirstBroadcast => "first-broadcast",
            Self::StaleCoherence => "stale-coherence",
            Self::HaloExchange => "halo-exchange",
            Self::SlabGather => "slab-gather",
            Self::Relayout => "relayout",
            Self::FaultCombine => "fault-combine",
            Self::HostWaitAll => "host-wait-all",
        }
    }

    /// Whether the kind moves bytes (every kind but the host wait).
    #[must_use]
    pub const fn moves_bytes(self) -> bool {
        !matches!(self, Self::HostWaitAll)
    }
}

/// Count, bytes and host-blocked time of one kind of cross-partition sync.
///
/// `count` is transport calls for a byte-moving kind and waits for
/// [`SpanSyncKind::HostWaitAll`]. `blocked_ns` is the wall time the host spent
/// inside the sync (reads, writes and waits), which a host-mediated transport
/// cannot separate from the copy itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanSyncStats {
    /// The kind.
    pub kind: SpanSyncKind,
    /// Syncs of this kind.
    pub count: u64,
    /// Bytes moved between partitions (0 for a wait).
    pub bytes: u64,
    /// Of `bytes`, those that moved device to device (`Peer` or `SameDevice`).
    pub peer_bytes: u64,
    /// Of `bytes`, those that moved directly between cluster workers over a
    /// [`PeerLinkClass::ClusterPeer`] fabric.
    pub cluster_peer_bytes: u64,
    /// Host wall time spent in syncs of this kind, in nanoseconds. Over a
    /// device-to-device pair this is only the host's time enqueueing the
    /// copies and events: the dependency itself is ordered on the devices and
    /// shows in [`SpanStats::peer`].
    pub blocked_ns: u64,
}

/// How one entry's launches ran on a spanned logical device.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpanEntryStats {
    /// The launched entry.
    pub entry: String,
    /// Launches split over the partitions.
    pub split_launches: u64,
    /// Launches replicated on every partition.
    pub replicated_launches: u64,
    /// Launches run on the first partition.
    pub first_launches: u64,
    /// Why the entry ran on the first partition (the latest reason given).
    pub fallback: Option<SpanFallback>,
    /// The entry's cross-partition syncs by kind (kinds with none are absent).
    pub syncs: Vec<SpanSyncStats>,
}

/// Why a launch on a spanned logical device runs on its first partition
/// instead of splitting or replicating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpanFallback {
    /// A lane-grid kernel writes a binding that is not one element per lane
    /// of the lane domain, so no lane-local write is proven.
    WritesNotLaneLocal,
    /// A library recipe (matmul, gather, row ops, ...): no split is proven.
    Recipe,
    /// A staged launch that is not a whole-grid reduction with a
    /// workgroup-range input.
    Staged,
    /// A lane-grid kernel emitted without a lane-range input.
    NoLaneRange,
    /// A launch geometry that is not a linear workgroup range.
    NotLinear,
    /// A plain launch with no statement of what it writes.
    Unstated,
}

impl SpanFallback {
    /// The stable machine name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WritesNotLaneLocal => "writes-not-lane-local",
            Self::Recipe => "recipe",
            Self::Staged => "staged",
            Self::NoLaneRange => "no-lane-range",
            Self::NotLinear => "not-linear",
            Self::Unstated => "unstated",
        }
    }

    /// The reason in words, completing "runs on one partition: ...".
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::WritesNotLaneLocal => "its writes are not lane-local",
            Self::Recipe => "it is a library recipe, which does not split",
            Self::Staged => "it is a staged launch, which does not split",
            Self::NoLaneRange => "it was emitted without a lane-range input",
            Self::NotLinear => "its launch grid is not linear",
            Self::Unstated => "the launch does not state what it writes",
        }
    }
}

/// One device runtime: the facade a driver implements.
///
/// Lifecycle: [`DeviceRuntime::discover`] returns a coordinator snapshot
/// and binds nothing; [`DeviceRuntime::open_partition`] binds **exactly one
/// partition** on an explicitly named
/// [`PhysicalDeviceId`](crate::device_identity::PhysicalDeviceId) with the
/// partition's one byte budget (rule 16: no implicit first-device pick).
/// [`DeviceRuntime::open_partitions`] binds one logical device spanning
/// several partitions on a runtime that can span (rule 18: the CPU runtime,
/// and [`crate::span::SpanningRuntime`] over per-partition children); every
/// other runtime accepts exactly one. Once open,
/// `alloc` enforces the logical device's [`crate::partition::MemoryBudget`]
/// and every allocation/write/launch/readback operates on that device.
pub trait DeviceRuntime: Send {
    /// The device class this runtime drives.
    fn class(&self) -> DeviceClass;

    /// Whether this runtime requires explicit ownership facts before a launch.
    fn owns_private_partitions(&self) -> bool {
        false
    }

    /// A worker-placement route requires complete access facts. Existing
    /// local runtimes may retain their declared conservative replica plans.
    fn requires_private_partition_facts(&self) -> bool {
        false
    }

    /// Supply typed access facts before submitting a physical entry. Ordinary
    /// local runtimes ignore this optional planning hook.
    ///
    /// # Errors
    ///
    /// The default implementation returns `Ok(())`; an override may return an
    /// error if it cannot configure the supplied operation.
    fn configure_partitioned_launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        _operation: PartitionOperation,
    ) -> HostResult<()> {
        Ok(())
    }

    /// Register one logical invocation at the dispatcher boundary. Non-CPU runtimes
    /// ignore this CPU-specific observation.
    fn record_cpu_logical_call(&mut self) {}

    /// Ask the runtime to time every launch on the device (the per-launch
    /// `gpu_us` of [`RuntimeStats`]). Per-launch timing is diagnostic and not
    /// free: on Metal it adds a counter-sample attachment to every encoder and
    /// a second GPU round trip to every host observation point. A runtime
    /// therefore keeps it off until a caller that reports it (run statistics)
    /// asks, and one with no per-launch timer ignores the request. Applies to
    /// launches issued after the call.
    fn set_gpu_timing(&mut self, _enabled: bool) {}

    /// Begin accounting for idle time between streamed launches.
    ///
    /// # Errors
    /// Returns an error if the runtime cannot start accounting.
    fn begin_stream_idle(&mut self) -> HostResult<()> {
        Ok(())
    }

    /// End stream idle accounting, returning None when timing is unavailable.
    ///
    /// # Errors
    /// Returns an error if the runtime cannot finish accounting.
    fn end_stream_idle(&mut self) -> HostResult<Option<u64>> {
        Ok(None)
    }

    /// Enumerate the physical devices as a timestamped coordinator
    /// snapshot. Binds nothing — selection happens on the snapshot.
    ///
    /// # Errors
    ///
    /// Driver/transport failures surface as typed
    /// [`HostError`](crate::error::HostError)s.
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot>;

    /// Bind exactly one partition on the explicitly selected device with
    /// the partition's budget. The identity must be one this runtime
    /// discovered; a second partition on one runtime fails closed.
    ///
    /// # Errors
    ///
    /// Unknown identity, an already-bound runtime, or driver open failures.
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()>;

    /// Bind one logical device spanning `partitions`, in partition order
    /// (rule 18: one logical device may bind many virtual partitions; the
    /// binding is internal to the runtime and kernels never name a
    /// partition).
    ///
    /// The default accepts exactly one partition and delegates to
    /// [`Self::open_partition`]; a runtime that cannot span fails closed on
    /// any other count. A spanning runtime overrides this and keeps one
    /// buffer store across its partitions.
    ///
    /// # Errors
    ///
    /// [`HostError::invalid_args`](crate::error::HostError::invalid_args)
    /// for zero partitions, or for more than one on a runtime that does not
    /// span; otherwise as [`Self::open_partition`].
    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        self.open_partition(sole_partition(self.class(), partitions)?)
    }

    /// Whether the registry may admit partitioned execution on this runtime.
    /// The registry refuses a spanned request otherwise. An allocation owner
    /// used inside a spanning wrapper may accept several partition budgets
    /// without advertising its own execution splitting. The default is `false`.
    fn spans_partitions(&self) -> bool {
        false
    }

    /// Whether a spanned request on this runtime puts each partition on its
    /// own physical device. The registry then admits the N lowest-ordinal
    /// healthy devices of the snapshot, one per partition, each with a budget
    /// derived from that device, and fails closed when fewer than N are
    /// healthy. Otherwise every partition binds the one lowest-ordinal
    /// device and splits its budget. Only meaningful when
    /// [`Self::spans_partitions`] is `true`. The default is `false`.
    fn spans_physical_devices(&self) -> bool {
        false
    }

    /// Compile a module image; returns its [`ModuleId`]. Implementations
    /// cache by [`ModuleSource::cache_key`] (source hash + signature).
    ///
    /// # Errors
    ///
    /// Invalid image, compile failure, or a runtime with no open partition.
    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId>;

    /// Allocate a device buffer of `len_bytes`, enforcing the partition's
    /// one byte budget.
    ///
    /// The allocation's base address is a multiple of
    /// [`BUFFER_BINDING_ALIGNMENT_BYTES`] (CUDA's allocator guarantees 256; a
    /// Metal buffer's contents are at least 16-byte aligned), which with an aligned
    /// offset makes every binding aligned.
    ///
    /// # Errors
    ///
    /// Returns the **recoverable**
    /// [`HostError::device_out_of_memory`][crate::error::HostError::device_out_of_memory]
    /// error when the budget is exceeded (rule 13.3) — the runtime stays
    /// usable; never a panic, never a silent spill.
    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle>;

    /// Allocate a buffer of `len_bytes` that reads as zeros, without the host
    /// streaming zero bytes into it when the runtime can clear on the device.
    ///
    /// The default allocates and writes zeros, which is exact on every
    /// runtime; a runtime with a device-side clear overrides it.
    ///
    /// # Errors
    ///
    /// As [`Self::alloc`] and [`Self::write`]; a failed clear releases the
    /// allocation before returning.
    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let handle = self.alloc(len_bytes)?;
        if len_bytes != 0 {
            let zeros = usize::try_from(len_bytes)
                .map(|len| vec![0_u8; len])
                .map_err(|_| {
                    HostError::invalid_args("zeroed allocation exceeds the address space")
                });
            let written = zeros.and_then(|zeros| self.write(handle.clone(), 0, &zeros));
            if let Err(error) = written {
                // The allocation must not leak; a failed release is carried on the
                // clear's error rather than replacing it.
                return Err(match self.release(handle) {
                    Ok(()) => error,
                    Err(release) => error.with_arg("release_error", release.code),
                });
            }
        }
        Ok(handle)
    }

    /// Allocate a logical buffer of `len_bytes` held as `layout`.
    ///
    /// A replica is [`Self::alloc`]. A slab needs several partitions that
    /// each own memory, so the default refuses it: a runtime with one
    /// partition has nothing to cut the buffer over (typed
    /// `E_DEVICE_UNSUPPORTED`, refusal `slab_needs_partitions`). A spanning
    /// runtime overrides this.
    ///
    /// # Errors
    ///
    /// As [`Self::alloc`]; a slab on a runtime that cannot cut it.
    fn alloc_laid_out(&mut self, len_bytes: u64, layout: &Layout) -> HostResult<DeviceHandle> {
        match layout {
            Layout::Replica { .. } => self.alloc(len_bytes),
            Layout::Slab(_) => Err(HostError::device_not_yet(
                "a slab layout needs a logical device spanning several partitions",
            )
            .with_arg("refusal", "slab_needs_partitions")
            .with_arg("layout", LayoutKind::Slab.as_str())),
        }
    }

    /// Allocate a zero-initialized logical buffer of `len_bytes` held as
    /// `layout`, clearing each partition's allocation on-device without
    /// streaming host zeros.
    ///
    /// # Errors
    ///
    /// As [`Self::alloc_zeroed`] and [`Self::alloc_laid_out`].
    fn alloc_laid_out_zeroed(
        &mut self,
        len_bytes: u64,
        layout: &Layout,
    ) -> HostResult<DeviceHandle> {
        match layout {
            Layout::Replica { .. } => self.alloc_zeroed(len_bytes),
            Layout::Slab(_) => Err(HostError::device_not_yet(
                "a slab layout needs a logical device spanning several partitions",
            )
            .with_arg("refusal", "slab_needs_partitions")
            .with_arg("layout", LayoutKind::Slab.as_str())),
        }
    }

    /// Allocate a contiguous slice `owned = (owned_lo, owned_hi)` (with allocation
    /// window `extent = (extent_lo, extent_hi)`) of a global `global_len_bytes`
    /// axis-0 slab buffer.
    ///
    /// Leaf runtimes simply allocate `extent.1 - extent.0` bytes via [`Self::alloc`]
    /// or [`Self::alloc_zeroed`]. Nested [`crate::span::SpanningRuntime`] and
    /// sub-cluster controllers recursively cut `owned` across their own children
    /// while preserving exact global byte origins.
    ///
    /// # Errors
    ///
    /// As [`Self::alloc`] / [`Self::alloc_zeroed`], or invalid window arguments.
    fn alloc_slab_window(
        &mut self,
        _global_len_bytes: u64,
        _spec: &SlabSpec,
        _owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        let len = extent.1.saturating_sub(extent.0);
        if zeroed {
            self.alloc_zeroed(len)
        } else {
            self.alloc(len)
        }
    }

    /// Explicit zero-copy import of a mapped region.
    ///
    /// # Errors
    ///
    /// Unsupported until core-norma's fs leaf lands: the typed
    /// [`HostError::device_unsupported`][crate::error::HostError::device_unsupported]
    /// error (decision 1).
    fn wrap_mapped(&mut self, region: &MappedRegion) -> HostResult<DeviceHandle>;

    /// Copy `bytes` into a live buffer at `offset_bytes`.
    ///
    /// # Errors
    ///
    /// Unknown/released handle or an out-of-range write.
    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()>;

    /// Copy bytes into a live buffer without retiring previously queued work.
    ///
    /// The default is the synchronous write; a runtime whose write commits a
    /// blocking wait overrides this with a stream-ordered copy. The source
    /// bytes are borrowed only for this call: an implementation that enqueues
    /// a transfer must retain or copy them before returning.
    ///
    /// # Errors
    ///
    /// Unknown/released handle or an out-of-range write.
    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.write(buffer, offset_bytes, bytes)
    }

    /// Zero the byte range `[offset_bytes, offset_bytes + len_bytes)` of a
    /// live buffer without retiring previously queued work.
    ///
    /// Stream-ordered like [`Self::write_async`]: the clear lands after the
    /// launches already queued and before anything queued later, and it does
    /// not retire queued work. A runtime with a device-side clear moves no
    /// host bytes; the default streams zeros with [`Self::write_async`].
    ///
    /// # Errors
    ///
    /// Unknown/released handle or an out-of-range clear; a range longer
    /// than the address space is refused.
    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        if len_bytes == 0 {
            return Ok(());
        }
        let zeros = usize::try_from(len_bytes)
            .map(|len| vec![0_u8; len])
            .map_err(|_| HostError::invalid_args("clear range exceeds the address space"))?;
        self.write_async(buffer, offset_bytes, &zeros)
    }

    /// Range-limited readback of a live buffer — the **sync point**: the
    /// pending command buffer commits once here.
    ///
    /// # Errors
    ///
    /// Unknown/released handle or an out-of-range read.
    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>>;

    /// Read a bounded byte range without waiting for its queued transfer to
    /// finish. The returned object owns either ready bytes (the portable
    /// fallback) or an opaque completion token.
    ///
    /// # Errors
    ///
    /// An invalid handle, range, or transfer submission error.
    fn read_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<AsyncReadback> {
        self.read(buffer, offset_bytes, len_bytes)
            .map(AsyncReadback::completed)
    }

    /// Wait for and take an async readback's owned bytes. The default accepts
    /// only ready values returned by the synchronous fallback.
    ///
    /// # Errors
    ///
    /// A backend error or a pending token passed to a backend without async
    /// completion support.
    fn complete_readback(&mut self, readback: AsyncReadback) -> HostResult<Vec<u8>> {
        readback.into_completed().ok_or_else(|| {
            crate::error::HostError::device_not_yet(
                "runtime cannot complete an asynchronous readback",
            )
        })
    }

    /// Encode one launch: resolve `entry` inside `module`, bind the
    /// arguments, dispatch over `geometry`. Encoding never commits — the
    /// pending command buffer commits at a `sync` or readback. Returns the
    /// per-launch id so faults attribute to this call.
    ///
    /// # Errors
    ///
    /// Unknown module/entry, a released buffer argument, or an encode
    /// failure.
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId>;

    /// Launch a global lane range against explicitly described private
    /// buffer windows. A backend without the window ABI refuses rather than
    /// binding shard bytes at a global offset as if they were a replica.
    ///
    /// # Errors
    ///
    /// The default implementation returns a device-unsupported error because
    /// it does not support private buffer windows.
    fn launch_windowed(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        _args: &[Arg<'_>],
        _geometry: LaunchGeometry,
        _window: &LaunchWindow,
    ) -> HostResult<LaunchId> {
        Err(crate::error::HostError::device_not_yet(
            "runtime does not support private buffer windows",
        )
        .with_arg("refusal", "private_window_launch_unavailable"))
    }

    /// Encode physical launches for shares of one logical entry invocation.
    ///
    /// All shares use `module`, `entry`, `args`, and `block`; only the argument
    /// at `range_arg` and the grid vary per share. This is an encoding batch,
    /// not a new logical launch or a commit boundary: every returned
    /// [`LaunchId`] still identifies one physical [`Self::launch`], and a
    /// spanning wrapper may map all of them to one logical ID for fault
    /// attribution. Like [`Self::launch`], encoding commits nothing by itself.
    ///
    /// `encoded` is cleared before any share is attempted, including for an
    /// empty batch. IDs are appended in share order after each successful
    /// encode. If share `n` fails, the error is returned immediately and
    /// `encoded` retains exactly the successful prefix `0..n`; the failed share
    /// contributes no returned ID and no later share is attempted. Successful
    /// prefix launches are not rolled back, so callers must register those IDs
    /// before handling either success or failure.
    ///
    /// The default implementation is the portable contract: it calls
    /// [`Self::launch`] once per share in order, replacing only `range_arg`
    /// with `share.range` and using `LaunchGeometry::new(share.grid, block)`.
    /// Backends may override it to encode the same batch more efficiently, but
    /// must preserve this ordering and successful-prefix error contract. For
    /// a nonempty batch, an out-of-range `range_arg` is rejected before any
    /// share is encoded.
    ///
    /// # Errors
    ///
    /// As [`Self::launch`] for the first share that fails; earlier successful
    /// launches remain encoded and their IDs remain in `encoded`. Also rejects
    /// a nonempty batch when `range_arg` is outside `args`.
    #[allow(clippy::too_many_arguments)]
    fn launch_same_entry(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        range_arg: usize,
        block: [u32; 3],
        shares: &[ShareLaunch],
        encoded: &mut Vec<LaunchId>,
    ) -> HostResult<()> {
        encoded.clear();
        if !shares.is_empty() && range_arg >= args.len() {
            return Err(HostError::invalid_args(format!(
                "launch range argument index {range_arg} is outside {} arguments",
                args.len()
            ))
            .with_arg("range_arg", range_arg.to_string())
            .with_arg("argument_count", args.len().to_string()));
        }
        for share in shares {
            let share_args: Vec<Arg<'_>> = args
                .iter()
                .enumerate()
                .map(|(index, arg)| {
                    if index == range_arg {
                        Arg::Bytes(&share.range)
                    } else {
                        arg.clone()
                    }
                })
                .collect();
            let id = self.launch(
                module,
                entry,
                &share_args,
                LaunchGeometry::new(share.grid, block),
            )?;
            encoded.push(id);
        }
        Ok(())
    }

    /// [`Self::launch`] with the caller's proof of how the launch may span
    /// the partitions of a logical device (rule 18).
    ///
    /// The default ignores `span` and encodes one ordinary launch: a runtime
    /// that binds one partition has nothing to split. A spanning runtime uses
    /// it to split the workgroup range or to run on one partition and
    /// broadcast what the launch wrote.
    ///
    /// # Errors
    ///
    /// As [`Self::launch`].
    fn launch_spanned(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        _span: &LaunchSpan,
    ) -> HostResult<LaunchId> {
        self.launch(module, entry, args, geometry)
    }

    /// Launch a contiguous sub-range `unit_range = (first, end)` of `span` on a
    /// nested spanning runtime or sub-cluster controller.
    ///
    /// Leaf runtimes ignore `span` and `unit_range` and delegate to [`Self::launch`].
    /// Nested spanning runtimes recursively split `[first, end)` across their inner
    /// children using exact global lane/workgroup coordinates.
    ///
    /// # Errors
    ///
    /// As [`Self::launch_spanned`].
    fn launch_sub_span(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        _span: &LaunchSpan,
        _unit_range: (u64, u64),
    ) -> HostResult<LaunchId> {
        self.launch(module, entry, args, geometry)
    }

    /// Where this runtime's buffers live, for a device-to-device copy from
    /// another runtime. `None` (the default) for a runtime that has no peer
    /// operations: bytes reach it only through host memory.
    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        None
    }

    /// Choose how bytes reach this runtime's buffers from the runtime at
    /// `peer`, enabling peer access when the hardware has it. The default is
    /// [`PeerLinkClass::HostStaged`]. Idempotent.
    ///
    /// # Errors
    ///
    /// A driver failure while probing or enabling the link (a pair that
    /// simply has no peer access answers [`PeerLinkClass::HostStaged`]).
    fn link_to(&mut self, _peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        Ok(PeerLinkClass::HostStaged)
    }

    /// Name `[offset_bytes, offset_bytes + len_bytes)` of a live buffer so a
    /// peer can copy from it. Enqueues nothing.
    ///
    /// # Errors
    ///
    /// Unknown/released handle, an out-of-range view, or a runtime with no
    /// peer operations ([`HostError::device_unsupported`]).
    fn peer_source(
        &mut self,
        _buffer: &DeviceHandle,
        _offset_bytes: u64,
        _len_bytes: u64,
    ) -> HostResult<PeerSource> {
        Err(HostError::device_not_yet(
            "this runtime has no device-to-device copies",
        ))
    }

    /// Record an event at the current end of this runtime's stream. Another
    /// runtime may [`Self::wait_event`] on it; the host never waits.
    ///
    /// # Errors
    ///
    /// A driver failure, or a runtime with no peer operations.
    fn record_event(&mut self) -> HostResult<StreamEvent> {
        Err(HostError::device_not_yet(
            "this runtime has no stream events",
        ))
    }

    /// Make this runtime's stream wait, on the device, for `event` (recorded
    /// by any runtime). Nothing enqueued afterwards starts before it fires.
    ///
    /// # Errors
    ///
    /// A driver failure, an unknown event, or a runtime with no peer
    /// operations.
    fn wait_event(&mut self, _event: StreamEvent) -> HostResult<()> {
        Err(HostError::device_not_yet(
            "this runtime has no stream events",
        ))
    }

    /// Return an event this runtime recorded to its pool. Every wait on it
    /// has already been enqueued, so this never waits.
    fn release_event(&mut self, _event: StreamEvent) {}

    /// Enqueue a copy of `source` (another runtime's bytes) into a live
    /// buffer of this runtime at `offset_bytes`, in this stream's order. When
    /// `after` is given the stream first waits for that event, and the
    /// dependency latency is timed from before that wait to the copy's end
    /// ([`PeerCopyStats`]). The host does not wait.
    ///
    /// # Errors
    ///
    /// Unknown/released handle, an out-of-range view, a driver failure, or a
    /// runtime with no peer operations.
    fn copy_from_peer(
        &mut self,
        _buffer: &DeviceHandle,
        _offset_bytes: u64,
        _source: &PeerSource,
        _after: Option<StreamEvent>,
    ) -> HostResult<()> {
        Err(HostError::device_not_yet(
            "this runtime has no device-to-device copies",
        ))
    }

    /// Submit pending work. Backends without asynchronous submission synchronize;
    /// bounded queues may wait when their in-flight capacity is reached.
    ///
    /// # Errors
    ///
    /// Submission or synchronization failures.
    fn submit(&mut self) -> HostResult<()> {
        self.sync()
    }

    /// Commit the pending command buffer (if any) and wait once.
    ///
    /// # Errors
    ///
    /// Commit/wait failures, attributed to the launches on the buffer.
    fn sync(&mut self) -> HostResult<()>;

    /// Release a module or buffer. A released id can never launch or be
    /// read back.
    ///
    /// # Errors
    ///
    /// Unknown or already-released handle.
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()>;

    /// Whether this runtime still owns `handle`: the buffer or module behind
    /// it lives here, minted by this runtime, and has not been freed.
    ///
    /// [`Self::release`] can fail before or after it freed the resource, and
    /// the error alone does not say which. The spanning runtime asks a child
    /// this after a failed release of one of the child's own handles: a
    /// child that still owns the handle keeps its slot in the logical entry,
    /// so a later release (a caller's retry, or a session teardown) frees it,
    /// while a child that no longer owns it is finished with that handle.
    /// The default answer is that the handle is still owned: the safe
    /// direction, whose worst case is one more attempted release, never a
    /// live resource nobody can address again.
    fn owns_handle(&self, _handle: &DeviceHandle) -> bool {
        true
    }

    /// Number of command buffers submitted by this runtime.
    ///
    /// The default reads the counter from full stats. Runtimes that maintain
    /// a cached count may override this accessor for lightweight retirement
    /// checks.
    fn command_submit_count(&self) -> u64 {
        self.stats().command_submit_count
    }

    /// Cumulative host wall nanoseconds blocked in committing waits.
    ///
    /// The default reads the counter from full stats. A launch loop reads
    /// this twice per launch to separate encode time from the waits a driver
    /// makes inside it, so runtimes that keep the counter cached override
    /// this accessor.
    fn blocking_wait_ns(&self) -> u64 {
        self.stats().blocking_wait_ns
    }

    /// Backend module-compilation sub-windows. Unobserved backends return zeros.
    fn module_compile_timing(&self) -> ModuleCompileTiming {
        ModuleCompileTiming::default()
    }

    /// Runtime-level stats (submit/wait counts, live handles, last-step
    /// timestamps).
    fn stats(&self) -> RuntimeStats;
}

/// How a split launch reads a slab buffer relative to each partition's lane share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabReadWindow {
    /// An aligned lane share `[first, end)` reads bytes within
    /// `[first * bytes_per_unit - before_bytes, end * bytes_per_unit + after_bytes)`,
    /// clamped to `[0, len_bytes)`. Valid local/halo bytes move nothing; stale
    /// halo bytes within the partition's extent are fetched via `HaloExchange`.
    LocalHalo {
        bytes_per_unit: u64,
        before_bytes: u64,
        after_bytes: u64,
        /// Both ends of a nonempty lane share must be multiples of this value.
        align_units: u64,
    },
    /// A proven out-of-extent read of `[offset_bytes, offset_bytes + len_bytes)`.
    /// When a partition's extent does not cover it, the runtime performs an
    /// explicit named [`SpanSyncKind::SlabGather`] from the owners.
    ExplicitGather { offset_bytes: u64, len_bytes: u64 },
}

/// Per-binding slab-origin launch metadata for a [`LaunchSpan::Split`] launch.
///
/// Ties a buffer argument position to the 16-byte inline `[origin, stride]`
/// argument (`Param::SlabOrigin`) that the kernel subtracts from its global
/// flat element coordinates. When the bound buffer is a replica, the runtime
/// keeps its origin at `[0, 0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabBinding {
    /// Position of the buffer argument in the launch's `args`.
    pub argument: usize,
    /// Location of the 16-byte [`Arg::Bytes`] `[origin, stride]` inline value.
    pub origin_argument: InlineWord,
    /// Size in bytes of one KIR buffer element (the unit of `origin`).
    pub element_bytes: u64,
    /// Local row stride (second `u64` of `[origin, stride]`); `0` for 1D
    /// and row-major axis-0 slabs.
    pub local_stride: u64,
    /// Proven read access pattern when the launch reads this buffer, or `None`
    /// for a write-only slab output.
    pub read_window: Option<SlabReadWindow>,
}

/// How one launch may span the partitions of a logical device (rule 18).
///
/// What a caller has proved about how a spanned launch accesses buffers.
/// The runtime uses this to split work across partitions and to keep only
/// the needed bytes coherent. The caller states which ranges each partitioned
/// launch writes; the runtime never infers it from the arguments. Argument
/// positions index the launch's `args`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchSpan {
    /// Every lane writes only its own element of each `own_writes` binding
    /// (rule 10), so the lane range `[0, lanes)` may be split into contiguous
    /// partition ranges. The `lane_range_arg` inline word is two `u32`
    /// little-endian words `[first, end)`: the kernel adds `first` to its grid
    /// position and does nothing for a lane at or past `end`. The runtime
    /// rewrites it per partition; unsplit it is `[0, u32::MAX)`. The launch
    /// geometry must be a linear workgroup range.
    Split {
        /// Location of the 8-byte [`Arg::Bytes`] lane-range word.
        lane_range_arg: InlineWord,
        /// Lanes in the domain; lanes at or past it write nothing.
        lanes: u64,
        /// The bindings and byte ranges each lane owns.
        own_writes: Vec<UnitWrite>,
        /// Bindings whose `u32` words combine by the minimum nonzero word
        /// (the fault record: the lowest faulting lane wins).
        min_nonzero_u32: Vec<usize>,
        /// Bindings that hold KIR fault records ([`FAULT_RECORD_BYTES`] each:
        /// the code, the lane word `lane + 1` of the lowest faulting lane
        /// (zero for no fault), the detail). The kernel numbers its lane by the
        /// window's `first` plus its grid position, so the record of the lowest
        /// nonzero lane word across the partitions is the lowest of the whole
        /// launch, and the combine keeps that whole record.
        fault_records: Vec<usize>,
        /// Per-binding slab-origin arguments for buffers that can be addressed
        /// as partition-local slabs (`Param::SlabOrigin`). Empty when every
        /// buffer is globally addressed as a replica.
        slab_bindings: Vec<SlabBinding>,
    },
    /// Every workgroup writes only its own slot of each `own_writes` binding
    /// (a whole-grid reduction's first stage: workgroup `w` writes partial `w`),
    /// so the workgroup range `[0, grid[0])` may be split into contiguous
    /// partition ranges. The `range_arg` inline argument is two `u32`
    /// little-endian words `[first, end)` of workgroups: the kernel adds
    /// `first` to its workgroup position and keeps every stride at its whole
    /// value, so each workgroup computes what it computes unsplit. Each
    /// partition launches exactly its share of workgroups (none for an empty
    /// share); afterwards every partition's slots are sent to every other
    /// partition (an all-gather), so every replica holds them all. The launch
    /// geometry must be a linear workgroup range.
    SplitWorkgroups {
        /// Location of the 8-byte [`Arg::Bytes`] workgroup range word.
        range_arg: InlineWord,
        /// Keep these workgroups together as one owned output unit.
        workgroups_per_unit: u32,
        /// The bindings and byte ranges each workgroup owns.
        own_writes: Vec<UnitWrite>,
        /// Fault words combine across partitions before the next stage.
        min_nonzero_u32: Vec<usize>,
        /// Per-binding slab-origin arguments for buffers that can be addressed
        /// as partition-local slabs (`Param::SlabOrigin`). Empty when every
        /// buffer is globally addressed as a replica.
        slab_bindings: Vec<SlabBinding>,
    },
    /// The whole launch runs on every partition: a kernel that computes the
    /// same bytes from the same inputs on the same device type (a single-lane
    /// kernel), so every replica it writes stays coherent with no transport.
    /// The runtime first makes every buffer it binds coherent.
    Replicate,
    /// No split is proven: run on the first partition, then broadcast each
    /// declared `written` byte range to the other partitions. A partial range
    /// first makes its bound buffer coherent so untouched bytes stay current.
    First {
        /// Byte ranges the launch may write and others read. Offsets are
        /// relative to the start of the corresponding bound buffer view.
        written: Vec<BindingWriteRange>,
        /// Positions of bindings the launch writes that stay current on the
        /// first partition only (a grid reduction's partials scratch, read
        /// only by its own next stage there).
        local: Vec<usize>,
        /// Why the launch does not split or replicate.
        reason: SpanFallback,
    },
}

/// The one partition of a non-spanning open: `partitions` must hold
/// exactly one. The refusal names the class and the count, so a spanned
/// request on a runtime that cannot span fails closed and says why.
///
/// # Errors
///
/// [`HostError::invalid_args`](crate::error::HostError::invalid_args) when
/// `partitions` is empty or holds more than one partition.
pub fn sole_partition(
    class: DeviceClass,
    partitions: &[VirtualDevice],
) -> HostResult<&VirtualDevice> {
    match partitions {
        [partition] => Ok(partition),
        _ => Err(crate::error::HostError::invalid_args(format!(
            "the {class} runtime binds exactly one partition; {} were requested \
             (spanning one logical device over several partitions is not supported \
             by this runtime)",
            partitions.len()
        ))
        .with_arg("class", class.to_string())
        .with_arg("partitions", partitions.len().to_string())),
    }
}

#[cfg(test)]
#[path = "runtime_test.rs"]
mod tests;
