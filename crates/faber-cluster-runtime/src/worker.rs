//! Private CPU execution stores and the prepared-entry worker service.
//!
//! `config.rs` supplies membership, TLS identities, and partition budgets. The coordinator in
//! `runtime.rs` and `client.rs` sends portable CPU images, opaque resource handles, byte ranges,
//! versions, and launch windows; `local.rs` uses the same operations without a socket. This file
//! owns resident allocations, artifact preparation, completion history, transfers, and execution.
//! Source analysis and partition/access planning are upstream; the CPU image loader reconstructs
//! and validates executable device-form MIR rather than recompiling Faber source here.
//!
//! Each partition has a private runtime. A launch removes it from shared state, runs outside
//! the state mutex, then returns it before committing versions and completion. Within a batch,
//! work is FIFO per partition, with one launch per partition in each concurrent execution wave.
//! Handles are checked against the configured worker incarnation and allocation generation;
//! reads require exact range versions, and writes cannot roll versions back. Completion zero
//! is an always-ready dependency sentinel, not an executable event; retired IDs cannot be reused.
//!
//! Network callers arrive through an admitted, role-checked mTLS channel; local requests still
//! undergo envelope validation. Errors preserve protocol fault categories where available.
//! Ordinary network operations can return a fault without closing the session; batch failure
//! is terminal, and coordinator-channel failure stops the service. Local dispatch errors close
//! its state. Effects are not transactional: bytes, reservations, or earlier launches can remain
//! changed when a later step fails, so callers must not assume retry safety.
//!
//! Effects include CPU worker threads, private memory, certificate/key and executable reads,
//! listening and outbound peer sockets, and stderr status/fault reports. Shutdown is best-effort;
//! runtime release failures are logged. `run_worker` is reached through `run_worker_file` in
//! `mod.rs`; `LocalWorker` is the in-process entry point used by `local.rs`.

use super::config::{ClusterWorkerConfig, PartitionConfig, WorkerDeviceKind, executable_digest};
use super::partition_table::PartitionTable;
use faber_device_runtime::device::cpu_engine::{CpuImage, CpuLaneEngine};
use radix_device_cluster as wire;
use radix_device_core::{
    HostError,
    backend::{DeviceBackend, DeviceClass},
    device_handle::DeviceHandle,
    discovery::{DeviceCapabilities, DeviceHealth},
    error::{E_DEVICE_OUT_OF_MEMORY, E_DEVICE_UNSUPPORTED, E_DEVICE_UNSUPPORTED_NOT_YET},
    partition::{
        DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
    },
    policy::BudgetRequest,
    registry::{DeviceRegistry, DeviceSelection},
    runtime::{
        Arg, BUFFER_BINDING_ALIGNMENT_BYTES, BufferWindow, DeviceRuntime, LaunchGeometry,
        LaunchWindow, ModuleId, ModuleSource, PeerEndpoint, PeerLinkClass, StreamEvent,
    },
};
use radix_device_cpu::CpuRuntime;
use radix_device_cuda::{
    CudaDeviceInfo, CudaRuntime, E_CUDA_CONTEXT_LOST, FakeCudaDriver, system_runtime,
};
#[cfg(target_os = "macos")]
use radix_device_metal::{MetalRuntime, SharedMetalContext, SystemMetalDriver, system_devices};
use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{
    Arc, Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::Duration;
use wire::artifact::ArtifactAssembler;
use wire::resources::ResourceTable;
use wire::transport::PeerAuthorization;
use wire::{
    ArtifactId, Channel, ChannelRole, CompletionId, Digest, Envelope, FaultCode, Identity, Message,
    PeerTarget, RemoteHandle, RequestId, Version,
};

/// Local error text plus an optional protocol or explicit wire fault category.
/// Converting plain text loses category information; operation-specific fallbacks cover that case.
#[derive(Debug)]
pub(super) struct WorkerError {
    /// Detail for stderr or the local caller; not included in a wire `Fault` response.
    message: String,
    /// Original protocol failure, or `None` for runtime and other text-only failures.
    protocol: Option<wire::ProtocolError>,
    /// Explicit wire fault classification (for example `FaultCode::ContextLost`).
    fault: Option<FaultCode>,
    /// Optional logical call identifier attributed to this fault (for example `SubmitGpuBatch`).
    logical_call: Option<u64>,
}

impl WorkerError {
    /// Construct a text-only failure whose wire category must come from its operation.
    fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            protocol: None,
            fault: None,
            logical_call: None,
        }
    }

    /// Construct a failure carrying an explicit wire fault code and optional logical call ID.
    fn with_fault(message: impl Into<String>, fault: FaultCode, logical_call: Option<u64>) -> Self {
        Self {
            message: message.into(),
            protocol: None,
            fault: Some(fault),
            logical_call,
        }
    }

    /// Attach a logical call identifier when this error is not already attributed.
    fn with_logical_call(mut self, logical_call: u64) -> Self {
        if self.logical_call.is_none() {
            self.logical_call = Some(logical_call);
        }
        self
    }

    /// Prefer an explicit fault or preserved protocol category over the caller's fallback.
    fn fault_code(&self, fallback: FaultCode) -> FaultCode {
        self.fault
            .or_else(|| self.protocol.map(protocol_fault_code))
            .unwrap_or(fallback)
    }

    /// Whether this error indicates a poisoned GPU device context requiring terminal shutdown.
    fn is_context_lost(&self) -> bool {
        self.fault == Some(FaultCode::ContextLost)
    }

    /// Keep contextual text without losing the protocol reason used by network callers.
    fn with_protocol(message: impl Into<String>, protocol: wire::ProtocolError) -> Self {
        Self {
            message: message.into(),
            protocol: Some(protocol),
            fault: None,
            logical_call: None,
        }
    }

    /// Map a native `DeviceRuntime` `HostError`, preserving `E_CUDA_CONTEXT_LOST` and OOM.
    fn from_host(context: &str, error: HostError) -> Self {
        let fault = if error.code == E_CUDA_CONTEXT_LOST {
            Some(FaultCode::ContextLost)
        } else if error.code == E_DEVICE_OUT_OF_MEMORY {
            Some(FaultCode::Budget)
        } else {
            None
        };
        Self {
            message: format!("{context}: {error:?}"),
            protocol: None,
            fault,
            logical_call: None,
        }
    }

    /// Wrap a resource-table refusal, preserving stale-handle and budget classifications.
    fn resource(error: wire::ProtocolError) -> Self {
        Self::with_protocol(format!("worker resource: {error:?}"), error)
    }
}

impl From<String> for WorkerError {
    fn from(message: String) -> Self {
        Self::message(message)
    }
}

impl From<&str> for WorkerError {
    fn from(message: &str) -> Self {
        Self::message(message)
    }
}

impl From<wire::ProtocolError> for WorkerError {
    fn from(error: wire::ProtocolError) -> Self {
        Self {
            message: format!("worker protocol: {error:?}"),
            protocol: Some(error),
            fault: None,
            logical_call: None,
        }
    }
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// Map detailed protocol errors onto the smaller wire fault vocabulary, without parsing text.
fn protocol_fault_code(error: wire::ProtocolError) -> FaultCode {
    match error {
        wire::ProtocolError::Range
        | wire::ProtocolError::Duplicate
        | wire::ProtocolError::Malformed => FaultCode::Malformed,
        wire::ProtocolError::Version
        | wire::ProtocolError::Build
        | wire::ProtocolError::Device
        | wire::ProtocolError::Capability
        | wire::ProtocolError::Identity
        | wire::ProtocolError::Session
        | wire::ProtocolError::NotAdmitted => FaultCode::Admission,
        wire::ProtocolError::Budget => FaultCode::Budget,
        wire::ProtocolError::StaleHandle => FaultCode::StaleHandle,
        wire::ProtocolError::Digest | wire::ProtocolError::NotPrepared => FaultCode::Artifact,
        wire::ProtocolError::Dependency => FaultCode::Dependency,
        wire::ProtocolError::Closed => FaultCode::Cancelled,
    }
}

/// Select allocation-relative bytes whose version a binding must match and may later advance.
///
/// Read-only bindings cover the whole bound view and must have no `write_bytes`. Writable
/// bindings require a nonempty verified write subrange relative to that view; halos outside it
/// are not stamped as written. This checks the subrange and offset arithmetic, not the handle's
/// allocation bounds or the provenance of the upstream access facts. Invalid combinations,
/// out-of-view ranges, and overflow return text errors.
fn binding_version_range(binding: &wire::BufferBinding) -> Result<(u64, u64), String> {
    match (binding.writable, binding.write_bytes) {
        (false, None) => Ok((binding.byte_offset, binding.byte_len)),
        (true, Some(range))
            if range.len > 0
                && range.end().map_err(|error| error.to_string())? <= binding.byte_len =>
        {
            let offset = binding
                .byte_offset
                .checked_add(range.start)
                .ok_or("binding write offset overflow")?;
            Ok((offset, range.len))
        }
        _ => Err("binding has no valid verified write byte range".to_owned()),
    }
}

/// Worker-resident version for one half-open, allocation-relative byte interval.
struct VersionSpan {
    /// First covered byte, inclusive.
    start: u64,
    /// First uncovered byte, exclusive.
    end: u64,
    /// Exact data version required by readers of this interval; zero is the initial version.
    version: Version,
}
/// Native storage and range-version coverage behind one opaque remote handle.
struct Allocation {
    /// Configured private partition that owns `native`.
    partition: u32,
    /// Worker-local device handle; never supplied by the coordinator as a native address.
    native: DeviceHandle,
    /// Sorted, non-overlapping full coverage, initially one span at version zero.
    /// Successful writes split it and merge adjacent equal versions.
    versions: Vec<VersionSpan>,
}
/// Imported image or GPU module source plus its per-partition module namespace.
struct Prepared {
    /// Strong owner for CPU portable images; `None` for GPU `ModuleSource` artifacts.
    _image: Option<Arc<CpuImage>>,
    /// Stable sorted entry names; a CPU launch's numeric entry indexes this vector.
    entries: Vec<String>,
    /// Module IDs are native to each partition runtime, not interchangeable across partitions.
    modules: BTreeMap<u32, ModuleId>,
}
/// In-progress artifact upload; not executable until its digest and payload are validated.
struct Upload {
    /// Enforces contiguous chunks, the declared byte count, and final content digest.
    assembler: ArtifactAssembler,
    /// Bytes successfully accepted so far; triggers preparation when equal to `bytes`.
    received: u64,
    /// Declared total byte length, fixed by the initial `Prepare` request.
    bytes: u64,
}
/// Continuation identity for a peer upload after its first non-final chunk.
/// Bytes and versions are written as chunks arrive; only the final chunk publishes completion.
struct PeerUpload {
    /// All continuation chunks must target this same remote allocation.
    destination: RemoteHandle,
    /// All chunks in the transfer must publish this version.
    version: Version,
    /// Required allocation-relative offset of the next chunk, in bytes.
    next_offset: u64,
}
/// Continuation identity for a multi-destination broadcast peer upload.
struct BroadcastPeerUpload {
    /// Ordered local target slices receiving the incoming payload.
    destinations: Vec<PeerTarget>,
    /// Version stamped onto all destination slices.
    version: Version,
    /// Chunk-relative starting offset of the first chunk in this transfer.
    start_offset: u64,
    /// Required chunk-relative offset of the next incoming chunk.
    next_offset: u64,
}
/// Source interval protected while an outgoing peer snapshot is awaiting acknowledgement.
/// Multiple identical leases are allowed; each snapshot must relinquish only its own lease.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ReadLease {
    /// Full remote handle identity, including incarnation and generation.
    handle: RemoteHandle,
    /// Allocation-relative first protected byte.
    offset: u64,
    /// Nonzero protected byte length; disjoint writes to the allocation remain possible.
    bytes: u64,
}
/// Shared session state; callers serialize access with the surrounding mutex.
///
/// A missing configured runtime means it is checked out for a launch. Completion membership
/// records only successfully committed operations, not pending work or implicit dependencies.
/// Mutex poisoning is recovered by callers; it does not itself restore partially changed state.
struct WorkerState {
    /// Validated immutable membership and private partition policy for this session.
    config: ClusterWorkerConfig,
    /// Discovered per-partition hardware descriptors reported in `Admitted` for GPU workers.
    partition_descriptors: Vec<wire::PartitionDescriptor>,
    /// Intra-worker pairwise link classes (`Peer` / `SameDevice` / `HostStaged`) probed at startup.
    local_links: BTreeMap<(u32, u32), PeerLinkClass>,
    /// Accumulated traffic/execution counters and bounded launch log, augmented by `snapshot`.
    stats: wire::WorkerStats,
    /// Committed launch counts keyed by configured partition ID; an absent entry means zero.
    partition_completed: BTreeMap<u32, u64>,
    /// Entry counters `(launches, global lanes)` keyed by partition and resolved entry name.
    /// Preparation can create a zero-count entry before execution succeeds.
    entry_completed: BTreeMap<(u32, String), (u64, u64)>,
    /// Session-local CPU image resolver shared by all private CPU runtimes.
    engine: Arc<CpuLaneEngine>,
    /// Explicit partition runtime checkout/checkin and deferred-release table.
    runtimes: PartitionTable<Box<dyn DeviceRuntime>, DeviceHandle>,
    /// Identity-, generation-, count-, range-, and total-byte-budget-checked remote allocations.
    resources: ResourceTable<Allocation>,
    /// Artifact IDs reserved for incomplete uploads, disjoint from `prepared` on success paths.
    uploads: BTreeMap<ArtifactId, Upload>,
    /// Executable imported artifacts, retained until the session closes.
    prepared: BTreeMap<ArtifactId, Prepared>,
    /// Explicitly completed operations plus sentinel zero; retirement clears all nonzero IDs.
    completed: BTreeSet<CompletionId>,
    /// Condition variable notified whenever a completion finishes or the worker closes, so
    /// autonomous `BeginCollectivePlan` threads wake immediately when peer transfers land.
    completion_notify: Arc<Condvar>,
    /// Unsynced GPU partitions that produced each asynchronous completion ID.
    /// Stream events are recorded lazily only when a cross-partition wait is actually issued.
    gpu_completion_partitions: BTreeMap<CompletionId, Vec<u32>>,
    /// Live cross-partition `StreamEvent`s recorded per producer partition, released on sync.
    pending_gpu_events: BTreeMap<u32, Vec<StreamEvent>>,
    /// Reserved IDs, including those later completed or left reserved by an active operation.
    used_completions: BTreeSet<CompletionId>,
    /// Inclusive high-water mark below which no new completion may be reserved.
    retired_through: CompletionId,
    /// Incomplete incoming single-destination peer streams keyed by their reserved completion ID.
    peer_uploads: BTreeMap<CompletionId, PeerUpload>,
    /// Incomplete incoming multi-destination peer broadcast streams keyed by completion ID.
    broadcast_peer_uploads: BTreeMap<CompletionId, BroadcastPeerUpload>,
    /// Persistent pooled mTLS peer channels reused across steps (`1` handshake per remote worker).
    peer_pool: Arc<PeerChannelPool>,
    /// Outgoing snapshot source intervals; overlaps block writes and any lease blocks release.
    leased: Vec<ReadLease>,
    /// Aggregate bytes retained by outgoing snapshots until their guards are dropped.
    inflight_snapshot_bytes: u64,
    /// True when one or more Metal partitions hold lazily-encoded uncommitted command buffers
    /// that should be submitted together before blocking on any single partition.
    metal_pending_submit: bool,
    /// Terminal dispatch gate, set by cleanup even if native releases reported failures.
    closed: bool,
}

impl Allocation {
    /// Require continuous coverage at exactly `version` for `[offset, offset + bytes)`.
    ///
    /// Callers first validate a nonzero in-allocation range through the resource table. This
    /// checks version coverage only and returns a detailed mismatch or overflow error without
    /// mutation. A newer resident version does not satisfy a request for an older snapshot.
    fn require_version(&self, offset: u64, bytes: u64, version: Version) -> Result<(), String> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "version range overflows".to_owned())?;
        let mut position = offset;
        for span in &self.versions {
            if span.end <= position {
                continue;
            }
            if span.start > position || span.version != version {
                return Err(format!(
                    "resident byte range has a stale version: requested {offset}..{end} version {}, first mismatch {}..{} version {}, covered through {position}",
                    version.0, span.start, span.end, span.version.0
                ));
            }
            position = span.end.min(end);
            if position == end {
                return Ok(());
            }
        }
        Err(format!(
            "resident byte range has a stale version: requested {offset}..{end} version {}, no coverage after {position}",
            version.0
        ))
    }
    /// Replace version coverage for a caller-validated, nonempty allocation-relative range.
    ///
    /// Preserves untouched prefixes/suffixes and coalesces adjacent equal versions. Only end
    /// overflow is checked here; bounds and rollback prevention belong to `write` or launch
    /// validation. The caller must publish metadata only after the native effect succeeds.
    fn set_version(&mut self, offset: u64, bytes: u64, version: Version) -> Result<(), String> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "version range overflows".to_owned())?;
        let mut next = Vec::new();
        for span in self.versions.drain(..) {
            if span.end <= offset || span.start >= end {
                next.push(span);
                continue;
            }
            if span.start < offset {
                next.push(VersionSpan {
                    start: span.start,
                    end: offset,
                    version: span.version,
                });
            }
            if span.end > end {
                next.push(VersionSpan {
                    start: end,
                    end: span.end,
                    version: span.version,
                });
            }
        }
        next.push(VersionSpan {
            start: offset,
            end,
            version,
        });
        next.sort_by_key(|span| span.start);
        let mut merged: Vec<VersionSpan> = Vec::new();
        for span in next {
            if let Some(last) = merged.last_mut()
                && last.end == span.start
                && last.version == span.version
            {
                last.end = span.end;
                continue;
            }
            merged.push(span);
        }
        self.versions = merged;
        Ok(())
    }
}

fn descriptor_from_capabilities(
    partition_id: u32,
    memory_bytes: u64,
    capabilities: &DeviceCapabilities,
) -> wire::PartitionDescriptor {
    wire::PartitionDescriptor {
        id: partition_id,
        memory_bytes,
        compute_major: capabilities.compute_capability.major,
        compute_minor: capabilities.compute_capability.minor,
        sm_count: capabilities.sm_count,
        max_threads_per_workgroup: capabilities.max_threads_per_workgroup.max(1),
        shared_memory_min_bytes: capabilities.workgroup_shared_memory_min_bytes,
        shared_memory_max_bytes: capabilities
            .workgroup_shared_memory_max_bytes
            .max(capabilities.workgroup_shared_memory_min_bytes),
        collective_width: capabilities.collective_width.max(1),
        unified_memory: capabilities.unified_memory,
        supports_fp16: capabilities.dtype_surface.f16,
        supports_bf16: capabilities.dtype_surface.bf16,
        supports_fp64: capabilities.dtype_surface.f64,
    }
}

fn fake_cuda_devices(config: &ClusterWorkerConfig) -> Vec<CudaDeviceInfo> {
    let device_count = config
        .partitions
        .iter()
        .enumerate()
        .map(|(index, partition)| {
            partition
                .device_ordinal
                .unwrap_or(u32::try_from(index).unwrap_or(0))
        })
        .max()
        .map_or(1, |max| max.saturating_add(1));
    let min_total_bytes = config
        .partitions
        .iter()
        .map(|partition| partition.budget_bytes)
        .max()
        .unwrap_or(1 << 20)
        .max(16 * 1024 * 1024 * 1024);
    (0..device_count)
        .map(|ordinal| CudaDeviceInfo {
            ordinal,
            name: format!("Fake CUDA GPU {ordinal}"),
            uuid: format!("fake-cuda-{}-{ordinal:04}", config.worker.0),
            total_bytes: min_total_bytes,
            compute_capability: (9, 0),
            sm_count: 132,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 232_448,
            warp_size: 32,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        })
        .collect()
}

#[cfg(target_os = "macos")]
struct WorkerMetalPool {
    devices: Vec<radix_device_metal::MetalDeviceInfo>,
    contexts: BTreeMap<u64, (SharedMetalContext, usize)>,
}

#[cfg(target_os = "macos")]
impl WorkerMetalPool {
    fn open_driver(
        &mut self,
        target_ordinal: u32,
        total_partitions: u32,
    ) -> Result<SystemMetalDriver, String> {
        let info = self
            .devices
            .get(target_ordinal as usize)
            .ok_or_else(|| format!("Metal device ordinal {target_ordinal} is absent"))?;
        let registry_id = info.registry_id;
        let entry = match self.contexts.entry(registry_id) {
            std::collections::btree_map::Entry::Occupied(occupied) => occupied.into_mut(),
            std::collections::btree_map::Entry::Vacant(vacant) => {
                let ctx = SharedMetalContext::open_for_partitions(registry_id, total_partitions)
                    .map_err(|error| format!("worker Metal open: {error:?}"))?;
                vacant.insert((ctx, 0))
            }
        };
        let slot = entry.1;
        entry.1 = entry.1.saturating_add(1);
        Ok(SystemMetalDriver::open_shared(&entry.0, slot))
    }
}

fn open_gpu_partition(
    config: &ClusterWorkerConfig,
    partition: &PartitionConfig,
    local_index: usize,
    #[cfg(target_os = "macos")] metal_pool: &mut Option<WorkerMetalPool>,
) -> Result<(Box<dyn DeviceRuntime>, wire::PartitionDescriptor), String> {
    let target_ordinal = partition
        .device_ordinal
        .unwrap_or_else(|| match config.device {
            WorkerDeviceKind::Metal => 0,
            WorkerDeviceKind::Cuda | WorkerDeviceKind::FakeCuda | WorkerDeviceKind::Cpu => {
                u32::try_from(local_index).unwrap_or(u32::MAX)
            }
        });
    let (mut runtime, device_class): (Box<dyn DeviceRuntime>, DeviceClass) = match config.device {
        WorkerDeviceKind::Cuda => (
            Box::new(system_runtime()),
            DeviceClass::Backend(DeviceBackend::Cuda),
        ),
        WorkerDeviceKind::FakeCuda => (
            Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
                fake_cuda_devices(config),
            ))),
            DeviceClass::Backend(DeviceBackend::Cuda),
        ),
        WorkerDeviceKind::Metal => {
            #[cfg(target_os = "macos")]
            {
                let total_partitions = u32::try_from(config.partitions.len()).unwrap_or(1);
                let pool = metal_pool.get_or_insert_with(|| WorkerMetalPool {
                    devices: system_devices(),
                    contexts: BTreeMap::new(),
                });
                let driver = pool.open_driver(target_ordinal, total_partitions)?;
                (
                    Box::new(MetalRuntime::new(driver)),
                    DeviceClass::Backend(DeviceBackend::Metal),
                )
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err("Metal worker backend is only supported on macOS".to_owned());
            }
        }
        WorkerDeviceKind::Cpu => {
            return Err("internal error: CPU partition passed to GPU opener".to_owned());
        }
    };
    let snapshot = runtime
        .discover()
        .map_err(|error| format!("worker GPU discovery: {error:?}"))?;
    let entry = snapshot
        .devices()
        .values()
        .find(|entry| {
            entry.ordinal.get() == target_ordinal && matches!(entry.health, DeviceHealth::Healthy)
        })
        .ok_or_else(|| {
            format!(
                "healthy GPU device ordinal {target_ordinal} not found for partition {}",
                partition.id
            )
        })?;
    if entry.memory.api_total_bytes > 0 && partition.budget_bytes > entry.memory.api_total_bytes {
        return Err(format!(
            "partition {} budget {} B exceeds device ordinal {target_ordinal} memory {} B",
            partition.id, partition.budget_bytes, entry.memory.api_total_bytes
        ));
    }
    let safe_limit = entry.memory.api_total_bytes.max(partition.budget_bytes);
    let virtual_device = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(u64::from(partition.id)),
        device_class,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities.clone(),
        MemoryBudget::new(partition.budget_bytes),
        SafePhysicalLimit::new(safe_limit),
    )
    .map_err(|error| format!("worker GPU partition admission: {error:?}"))?;
    runtime
        .open_partition(&virtual_device)
        .map_err(|error| format!("worker GPU open_partition: {error:?}"))?;
    let descriptor =
        descriptor_from_capabilities(partition.id, partition.budget_bytes, &entry.capabilities);
    Ok((runtime, descriptor))
}

impl WorkerState {
    /// Validate configuration and open one budgeted native runtime per private partition.
    ///
    /// Supports CPU, CUDA, Metal, and `FakeCuda` workers. For multi-partition GPU workers,
    /// probes and enables pairwise intra-worker peer access (`cuCtxEnablePeerAccess` on CUDA,
    /// `FABRIC` on `FakeCuda`) across all local partition pairs during startup.
    fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        config.validate()?;
        let engine = Arc::new(CpuLaneEngine::default());
        let mut runtimes = PartitionTable::default();
        let mut partition_descriptors = Vec::new();
        #[cfg(target_os = "macos")]
        let mut metal_pool: Option<WorkerMetalPool> = None;
        for (local_index, partition) in config.partitions.iter().enumerate() {
            match config.device {
                WorkerDeviceKind::Cpu => {
                    let threads = NonZeroUsize::new(
                        usize::try_from(partition.threads)
                            .map_err(|_| "worker thread count overflows")?,
                    )
                    .ok_or_else(|| "zero worker threads".to_owned())?;
                    let mut registry = DeviceRegistry::new();
                    registry.register(Box::new(CpuRuntime::new(engine.clone(), threads)));
                    let opened = registry
                        .open_workers(
                            DeviceSelection::Class(DeviceClass::Cpu),
                            BudgetRequest::Declared(partition.budget_bytes),
                            NonZeroU32::new(partition.threads),
                        )
                        .map_err(|error| format!("worker CPU admission: {error:?}"))?;
                    runtimes.insert_idle(partition.id, opened.runtime);
                }
                WorkerDeviceKind::Cuda | WorkerDeviceKind::Metal | WorkerDeviceKind::FakeCuda => {
                    let (runtime, descriptor) = open_gpu_partition(
                        &config,
                        partition,
                        local_index,
                        #[cfg(target_os = "macos")]
                        &mut metal_pool,
                    )?;
                    runtimes.insert_idle(partition.id, runtime);
                    partition_descriptors.push(descriptor);
                }
            }
        }
        // Probe intra-worker peer links across all local CUDA/FakeCuda pairs (enables NVLink
        // P2P on CUDA). Metal partitions classify same-ordinal pairs in-memory on the coordinator
        // and execute intra-worker copies locally over unified memory without O(K^2) probes.
        let mut local_links = BTreeMap::new();
        if config.device.is_gpu()
            && config.device != WorkerDeviceKind::Metal
            && config.partitions.len() > 1
        {
            let endpoints: Vec<(u32, Option<PeerEndpoint>)> = config
                .partitions
                .iter()
                .map(|partition| {
                    let endpoint = runtimes
                        .get_idle(partition.id)
                        .and_then(|runtime| runtime.peer_endpoint());
                    (partition.id, endpoint)
                })
                .collect();
            for &(from_id, from_endpoint) in &endpoints {
                for &(to_id, to_endpoint) in &endpoints {
                    if from_id == to_id {
                        continue;
                    }
                    let class = match (from_endpoint, to_endpoint) {
                        (Some(source), Some(_)) => {
                            if let Some(target_runtime) = runtimes.get_idle_mut(to_id) {
                                target_runtime
                                    .link_to(source)
                                    .map_err(|error| format!("worker peer link probe: {error:?}"))?
                            } else {
                                PeerLinkClass::HostStaged
                            }
                        }
                        _ => PeerLinkClass::HostStaged,
                    };
                    local_links.insert((from_id, to_id), class);
                }
            }
        }
        let budget = config
            .partitions
            .iter()
            .try_fold(0u64, |sum, partition| {
                sum.checked_add(partition.budget_bytes)
            })
            .ok_or_else(|| "worker byte budget overflows".to_owned())?;
        let resources = ResourceTable::new(
            config.job,
            config.session,
            config.identity(),
            budget,
            wire::MAX_COLLECTION_ITEMS,
        )
        .map_err(|error| format!("worker resources: {error:?}"))?;
        Ok(Self {
            stats: wire::WorkerStats {
                worker: config.worker,
                incarnation: config.incarnation,
                process_id: std::process::id(),
                ..wire::WorkerStats::default()
            },
            config,
            partition_descriptors,
            local_links,
            partition_completed: BTreeMap::new(),
            entry_completed: BTreeMap::new(),
            engine,
            runtimes,
            resources,
            uploads: BTreeMap::new(),
            prepared: BTreeMap::new(),
            completed: BTreeSet::from([CompletionId(0)]),
            completion_notify: Arc::new(Condvar::new()),
            gpu_completion_partitions: BTreeMap::new(),
            pending_gpu_events: BTreeMap::new(),
            used_completions: BTreeSet::new(),
            retired_through: CompletionId(0),
            peer_uploads: BTreeMap::new(),
            broadcast_peer_uploads: BTreeMap::new(),
            peer_pool: Arc::new(PeerChannelPool::default()),
            leased: Vec::new(),
            inflight_snapshot_bytes: 0,
            metal_pending_submit: false,
            closed: false,
        })
    }

    /// Build this worker's admission payload carrying real discovered GPU descriptors
    /// and probed intra-worker non-peer (`HostStaged`) partition pairs.
    fn admission_for(&self, identity: Identity, build: Digest) -> Result<wire::Admission, String> {
        let (descriptors, non_peer_pairs) =
            if self.config.device.is_gpu() && identity.role == ChannelRole::Worker {
                let non_peer_pairs: Vec<(u32, u32)> = self
                    .local_links
                    .iter()
                    .filter(|&(&(src, dst), &class)| src != dst && !class.is_device_to_device())
                    .map(|(&pair, _)| pair)
                    .collect();
                (self.partition_descriptors.clone(), non_peer_pairs)
            } else {
                (Vec::new(), Vec::new())
            };
        let mut admission = self
            .config
            .admission_with_descriptors(identity, build, descriptors)?;
        admission.non_peer_pairs = non_peer_pairs;
        Ok(admission)
    }

    /// Publish a previously reserved ID once, subject to the bounded completion table.
    /// Retired, unreserved, repeated IDs or a full table fail without publishing the event.
    fn complete(&mut self, completion: CompletionId) -> Result<(), String> {
        if completion <= self.retired_through
            || !self.used_completions.contains(&completion)
            || self.completed.contains(&completion)
            || self.completed.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("completion was repeated or completion budget exhausted".to_owned());
        }
        self.completed.insert(completion);
        self.completion_notify.notify_all();
        Ok(())
    }
    /// Verify an ID is above the retirement watermark, unused, and within the completion budget
    /// without mutating `used_completions`.
    fn check_completion_available(&self, completion: CompletionId) -> Result<(), String> {
        if completion <= self.retired_through
            || self.used_completions.contains(&completion)
            || self.completed.contains(&completion)
            || self.used_completions.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("completion was retired, repeated or exceeded its budget".to_owned());
        }
        Ok(())
    }
    /// Consume an unused ID above the retirement watermark before beginning its operation.
    /// Fails on reuse, retirement, or table exhaustion.
    fn reserve_completion(&mut self, completion: CompletionId) -> Result<(), String> {
        self.check_completion_available(completion)?;
        self.used_completions.insert(completion);
        Ok(())
    }
    /// Roll back an uncompleted reservation after a pre-execution or recoverable failure so
    /// subsequent `RetireCompleted` barriers are not poisoned by an unexecuted ID.
    fn unreserve_completion(&mut self, completion: CompletionId) {
        if !self.completed.contains(&completion) {
            self.used_completions.remove(&completion);
        }
    }
    /// Forget completion history only at a drained barrier and advance the reuse watermark.
    ///
    /// Every runtime must be returned, every reserved operation completed at or below
    /// `through`, and all peer uploads and outgoing snapshot leases drained. A backward
    /// watermark or any unmet condition is an error. Success retains only completed sentinel
    /// zero; retired nonzero IDs no longer satisfy dependencies, even if they once completed.
    fn retire_completed(&mut self, through: CompletionId) -> Result<(), String> {
        if through < self.retired_through
            || !self.runtimes.all_idle()
            || !self.peer_uploads.is_empty()
            || !self.broadcast_peer_uploads.is_empty()
            || !self.leased.is_empty()
            || self.inflight_snapshot_bytes != 0
            || self
                .used_completions
                .iter()
                .any(|id| *id > through || !self.completed.contains(id))
        {
            return Err("completion retirement requires a drained global barrier".to_owned());
        }
        self.sync_all_pending_gpu_events()?;
        self.completed.clear();
        self.completed.insert(CompletionId(0));
        self.used_completions.clear();
        self.retired_through = through;
        Ok(())
    }

    /// Non-blockingly commit all lazily-encoded Metal command buffers across idle partitions
    /// so the GPU executes them concurrently before any per-partition sync/read blocks.
    fn submit_pending_metal_partitions(&mut self) -> Result<(), WorkerError> {
        if self.config.device != WorkerDeviceKind::Metal || !self.metal_pending_submit {
            return Ok(());
        }
        self.metal_pending_submit = false;
        for (_, runtime) in self.runtimes.iter_idle_mut() {
            runtime
                .submit()
                .map_err(|error| WorkerError::from_host("worker Metal batch submit", error))?;
        }
        Ok(())
    }

    /// Track which unsynced GPU partitions produced `completion` so downstream cross-partition
    /// waits or host observations can order against them without eagerly allocating a `CUevent`
    /// for every pipelined launch.
    fn record_gpu_completion(&mut self, completion: CompletionId, partitions: &[u32]) {
        if !self.config.device.is_gpu() || partitions.is_empty() {
            return;
        }
        self.gpu_completion_partitions
            .insert(completion, partitions.to_vec());
    }

    /// Establish device-side ordering on `consumer_partition`'s stream for all GPU dependencies
    /// produced on other partitions (same-partition dependencies are already FIFO-ordered).
    ///
    /// Records stream events lazily on demand here rather than on every launch; falls back to
    /// host synchronization only when the backend explicitly reports stream events unsupported.
    fn wait_gpu_dependencies_on_stream(
        &mut self,
        consumer_partition: u32,
        waits: &[CompletionId],
    ) -> Result<(), WorkerError> {
        if !self.config.device.is_gpu() {
            return Ok(());
        }
        let mut prod_parts = BTreeSet::new();
        for &wait_id in waits {
            if let Some(parts) = self.gpu_completion_partitions.get(&wait_id) {
                for &prod_part in parts {
                    if prod_part != consumer_partition {
                        prod_parts.insert(prod_part);
                    }
                }
            }
        }
        for prod_part in prod_parts {
            match self.runtime(prod_part)?.record_event() {
                Ok(event) => {
                    self.pending_gpu_events
                        .entry(prod_part)
                        .or_default()
                        .push(event);
                    match self.runtime(consumer_partition)?.wait_event(event) {
                        Ok(()) => {}
                        Err(error)
                            if error.code == E_DEVICE_UNSUPPORTED
                                || error.code == E_DEVICE_UNSUPPORTED_NOT_YET =>
                        {
                            self.runtime(prod_part)?.sync().map_err(|sync_err| {
                                WorkerError::from_host("worker dependency sync", sync_err)
                            })?;
                            self.release_gpu_events_for_partition(prod_part);
                        }
                        Err(error) => {
                            return Err(WorkerError::from_host("worker wait_event", error));
                        }
                    }
                }
                Err(error)
                    if error.code == E_DEVICE_UNSUPPORTED
                        || error.code == E_DEVICE_UNSUPPORTED_NOT_YET =>
                {
                    self.runtime(prod_part)?.sync().map_err(|sync_err| {
                        WorkerError::from_host("worker dependency sync", sync_err)
                    })?;
                    self.release_gpu_events_for_partition(prod_part);
                }
                Err(error) => {
                    return Err(WorkerError::from_host("worker record_event", error));
                }
            }
        }
        Ok(())
    }

    /// Ensure any asynchronous GPU stream that produced `wait_id` has completed before
    /// host observation (`Read`, `ReduceI32`, or outgoing peer snapshot).
    fn sync_gpu_dependency(&mut self, wait_id: CompletionId) -> Result<(), WorkerError> {
        if !self.config.device.is_gpu() {
            return Ok(());
        }
        self.submit_pending_metal_partitions()?;
        let partitions: Vec<u32> = self
            .gpu_completion_partitions
            .get(&wait_id)
            .cloned()
            .unwrap_or_default();
        for part in partitions {
            self.runtime(part)?
                .sync()
                .map_err(|error| WorkerError::from_host("worker dependency sync", error))?;
            self.release_gpu_events_for_partition(part);
        }
        Ok(())
    }

    /// Synchronize and release all remaining tracked GPU events at a global retirement barrier.
    fn sync_all_pending_gpu_events(&mut self) -> Result<(), String> {
        self.submit_pending_metal_partitions()
            .map_err(|error| error.message)?;
        let mut partitions: BTreeSet<u32> = self
            .gpu_completion_partitions
            .values()
            .flatten()
            .copied()
            .collect();
        partitions.extend(self.pending_gpu_events.keys().copied());
        for part in partitions {
            self.runtime(part)?
                .sync()
                .map_err(|error| format!("worker retire sync: {error:?}"))?;
            self.release_gpu_events_for_partition(part);
        }
        self.release_all_gpu_events();
        Ok(())
    }

    /// Release all tracked GPU stream events belonging to a partition whose stream just synced.
    fn release_gpu_events_for_partition(&mut self, partition: u32) {
        self.gpu_completion_partitions.retain(|_, parts| {
            parts.retain(|&part| part != partition);
            !parts.is_empty()
        });
        if let Some(events) = self.pending_gpu_events.remove(&partition)
            && let Some(runtime) = self.runtimes.get_idle_mut(partition)
        {
            for event in events {
                runtime.release_event(event);
            }
        }
    }

    /// Best-effort release of all tracked GPU stream events during shutdown or retirement.
    fn release_all_gpu_events(&mut self) {
        self.gpu_completion_partitions.clear();
        for (partition, events) in std::mem::take(&mut self.pending_gpu_events) {
            if let Some(runtime) = self.runtimes.get_idle_mut(partition) {
                for event in events {
                    runtime.release_event(event);
                }
            }
        }
    }
    /// Check that all dependencies are explicitly complete now; this never blocks or queues.
    /// Empty waits succeed. Unknown, pending, and retired nonzero IDs all fail rather than
    /// being inferred ready from numeric order; zero remains the no-dependency sentinel.
    fn wait_for(&self, waits: &[CompletionId]) -> Result<(), String> {
        if waits
            .iter()
            .all(|completion| self.completed.contains(completion))
        {
            Ok(())
        } else {
            Err("dependency has not completed on this worker".to_owned())
        }
    }
    /// Borrow an available private runtime; unknown and currently checked-out IDs both fail.
    fn runtime(&mut self, partition: u32) -> Result<&mut Box<dyn DeviceRuntime>, String> {
        self.runtimes
            .get_idle_mut(partition)
            .ok_or_else(|| "unknown private partition".to_owned())
    }
    /// Resolve an opaque handle and nonzero byte range through the resource table.
    /// Preserves structured closed-session, stale-identity/generation, and range failures.
    fn allocation(
        &self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
    ) -> Result<&Allocation, WorkerError> {
        self.resources
            .get(handle, offset, bytes)
            .map_err(WorkerError::resource)
    }
    /// Write resident bytes and stamp only that range after the native write succeeds.
    ///
    /// Rejects invalid handles/ranges, any overlapping outgoing read lease, and rollback of
    /// any intersecting resident span; equal-version overwrites are allowed. The partition
    /// runtime must be available. Native and metadata errors propagate without a rollback
    /// guarantee; the traffic counter advances only after both steps succeed.
    fn write(
        &mut self,
        handle: RemoteHandle,
        offset: u64,
        version: Version,
        data: &[u8],
    ) -> Result<(), WorkerError> {
        let len = u64::try_from(data.len()).map_err(|_| "write length overflows")?;
        if self.overlaps_read_lease(handle, offset, len)? {
            return Err("written byte range overlaps an outgoing peer read lease".into());
        }
        let allocation = self.allocation(handle, offset, len)?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| "write range overflows".to_owned())?;
        if allocation
            .versions
            .iter()
            .any(|span| span.start < end && span.end > offset && span.version.0 > version.0)
        {
            return Err("write would roll a resident byte range back to an older version".into());
        }
        let (partition, native) = (allocation.partition, allocation.native.clone());
        let is_gpu = self.config.device.is_gpu();
        let runtime = self.runtime(partition)?;
        let write_result = if is_gpu {
            runtime.write_async(native, offset, data)
        } else {
            runtime.write(native, offset, data)
        };
        write_result.map_err(|error| WorkerError::from_host("worker write", error))?;
        self.resources
            .get_mut(handle, offset, len)
            .map_err(WorkerError::resource)?
            .set_version(offset, len, version)?;
        self.stats.write_bytes = self.stats.write_bytes.saturating_add(len);
        Ok(())
    }

    /// Zero `[offset, offset + bytes)` on-device in stream order without streaming host zeros.
    fn clear_range(
        &mut self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
        version: Version,
    ) -> Result<(), WorkerError> {
        if self.overlaps_read_lease(handle, offset, bytes)? {
            return Err("cleared byte range overlaps an outgoing peer read lease".into());
        }
        let allocation = self.allocation(handle, offset, bytes)?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "clear range overflows".to_owned())?;
        if allocation
            .versions
            .iter()
            .any(|span| span.start < end && span.end > offset && span.version.0 > version.0)
        {
            return Err("clear would roll a resident byte range back to an older version".into());
        }
        let (partition, native) = (allocation.partition, allocation.native.clone());
        self.runtime(partition)?
            .clear_range(native, offset, bytes)
            .map_err(|error| WorkerError::from_host("worker clear_range", error))?;
        self.resources
            .get_mut(handle, offset, bytes)
            .map_err(WorkerError::resource)?
            .set_version(offset, bytes, version)?;
        Ok(())
    }
    /// Test a checked half-open write interval against this handle's outstanding read leases.
    /// Returns an error on end overflow; disjoint intervals on the same allocation do not clash.
    fn overlaps_read_lease(
        &self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
    ) -> Result<bool, String> {
        let end = offset.checked_add(bytes).ok_or("write range overflows")?;
        Ok(self.leased.iter().any(|lease| {
            lease.handle == handle
                && lease.offset < end
                && offset < lease.offset.saturating_add(lease.bytes)
        }))
    }
    /// Copy a nonzero resident range into owned host bytes after exact-version validation.
    ///
    /// The resource table validates identity, generation, and bounds. A missing runtime,
    /// coverage/version mismatch, or native read error fails without incrementing read bytes.
    /// This does not check a completion dependency: dispatch/transfer callers do that first.
    fn read(
        &mut self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
        version: Version,
    ) -> Result<Vec<u8>, WorkerError> {
        let allocation = self.allocation(handle, offset, bytes)?;
        allocation.require_version(offset, bytes, version)?;
        let (partition, native) = (allocation.partition, allocation.native.clone());
        self.submit_pending_metal_partitions()?;
        let data = self
            .runtime(partition)?
            .read(native, offset, bytes)
            .map_err(|error| WorkerError::from_host("worker read", error))?;
        if self.config.device.is_gpu() {
            self.release_gpu_events_for_partition(partition);
        }
        self.stats.read_bytes = self.stats.read_bytes.saturating_add(bytes);
        Ok(data)
    }

    /// Consume a finished artifact upload, validate its CPU image or GPU module source,
    /// and compile it into every local partition runtime.
    fn prepare(&mut self, id: ArtifactId) -> Result<(), WorkerError> {
        let upload = self
            .uploads
            .remove(&id)
            .ok_or_else(|| "artifact upload is absent".to_owned())?;
        let kind = upload.assembler.spec().kind;
        let declared_entries = upload.assembler.spec().entries.clone();
        let bytes = upload.assembler.finish().map_err(|error| {
            WorkerError::with_protocol(format!("worker artifact: {error:?}"), error)
        })?;
        match kind {
            wire::ArtifactKind::CpuImage => {
                if self.config.device.is_gpu() {
                    return Err("GPU worker refuses CpuImage artifact".into());
                }
                let image = Arc::new(CpuImage::import_portable(&bytes)?);
                let entries = image.entry_names();
                if entries.is_empty() {
                    return Err("portable image admits no CPU entries".into());
                }
                // Portable images carry no native chunk executors, and the CPU device has no interpreted
                // lane fallback: refuse the image by its first kernel rather than run it interpreted.
                if let Some((kernel, reason)) = image.interpreted_kernels().into_iter().next() {
                    return Err(format!(
                        "{}: refusing to run kernel `{kernel}` on the interpreted lane engine: {reason}",
                        faber_device_runtime::exit_status::LANE_INTERPRETER_CODE
                    )
                    .into());
                }
                self.engine.install(&image);
                let source = ModuleSource::new(image.artifact(), entries.clone());
                let mut modules = BTreeMap::new();
                for (partition, runtime) in self.runtimes.iter_idle_mut() {
                    modules.insert(
                        partition,
                        runtime
                            .compile(&source)
                            .map_err(|error| WorkerError::from_host("worker CPU compile", error))?,
                    );
                }
                self.prepared.insert(
                    id,
                    Prepared {
                        _image: Some(image),
                        entries,
                        modules,
                    },
                );
                Ok(())
            }
            wire::ArtifactKind::ModuleSource => {
                if !self.config.device.is_gpu() {
                    return Err("CPU worker refuses GPU ModuleSource artifact".into());
                }
                let text = String::from_utf8(bytes)
                    .map_err(|_| "GPU module source artifact is not valid UTF-8")?;
                let source = ModuleSource::new(text, declared_entries.clone());
                let mut modules = BTreeMap::new();
                for (partition, runtime) in self.runtimes.iter_idle_mut() {
                    modules.insert(
                        partition,
                        runtime
                            .compile(&source)
                            .map_err(|error| WorkerError::from_host("worker GPU compile", error))?,
                    );
                }
                self.prepared.insert(
                    id,
                    Prepared {
                        _image: None,
                        entries: declared_entries,
                        modules,
                    },
                );
                Ok(())
            }
        }
    }

    /// Enqueue an asynchronous GPU kernel launch on its partition stream without calling `sync()`.
    fn enqueue_gpu_launch(&mut self, launch: &wire::GpuLaunch) -> Result<(), WorkerError> {
        if !self.config.device.is_gpu() {
            return Err("GPU launch batch requires a GPU worker".into());
        }
        self.wait_for(&launch.waits)?;
        self.check_completion_available(launch.completion)?;
        let prepared = self
            .prepared
            .get(&launch.artifact)
            .ok_or_else(|| "launch artifact is not prepared".to_owned())?;
        if !prepared.entries.iter().any(|entry| entry == &launch.entry) {
            return Err("launch entry is not declared in prepared module".into());
        }
        let module = *prepared
            .modules
            .get(&launch.partition)
            .ok_or_else(|| "launch partition is absent".to_owned())?;
        if !self.runtimes.is_idle(launch.partition) {
            return Err("unknown private partition".into());
        }
        if !self
            .entry_completed
            .contains_key(&(launch.partition, launch.entry.clone()))
            && self.entry_completed.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("worker entry statistics budget exhausted".into());
        }
        let mut resolved_ids = Vec::with_capacity(launch.args.len());
        let mut pending_writes: Vec<(RemoteHandle, u64, u64, Version)> = Vec::new();
        for arg in &launch.args {
            if let wire::GpuArg::Buffer {
                handle,
                offset_bytes,
                span_bytes,
                write_version,
            } = arg
            {
                if let Some(write_ver) = *write_version {
                    if self.overlaps_read_lease(*handle, *offset_bytes, *span_bytes)? {
                        return Err(
                            "GPU launch write range overlaps an outgoing peer read lease".into(),
                        );
                    }
                    let allocation = self.allocation(*handle, *offset_bytes, *span_bytes)?;
                    if allocation.partition != launch.partition {
                        return Err(
                            "GPU launch binding belongs to another private partition".into()
                        );
                    }
                    let end = offset_bytes
                        .checked_add(*span_bytes)
                        .ok_or_else(|| "GPU launch write range overflows".to_owned())?;
                    if allocation.versions.iter().any(|span| {
                        span.start < end && span.end > *offset_bytes && span.version.0 > write_ver.0
                    }) {
                        return Err(
                            "GPU launch write would roll a resident byte range backward".into()
                        );
                    }
                    if pending_writes
                        .iter()
                        .any(|&(prev_h, prev_off, prev_len, prev_ver)| {
                            prev_h == *handle
                                && prev_off < end
                                && prev_off.saturating_add(prev_len) > *offset_bytes
                                && prev_ver != write_ver
                        })
                    {
                        return Err(
                            "GPU launch has overlapping buffer writes with conflicting versions"
                                .into(),
                        );
                    }
                    pending_writes.push((*handle, *offset_bytes, *span_bytes, write_ver));
                    resolved_ids.push(Some(allocation.native.id));
                } else {
                    let allocation = self.allocation(*handle, *offset_bytes, *span_bytes)?;
                    if allocation.partition != launch.partition {
                        return Err(
                            "GPU launch binding belongs to another private partition".into()
                        );
                    }
                    resolved_ids.push(Some(allocation.native.id));
                }
            } else {
                resolved_ids.push(None);
            }
        }
        self.wait_gpu_dependencies_on_stream(launch.partition, &launch.waits)?;
        let mut args = Vec::with_capacity(launch.args.len());
        for (arg, native_id) in launch.args.iter().zip(resolved_ids) {
            match (arg, native_id) {
                (
                    wire::GpuArg::Buffer {
                        offset_bytes,
                        span_bytes,
                        ..
                    },
                    Some(id),
                ) => args.push(Arg::Buffer {
                    id,
                    offset_bytes: *offset_bytes,
                    span_bytes: *span_bytes,
                }),
                (wire::GpuArg::Bytes(bytes), None) => args.push(Arg::Bytes(bytes.as_slice())),
                _ => return Err("internal GPU launch argument mismatch".into()),
            }
        }
        let geometry = LaunchGeometry::new(launch.grid, launch.block);
        let runtime = self.runtime(launch.partition)?;
        let _launch_id = runtime
            .launch(module, &launch.entry, &args, geometry)
            .map_err(|error| WorkerError::from_host("worker GPU launch", error))?;
        self.reserve_completion(launch.completion)?;
        for (handle, offset_bytes, span_bytes, write_ver) in pending_writes {
            if let Err(error) = self
                .resources
                .get_mut(handle, offset_bytes, span_bytes)
                .map_err(WorkerError::resource)
                .and_then(|alloc| {
                    alloc
                        .set_version(offset_bytes, span_bytes, write_ver)
                        .map_err(WorkerError::from)
                })
            {
                self.unreserve_completion(launch.completion);
                return Err(error);
            }
        }
        self.record_gpu_completion(launch.completion, &[launch.partition]);
        if self.config.device == WorkerDeviceKind::Metal {
            self.metal_pending_submit = true;
        }
        self.complete(launch.completion)?;
        self.stats.completed_launches = self.stats.completed_launches.saturating_add(1);
        let completed = self
            .partition_completed
            .entry(launch.partition)
            .or_default();
        *completed = completed.saturating_add(1);
        let totals = self
            .entry_completed
            .entry((launch.partition, launch.entry.clone()))
            .or_default();
        totals.0 = totals.0.saturating_add(1);
        Ok(())
    }

    /// Perform an intra-worker GPU-to-GPU copy via `copy_from_peer` + stream events
    /// (NVLink `cuMemcpyPeerAsync`, `SameDevice` `cuMemcpyDtoDAsync`, or `FakeCuda` `FABRIC`),
    /// falling back to `read` + `write_async` only for `HostStaged` pairs (e.g. Metal).
    fn local_peer_copy_gpu(
        &mut self,
        source: RemoteHandle,
        destination: RemoteHandle,
        source_byte_offset: u64,
        destination_byte_offset: u64,
        bytes: u64,
        version: Version,
    ) -> Result<u32, WorkerError> {
        if source == destination {
            return Err("local peer copy requires distinct private allocations".into());
        }
        if self.overlaps_read_lease(destination, destination_byte_offset, bytes)? {
            return Err("local peer copy destination overlaps an outgoing peer read lease".into());
        }
        let (src_part, src_native) = {
            let alloc = self.allocation(source, source_byte_offset, bytes)?;
            (alloc.partition, alloc.native.clone())
        };
        let (dst_part, dst_native) = {
            let alloc = self.allocation(destination, destination_byte_offset, bytes)?;
            let end = destination_byte_offset
                .checked_add(bytes)
                .ok_or_else(|| "local peer copy destination offset overflows".to_owned())?;
            if alloc.versions.iter().any(|span| {
                span.start < end && span.end > destination_byte_offset && span.version.0 > version.0
            }) {
                return Err("local peer copy would roll destination version backward".into());
            }
            (alloc.partition, alloc.native.clone())
        };
        let link = self
            .local_links
            .get(&(src_part, dst_part))
            .copied()
            .unwrap_or(PeerLinkClass::HostStaged);
        let same_device_d2d = src_part == dst_part
            && self.config.device.is_gpu()
            && self.runtime(src_part)?.peer_endpoint().is_some();
        if same_device_d2d {
            // Same-partition GPU copy stays device-resident (`cuMemcpyDtoDAsync` on CUDA,
            // `FABRIC` on `FakeCuda`). Recording `prod_event` orders against any pending
            // transfer-stream `write_async` on `src_native` without host sync.
            let peer_src = self
                .runtime(src_part)?
                .peer_source(&src_native, source_byte_offset, bytes)
                .map_err(|error| WorkerError::from_host("worker peer_source", error))?;
            let prod_event = self
                .runtime(src_part)?
                .record_event()
                .map_err(|error| WorkerError::from_host("worker record_event", error))?;
            let copy_res = self
                .runtime(dst_part)?
                .copy_from_peer(
                    &dst_native,
                    destination_byte_offset,
                    &peer_src,
                    Some(prod_event),
                )
                .map_err(|error| WorkerError::from_host("worker copy_from_peer", error));
            if let Ok(src_rt) = self.runtime(src_part) {
                src_rt.release_event(prod_event);
            }
            copy_res?;
        } else if src_part != dst_part && link.is_device_to_device() {
            let peer_src = self
                .runtime(src_part)?
                .peer_source(&src_native, source_byte_offset, bytes)
                .map_err(|error| WorkerError::from_host("worker peer_source", error))?;
            let prod_event = self
                .runtime(src_part)?
                .record_event()
                .map_err(|error| WorkerError::from_host("worker record_event", error))?;
            let copy_res = self
                .runtime(dst_part)?
                .copy_from_peer(
                    &dst_native,
                    destination_byte_offset,
                    &peer_src,
                    Some(prod_event),
                )
                .map_err(|error| WorkerError::from_host("worker copy_from_peer", error));
            let mut order_err: Option<WorkerError> = None;
            match self.runtime(dst_part)?.record_event() {
                Ok(cons_event) => {
                    if let Err(error) = self.runtime(src_part)?.wait_event(cons_event) {
                        order_err = Some(WorkerError::from_host("worker wait_event", error));
                        if let Ok(dst_rt) = self.runtime(dst_part) {
                            drop(dst_rt.sync());
                        }
                    }
                    if let Ok(dst_rt) = self.runtime(dst_part) {
                        dst_rt.release_event(cons_event);
                    }
                }
                Err(error) => {
                    order_err = Some(WorkerError::from_host("worker record_event", error));
                    if let Ok(dst_rt) = self.runtime(dst_part) {
                        drop(dst_rt.sync());
                    }
                }
            }
            if let Ok(src_rt) = self.runtime(src_part) {
                src_rt.release_event(prod_event);
            }
            copy_res?;
            if let Some(error) = order_err {
                return Err(error);
            }
        } else {
            let is_gpu = self.config.device.is_gpu();
            let is_metal = self.config.device == WorkerDeviceKind::Metal;
            self.submit_pending_metal_partitions()?;
            let src_rt = self.runtime(src_part)?;
            if is_gpu && !is_metal {
                src_rt
                    .sync()
                    .map_err(|error| WorkerError::from_host("worker local peer sync", error))?;
            }
            let payload = src_rt
                .read(src_native, source_byte_offset, bytes)
                .map_err(|error| WorkerError::from_host("worker local peer read", error))?;
            if is_gpu {
                self.release_gpu_events_for_partition(src_part);
            }
            let dst_rt = self.runtime(dst_part)?;
            let write_res = if is_gpu && !is_metal {
                dst_rt.write_async(dst_native, destination_byte_offset, &payload)
            } else {
                dst_rt.write(dst_native, destination_byte_offset, &payload)
            };
            write_res.map_err(|error| WorkerError::from_host("worker local peer write", error))?;
        }
        self.resources
            .get_mut(destination, destination_byte_offset, bytes)
            .map_err(WorkerError::resource)?
            .set_version(destination_byte_offset, bytes, version)?;
        self.stats.local_transfer_bytes = self.stats.local_transfer_bytes.saturating_add(bytes);
        Ok(dst_part)
    }

    /// Validate one launch and check out its runtime for execution without the state lock.
    ///
    /// Callers supply an envelope-validated launch whose waits are already complete. Checks
    /// prepared artifact/entry/partition, a nonempty dense slot namespace shared by buffers
    /// and scalars, resource ownership and ranges, versions, write leases, and the lane window.
    /// Read-only views require their full range version; writable views check the verified
    /// write subrange, not untouched halos. The returned task owns native handle clones and
    /// the partition runtime, which the batch executor must return before committing.
    ///
    /// Errors may leave a reserved completion and a zero-count statistics entry. Runtime
    /// checkout occurs last, so failure here does not itself remove an idle runtime.
    fn prepare_launch(&mut self, launch: &wire::Launch) -> Result<LaunchTask, WorkerError> {
        self.wait_for(&launch.waits)?;
        self.check_completion_available(launch.completion)?;
        let prepared = self
            .prepared
            .get(&launch.artifact)
            .ok_or_else(|| "launch artifact is not prepared".to_owned())?;
        let entry = prepared
            .entries
            .get(launch.entry as usize)
            .ok_or_else(|| "launch entry index is absent".to_owned())?
            .clone();
        let module = *prepared
            .modules
            .get(&launch.partition)
            .ok_or_else(|| "launch partition is absent".to_owned())?;
        if !self
            .entry_completed
            .contains_key(&(launch.partition, entry.clone()))
            && self.entry_completed.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("worker entry statistics budget exhausted".into());
        }
        let count = launch
            .bindings
            .len()
            .checked_add(launch.scalars.len())
            .ok_or_else(|| "launch binding count overflows".to_owned())?;
        if count == 0 || count > wire::MAX_COLLECTION_ITEMS {
            return Err("invalid launch argument count".into());
        }
        let mut bound: BTreeMap<u32, DeviceHandle> = BTreeMap::new();
        let mut slots = BTreeSet::new();
        // Untouched halo bytes can retain older versions. Use upstream verified write bytes,
        // not the full bound capacity, for both lease exclusion and publication on success.
        for binding in &launch.bindings {
            if !slots.insert(binding.slot) {
                return Err("duplicate launch slot".into());
            }
            let allocation =
                self.allocation(binding.handle, binding.byte_offset, binding.byte_len)?;
            if allocation.partition != launch.partition {
                return Err("launch binding belongs to another private partition".into());
            }
            let (offset, bytes) = binding_version_range(binding)?;
            if binding.writable && self.overlaps_read_lease(binding.handle, offset, bytes)? {
                return Err("verified write range overlaps an outgoing peer read lease".into());
            }
            if binding.writable && binding.write_version.0 < binding.version.0 {
                return Err("written buffer version moves backward".into());
            }
            allocation.require_version(offset, bytes, binding.version)?;
            bound.insert(binding.slot, allocation.native.clone());
        }
        for scalar in &launch.scalars {
            if !slots.insert(scalar.slot) {
                return Err("duplicate launch slot".into());
            }
        }
        if slots
            .iter()
            .copied()
            .ne(0..u32::try_from(count).map_err(|_| "too many bindings")?)
        {
            return Err("launch slots have a gap".into());
        }
        launch.window.validate().map_err(WorkerError::from)?;
        if !self.runtimes.is_idle(launch.partition) {
            return Err("private partition is busy".into());
        }
        self.reserve_completion(launch.completion)?;
        self.entry_completed
            .entry((launch.partition, entry.clone()))
            .or_default();
        let runtime = self
            .runtimes
            .checkout(launch.partition)
            .ok_or("private partition is busy")?;
        Ok(LaunchTask {
            launch: launch.clone(),
            entry,
            module,
            bound,
            runtime,
        })
    }

    /// Publish verified write versions, completion, and execution counters after native sync.
    ///
    /// Requires a successfully executed, prepared launch and its resolved entry name, with
    /// the runtime already returned to shared state. Only writable subranges advance. Counter
    /// totals saturate and the detailed launch log is capped; later successes remain counted
    /// as unlogged launches. Range/version/completion errors can leave partial metadata updates.
    fn commit_launch(&mut self, launch: &wire::Launch, entry: String) -> Result<(), WorkerError> {
        for binding in launch.bindings.iter().filter(|binding| binding.writable) {
            let next = binding.write_version;
            if next.0 < binding.version.0 {
                return Err("written buffer version moves backward".into());
            }
            let (offset, bytes) = binding_version_range(binding)?;
            self.resources
                .get_mut(binding.handle, offset, bytes)
                .map_err(WorkerError::resource)?
                .set_version(offset, bytes, next)?;
        }
        self.complete(launch.completion)?;
        self.stats.completed_launches = self.stats.completed_launches.saturating_add(1);
        let completed = self
            .partition_completed
            .entry(launch.partition)
            .or_default();
        *completed = completed.saturating_add(1);
        let totals = self
            .entry_completed
            .entry((launch.partition, entry.clone()))
            .or_default();
        totals.0 = totals.0.saturating_add(1);
        totals.1 = totals.1.saturating_add(launch.window.global.len);
        if self.stats.launches.len() < wire::LAUNCH_LOG_BOUND {
            self.stats.launches.push(wire::LaunchRecord {
                partition: launch.partition,
                entry,
                logical_call: launch.logical_call,
                range: launch.window.global,
                completion: launch.completion,
            });
        } else {
            self.stats.unlogged_launches = self.stats.unlogged_launches.saturating_add(1);
        }
        Ok(())
    }

    /// Combine accumulated counters with current resource and available-runtime statistics.
    ///
    /// Returns an owned receipt with entry records ordered by `(partition, entry)` and
    /// partition records in configuration order. Checked-out runtimes are omitted; normal
    /// `Inspect` dispatch waits for all runtimes so its receipt covers every partition.
    fn snapshot(&self) -> wire::WorkerStats {
        let mut stats = self.stats.clone();
        stats.entries = self
            .entry_completed
            .iter()
            .map(
                |((partition, entry), (completed_launches, completed_lanes))| wire::EntryStats {
                    partition: *partition,
                    entry: entry.clone(),
                    completed_launches: *completed_launches,
                    completed_lanes: *completed_lanes,
                },
            )
            .collect();
        stats.resource_bytes = self.resources.used_bytes();
        stats.peer_connections = self.peer_pool.connect_count();
        for partition in &self.config.partitions {
            if let Some(runtime) = self.runtimes.get_idle(partition.id) {
                let native = runtime.stats();
                stats.command_submit_count = stats
                    .command_submit_count
                    .saturating_add(native.command_submit_count);
                stats.blocking_wait_count = stats
                    .blocking_wait_count
                    .saturating_add(native.blocking_wait_count);
                stats.blocking_wait_ns = stats
                    .blocking_wait_ns
                    .saturating_add(native.blocking_wait_ns);
                let runtime_threads = native.cpu_partitions.as_ref().map_or(0, |cpu| cpu.workers);
                let completed_launches = self
                    .partition_completed
                    .get(&partition.id)
                    .copied()
                    .unwrap_or(0);
                stats.configured_threads += u64::from(partition.threads);
                stats.runtime_threads += runtime_threads;
                stats.allocation_calls = stats
                    .allocation_calls
                    .saturating_add(native.buffer_alloc_count);
                stats.partitions.push(wire::PartitionStats {
                    partition: partition.id,
                    configured_threads: u64::from(partition.threads),
                    runtime_threads,
                    worker_priorities: native
                        .cpu_partitions
                        .as_ref()
                        .map_or_else(Vec::new, |cpu| cpu.worker_priorities.clone()),
                    allocated_bytes: native.allocated_bytes,
                    peak_allocated_bytes: native.peak_allocated_bytes,
                    allocation_calls: native.buffer_alloc_count,
                    release_calls: native.buffer_release_count,
                    completed_launches,
                    gpu_busy_ns: native.gpu_busy_ns,
                    gpu_launch_count: native.gpu_launch_count,
                    timed_launch_count: native.timed_launch_count,
                    untimed_launch_count: native.untimed_launch_count,
                });
                for entry_gpu in native.entry_gpu {
                    if stats.entry_gpu.len() < wire::MAX_COLLECTION_ITEMS {
                        stats.entry_gpu.push(wire::EntryGpuTiming {
                            partition: partition.id,
                            entry: entry_gpu.entry,
                            launches: entry_gpu.launches,
                            timed_launches: entry_gpu.timed_launches,
                            gpu_busy_ns: entry_gpu.gpu_ns,
                        });
                    }
                }
            }
        }
        stats
    }

    /// Copy a versioned range between distinct allocations in this worker, in bounded chunks.
    ///
    /// Producer and consumer dependencies must already be complete; both ranges and the
    /// source version are checked before reserving completion. Per-chunk writes enforce
    /// destination leases and rollback prevention. Errors do not undo copied chunks or the
    /// reservation. Success publishes the supplied transfer completion after all bytes move.
    fn transfer_local(&mut self, transfer: &wire::PeerRange) -> Result<(), WorkerError> {
        self.wait_for(&[transfer.produced])?;
        self.wait_for(&transfer.consumers)?;
        if self.used_completions.contains(&transfer.completion)
            || self.completed.contains(&transfer.completion)
        {
            return Err("duplicate local transfer completion".into());
        }
        self.allocation(transfer.source, transfer.source_byte_offset, transfer.bytes)?
            .require_version(
                transfer.source_byte_offset,
                transfer.bytes,
                transfer.version,
            )?;
        self.allocation(
            transfer.destination,
            transfer.destination_byte_offset,
            transfer.bytes,
        )?;
        // Requiring distinct allocations avoids in-place aliasing across chunk boundaries;
        // even disjoint ranges of the same handle are refused rather than treated as a move.
        if transfer.source == transfer.destination {
            return Err("local transfer requires distinct private allocations".into());
        }
        self.reserve_completion(transfer.completion)?;
        let mut consumed = 0;
        while consumed < transfer.bytes {
            let bytes = (transfer.bytes - consumed).min(wire::MAX_CHUNK_BYTES as u64);
            let source = transfer
                .source_byte_offset
                .checked_add(consumed)
                .ok_or("local source offset overflow")?;
            let destination = transfer
                .destination_byte_offset
                .checked_add(consumed)
                .ok_or("local destination offset overflow")?;
            let data = self.read(transfer.source, source, bytes, transfer.version)?;
            self.write(transfer.destination, destination, transfer.version, &data)?;
            consumed += bytes;
            self.stats.local_transfer_bytes = self.stats.local_transfer_bytes.saturating_add(bytes);
        }
        self.complete(transfer.completion)?;
        Ok(())
    }

    /// Make local resource lookup terminal and drop uploads/prepared image owners without
    /// performing any outbound peer network I/O under `WorkerState`'s mutex.
    ///
    /// Returns `(peer_pool, config)` so the caller can close outbound peer channels AFTER
    /// dropping `state.lock()`, preventing distributed AB-BA deadlocks during simultaneous
    /// worker shutdown.
    fn close_local(&mut self) -> (Arc<PeerChannelPool>, ClusterWorkerConfig) {
        self.release_all_gpu_events();
        for allocation in self.resources.cancel() {
            self.runtimes.release_or_defer(
                allocation.partition,
                allocation.native,
                |runtime, native| {
                    if let Err(error) = runtime.release(native) {
                        eprintln!("worker cleanup: {error:?}");
                    }
                },
            );
        }
        self.uploads.clear();
        self.prepared.clear();
        self.closed = true;
        self.completion_notify.notify_all();
        (self.peer_pool.clone(), self.config.clone())
    }
}

/// Close local worker state under its mutex, then close all pooled outbound peer channels
/// AFTER releasing the mutex so concurrent peer teardown cannot AB-BA deadlock.
fn close_worker_state(state: &Arc<Mutex<WorkerState>>) {
    let (peer_pool, config) = {
        let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
        locked.close_local()
    };
    peer_pool.close_all(&config);
}

/// Close pooled outbound peer channels without closing local allocations or holding `state`'s lock.
#[cfg(test)]
fn close_peer_channels(state: &Arc<Mutex<WorkerState>>) {
    let (peer_pool, config) = {
        let locked = state.lock().unwrap_or_else(PoisonError::into_inner);
        (locked.peer_pool.clone(), locked.config.clone())
    };
    peer_pool.close_all(&config);
}

/// Apply a synchronous worker operation while the caller holds exclusive state access.
///
/// Requires envelope validation first and the affected runtimes to be available. Network
/// callers use `dispatch_ready` to await runtime return; local calls are synchronous. Launch
/// batches, admission, close/cancel, and outbound network transfers are handled elsewhere.
/// Returns ordered response messages; an empty vector means an intermediate upload chunk
/// needs no acknowledgement. Errors leave any already-applied effects/reservations intact;
/// the caller chooses whether to fault the request or terminate the session.
fn dispatch(
    state: &mut WorkerState,
    request: RequestId,
    message: Message,
) -> Result<Vec<Message>, WorkerError> {
    if state.closed {
        return Err("worker session is closed".into());
    }
    match message {
        Message::Prepare(spec) => {
            if state.uploads.contains_key(&spec.id)
                || state.prepared.contains_key(&spec.id)
                || state.uploads.len() + state.prepared.len() >= wire::MAX_COLLECTION_ITEMS
            {
                return Err("artifact id repeated or table exhausted".into());
            }
            let bytes = spec.bytes;
            let assembler = ArtifactAssembler::new(spec.clone(), &wire::Limits::default())
                .map_err(|error| format!("artifact preparation: {error:?}"))?;
            state.uploads.insert(
                spec.id,
                Upload {
                    assembler,
                    received: 0,
                    bytes,
                },
            );
            Ok(vec![Message::Accepted { request }])
        }
        Message::ArtifactChunk {
            artifact,
            offset,
            data,
        } => {
            let upload = state
                .uploads
                .get_mut(&artifact)
                .ok_or_else(|| "artifact upload is absent".to_owned())?;
            upload
                .assembler
                .push(artifact, offset, &data)
                .map_err(|error| format!("artifact chunk: {error:?}"))?;
            upload.received = upload
                .received
                .checked_add(data.len() as u64)
                .ok_or_else(|| "artifact offset overflows".to_owned())?;
            state.stats.artifact_bytes =
                state.stats.artifact_bytes.saturating_add(data.len() as u64);
            if upload.received == upload.bytes {
                state.prepare(artifact)?;
                Ok(vec![Message::Prepared { artifact }])
            } else {
                Ok(vec![])
            }
        }
        Message::Allocate {
            partition,
            handle,
            bytes,
            alignment,
        }
        | Message::AllocZeroed {
            partition,
            handle,
            bytes,
            alignment,
        } => {
            let zeroed = matches!(message, Message::AllocZeroed { .. });
            let max_alignment =
                if state.config.device.wire_device_class() == wire::DeviceClass::Cuda {
                    256
                } else {
                    u32::try_from(BUFFER_BINDING_ALIGNMENT_BYTES).unwrap_or(u32::MAX)
                };
            if alignment > max_alignment {
                return Err("requested alignment exceeds device buffer ABI".into());
            }
            let runtime = state
                .runtimes
                .get_idle_mut(partition)
                .ok_or("unknown private partition")?;
            let mut native_error: Option<WorkerError> = None;
            // Admission must precede native allocation: invalid identities or exhausted table
            // budgets must not allocate memory or inflate the native allocation counters.
            state
                .resources
                .allocate(handle, bytes, || {
                    let alloc_res = if zeroed {
                        runtime.alloc_zeroed(bytes)
                    } else {
                        runtime.alloc(bytes)
                    };
                    let native = alloc_res.map_err(|error| {
                        native_error = Some(WorkerError::from_host("worker allocate", error));
                        wire::ProtocolError::Budget
                    })?;
                    Ok(Allocation {
                        partition,
                        native,
                        versions: vec![VersionSpan {
                            start: 0,
                            end: bytes,
                            version: Version(0),
                        }],
                    })
                })
                .map_err(|error| native_error.unwrap_or_else(|| WorkerError::resource(error)))?;
            state.stats.peak_resource_bytes = state
                .stats
                .peak_resource_bytes
                .max(state.resources.used_bytes());
            Ok(vec![Message::Allocated { handle }])
        }
        Message::ClearRange {
            handle,
            offset,
            bytes,
            version,
        } => {
            state.clear_range(handle, offset, bytes, version)?;
            Ok(vec![])
        }
        Message::Write {
            handle,
            offset,
            version,
            data,
            last: _,
            ack,
        } => {
            state.write(handle, offset, version, &data)?;
            if ack {
                // This is a request acknowledgement, not a reserved dependency event. Launches
                // and transfers publish their own explicit completion IDs through `complete`.
                Ok(vec![Message::Completed {
                    completion: CompletionId(request.0),
                }])
            } else {
                Ok(vec![])
            }
        }
        Message::SubmitGpuBatch { launches } => {
            for launch in &launches {
                state
                    .enqueue_gpu_launch(launch)
                    .map_err(|error| error.with_logical_call(launch.logical_call))?;
            }
            Ok(vec![])
        }
        Message::Sync {
            partition,
            completion,
        } => {
            state.check_completion_available(completion)?;
            state.submit_pending_metal_partitions()?;
            state
                .runtime(partition)?
                .sync()
                .map_err(|error| WorkerError::from_host("worker sync", error))?;
            state.release_gpu_events_for_partition(partition);
            state.reserve_completion(completion)?;
            state.complete(completion)?;
            Ok(vec![Message::Completed { completion }])
        }
        Message::SetGpuTiming { enabled } => {
            for (_, runtime) in state.runtimes.iter_idle_mut() {
                runtime.set_gpu_timing(enabled);
            }
            Ok(vec![])
        }
        Message::LocalPeerCopy {
            source,
            destination,
            source_byte_offset,
            destination_byte_offset,
            bytes,
            version,
            completion,
        } => {
            state.check_completion_available(completion)?;
            let dst_part = state.local_peer_copy_gpu(
                source,
                destination,
                source_byte_offset,
                destination_byte_offset,
                bytes,
                version,
            )?;
            state.reserve_completion(completion)?;
            state.record_gpu_completion(completion, &[dst_part]);
            state.complete(completion)?;
            Ok(vec![])
        }
        Message::Read {
            handle,
            offset,
            bytes,
            version,
            after,
        } => {
            state.wait_for(&[after])?;
            state.sync_gpu_dependency(after)?;
            let chunk = u64::from(wire::Limits::default().max_chunk_bytes);
            let mut messages = Vec::new();
            let mut consumed = 0;
            while consumed < bytes {
                let len = (bytes - consumed).min(chunk);
                let at = offset
                    .checked_add(consumed)
                    .ok_or_else(|| "read offset overflows".to_owned())?;
                let data = state.read(handle, at, len, version)?;
                consumed += len;
                messages.push(Message::ReadChunk {
                    handle,
                    offset: at,
                    version,
                    data,
                    last: consumed == bytes,
                });
            }
            Ok(messages)
        }
        Message::ReduceI32 {
            handle,
            offset_bytes,
            elements,
            version,
            after,
            completion,
        } => {
            state.wait_for(&[after])?;
            state.sync_gpu_dependency(after)?;
            state.check_completion_available(completion)?;
            let bytes = u64::from(elements)
                .checked_mul(4)
                .ok_or_else(|| "reduction extent overflows".to_owned())?;
            // Keep source bytes resident on the worker and return only an exact i64 partial.
            // The chunk bound is divisible by four, so cell boundaries survive chunking.
            let mut value = 0i64;
            let mut consumed = 0u64;
            while consumed < bytes {
                let len = (bytes - consumed).min(wire::MAX_CHUNK_BYTES as u64);
                let data = state.read(
                    handle,
                    offset_bytes
                        .checked_add(consumed)
                        .ok_or_else(|| "reduction offset overflows".to_owned())?,
                    len,
                    version,
                )?;
                for cell in data.chunks_exact(4) {
                    let cell = i32::from_le_bytes(
                        cell.try_into().map_err(|_| "partial i32 reduction cell")?,
                    );
                    value = value
                        .checked_add(i64::from(cell))
                        .ok_or_else(|| "i64 partial reduction overflow".to_owned())?;
                }
                consumed += len;
            }
            state.reserve_completion(completion)?;
            state.complete(completion)?;
            state.stats.reduction_bytes = state.stats.reduction_bytes.saturating_add(bytes);
            state.stats.completed_reductions = state.stats.completed_reductions.saturating_add(1);
            Ok(vec![Message::ReducedI64 { completion, value }])
        }
        Message::Release { handle } => {
            if state.leased.iter().any(|lease| lease.handle == handle) {
                return Err("buffer is leased to an outgoing peer transfer".into());
            }
            if let Some(allocation) = state
                .resources
                .release(handle)
                .map_err(WorkerError::resource)?
            {
                state
                    .runtime(allocation.partition)?
                    .release(allocation.native)
                    .map_err(|error| format!("worker release: {error:?}"))?;
            }
            Ok(vec![Message::Released { handle }])
        }
        Message::PeerChunk {
            transfer,
            destination,
            offset,
            version,
            data,
            last,
        } => dispatch_peer_chunk(state, transfer, destination, offset, version, &data, last),
        Message::PeerBroadcastChunk {
            transfer,
            destinations,
            chunk_offset,
            version,
            data,
            last,
        } => dispatch_peer_broadcast_chunk(
            state,
            transfer,
            destinations,
            chunk_offset,
            version,
            &data,
            last,
        ),
        Message::Transfer(transfer) => {
            state.transfer_local(&transfer)?;
            Ok(vec![Message::Completed {
                completion: transfer.completion,
            }])
        }
        Message::RetireCompleted { through } => {
            state.retire_completed(through)?;
            Ok(vec![Message::Retired { through }])
        }
        Message::Inspect => Ok(vec![Message::Stats(state.snapshot())]),
        _ => Err("message is not a worker operation".into()),
    }
}

/// Apply one incoming chunk of a single-destination peer transfer.
///
/// Chunks are written eagerly, while completion is published only on `last == true`. If a
/// subsequent chunk fails validation or execution, the partial upload entry and its reserved
/// completion are rolled back so `RetireCompleted` is never poisoned.
fn dispatch_peer_chunk(
    state: &mut WorkerState,
    transfer: CompletionId,
    destination: RemoteHandle,
    offset: u64,
    version: Version,
    data: &[u8],
    last: bool,
) -> Result<Vec<Message>, WorkerError> {
    if state.completed.contains(&transfer) {
        return Err("peer transfer already completed".into());
    }
    let had_existing_upload = state.peer_uploads.contains_key(&transfer);
    let mut reserved_here = false;
    let result = (|| -> Result<Vec<Message>, WorkerError> {
        if let Some(upload) = state.peer_uploads.get(&transfer) {
            if upload.destination != destination
                || upload.version != version
                || upload.next_offset != offset
            {
                return Err("peer chunk changed identity, version or contiguous offset".into());
            }
        } else {
            if state.peer_uploads.len() >= wire::MAX_COLLECTION_ITEMS {
                return Err("peer upload table exhausted".into());
            }
            state.check_completion_available(transfer)?;
        }
        let next_offset = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| "peer chunk offset overflows".to_owned())?;
        state.write(destination, offset, version, data)?;
        if !had_existing_upload {
            state.reserve_completion(transfer)?;
            reserved_here = true;
        }
        state.stats.peer_received_bytes = state
            .stats
            .peer_received_bytes
            .saturating_add(data.len() as u64);
        if last {
            let touched_part = state
                .allocation(destination, offset, 1)
                .ok()
                .map(|alloc| alloc.partition);
            state.peer_uploads.remove(&transfer);
            if let Some(part) = touched_part {
                state.record_gpu_completion(transfer, &[part]);
            }
            state.complete(transfer)?;
            Ok(vec![Message::Completed {
                completion: transfer,
            }])
        } else {
            state.peer_uploads.insert(
                transfer,
                PeerUpload {
                    destination,
                    version,
                    next_offset,
                },
            );
            Ok(vec![])
        }
    })();
    if result.is_err() && (had_existing_upload || reserved_here) {
        state.peer_uploads.remove(&transfer);
        state.unreserve_completion(transfer);
    }
    result
}

/// Apply one incoming chunk of a multi-destination broadcast transfer.
///
/// Validates every destination slice (handle, range, read lease, version rollback, runtime
/// availability) before mutating resident bytes or reserving `transfer` so recoverable
/// pre-execution failures never poison `RetireCompleted`. If a subsequent chunk fails, the
/// partial upload entry and its reserved completion are rolled back.
///
/// Secondary destinations whose link from `primary` is `HostStaged` or on the same partition
/// receive `&data` directly via host write instead of bouncing through a D2H readback.
/// Direct device-to-device (`Peer`) secondary destinations coalesce onto a single full-range
/// NVLink `local_peer_copy_gpu` when `last == true` rather than paying per-chunk event
/// round-trips across multi-chunk transfers.
fn dispatch_peer_broadcast_chunk(
    state: &mut WorkerState,
    transfer: CompletionId,
    destinations: Vec<PeerTarget>,
    chunk_offset: u64,
    version: Version,
    data: &[u8],
    last: bool,
) -> Result<Vec<Message>, WorkerError> {
    if state.completed.contains(&transfer) {
        return Err("peer broadcast transfer already completed".into());
    }
    let had_existing_upload = state.broadcast_peer_uploads.contains_key(&transfer);
    let mut reserved_here = false;
    let result = (|| -> Result<Vec<Message>, WorkerError> {
        let start_offset = if let Some(upload) = state.broadcast_peer_uploads.get(&transfer) {
            if upload.destinations != destinations
                || upload.version != version
                || upload.next_offset != chunk_offset
            {
                return Err(
                    "peer broadcast chunk changed destinations, version or contiguous offset"
                        .into(),
                );
            }
            upload.start_offset
        } else {
            if state.broadcast_peer_uploads.len() >= wire::MAX_COLLECTION_ITEMS {
                return Err("peer broadcast upload table exhausted".into());
            }
            state.check_completion_available(transfer)?;
            chunk_offset
        };
        let primary = destinations
            .first()
            .copied()
            .ok_or_else(|| "peer broadcast requires at least one destination".to_owned())?;
        let chunk_len = u64::try_from(data.len()).map_err(|_| "chunk length overflows")?;
        let next_offset = chunk_offset
            .checked_add(chunk_len)
            .ok_or_else(|| "peer broadcast next offset overflows".to_owned())?;
        let mut target_parts = Vec::with_capacity(destinations.len());
        for target in &destinations {
            let dst_offset = target
                .byte_offset
                .checked_add(chunk_offset)
                .ok_or_else(|| "peer broadcast fan-out offset overflows".to_owned())?;
            if state.overlaps_read_lease(target.handle, dst_offset, chunk_len)? {
                return Err(
                    "peer broadcast destination overlaps an outgoing peer read lease".into(),
                );
            }
            let end = dst_offset
                .checked_add(chunk_len)
                .ok_or_else(|| "peer broadcast range overflows".to_owned())?;
            let alloc = state.allocation(target.handle, dst_offset, chunk_len)?;
            if alloc
                .versions
                .iter()
                .any(|span| span.start < end && span.end > dst_offset && span.version.0 > version.0)
            {
                return Err("peer broadcast would roll a resident byte range backward".into());
            }
            if !state.runtimes.is_idle(alloc.partition) {
                return Err("unknown private partition".into());
            }
            target_parts.push(alloc.partition);
        }
        let primary_part = target_parts[0];
        let primary_offset = primary
            .byte_offset
            .checked_add(chunk_offset)
            .ok_or_else(|| "peer broadcast primary offset overflows".to_owned())?;
        state.write(primary.handle, primary_offset, version, data)?;
        let is_gpu = state.config.device.is_gpu();
        let total_bytes = next_offset.saturating_sub(start_offset);
        for (target, &dst_part) in destinations[1..].iter().zip(&target_parts[1..]) {
            let use_nvlink = is_gpu
                && dst_part != primary_part
                && state
                    .local_links
                    .get(&(primary_part, dst_part))
                    .copied()
                    .unwrap_or(PeerLinkClass::HostStaged)
                    .is_device_to_device();
            if !use_nvlink {
                let dst_offset = target
                    .byte_offset
                    .checked_add(chunk_offset)
                    .ok_or_else(|| "peer broadcast fan-out offset overflows".to_owned())?;
                state.write(target.handle, dst_offset, version, data)?;
                state.stats.local_transfer_bytes =
                    state.stats.local_transfer_bytes.saturating_add(chunk_len);
            } else if last {
                let full_src_offset = primary
                    .byte_offset
                    .checked_add(start_offset)
                    .ok_or_else(|| "peer broadcast primary offset overflows".to_owned())?;
                let full_dst_offset = target
                    .byte_offset
                    .checked_add(start_offset)
                    .ok_or_else(|| "peer broadcast fan-out offset overflows".to_owned())?;
                let _dst_part = state.local_peer_copy_gpu(
                    primary.handle,
                    target.handle,
                    full_src_offset,
                    full_dst_offset,
                    total_bytes,
                    version,
                )?;
            }
        }
        state.stats.peer_received_bytes = state.stats.peer_received_bytes.saturating_add(chunk_len);
        if !had_existing_upload {
            state.reserve_completion(transfer)?;
            reserved_here = true;
        }
        if last {
            let mut touched_parts = Vec::with_capacity(target_parts.len());
            for part in target_parts {
                if !touched_parts.contains(&part) {
                    touched_parts.push(part);
                }
            }
            state.broadcast_peer_uploads.remove(&transfer);
            state.record_gpu_completion(transfer, &touched_parts);
            state.complete(transfer)?;
            Ok(vec![Message::Completed {
                completion: transfer,
            }])
        } else {
            state.broadcast_peer_uploads.insert(
                transfer,
                BroadcastPeerUpload {
                    destinations,
                    version,
                    start_offset,
                    next_offset,
                },
            );
            Ok(vec![])
        }
    })();
    if result.is_err() && (had_existing_upload || reserved_here) {
        state.broadcast_peer_uploads.remove(&transfer);
        state.unreserve_completion(transfer);
    }
    result
}

/// Validated launch with exclusive ownership of its private runtime during execution.
struct LaunchTask {
    /// Owned protocol launch, including the reserved completion and verified binding ranges.
    launch: wire::Launch,
    /// Entry name resolved from the prepared image's stable index table.
    entry: String,
    /// Module compiled in this task's partition runtime.
    module: ModuleId,
    /// Native buffer handles keyed by validated dense argument slots; scalar slots are absent.
    bound: BTreeMap<u32, DeviceHandle>,
    /// Checked-out runtime; the executor restores it after `execute` returns, including errors.
    runtime: Box<dyn DeviceRuntime>,
}

impl LaunchTask {
    /// Execute a prepared window using 64-lane groups, then synchronize native completion.
    ///
    /// Preparation must have established dense slots and a native handle for every buffer
    /// slot. Global lane bounds and per-buffer origins remain explicit so partial final groups
    /// and halo-backed views use source-visible coordinates. Does not publish versions or
    /// completion; conversion, launch, and sync failures return text for batch attribution.
    ///
    /// # Panics
    /// Indexing `bound` panics if an internally constructed task lacks a buffer slot; normal
    /// construction in `prepare_launch` supplies every slot. The batch executor catches unwind.
    fn execute(&mut self) -> Result<(), String> {
        let launch = &self.launch;
        let count = launch.bindings.len() + launch.scalars.len();
        let mut arguments = Vec::with_capacity(count);
        for slot in 0..u32::try_from(count).map_err(|_| "too many launch bindings")? {
            if let Some(binding) = launch.bindings.iter().find(|binding| binding.slot == slot) {
                arguments.push(Arg::Buffer {
                    id: self.bound[&slot].id,
                    offset_bytes: binding.byte_offset,
                    span_bytes: binding.byte_len,
                });
            } else {
                let scalar = launch
                    .scalars
                    .iter()
                    .find(|scalar| scalar.slot == slot)
                    .ok_or("launch scalar slot absent")?;
                arguments.push(Arg::Bytes(&scalar.data));
            }
        }
        let window = LaunchWindow {
            buffers: launch
                .bindings
                .iter()
                .map(|binding| BufferWindow {
                    binding: binding.slot,
                    logical_bytes: binding.logical_bytes,
                    origin_bytes: binding.origin_bytes,
                })
                .collect(),
            lane_start: launch.window.global.start,
            lane_end: launch
                .window
                .global
                .end()
                .map_err(|error| error.to_string())?,
        };
        let groups = u32::try_from(launch.window.global.len.div_ceil(64))
            .map_err(|_| "launch grid exceeds 32 bits")?;
        self.runtime
            .launch_windowed(
                self.module,
                &self.entry,
                &arguments,
                LaunchGeometry::new([groups, 1, 1], [64, 1, 1]),
                &window,
            )
            .map_err(|error| format!("worker launch: {error:?}"))?;
        self.runtime
            .sync()
            .map_err(|error| format!("worker execution: {error:?}"))
    }
}

/// Batch error with optional logical-call attribution for the wire fault.
struct BatchFailure {
    /// The failing launch's logical call ID, or `None` for session/thread-wide failures.
    logical_call: Option<u64>,
    /// Runtime detail or a preserved protocol refusal; no lane-specific attribution is added.
    error: WorkerError,
}

/// Execute FIFO partition queues in concurrent waves, without holding state during compute.
///
/// Callers supply envelope-validated launches. Each wave prepares at most one launch per
/// partition under the mutex, then runs scoped threads and joins all outcomes before commit.
/// Dependencies must be complete when that wave is prepared; same-wave waits are not queued.
/// Successful completion IDs are returned in original submission order, independent of finish
/// order. Runtimes returned by task execution are reinserted before results are committed.
///
/// # Errors
/// Reports preparation, execution, commit, thread, or closed-session failures, attributing a
/// logical call when possible. A task panic is converted to an execution error on unwind.
/// Earlier waves/commits and native writes may already have happened; prepared reservations
/// are not rolled back. Both local and network entry points close state after a batch error.
fn execute_batch(
    state: &Arc<Mutex<WorkerState>>,
    launches: Vec<wire::Launch>,
) -> Result<Vec<CompletionId>, BatchFailure> {
    let count = launches.len();
    let mut queues: BTreeMap<u32, std::collections::VecDeque<(usize, wire::Launch)>> =
        BTreeMap::new();
    for (index, launch) in launches.into_iter().enumerate() {
        queues
            .entry(launch.partition)
            .or_default()
            .push_back((index, launch));
    }
    let mut completed = BTreeMap::new();
    while queues.values().any(|queue| !queue.is_empty()) {
        let mut tasks = Vec::new();
        {
            let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
            if locked.closed {
                return Err(BatchFailure {
                    logical_call: None,
                    error: WorkerError::message("worker session closed during batch"),
                });
            }
            for queue in queues.values_mut() {
                let Some((index, launch)) = queue.pop_front() else {
                    continue;
                };
                match locked.prepare_launch(&launch) {
                    Ok(task) => tasks.push((index, task)),
                    Err(message) => {
                        for (_, task) in tasks {
                            locked.runtimes.checkin(
                                task.launch.partition,
                                task.runtime,
                                |runtime, native| {
                                    if let Err(error) = runtime.release(native) {
                                        eprintln!("worker cleanup: {error:?}");
                                    }
                                },
                            );
                        }
                        return Err(BatchFailure {
                            logical_call: Some(launch.logical_call),
                            error: message,
                        });
                    }
                }
            }
        }
        // Checkout under the mutex makes each partition unavailable to channel operations
        // while scoped executors run; the expensive native work must not own this lock.
        let outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = tasks
                .into_iter()
                .map(|(index, mut task)| {
                    scope.spawn(move || {
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            task.execute()
                        }))
                        .unwrap_or_else(|_| Err("private partition executor panicked".to_owned()));
                        (index, task, result)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(std::thread::ScopedJoinHandle::join)
                .collect::<Vec<_>>()
        });
        let mut returned = Vec::new();
        let mut join_failed = false;
        let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
        for outcome in outcomes {
            let Ok((index, task, result)) = outcome else {
                join_failed = true;
                continue;
            };
            let LaunchTask {
                launch,
                entry,
                runtime,
                ..
            } = task;
            locked
                .runtimes
                .checkin(launch.partition, runtime, |runtime, native| {
                    if let Err(error) = runtime.release(native) {
                        eprintln!("worker cleanup: {error:?}");
                    }
                });
            returned.push((index, launch, entry, result));
        }
        if join_failed {
            return Err(BatchFailure {
                logical_call: None,
                error: WorkerError::message("private executor thread failed"),
            });
        }
        // Reinsert every normally returned runtime before a failed result can stop commit.
        // Within this wave, publish versions/counters in submission order, not finish order.
        returned.sort_by_key(|(index, ..)| *index);
        if locked.closed {
            return Err(BatchFailure {
                logical_call: None,
                error: WorkerError::message("worker session closed during execution"),
            });
        }
        for (index, launch, entry, result) in returned {
            result
                .map_err(WorkerError::from)
                .and_then(|()| locked.commit_launch(&launch, entry))
                .map_err(|error| BatchFailure {
                    logical_call: Some(launch.logical_call),
                    error,
                })?;
            completed.insert(index, launch.completion);
        }
    }
    if completed.len() != count {
        return Err(BatchFailure {
            logical_call: None,
            error: WorkerError::message("incomplete private batch"),
        });
    }
    Ok(completed.into_values().collect())
}

/// In-process entry point sharing the native worker's private stores and operation checks.
///
/// Requests are synchronous, including launch batches and `BeginTransfer`; no TLS or peer
/// connection is created. Remote-to-remote staging in local mode is handled by the coordinator,
/// not this object. Explicit abort, close/cancel, and drop all invoke best-effort state cleanup.
/// Most request errors close state, so a failed request is not permission to retry its effects.
pub struct LocalWorker {
    /// Mutex shared with scoped launch executors, even though public requests are serialized.
    state: Arc<Mutex<WorkerState>>,
    /// Last assigned request ID; zero is initial, and each request consumes the next value.
    request: u64,
}

impl LocalWorker {
    /// Validate configuration and open private CPU runtimes without network admission or TLS.
    /// No buffers or executable entries exist until subsequent requests prepare them.
    ///
    /// # Errors
    /// Returns configuration, arithmetic/budget, or CPU-runtime admission errors as text.
    pub fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        Ok(Self {
            state: Arc::new(Mutex::new(WorkerState::new(config)?)),
            request: 0,
        })
    }
    /// Close resident resources immediately, logging native release errors rather than panicking.
    /// Repeated calls are safe; later ordinary requests fail the closed-state dispatch gate.
    pub fn abort(&mut self) {
        close_worker_state(&self.state);
    }
    /// Validate and synchronously apply one operation, returning its ordered response messages.
    ///
    /// Assigns a checked increasing request ID and validates an envelope against default wire
    /// limits. Intermediate chunks return no messages. Batch success returns `Accepted` then
    /// ordered completions; `BeginTransfer` returns `Accepted` then a local copy completion,
    /// so acceptance here does not imply asynchronous progress. Close/cancel bypass ordinary
    /// dispatch and remain safe after the worker is already closed.
    ///
    /// # Errors
    /// Envelope, dispatch, and batch errors are returned as text after closing state, without
    /// rolling back earlier effects. Request-ID exhaustion fails before dispatch or cleanup.
    /// Ordinary requests after close also fail; this path does not perform TLS membership
    /// admission or open outbound peer channels.
    pub fn request(&mut self, message: Message) -> Result<Vec<Message>, String> {
        self.request = self
            .request
            .checked_add(1)
            .ok_or("local request id overflow")?;
        let request = RequestId(self.request);
        if matches!(message, Message::Close | Message::Cancel) {
            close_worker_state(&self.state);
            return Ok(vec![if matches!(message, Message::Close) {
                Message::Closed
            } else {
                Message::Cancelled
            }]);
        }
        let (job, session) = {
            let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            (state.config.job, state.config.session)
        };
        let envelope = Envelope {
            job,
            session,
            request,
            message,
        };
        let result = envelope
            .validate(&wire::Limits::default())
            .map_err(WorkerError::from)
            .and_then(|()| match envelope.message {
                Message::SubmitBatch { launches } => {
                    let completed =
                        execute_batch(&self.state, launches).map_err(|error| error.error)?;
                    let mut responses = vec![Message::Accepted { request }];
                    responses.extend(
                        completed
                            .into_iter()
                            .map(|completion| Message::Completed { completion }),
                    );
                    Ok(responses)
                }
                Message::BeginTransfer(transfer) => {
                    let mut messages = dispatch(
                        &mut self.state.lock().unwrap_or_else(PoisonError::into_inner),
                        request,
                        Message::Transfer(transfer),
                    )?;
                    messages.insert(0, Message::Accepted { request });
                    Ok(messages)
                }
                message => dispatch(
                    &mut self.state.lock().unwrap_or_else(PoisonError::into_inner),
                    request,
                    message,
                ),
            });
        if result.is_err() {
            close_worker_state(&self.state);
        }
        result.map_err(|error| error.to_string())
    }
}
impl Drop for LocalWorker {
    fn drop(&mut self) {
        close_worker_state(&self.state);
    }
}

/// Wrap a response in the configured session and the originating request ID.
/// This constructs metadata only; the channel still enforces session and message limits.
pub(super) fn response(
    config: &ClusterWorkerConfig,
    request: RequestId,
    message: Message,
) -> Envelope {
    Envelope {
        job: config.job,
        session: config.session,
        request,
        message,
    }
}

/// Bind an already authenticated TLS certificate to configured membership and channel role.
///
/// Worker ID zero identifies the coordinator. Other members are peers when `peer_mode` is
/// set, and workers otherwise. Installs expected session, identity, build, and capability
/// metadata in the channel; admission messages are subsequently checked by the transport.
/// Returns the certificate-bound identity, or text on absent membership, capability
/// construction failure, or channel authorization failure. Does not itself exchange frames.
pub(super) fn authorize(
    channel: &mut Channel,
    config: &ClusterWorkerConfig,
    build: Digest,
    peer_mode: bool,
) -> Result<Identity, String> {
    let member = config
        .members
        .iter()
        .find(|member| member.certificate_sha256 == channel.peer_certificate())
        .ok_or_else(|| "TLS certificate has no job membership".to_owned())?;
    let role = if member.worker.0 == 0 {
        ChannelRole::Coordinator
    } else if peer_mode {
        ChannelRole::Peer
    } else {
        ChannelRole::Worker
    };
    let identity = Identity {
        worker: member.worker,
        incarnation: member.incarnation,
        role,
    };
    let mut capabilities = config.admission(identity, build)?;
    if role == ChannelRole::Peer {
        // Workers only carry their own local partition/memory configuration; peer
        // authorization still enforces protocol, ABI, build digest, device class,
        // feature mask, and wire limits without assuming identical partition counts.
        capabilities.partitions = u32::MAX;
        capabilities.memory_bytes = u64::MAX;
        if config.device == WorkerDeviceKind::Cpu {
            capabilities.threads = u32::MAX;
        }
    }
    channel
        .authorize(PeerAuthorization {
            job: config.job,
            session: config.session,
            identity,
            certificate: member.certificate_sha256,
            capabilities,
        })
        .map_err(|error| error.to_string())?;
    Ok(identity)
}

/// Guard for one outgoing snapshot's source lease and in-flight byte reservation.
/// The snapshot bytes are owned separately; dropping the guard relinquishes protection even
/// on send failure. Drop must occur outside the state mutex because it acquires that mutex.
struct TransferLease {
    /// Shared session to update when the snapshot finishes or is abandoned.
    state: Arc<Mutex<WorkerState>>,
    /// Identity of the allocation protected against release or overlapping writes.
    source: RemoteHandle,
    /// Snapshot byte count, also charged against the aggregate in-flight budget.
    bytes: u64,
    /// Allocation-relative first protected byte.
    offset: u64,
}
impl Drop for TransferLease {
    // Identical snapshots can coexist. Remove a single matching lease, not every match,
    // so another sender's outstanding acknowledgement still protects the same source bytes.
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(index) = state.leased.iter().position(|lease| {
            lease.handle == self.source && lease.offset == self.offset && lease.bytes == self.bytes
        }) {
            state.leased.remove(index);
        }
        state.inflight_snapshot_bytes = state.inflight_snapshot_bytes.saturating_sub(self.bytes);
    }
}

/// Validate that `destination` identifies a current remote peer worker (neither self nor
/// coordinator) in `config.members`.
fn resolve_remote_peer_member(
    config: &ClusterWorkerConfig,
    destination: RemoteHandle,
) -> Result<&super::config::MemberConfig, WorkerError> {
    let member = config
        .members
        .iter()
        .find(|member| {
            member.worker == destination.worker && member.incarnation == destination.incarnation
        })
        .ok_or_else(|| "peer destination has no current remote membership".to_owned())?;
    if member.worker == config.worker || member.worker.0 == 0 {
        return Err("peer transfer requires another worker".into());
    }
    Ok(member)
}

/// Validate that all broadcast destinations target one current remote peer worker incarnation.
fn resolve_remote_broadcast_member<'a>(
    config: &'a ClusterWorkerConfig,
    broadcast: &wire::BroadcastPeerRange,
) -> Result<&'a super::config::MemberConfig, WorkerError> {
    let dest_handle = broadcast
        .destinations
        .first()
        .ok_or_else(|| "broadcast transfer requires at least one destination".to_owned())?
        .handle;
    if broadcast.destinations.iter().any(|target| {
        target.handle.worker != dest_handle.worker
            || target.handle.incarnation != dest_handle.incarnation
    }) {
        return Err("peer broadcast destinations must target one remote worker incarnation".into());
    }
    resolve_remote_peer_member(config, dest_handle)
}

/// Copy an outgoing peer range under the mutex and retain a guarded source read lease.
///
/// Requires a different, current worker destination in configured membership and an already
/// completed producer. Consumer waits are checked by local copies, not by this snapshot path.
/// Enforces nonzero length, default aggregate snapshot byte/command bounds, an unused
/// completion ID, and exact source version. Success returns owned bytes and a guard that
/// must survive the send/acknowledgement; disjoint source writes remain legal while leased.
/// Pre-execution errors never reserve the completion or install a lease.
fn snapshot_transfer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    transfer: &wire::PeerRange,
) -> Result<(Vec<u8>, TransferLease), WorkerError> {
    let _member = resolve_remote_peer_member(config, transfer.destination)?;
    let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
    locked.wait_for(&[transfer.produced])?;
    locked.sync_gpu_dependency(transfer.produced)?;
    if locked.closed {
        return Err("peer transfer completion repeated or session closed".into());
    }
    locked.check_completion_available(transfer.completion)?;
    let total = locked
        .inflight_snapshot_bytes
        .checked_add(transfer.bytes)
        .ok_or("peer snapshot byte budget overflow")?;
    if transfer.bytes == 0
        || total > wire::Limits::default().max_inflight_bytes
        || locked.leased.len() >= wire::Limits::default().max_inflight_commands as usize
    {
        return Err("peer snapshot budget exhausted".into());
    }
    let data = locked.read(
        transfer.source,
        transfer.source_byte_offset,
        transfer.bytes,
        transfer.version,
    )?;
    locked.reserve_completion(transfer.completion)?;
    locked.leased.push(ReadLease {
        handle: transfer.source,
        offset: transfer.source_byte_offset,
        bytes: transfer.bytes,
    });
    locked.inflight_snapshot_bytes = total;
    Ok((
        data,
        TransferLease {
            state: state.clone(),
            source: transfer.source,
            bytes: transfer.bytes,
            offset: transfer.source_byte_offset,
        },
    ))
}

/// Send a bounded source snapshot to a remote worker, keeping its lease through the exchange.
/// Propagates snapshot errors with their category and network errors as text-only failures.
/// The guard is dropped on either result; neither destination chunks nor reservations roll back.
fn transfer_to_peer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    transfer: &wire::PeerRange,
) -> Result<(), WorkerError> {
    let (data, lease) = snapshot_transfer(state, config, transfer)?;
    let result = send_snapshot_to_peer(state, config, build, transfer, &data);
    drop(lease);
    result
}

/// Persistent per-destination mTLS peer channel reused across transfer steps.
pub(super) struct PooledPeerChannel {
    pub(super) channel: Channel,
    next_request: u64,
}

impl PooledPeerChannel {
    pub(super) fn next_request_id(&mut self) -> Result<RequestId, String> {
        self.next_request = self
            .next_request
            .checked_add(1)
            .ok_or_else(|| "peer channel request id space exhausted".to_owned())?;
        Ok(RequestId(self.next_request))
    }
}

/// Pool of persistent admitted `ChannelRole::Peer` mTLS channels keyed by remote `WorkerId`.
///
/// Each remote worker has its own inner mutex so concurrent transfers to distinct nodes
/// run in parallel without head-of-line blocking, while repeated steps to the same remote
/// worker reuse one TLS 1.3 connection with zero extra handshakes.
#[derive(Default)]
pub(super) struct PeerChannelPool {
    slots: Mutex<BTreeMap<wire::WorkerId, Arc<Mutex<Option<PooledPeerChannel>>>>>,
    connect_count: AtomicU64,
    closed: AtomicBool,
}

impl PeerChannelPool {
    fn slot(&self, worker: wire::WorkerId) -> Arc<Mutex<Option<PooledPeerChannel>>> {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(worker)
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone()
    }

    pub(super) fn connect_count(&self) -> u64 {
        self.connect_count.load(Ordering::Acquire)
    }

    fn connect_peer_once(
        &self,
        config: &ClusterWorkerConfig,
        member: &super::config::MemberConfig,
        build: Digest,
    ) -> Result<PooledPeerChannel, (String, bool)> {
        let tls = config.client_tls().map_err(|err| (err, false))?;
        let server_name = member.tls_server_name();
        let addr = member
            .endpoint
            .parse()
            .map_err(|_| ("peer endpoint is invalid".to_owned(), false))?;
        let mut channel = Channel::connect(
            addr,
            &server_name,
            &tls,
            wire::Limits::default(),
            Duration::from_millis(config.timeout_ms),
        )
        .map_err(|error| (error.to_string(), true))?;
        let peer = authorize(&mut channel, config, build, true).map_err(|err| (err, false))?;
        if peer.worker != member.worker {
            return Err((
                "peer endpoint certificate has another worker identity".to_owned(),
                false,
            ));
        }
        let mut own = config.identity();
        own.role = ChannelRole::Peer;
        let admission = config.admission(own, build).map_err(|err| (err, false))?;
        channel
            .send(&response(config, RequestId(1), Message::Admit(admission)))
            .map_err(|error| (error.to_string(), true))?;
        if !matches!(
            channel
                .receive()
                .map_err(|error| (error.to_string(), true))?
                .message,
            Message::Admitted(_)
        ) {
            return Err(("peer did not admit transfer channel".to_owned(), false));
        }
        self.connect_count.fetch_add(1, Ordering::AcqRel);
        Ok(PooledPeerChannel {
            channel,
            next_request: 1,
        })
    }

    fn connect_peer(
        &self,
        config: &ClusterWorkerConfig,
        member: &super::config::MemberConfig,
        build: Digest,
    ) -> Result<PooledPeerChannel, String> {
        const RETRY_BACKOFF_MS: [u64; 3] = [15, 40, 100];
        let jitter_ms = (config.worker.0 % 7).saturating_mul(3);
        let mut attempt = 0usize;
        loop {
            match self.connect_peer_once(config, member, build) {
                Ok(pooled) => return Ok(pooled),
                Err((error, false)) => return Err(error),
                Err((error, true)) => {
                    if attempt >= RETRY_BACKOFF_MS.len() || self.closed.load(Ordering::Acquire) {
                        return Err(error);
                    }
                    let delay_ms = RETRY_BACKOFF_MS[attempt].saturating_add(jitter_ms);
                    attempt = attempt.saturating_add(1);
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
            }
        }
    }

    pub(super) fn with_channel<T>(
        &self,
        config: &ClusterWorkerConfig,
        member: &super::config::MemberConfig,
        build: Digest,
        op: impl FnOnce(&mut PooledPeerChannel) -> Result<T, WorkerError>,
    ) -> Result<T, WorkerError> {
        if self.closed.load(Ordering::Acquire) {
            return Err("peer channel pool is closed".into());
        }
        let slot = self.slot(member.worker);
        let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if self.closed.load(Ordering::Acquire) {
            if let Some(mut existing) = guard.take() {
                existing.channel.close();
            }
            return Err("peer channel pool is closed".into());
        }
        if guard.is_none() {
            let mut connected = self.connect_peer(config, member, build)?;
            if self.closed.load(Ordering::Acquire) {
                connected.channel.close();
                return Err("peer channel pool is closed".into());
            }
            *guard = Some(connected);
        }
        let Some(pooled) = guard.as_mut() else {
            return Err("peer channel slot is empty".into());
        };
        let result = op(pooled);
        if result.is_err()
            && let Some(mut failed) = guard.take()
        {
            failed.channel.abort();
        } else if self.closed.load(Ordering::Acquire)
            && let Some(mut returning) = guard.take()
        {
            returning.channel.close();
        }
        result
    }

    pub(super) fn close_all(&self, config: &ClusterWorkerConfig) {
        const MAX_SHUTDOWN_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
        const SLOT_POLL_INTERVAL: Duration = Duration::from_millis(5);
        self.closed.store(true, Ordering::Release);
        let shutdown_timeout =
            Duration::from_millis(config.timeout_ms).min(MAX_SHUTDOWN_CLOSE_TIMEOUT);
        let shutdown_deadline = std::time::Instant::now() + shutdown_timeout;
        let slots: Vec<Arc<Mutex<Option<PooledPeerChannel>>>> = self
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        let close_slot = |slot: Arc<Mutex<Option<PooledPeerChannel>>>| {
            let pooled = loop {
                match slot.try_lock() {
                    Ok(mut guard) => break guard.take(),
                    Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                        break poisoned.into_inner().take();
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {
                        let now = std::time::Instant::now();
                        if now >= shutdown_deadline {
                            return;
                        }
                        let sleep = (shutdown_deadline - now).min(SLOT_POLL_INTERVAL);
                        std::thread::sleep(sleep);
                    }
                }
            };
            let Some(mut pooled) = pooled else {
                return;
            };
            let remaining = shutdown_deadline.saturating_duration_since(std::time::Instant::now());
            if !remaining.is_zero() {
                drop(pooled.channel.set_timeout(remaining));
                if let Ok(req) = pooled.next_request_id()
                    && pooled
                        .channel
                        .send(&response(config, req, Message::Close))
                        .is_ok()
                {
                    drop(pooled.channel.receive());
                }
            }
            pooled.channel.close();
        };
        if slots.len() <= 1 {
            for slot in slots {
                close_slot(slot);
            }
        } else {
            std::thread::scope(|scope| {
                for slot in slots {
                    scope.spawn(|| close_slot(slot));
                }
            });
        }
    }
}

/// Snapshot a source range for a multi-destination cross-node broadcast transfer.
fn snapshot_broadcast_transfer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    broadcast: &wire::BroadcastPeerRange,
) -> Result<(Vec<u8>, TransferLease), WorkerError> {
    let _member = resolve_remote_broadcast_member(config, broadcast)?;
    let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
    locked.wait_for(&[broadcast.produced])?;
    locked.sync_gpu_dependency(broadcast.produced)?;
    if locked.closed {
        return Err("peer broadcast completion repeated or session closed".into());
    }
    locked.check_completion_available(broadcast.completion)?;
    let total = locked
        .inflight_snapshot_bytes
        .checked_add(broadcast.bytes)
        .ok_or("peer snapshot byte budget overflow")?;
    if broadcast.bytes == 0
        || total > wire::Limits::default().max_inflight_bytes
        || locked.leased.len() >= wire::Limits::default().max_inflight_commands as usize
    {
        return Err("peer snapshot budget exhausted".into());
    }
    let data = locked.read(
        broadcast.source,
        broadcast.source_byte_offset,
        broadcast.bytes,
        broadcast.version,
    )?;
    locked.reserve_completion(broadcast.completion)?;
    locked.leased.push(ReadLease {
        handle: broadcast.source,
        offset: broadcast.source_byte_offset,
        bytes: broadcast.bytes,
    });
    locked.inflight_snapshot_bytes = total;
    Ok((
        data,
        TransferLease {
            state: state.clone(),
            source: broadcast.source,
            bytes: broadcast.bytes,
            offset: broadcast.source_byte_offset,
        },
    ))
}

/// Send snapshot bytes for a single-hop multi-destination broadcast over the persistent peer pool.
fn send_broadcast_to_peer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    broadcast: &wire::BroadcastPeerRange,
    snapshot: &[u8],
) -> Result<(), WorkerError> {
    let send_result = (|| -> Result<(), WorkerError> {
        let member = resolve_remote_broadcast_member(config, broadcast)?;
        let peer_pool = state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peer_pool
            .clone();
        peer_pool.with_channel(config, member, build, |pooled| {
            let request = pooled.next_request_id()?;
            let mut consumed = 0u64;
            while consumed < broadcast.bytes {
                let len = (broadcast.bytes - consumed).min(wire::MAX_CHUNK_BYTES as u64);
                let from =
                    usize::try_from(consumed).map_err(|_| "peer snapshot offset overflow")?;
                let until =
                    usize::try_from(consumed + len).map_err(|_| "peer snapshot extent overflow")?;
                let data = snapshot
                    .get(from..until)
                    .ok_or("peer snapshot truncated")?
                    .to_vec();
                let chunk_offset = consumed;
                consumed += len;
                pooled
                    .channel
                    .send(&response(
                        config,
                        request,
                        Message::PeerBroadcastChunk {
                            transfer: broadcast.completion,
                            destinations: broadcast.destinations.clone(),
                            chunk_offset,
                            version: broadcast.version,
                            data,
                            last: consumed == broadcast.bytes,
                        },
                    ))
                    .map_err(|error| error.to_string())?;
            }
            match pooled
                .channel
                .receive()
                .map_err(|error| error.to_string())?
                .message
            {
                Message::Completed { completion } if completion == broadcast.completion => Ok(()),
                Message::Fault {
                    code, logical_call, ..
                } => Err(WorkerError::with_fault(
                    format!("peer rejected broadcast transfer with {code:?}"),
                    code,
                    logical_call,
                )),
                _ => Err("peer did not complete the broadcast transfer".into()),
            }
        })
    })();
    if let Err(error) = send_result {
        state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unreserve_completion(broadcast.completion);
        return Err(error);
    }
    let result = state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .complete(broadcast.completion);
    if result.is_ok() {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        state.stats.peer_sent_bytes = state.stats.peer_sent_bytes.saturating_add(broadcast.bytes);
    } else {
        state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unreserve_completion(broadcast.completion);
    }
    result.map_err(WorkerError::from)
}

/// Wait until every completion in `waits` has completed on this worker (or fail if the worker
/// closes, `stop` is triggered, or `deadline` expires). When `sync_gpu` is true, also
/// synchronizes any asynchronous GPU stream that produced the awaited completions so
/// subsequent host snapshots observe finished bytes.
fn wait_for_completions(
    state: &Arc<Mutex<WorkerState>>,
    stop: &Arc<AtomicBool>,
    waits: &[CompletionId],
    deadline: std::time::Instant,
    sync_gpu: bool,
) -> Result<(), WorkerError> {
    if waits.is_empty() {
        return Ok(());
    }
    const WAIT_POLL_CAP: Duration = Duration::from_millis(50);
    let condvar = state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .completion_notify
        .clone();
    let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if locked.closed || stop.load(Ordering::Acquire) {
            return Err("worker session closed while awaiting collective dependency".into());
        }
        if waits
            .iter()
            .all(|completion| locked.completed.contains(completion))
        {
            if sync_gpu {
                for &completion in waits {
                    locked.sync_gpu_dependency(completion)?;
                }
            }
            return Ok(());
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return Err(WorkerError::with_fault(
                "collective plan dependency wait deadline exceeded",
                FaultCode::Dependency,
                None,
            ));
        }
        let slice = (deadline - now).min(WAIT_POLL_CAP);
        let (guard, _) = condvar
            .wait_timeout(locked, slice)
            .unwrap_or_else(PoisonError::into_inner);
        locked = guard;
    }
}

/// Execute all dependency-ordered rounds of a `CollectivePlan` autonomously on this worker.
///
/// Each step waits on its local incoming completion dependencies (syncing GPU streams before
/// snapshotting) and dispatches its peer broadcasts over the persistent peer channel pool.
/// After all steps complete, waits for `plan.final_waits` so every expected incoming peer
/// transfer has landed before reporting plan completion to the coordinator.
fn execute_collective_plan(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    stop: &Arc<AtomicBool>,
    plan: &wire::CollectivePlan,
) -> Result<(), WorkerError> {
    let deadline = std::time::Instant::now()
        .checked_add(Duration::from_millis(config.timeout_ms))
        .ok_or("worker collective deadline overflow")?;
    for step in &plan.steps {
        wait_for_completions(state, stop, &step.wait_completions, deadline, true)?;
        for broadcast in &step.sends {
            if broadcast.produced.0 != 0 {
                wait_for_completions(state, stop, &[broadcast.produced], deadline, true)?;
            }
            let (snapshot, lease) = snapshot_broadcast_transfer(state, config, broadcast)?;
            let send_result = send_broadcast_to_peer(state, config, build, broadcast, &snapshot);
            drop(lease);
            send_result?;
        }
    }
    wait_for_completions(state, stop, &plan.final_waits, deadline, false)?;
    Ok(())
}

/// Send snapshot bytes over a persistent pooled mTLS peer channel and publish source completion.
///
/// The caller must hold its `TransferLease` throughout this call and provide at least
/// `transfer.bytes` snapshot bytes at the requested version. Reuses the per-destination
/// persistent peer channel in `WorkerState::peer_pool` across steps (eliminating repeated
/// TLS handshakes), sends bounded contiguous chunks, and waits for the exact completion
/// receipt. On any transport failure the pooled channel is aborted and removed.
fn send_snapshot_to_peer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    transfer: &wire::PeerRange,
    snapshot: &[u8],
) -> Result<(), WorkerError> {
    let send_result = (|| -> Result<(), WorkerError> {
        let member = resolve_remote_peer_member(config, transfer.destination)?;
        let peer_pool = state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peer_pool
            .clone();
        peer_pool.with_channel(config, member, build, |pooled| {
            let request = pooled.next_request_id()?;
            let mut consumed = 0u64;
            while consumed < transfer.bytes {
                let len = (transfer.bytes - consumed).min(wire::MAX_CHUNK_BYTES as u64);
                let from =
                    usize::try_from(consumed).map_err(|_| "peer snapshot offset overflow")?;
                let until =
                    usize::try_from(consumed + len).map_err(|_| "peer snapshot extent overflow")?;
                let data = snapshot
                    .get(from..until)
                    .ok_or("peer snapshot truncated")?
                    .to_vec();
                let offset = transfer
                    .destination_byte_offset
                    .checked_add(consumed)
                    .ok_or_else(|| "peer destination offset overflows".to_owned())?;
                consumed += len;
                pooled
                    .channel
                    .send(&response(
                        config,
                        request,
                        Message::PeerChunk {
                            transfer: transfer.completion,
                            destination: transfer.destination,
                            offset,
                            version: transfer.version,
                            data,
                            last: consumed == transfer.bytes,
                        },
                    ))
                    .map_err(|error| error.to_string())?;
            }
            match pooled
                .channel
                .receive()
                .map_err(|error| error.to_string())?
                .message
            {
                Message::Completed { completion } if completion == transfer.completion => Ok(()),
                Message::Fault {
                    code, logical_call, ..
                } => Err(WorkerError::with_fault(
                    format!("peer rejected transfer with {code:?}"),
                    code,
                    logical_call,
                )),
                _ => Err("peer did not complete the transfer".into()),
            }
        })
    })();
    if let Err(error) = send_result {
        state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unreserve_completion(transfer.completion);
        return Err(error);
    }
    let result = state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .complete(transfer.completion);
    if result.is_ok() {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        state.stats.peer_sent_bytes = state.stats.peer_sent_bytes.saturating_add(transfer.bytes);
    } else {
        state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unreserve_completion(transfer.completion);
    }
    result.map_err(WorkerError::from)
}

/// Await the runtimes needed by a synchronous operation, then dispatch under the state lock.
///
/// Runtime absence denotes ongoing compute, not a dependency wait. Operations on one buffer
/// await its partition; copies await both, while image preparation and inspection await all
/// partitions. Invalid resource lookups fail immediately except for release, whose own
/// dispatcher reports the handle error. Polling drops the mutex between one-millisecond sleeps.
/// Returns lookup/dispatch errors or a text deadline error; completion dependencies are still
/// checked synchronously by `dispatch`, not waited on here. The timeout bounds polling only,
/// not execution of the eventual native operation.
fn dispatch_ready(
    state: &Arc<Mutex<WorkerState>>,
    request: RequestId,
    message: Message,
    timeout: Duration,
) -> Result<Vec<Message>, WorkerError> {
    let deadline = std::time::Instant::now()
        .checked_add(timeout)
        .ok_or("worker operation deadline overflow")?;
    loop {
        let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
        let partition = |handle: RemoteHandle| {
            locked
                .allocation(handle, 0, 1)
                .map(|allocation| allocation.partition)
        };
        let ready = match &message {
            Message::Allocate { partition, .. }
            | Message::AllocZeroed { partition, .. }
            | Message::Sync { partition, .. } => locked.runtimes.is_idle(*partition),
            Message::ClearRange { handle, .. }
            | Message::Write { handle, .. }
            | Message::Read { handle, .. }
            | Message::ReduceI32 { handle, .. } => locked.runtimes.is_idle(partition(*handle)?),
            Message::Release { handle } => {
                partition(*handle).map_or(true, |id| locked.runtimes.is_idle(id))
            }
            Message::PeerChunk { destination, .. } => {
                locked.runtimes.is_idle(partition(*destination)?)
            }
            Message::PeerBroadcastChunk { destinations, .. } => {
                let mut all_ready = true;
                for target in destinations {
                    if !locked.runtimes.is_idle(partition(target.handle)?) {
                        all_ready = false;
                        break;
                    }
                }
                all_ready
            }
            Message::LocalPeerCopy {
                source,
                destination,
                ..
            } => {
                locked.runtimes.is_idle(partition(*source)?)
                    && locked.runtimes.is_idle(partition(*destination)?)
            }
            Message::SubmitGpuBatch { launches } => launches
                .iter()
                .all(|launch| locked.runtimes.is_idle(launch.partition)),
            Message::Transfer(transfer) => {
                locked.runtimes.is_idle(partition(transfer.source)?)
                    && locked.runtimes.is_idle(partition(transfer.destination)?)
            }
            Message::Inspect
            | Message::Prepare(_)
            | Message::ArtifactChunk { .. }
            | Message::SetGpuTiming { .. } => locked.runtimes.all_idle(),
            _ => true,
        };
        if ready {
            return dispatch(&mut locked, request, message);
        }
        if locked.closed || std::time::Instant::now() >= deadline {
            return Err("private partition operation deadline".into());
        }
        drop(locked);
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Serve one certificate-bound coordinator or peer channel until close or an error.
///
/// The transport validates session, role, admission/build compatibility, and envelope bounds.
/// This layer requires admission first, then nondecreasing request IDs; equal IDs are allowed
/// only for artifact/peer chunks and close/cancel. Chunks may therefore share one request ID.
/// Batches acknowledge acceptance before execution; remote `BeginTransfer` acknowledges only
/// after a bounded snapshot and lease exist. Both later report explicit completion or fault.
///
/// Batch errors close shared state and set the service stop flag. Coordinator close/cancel
/// also stops the worker; peer close/cancel closes only that channel. Ordinary dispatch and
/// legacy `Transfer` errors generally produce a fault and continue; admission, replay, I/O,
/// and `BeginTransfer` errors return text, leaving `run_worker` to stop the service when the
/// failed channel belongs to the coordinator. Faults carry category/call IDs, not local text.
fn serve_channel(
    mut channel: Channel,
    config: &ClusterWorkerConfig,
    build: Digest,
    state: &Arc<Mutex<WorkerState>>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    let identity = authorize(&mut channel, config, build, true)?;
    let first = channel.receive().map_err(|error| error.to_string())?;
    if !matches!(first.message, Message::Admit(_)) {
        return Err("worker channel did not begin with admission".to_owned());
    }
    let mut own = config.identity();
    if identity.role == ChannelRole::Peer {
        own.role = ChannelRole::Peer;
    }
    let admitted = state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .admission_for(own, build)?;
    channel
        .send(&response(
            config,
            first.request,
            Message::Admitted(admitted),
        ))
        .map_err(|error| error.to_string())?;
    let mut last_request = None;
    let mut continuing_write = false;
    let mut continuing_chunk = false;
    let mut active_artifact_uploads: BTreeSet<wire::ArtifactId> = BTreeSet::new();
    loop {
        let envelope =
            if !continuing_write && !continuing_chunk && active_artifact_uploads.is_empty() {
                match channel
                    .receive_idle(Duration::from_millis(200), || stop.load(Ordering::Acquire))
                {
                    Ok(Some(envelope)) => envelope,
                    Ok(None) => {
                        channel.close();
                        return Ok(());
                    }
                    Err(_) if stop.load(Ordering::Acquire) => {
                        channel.close();
                        return Ok(());
                    }
                    Err(error) => return Err(error.to_string()),
                }
            } else {
                channel.receive().map_err(|error| error.to_string())?
            };
        let request = envelope.request;
        // Upload chunks and terminal messages reuse their initiating request ID. Other
        // equal IDs would replay an operation; older IDs are refused even for these messages.
        let repeatable = matches!(
            envelope.message,
            Message::ArtifactChunk { .. }
                | Message::PeerChunk { .. }
                | Message::PeerBroadcastChunk { .. }
                | Message::Close
                | Message::Cancel
        ) || (continuing_write
            && matches!(envelope.message, Message::Write { .. }));
        if last_request.is_some_and(|last| request < last || (request == last && !repeatable)) {
            return Err("worker request id was replayed or moved backward".to_owned());
        }
        last_request = Some(request);
        continuing_write = matches!(envelope.message, Message::Write { last: false, .. });
        continuing_chunk = matches!(
            envelope.message,
            Message::PeerChunk { last: false, .. }
                | Message::PeerBroadcastChunk { last: false, .. }
        );
        match envelope.message {
            Message::Close | Message::Cancel => {
                let cancelled = matches!(envelope.message, Message::Cancel);
                if identity.role == ChannelRole::Coordinator {
                    stop.store(true, Ordering::Release);
                    close_worker_state(state);
                }
                let message = if cancelled {
                    Message::Cancelled
                } else {
                    Message::Closed
                };
                channel
                    .send(&response(config, request, message))
                    .map_err(|error| error.to_string())?;
                channel.close();
                return Ok(());
            }
            Message::SubmitBatch { launches } => {
                channel
                    .send(&response(config, request, Message::Accepted { request }))
                    .map_err(|error| error.to_string())?;
                match execute_batch(state, launches) {
                    Ok(completed) => {
                        for completion in completed {
                            channel
                                .send(&response(
                                    config,
                                    request,
                                    Message::Completed { completion },
                                ))
                                .map_err(|error| error.to_string())?;
                        }
                    }
                    Err(error) => {
                        channel
                            .send(&response(
                                config,
                                request,
                                Message::Fault {
                                    code: error.error.fault_code(FaultCode::Execution),
                                    logical_call: error.logical_call,
                                    lane: None,
                                },
                            ))
                            .map_err(|error| error.to_string())?;
                        close_worker_state(state);
                        stop.store(true, Ordering::Release);
                        return Err(error.error.to_string());
                    }
                }
            }
            Message::BeginTransfer(transfer) => {
                if transfer.destination.worker == config.worker {
                    let messages = match dispatch_ready(
                        state,
                        request,
                        Message::Transfer(transfer),
                        Duration::from_millis(config.timeout_ms),
                    ) {
                        Ok(messages) => messages,
                        Err(error) => {
                            let code = error.fault_code(FaultCode::Dependency);
                            let terminal = error.is_context_lost();
                            eprintln!("worker local transfer refused: {error}");
                            channel
                                .send(&response(
                                    config,
                                    request,
                                    Message::Fault {
                                        code,
                                        logical_call: error.logical_call,
                                        lane: None,
                                    },
                                ))
                                .map_err(|send_err| send_err.to_string())?;
                            if terminal {
                                close_worker_state(state);
                                stop.store(true, Ordering::Release);
                                return Err(error.to_string());
                            }
                            continue;
                        }
                    };
                    channel
                        .send(&response(config, request, Message::Accepted { request }))
                        .map_err(|error| error.to_string())?;
                    for message in messages {
                        channel
                            .send(&response(config, request, message))
                            .map_err(|error| error.to_string())?;
                    }
                } else {
                    // Snapshot and lease before acceptance: after the acknowledgement,
                    // the coordinator can submit disjoint work while this channel sends bytes.
                    let (snapshot, lease) = match snapshot_transfer(state, config, &transfer) {
                        Ok(snapshot) => snapshot,
                        Err(error) => {
                            let code = error.fault_code(FaultCode::Dependency);
                            let terminal = error.is_context_lost();
                            eprintln!("worker transfer snapshot refused: {error}");
                            channel
                                .send(&response(
                                    config,
                                    request,
                                    Message::Fault {
                                        code,
                                        logical_call: error.logical_call,
                                        lane: None,
                                    },
                                ))
                                .map_err(|send_err| send_err.to_string())?;
                            if terminal {
                                close_worker_state(state);
                                stop.store(true, Ordering::Release);
                                return Err(error.to_string());
                            }
                            continue;
                        }
                    };
                    if let Err(error) =
                        channel.send(&response(config, request, Message::Accepted { request }))
                    {
                        state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .unreserve_completion(transfer.completion);
                        drop(lease);
                        return Err(error.to_string());
                    }
                    let result = send_snapshot_to_peer(state, config, build, &transfer, &snapshot);
                    drop(lease);
                    match result {
                        Ok(()) => channel
                            .send(&response(
                                config,
                                request,
                                Message::Completed {
                                    completion: transfer.completion,
                                },
                            ))
                            .map_err(|error| error.to_string())?,
                        Err(error) => {
                            eprintln!("worker peer transfer failed: {error}");
                            channel
                                .send(&response(
                                    config,
                                    request,
                                    Message::Fault {
                                        code: error.fault_code(FaultCode::Dependency),
                                        logical_call: error.logical_call,
                                        lane: None,
                                    },
                                ))
                                .map_err(|send_err| send_err.to_string())?;
                        }
                    }
                }
            }
            Message::BeginBroadcastPeer(broadcast) => {
                let (snapshot, lease) = match snapshot_broadcast_transfer(state, config, &broadcast)
                {
                    Ok(snapshot) => snapshot,
                    Err(error) => {
                        let code = error.fault_code(FaultCode::Dependency);
                        let terminal = error.is_context_lost();
                        eprintln!("worker broadcast snapshot refused: {error}");
                        channel
                            .send(&response(
                                config,
                                request,
                                Message::Fault {
                                    code,
                                    logical_call: error.logical_call,
                                    lane: None,
                                },
                            ))
                            .map_err(|send_err| send_err.to_string())?;
                        if terminal {
                            close_worker_state(state);
                            stop.store(true, Ordering::Release);
                            return Err(error.to_string());
                        }
                        continue;
                    }
                };
                if let Err(error) =
                    channel.send(&response(config, request, Message::Accepted { request }))
                {
                    state
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .unreserve_completion(broadcast.completion);
                    drop(lease);
                    return Err(error.to_string());
                }
                let result = send_broadcast_to_peer(state, config, build, &broadcast, &snapshot);
                drop(lease);
                match result {
                    Ok(()) => channel
                        .send(&response(
                            config,
                            request,
                            Message::Completed {
                                completion: broadcast.completion,
                            },
                        ))
                        .map_err(|error| error.to_string())?,
                    Err(error) => {
                        eprintln!("worker peer broadcast failed: {error}");
                        channel
                            .send(&response(
                                config,
                                request,
                                Message::Fault {
                                    code: error.fault_code(FaultCode::Dependency),
                                    logical_call: error.logical_call,
                                    lane: None,
                                },
                            ))
                            .map_err(|send_err| send_err.to_string())?;
                    }
                }
            }
            Message::BeginCollectivePlan(plan) => {
                let reserve_result = (|| -> Result<(), WorkerError> {
                    for step in &plan.steps {
                        for broadcast in &step.sends {
                            let _member = resolve_remote_broadcast_member(config, broadcast)?;
                        }
                    }
                    let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
                    if locked.closed {
                        return Err("collective plan rejected: worker session closed".into());
                    }
                    locked.reserve_completion(plan.completion)?;
                    Ok(())
                })();
                if let Err(error) = reserve_result {
                    let code = error.fault_code(FaultCode::Dependency);
                    let terminal = error.is_context_lost();
                    eprintln!("worker collective plan refused: {error}");
                    channel
                        .send(&response(
                            config,
                            request,
                            Message::Fault {
                                code,
                                logical_call: error.logical_call,
                                lane: None,
                            },
                        ))
                        .map_err(|send_err| send_err.to_string())?;
                    if terminal {
                        close_worker_state(state);
                        stop.store(true, Ordering::Release);
                        return Err(error.to_string());
                    }
                    continue;
                }
                if let Err(error) =
                    channel.send(&response(config, request, Message::Accepted { request }))
                {
                    state
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .unreserve_completion(plan.completion);
                    return Err(error.to_string());
                }
                let exec_result = execute_collective_plan(state, config, build, stop, &plan)
                    .and_then(|()| {
                        state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .complete(plan.completion)
                            .map_err(WorkerError::from)
                    });
                match exec_result {
                    Ok(()) => channel
                        .send(&response(
                            config,
                            request,
                            Message::Completed {
                                completion: plan.completion,
                            },
                        ))
                        .map_err(|error| error.to_string())?,
                    Err(error) => {
                        state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .unreserve_completion(plan.completion);
                        let code = error.fault_code(FaultCode::Dependency);
                        let terminal = error.is_context_lost();
                        eprintln!("worker collective plan failed: {error}");
                        channel
                            .send(&response(
                                config,
                                request,
                                Message::Fault {
                                    code,
                                    logical_call: error.logical_call,
                                    lane: None,
                                },
                            ))
                            .map_err(|send_err| send_err.to_string())?;
                        if terminal {
                            close_worker_state(state);
                            stop.store(true, Ordering::Release);
                            return Err(error.to_string());
                        }
                    }
                }
            }
            Message::Transfer(transfer) => {
                let result = if transfer.destination.worker == config.worker {
                    dispatch_ready(
                        state,
                        request,
                        Message::Transfer(transfer.clone()),
                        Duration::from_millis(config.timeout_ms),
                    )
                    .map(|_| ())
                } else {
                    transfer_to_peer(state, config, build, &transfer)
                };
                let message = match result {
                    Ok(()) => Message::Completed {
                        completion: transfer.completion,
                    },
                    Err(error) => {
                        eprintln!("worker peer transfer refused: {error}");
                        Message::Fault {
                            code: error.fault_code(FaultCode::Dependency),
                            logical_call: None,
                            lane: None,
                        }
                    }
                };
                channel
                    .send(&response(config, request, message))
                    .map_err(|error| error.to_string())?;
            }
            message => {
                let artifact_upload_id = match &message {
                    Message::Prepare(spec) => Some(spec.id),
                    Message::ArtifactChunk { artifact, .. } => Some(*artifact),
                    _ => None,
                };
                let fault_code = match &message {
                    Message::Prepare(_) | Message::ArtifactChunk { .. } => FaultCode::Artifact,
                    Message::RetireCompleted { .. } => FaultCode::Dependency,
                    _ => FaultCode::Execution,
                };
                let result = dispatch_ready(
                    state,
                    request,
                    message,
                    Duration::from_millis(config.timeout_ms),
                );
                if let Some(id) = artifact_upload_id {
                    let pending = state
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .uploads
                        .contains_key(&id);
                    if pending {
                        active_artifact_uploads.insert(id);
                    } else {
                        active_artifact_uploads.remove(&id);
                    }
                }
                let mut context_lost = None;
                let messages = match result {
                    Ok(messages) => messages,
                    Err(error) => {
                        continuing_write = false;
                        continuing_chunk = false;
                        eprintln!("worker operation refused: {error}");
                        let code = error.fault_code(fault_code);
                        if error.is_context_lost() {
                            context_lost = Some(error.to_string());
                        }
                        vec![Message::Fault {
                            code,
                            logical_call: error.logical_call,
                            lane: None,
                        }]
                    }
                };
                for message in messages {
                    channel
                        .send(&response(config, request, message))
                        .map_err(|error| error.to_string())?;
                }
                if let Some(detail) = context_lost {
                    close_worker_state(state);
                    stop.store(true, Ordering::Release);
                    return Err(detail);
                }
            }
        }
    }
}

/// RAII accounting for one accepted channel, including TLS handshakes still in progress.
/// Drop releases the slot on handshake errors and on every serving-thread exit.
struct ChannelPermit(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for ChannelPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Run the native CPU worker listener for an explicit, validated session configuration.
///
/// Validates configuration again, hashes the current executable for homogeneous-build
/// admission, opens partition runtimes, reads TLS credentials, and binds the configured
/// endpoint. Non-loopback listening requires the configuration opt-in. Emits a JSON readiness
/// record to stderr after binding. Accepted sockets consume a bounded channel permit during
/// TLS admission and serving; each TLS-accepted channel runs in a detached thread, which
/// performs application admission before handling worker operations.
///
/// Coordinator close/cancel, batch failure, or coordinator-channel failure stops listener
/// polling. Peer-channel errors and accept/TLS refusals are logged without normally stopping
/// the service. A stopped loop returns `Ok(())`; it does not propagate serving-thread errors
/// or join those threads. State is shared until its remaining channel/task owners finish.
///
/// # Errors
/// Returns setup failures (configuration, executable/TLS file reads, CPU admission, bind,
/// or readiness-address lookup) and accepted-channel timeout configuration failures as text.
/// Runtime and protocol failures during service are reported through faults and/or stderr,
/// not collected into this return value. Cleanup is best-effort, not an execution rollback.
/// Probe local device partitions and memory budgets for ephemeral rendezvous bootstrap.
///
/// Local partition count priority: explicit `local_partitions`, then `NUM_TRAINERS`, then
/// `CUDA_VISIBLE_DEVICES` (for CUDA/FakeCuda), then runtime discovery (or 1 for FakeCuda/CPU).
/// An optional `partition_budget_bytes` override caps or sets the per-partition budget in bytes.
///
/// # Errors
/// Returns an error if requested counts are zero, invalid, exceed available hardware devices,
/// or if device discovery fails.
pub fn probe_local_partitions(
    device: WorkerDeviceKind,
    local_partitions: Option<u32>,
    partition_budget_bytes: Option<u64>,
) -> Result<Vec<wire::bootstrap::JoinPartitionSpec>, String> {
    const DEFAULT_FAKE_BUDGET: u64 = 128 * 1024 * 1024;
    const DEFAULT_CPU_BUDGET: u64 = 256 * 1024 * 1024;

    if matches!(partition_budget_bytes, Some(0)) {
        return Err("`--partition-budget-bytes` must be nonzero".to_owned());
    }
    let budget_override = partition_budget_bytes;

    let env_trainers = match std::env::var("NUM_TRAINERS") {
        Ok(raw) if !raw.trim().is_empty() => {
            let parsed = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid NUM_TRAINERS `{raw}`"))?;
            if parsed == 0 {
                return Err("NUM_TRAINERS must be nonzero".to_owned());
            }
            Some(parsed)
        }
        _ => None,
    };

    let cuda_visible_count = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("nodevfiles") {
                Some(0u32)
            } else {
                let count = trimmed
                    .split(',')
                    .filter(|item| !item.trim().is_empty())
                    .count();
                Some(u32::try_from(count).map_err(|_| "CUDA_VISIBLE_DEVICES count overflow")?)
            }
        }
        Err(_) => None,
    };

    let requested_count = local_partitions.or(env_trainers);
    if matches!(requested_count, Some(0)) {
        return Err("local partition count must be nonzero".to_owned());
    }

    match device {
        WorkerDeviceKind::Cuda => {
            let mut runtime = system_runtime();
            let snapshot = runtime
                .discover()
                .map_err(|error| format!("CUDA device discovery failed: {error:?}"))?;
            let healthy: Vec<_> = snapshot
                .devices()
                .values()
                .filter(|entry| matches!(entry.health, DeviceHealth::Healthy))
                .collect();
            if healthy.is_empty() {
                return Err("no healthy CUDA devices found on this node".to_owned());
            }
            let target_count = match requested_count {
                Some(count) => count as usize,
                None => match cuda_visible_count {
                    Some(0) => {
                        return Err("CUDA_VISIBLE_DEVICES exposes zero CUDA devices".to_owned());
                    }
                    Some(visible) => (visible as usize).min(healthy.len()),
                    None => healthy.len(),
                },
            };
            if target_count > healthy.len() {
                return Err(format!(
                    "requested {target_count} local CUDA partitions, but only {} healthy CUDA devices were discovered",
                    healthy.len()
                ));
            }
            let mut specs = Vec::with_capacity(target_count);
            for entry in healthy.into_iter().take(target_count) {
                let raw_mem = entry
                    .memory
                    .available_bytes
                    .unwrap_or(entry.memory.api_total_bytes);
                let safe_default = raw_mem.saturating_mul(9) / 10;
                let budget_bytes = budget_override
                    .map_or(safe_default, |ov| {
                        if entry.memory.api_total_bytes > 0 {
                            ov.min(entry.memory.api_total_bytes)
                        } else {
                            ov
                        }
                    })
                    .max(1);
                specs.push(wire::bootstrap::JoinPartitionSpec {
                    device_ordinal: Some(entry.ordinal.get()),
                    budget_bytes,
                    threads: 0,
                });
            }
            Ok(specs)
        }
        WorkerDeviceKind::FakeCuda => {
            let count = requested_count
                .or_else(|| cuda_visible_count.filter(|&c| c > 0))
                .unwrap_or(1);
            let budget_bytes = budget_override.unwrap_or(DEFAULT_FAKE_BUDGET);
            Ok((0..count)
                .map(|ordinal| wire::bootstrap::JoinPartitionSpec {
                    device_ordinal: Some(ordinal),
                    budget_bytes,
                    threads: 0,
                })
                .collect())
        }
        WorkerDeviceKind::Metal => {
            #[cfg(target_os = "macos")]
            {
                let devices = system_devices();
                if devices.is_empty() {
                    return Err("no Apple Metal devices found on this node".to_owned());
                }
                let device_count = u32::try_from(devices.len()).unwrap_or(1).max(1);
                let count = requested_count.unwrap_or(device_count);
                let mut specs = Vec::with_capacity(count as usize);
                for idx in 0..count {
                    let ordinal = idx % device_count;
                    let raw_mem = devices[ordinal as usize].api_total_bytes;
                    let safe_default = if raw_mem > 0 {
                        raw_mem.saturating_mul(9) / 10
                    } else {
                        DEFAULT_FAKE_BUDGET
                    };
                    let budget_bytes = budget_override
                        .map_or(
                            safe_default,
                            |ov| {
                                if raw_mem > 0 { ov.min(raw_mem) } else { ov }
                            },
                        )
                        .max(1);
                    specs.push(wire::bootstrap::JoinPartitionSpec {
                        device_ordinal: Some(ordinal),
                        budget_bytes,
                        threads: 0,
                    });
                }
                Ok(specs)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err("Metal worker backend is only supported on macOS".to_owned())
            }
        }
        WorkerDeviceKind::Cpu => {
            let count = requested_count.unwrap_or(1);
            let budget_bytes = budget_override.unwrap_or(DEFAULT_CPU_BUDGET);
            Ok((0..count)
                .map(|_| wire::bootstrap::JoinPartitionSpec {
                    device_ordinal: None,
                    budget_bytes,
                    threads: 1,
                })
                .collect())
        }
    }
}

pub fn run_worker(config: &ClusterWorkerConfig) -> Result<(), String> {
    run_worker_with_listener(config, None, None, None)
}

/// Serve `config` using an optional pre-bound listener (avoiding port races after rendezvous),
/// an optional cooperative stop flag (used by Node 0's co-located worker thread), and an
/// optional initial-connect timeout (so joined workers do not hang indefinitely if a coordinator
/// exits before admitting them).
///
/// # Errors
/// Returns setup, validation, TLS, listener, initial-connect deadline, or timeout errors as text.
pub fn run_worker_with_listener(
    config: &ClusterWorkerConfig,
    prebound: Option<wire::Listener>,
    external_stop: Option<Arc<AtomicBool>>,
    initial_connect_timeout: Option<Duration>,
) -> Result<(), String> {
    config.validate()?;
    let build = executable_digest()?;
    let state = Arc::new(Mutex::new(WorkerState::new(config.clone())?));
    let stop = external_stop.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let active_channels = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // Bound both a coordinator's control/auxiliary channels and direct peer channels, with a
    // hard cap so configured membership cannot imply an unbounded serving-thread population.
    let channel_limit = config
        .members
        .len()
        .saturating_mul(2)
        .saturating_add(2)
        .min(1024);
    let tls = Arc::new(config.server_tls()?);
    let handshake_timeout = Duration::from_millis(config.timeout_ms)
        .min(Duration::from_secs(15))
        .max(Duration::from_secs(2));
    let listener = match prebound {
        Some(listener) => listener,
        None => wire::Listener::bind(
            config
                .endpoint
                .parse()
                .map_err(|_| "invalid worker endpoint")?,
            config.allow_non_loopback,
        )
        .map_err(|error| error.to_string())?,
    };
    let initial_deadline = initial_connect_timeout.map(|budget| std::time::Instant::now() + budget);
    let coordinator_seen = Arc::new(AtomicBool::new(false));
    let mut channel_threads: Vec<std::thread::JoinHandle<()>> = Vec::new();
    eprintln!(
        "{}",
        serde_json::json!({"cluster_worker_ready":true,"pid":std::process::id(),"worker":config.worker.0,"endpoint":listener.local_addr().map_err(|error| error.to_string())?.to_string()})
    );
    let mut startup_error: Option<String> = None;
    while !stop.load(Ordering::Acquire) {
        let mut idx = 0;
        while idx < channel_threads.len() {
            if channel_threads[idx].is_finished() {
                let handle = channel_threads.swap_remove(idx);
                drop(handle.join());
            } else {
                idx += 1;
            }
        }
        if !coordinator_seen.load(Ordering::Acquire)
            && let Some(deadline) = initial_deadline
            && std::time::Instant::now() >= deadline
        {
            startup_error =
                Some("coordinator never connected before worker startup deadline".to_owned());
            break;
        }
        match listener.accept_socket(Duration::from_millis(200)) {
            Ok(socket) => {
                if active_channels.fetch_add(1, Ordering::AcqRel) >= channel_limit {
                    active_channels.fetch_sub(1, Ordering::AcqRel);
                    drop(socket);
                    eprintln!("worker active channel budget exhausted");
                    continue;
                }
                let permit = ChannelPermit(active_channels.clone());
                let (config, state, stop, tls, coordinator_seen) = (
                    config.clone(),
                    state.clone(),
                    stop.clone(),
                    tls.clone(),
                    coordinator_seen.clone(),
                );
                // Run the mTLS handshake inside the per-channel thread so slow WAN handshakes
                // never serialize or stall concurrent peer connections on the accept loop.
                channel_threads.push(std::thread::spawn(move || {
                    let _permit = permit;
                    let mut channel = match Channel::accept(
                        socket,
                        &tls,
                        wire::Limits::default(),
                        handshake_timeout,
                    ) {
                        Ok(channel) => channel,
                        Err(error) => {
                            if !stop.load(Ordering::Acquire) {
                                eprintln!("worker TLS handshake refused: {error}");
                            }
                            return;
                        }
                    };
                    if let Err(error) =
                        channel.set_timeout(Duration::from_millis(config.timeout_ms))
                    {
                        eprintln!("worker channel timeout setup failed: {error}");
                        return;
                    }
                    let coordinator = config.members.iter().any(|member| {
                        member.worker.0 == 0
                            && member.certificate_sha256 == channel.peer_certificate()
                    });
                    // The first admitted coordinator socket is the primary control channel;
                    // subsequent coordinator sockets are auxiliary transfer channels whose
                    // drop/reset must not terminate a healthy worker.
                    let is_primary_coordinator =
                        coordinator && !coordinator_seen.swap(true, Ordering::AcqRel);
                    if let Err(error) = serve_channel(channel, &config, build, &state, &stop) {
                        eprintln!("worker channel ended: {error}");
                    }
                    if is_primary_coordinator {
                        stop.store(true, Ordering::Release);
                        close_worker_state(&state);
                    }
                }));
            }
            Err(wire::transport::TransportError::Deadline) => {}
            Err(error) => {
                eprintln!("worker channel refused: {error}");
            }
        }
    }
    stop.store(true, Ordering::Release);
    close_worker_state(&state);
    for handle in channel_threads {
        drop(handle.join());
    }
    if let Some(error) = startup_error {
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
#[path = "worker_test.rs"]
mod tests;
