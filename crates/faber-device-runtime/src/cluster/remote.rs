//! Coordinator-side multiplexed GPU cluster client, `RemotePartition` runtime adapter,
//! and `TcpClusterFabric` cross-node transfer plane.
//!
//! Each worker node owns one shared `Arc<Mutex<NodeClient>>` multiplexing all `K`
//! `RemotePartition` instances hosted by that worker over one authenticated control
//! mTLS channel plus lazily pooled auxiliary channels for concurrent cross-node
//! `BeginBroadcastPeer` transfers.
//!
//! Pipelining follows Rule 9 ("invisible laziness"): `clear_range`, `write_async`,
//! `launch`, `set_gpu_timing`, and intra-node `copy_from_peer` enqueue commands into
//! the node's outbound buffer without waiting for per-call network replies, coalescing
//! consecutive GPU launches into `SubmitGpuBatch` frames and flushing via
//! `Channel::send_batch` at thresholds or explicit ordering points (`read`, `sync`,
//! `release`, `alloc`, `compile`, and cross-node transfer barriers).

use super::client::{ClusterConfig, ColocatedWorkerGuard, WorkerProcess};
use super::config::{ClusterWorkerConfig, IdentityFiles, WorkerDeviceKind, executable_digest};
use radix_device_cluster as wire;
use radix_device_core::{
    DeviceBackend, DeviceClass, HostError, HostResult,
    cluster_plan::{WorkerId as CoreWorkerId, WorkerIdentity, WorkerIncarnation},
    device_handle::{DeviceHandle, DeviceHandleKind},
    device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId},
    discovery::{
        ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceDiscoverySnapshot,
        DeviceHealth, DeviceMemory, DtypeSurface, P2pProbeState, ProbeProvenance,
    },
    mesh::{DeviceMesh, MeshLinkTier},
    partition::{
        MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
        WorkerEndpointBinding,
    },
    registry::OpenedDevice,
    runtime::{
        Arg, BUFFER_BINDING_ALIGNMENT_BYTES, ClusterPartitionStats, ClusterStats,
        ClusterWorkerStats, DeviceRuntime, EntryGpuStats, LaunchGeometry, LaunchId, MappedRegion,
        ModuleCacheKey, ModuleId, ModuleSource, PeerEndpoint, PeerLinkClass, PeerSource,
        RuntimeStats, StreamEvent,
    },
    span::{
        ClusterAllGatherSlice, ClusterCollectiveStats, ClusterFabric, ClusterTransfer,
        SpanningRuntime,
    },
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};
use wire::transport::PeerAuthorization;
use wire::{Channel, CompletionId, Envelope, FaultCode, Message, PeerTarget, RequestId, Version};

/// Flush queued outbound pipelined frames once the buffer reaches this many envelopes.
const PIPELINE_ENVELOPE_FLUSH_THRESHOLD: usize = 32;

/// Maximum GPU launches packed into one `SubmitGpuBatch` envelope so frames stay well-bounded.
const GPU_LAUNCH_BATCH_LIMIT: usize = 64;

/// Retire worker completion history once this many unretired IDs have accumulated at a barrier.
const COMPLETION_RETIRE_THRESHOLD: usize = wire::MAX_COLLECTION_ITEMS / 2;

/// Maximum concurrent `BeginBroadcastPeer` streams dispatched simultaneously from one source
/// worker across distinct destination workers.
const MAX_CONCURRENT_SENDS_PER_WORKER: usize = 8;

/// Distinct destination worker threshold above which a single-source identical-payload
/// broadcast switches from 1-hop star fan-out to a binomial tree (`ceil(log2(M + 1))`
/// rounds, `<= 1` outbound peer transfer per worker per round).
const TREE_BROADCAST_MIN_PEERS: usize = MAX_CONCURRENT_SENDS_PER_WORKER;

/// Distinct worker threshold above which multi-writer buffer `AllGather` switches from
/// pairwise 1-hop fan-out to hierarchical 2-level Bruck `O(log W)` `AllGather`.
/// Small clusters (`<= 4` workers) stay on the direct 1-hop path with zero extra setup.
const ALLGATHER_MIN_WORKERS: usize = 4;

/// Maximum `Message::Read` or `Message::Release` frames packed into one pipelined
/// `Channel::send_batch` round trip on a single worker control channel.
const CONTROL_RPC_BATCH_LIMIT: usize = 64;

/// Hard ceiling on scoped coordinator helper threads used for parallel worker connect,
/// sync barriers, and cross-node transfer dispatch so high worker counts (`W >= 256`) never
/// cause an OS thread storm.
pub(super) const MAX_CLUSTER_CONTROL_THREADS: usize = 32;

/// Execute `work` across `items` using at most `max_threads` scoped OS threads, returning
/// each item's outcome in its original index order.
pub(super) fn run_bounded_parallel<T, R, F>(
    items: Vec<T>,
    max_threads: usize,
    work: F,
) -> Vec<HostResult<R>>
where
    T: Send,
    R: Send,
    F: Fn(T) -> HostResult<R> + Sync,
{
    let count = items.len();
    if count == 0 {
        return Vec::new();
    }
    if count == 1 || max_threads <= 1 {
        return items.into_iter().map(work).collect();
    }
    let threads = count.min(max_threads);
    let inputs: Vec<Mutex<Option<T>>> = items
        .into_iter()
        .map(|item| Mutex::new(Some(item)))
        .collect();
    let outputs: Vec<Mutex<Option<HostResult<R>>>> = (0..count).map(|_| Mutex::new(None)).collect();
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let work_ref = &work;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let idx = cursor.fetch_add(1, Ordering::AcqRel);
                    if idx >= count {
                        break;
                    }
                    let Some(item) = inputs[idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                    else {
                        continue;
                    };
                    let result = work_ref(item);
                    *outputs[idx].lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
                }
            });
        }
    });
    outputs
        .into_iter()
        .map(|slot| {
            slot.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .unwrap_or_else(|| Err(HostError::internal("cluster helper thread missing result")))
        })
        .collect()
}

/// Maximum payload bytes per single `BroadcastPeerRange` slice so large transfers stay well
/// below the worker's `max_inflight_bytes` snapshot budget.
const MAX_BROADCAST_SLICE_BYTES: u64 = 32 * 1024 * 1024;

/// Cached worker-wide compiled module metadata (uploaded once per worker node, shared across GPUs).
struct CompiledRemoteModule {
    artifact_id: wire::ArtifactId,
    module_id: ModuleId,
    entries: Vec<String>,
}

/// Live allocation tracked on one remote partition.
struct RemoteAllocation {
    /// `None` represents a zero-byte logical buffer that needs no worker-side reservation.
    remote: Option<wire::RemoteHandle>,
    len_bytes: u64,
    /// Per-leaf byte reservation contributed by this allocation (equals `len_bytes` on leaf
    /// workers; equals `len_bytes` for replicas or the worst-case leaf share for slab windows on
    /// recursive sub-cluster controllers).
    leaf_bytes: u64,
}

/// Conservative upper bound on the bytes held by any single leaf partition inside a sub-cluster
/// controller for an `AllocSlabWindow` covering `owned` / `extent` across `leaf_stride` leaves.
fn slab_max_leaf_bytes(
    owned: (u64, u64),
    extent: (u64, u64),
    spec: &wire::WireSlabSpec,
    leaf_stride: u64,
) -> u64 {
    let window_len = extent.1.saturating_sub(extent.0);
    let owned_len = owned.1.saturating_sub(owned.0);
    if window_len == 0 || owned_len == 0 {
        return 0;
    }
    let unit = spec.row_bytes.max(1).saturating_mul(spec.align_rows.max(1));
    let units = owned_len.div_ceil(unit);
    let max_leaf_units = units.div_ceil(leaf_stride.max(1));
    let max_leaf_owned = max_leaf_units.saturating_mul(unit);
    max_leaf_owned
        .saturating_add(spec.halo_bytes.saturating_mul(2))
        .min(window_len)
}

/// Reusable auxiliary coordinator-to-worker mTLS channel carrying its monotonic request counter.
struct AuxChannel {
    channel: Channel,
    next_request: u64,
}

/// Metadata for one pipelined `AllocZeroed` awaiting its deferred `Allocated` receipt.
struct PendingAllocAck {
    request: RequestId,
    partition: u32,
    handle_id: u64,
    remote: wire::RemoteHandle,
    len_bytes: u64,
}

/// Shared coordinator connection to one remote GPU worker node.
///
/// All `K` `RemotePartition` instances on the same worker share one `Arc<Mutex<NodeClient>>`.
pub struct NodeClient {
    config: ClusterWorkerConfig,
    coordinator: IdentityFiles,
    extra_features: u64,
    admitted: wire::Admission,
    channel: Channel,
    /// Auxiliary authenticated channels for concurrent `BeginBroadcastPeer` transfers.
    data_channels: Vec<(Option<CompletionId>, AuxChannel)>,
    next_request: u64,
    /// Cluster-wide monotonic completion ID allocator so cross-worker `PeerBroadcastChunk`
    /// transfer IDs never collide with a destination worker's own local completion IDs.
    global_completion: Arc<AtomicU64>,
    /// Highest completion ID observed on this worker (local or incoming peer broadcast).
    max_completion_seen: u64,
    unretired_completions: usize,
    next_handle_id: u64,
    /// Recycled handle IDs returned by cleanly released remote buffers.
    free_handles: VecDeque<u64>,
    /// Strictly monotonic generation counter for recycled handle IDs (starting at 2) so every
    /// reused handle satisfies `ResourceTable`'s `generation > max_generation` invariant.
    next_reuse_generation: u64,
    next_artifact_id: u64,
    next_module_id: u64,
    next_launch_id: u64,
    next_peer_source_id: u64,
    next_event_id: u64,
    /// Outbound non-blocking envelopes queued until threshold or barrier flush.
    pending: Vec<Envelope>,
    /// Consecutive GPU launches coalesced into a single `SubmitGpuBatch` envelope.
    pending_launches: Vec<wire::GpuLaunch>,
    /// Deferred `Message::Allocated` replies expected for pipelined `AllocZeroed` requests.
    pending_alloc_acks: VecDeque<PendingAllocAck>,
    /// Pipelined no-ACK envelopes (and the remote handles they reference) sent since the last
    /// synchronized barrier, so dependent `StaleHandle` faults behind a failed `AllocZeroed`
    /// can be reconciled cleanly without desynchronizing or aborting the control channel.
    queued_pipelined_ops: BTreeMap<RequestId, Vec<wire::RemoteHandle>>,
    /// Partitions on this worker that have un-synced GPU stream work.
    dirty_partitions: BTreeSet<u32>,
    /// Map from global partition ID to its configured device ordinal on this worker.
    partition_ordinals: BTreeMap<u32, u32>,
    /// Map from global partition ID to its configured memory budget in bytes.
    partition_budgets: BTreeMap<u32, u64>,
    /// For recursive sub-cluster controllers (`FEATURE_SUBCLUSTER`), tracks
    /// `(leaf_stride, per_leaf_budget_bytes)` so replica allocations enforce the per-leaf memory
    /// ceiling synchronously while slab windows account for each leaf's share.
    subcluster_leaf_budget: Option<(u64, u64)>,
    /// Live per-leaf byte reservation on this sub-cluster controller.
    subcluster_leaf_used: u64,
    /// Confirmed per-partition high-water allocation bytes for accurate rollback when a
    /// pipelined `AllocZeroed` is rejected by the worker with `FaultCode::Budget`.
    confirmed_peak_bytes: BTreeMap<u32, u64>,
    /// Intra-worker `(source_partition_id, destination_partition_id)` pairs that lack direct
    /// P2P connectivity and must stage through host memory rather than claim `Peer`.
    non_peer_pairs: BTreeSet<(u32, u32)>,
    /// Node-wide deduplicated module cache keyed by `ModuleSource::cache_key()`.
    modules: BTreeMap<ModuleCacheKey, CompiledRemoteModule>,
    /// Reverse lookup from `ModuleId` to `(ArtifactId, declared entries)`.
    module_by_id: BTreeMap<ModuleId, (wire::ArtifactId, Vec<String>)>,
    /// Per-partition sets of module IDs compiled/retained on each partition.
    partition_modules: BTreeMap<u32, BTreeSet<ModuleId>>,
    /// Number of `Prepare` + `ArtifactChunk` module uploads performed for this worker node.
    module_upload_count: u64,
    /// Cumulative module source bytes uploaded to this worker node.
    artifact_bytes_uploaded: u64,
    /// Latest scalar worker-level counters observed via `Message::Inspect`.
    last_inspect: WorkerInspectSummary,
    /// Live allocations keyed by `(global_partition_id, DeviceHandle.id)`.
    allocations: BTreeMap<(u32, u64), RemoteAllocation>,
    /// Active intra-node `peer_source` tokens mapping token ID -> `(source_handle, offset, len)`.
    peer_sources: BTreeMap<u64, (wire::RemoteHandle, u64, u64)>,
    /// Cached per-partition `RuntimeStats`, updated locally and refreshed from `Inspect`.
    partition_stats: BTreeMap<u32, RuntimeStats>,
    /// Cumulative bytes sent over cross-node `BeginBroadcastPeer` transfers from this node.
    cross_node_sent_bytes: u64,
    /// Cumulative cross-node `BeginBroadcastPeer` operations issued from this node.
    cross_node_broadcast_count: u64,
    /// Whether worker-side counters changed since the last `Message::Inspect` refresh.
    inspect_dirty: bool,
    #[cfg(test)]
    inspect_rpc_count: u64,
    #[cfg(test)]
    sync_batch_count: u64,
    gpu_timing_enabled: bool,
    closed: bool,
    /// Optional owned local worker subprocess (reaped on drop after `Close`).
    _process: Option<WorkerProcess>,
    /// Optional co-located Node 0 worker thread synthesized by `--cluster env` (joined after `Close`).
    _colocated_worker: Option<Arc<ColocatedWorkerGuard>>,
}

/// Latest scalar worker-level counters refreshed from `Message::Inspect`.
#[derive(Default, Clone, Copy)]
struct WorkerInspectSummary {
    process_id: u32,
    resource_bytes: u64,
    peak_resource_bytes: u64,
    allocation_calls: u64,
    artifact_bytes: u64,
    read_bytes: u64,
    write_bytes: u64,
    peer_sent_bytes: u64,
    peer_received_bytes: u64,
    local_transfer_bytes: u64,
    reduction_bytes: u64,
    sub_span_moved_bytes: u64,
    sub_span_transfers: u64,
    sub_span_peer_bytes: u64,
    sub_span_cluster_peer_bytes: u64,
    sub_span_host_staged_bytes: u64,
    sub_configured_workers: u64,
    sub_global_partitions: u64,
    sub_max_partition_peak_bytes: u64,
}

/// Convert a wire fault code into the appropriate `HostError` category.
fn fault_to_host_error(worker: wire::WorkerId, code: FaultCode, detail: &str) -> HostError {
    match code {
        FaultCode::Budget => HostError::device_out_of_memory_detail(format!(
            "cluster worker {} out of memory ({detail})",
            worker.0
        )),
        FaultCode::ContextLost => HostError {
            code: "E_CUDA_CONTEXT_LOST".to_owned(),
            message: format!("cluster worker {} lost GPU context ({detail})", worker.0),
            retryable: false,
            launch_ids: Vec::new(),
            args: vec![("fault", "context_lost".to_owned())],
        },
        FaultCode::StaleHandle => HostError::device_invalid_handle(format!(
            "cluster worker {} stale handle ({detail})",
            worker.0
        )),
        _ => HostError::internal(format!(
            "cluster worker {} fault {code:?} ({detail})",
            worker.0
        )),
    }
}

/// Open and admit a raw coordinator `Channel` to `config`, retrying startup `ConnectionRefused`.
fn connect_admitted_channel(
    config: &ClusterWorkerConfig,
    coordinator: &IdentityFiles,
    extra_features: u64,
) -> HostResult<(Channel, wire::Admission)> {
    let endpoint = config
        .endpoint
        .parse()
        .map_err(|_| HostError::invalid_args("invalid cluster worker endpoint"))?;
    let own = config
        .members
        .iter()
        .find(|m| m.worker.0 == 0)
        .ok_or_else(|| HostError::invalid_args("cluster worker membership omits coordinator"))?;
    let peer = config
        .members
        .iter()
        .find(|m| m.worker == config.worker)
        .ok_or_else(|| HostError::invalid_args("cluster worker membership omits self"))?;
    let creds = coordinator
        .credentials()
        .map_err(|err| HostError::internal(format!("coordinator credentials: {err}")))?;
    let tls = wire::TlsClientConfig::new(creds, [peer.certificate_sha256])
        .map_err(|err| HostError::internal(format!("cluster TLS: {err:?}")))?;
    let server_name = peer.tls_server_name();
    let started = Instant::now();
    let startup_budget = Duration::from_millis(config.timeout_ms).max(Duration::from_secs(15));
    let mut channel = loop {
        let remaining = startup_budget
            .checked_sub(started.elapsed())
            .filter(|rem| !rem.is_zero())
            .ok_or_else(|| {
                HostError::internal(format!(
                    "worker {} readiness deadline expired",
                    config.worker.0
                ))
            })?;
        let timeout = remaining.min(Duration::from_millis(config.timeout_ms));
        match Channel::connect(
            endpoint,
            &server_name,
            &tls,
            wire::Limits::default(),
            timeout,
        ) {
            Ok(channel) => break channel,
            Err(wire::transport::TransportError::Io(error))
                if error.kind() == std::io::ErrorKind::ConnectionRefused
                    && started.elapsed() < startup_budget =>
            {
                std::thread::sleep(
                    Duration::from_millis(20).min(startup_budget.saturating_sub(started.elapsed())),
                );
            }
            Err(error) => {
                return Err(HostError::internal(format!(
                    "worker {} connect: {error:?}",
                    config.worker.0
                )));
            }
        }
    };
    channel
        .set_timeout(Duration::from_millis(config.timeout_ms))
        .map_err(|err| HostError::internal(format!("worker timeout: {err:?}")))?;
    let build = executable_digest()
        .map_err(|err| HostError::internal(format!("worker executable digest: {err}")))?;
    let mut available = config
        .admission(config.identity(), build)
        .map_err(|err| HostError::invalid_args(format!("worker admission template: {err}")))?;
    available.features |= extra_features;
    channel
        .authorize(PeerAuthorization {
            job: config.job,
            session: config.session,
            identity: config.identity(),
            certificate: peer.certificate_sha256,
            capabilities: available,
        })
        .map_err(|err| HostError::internal(format!("worker authorization: {err:?}")))?;
    let identity = config.member_identity(own.worker, own.incarnation);
    let mut admit_payload = config
        .admission(identity, build)
        .map_err(|err| HostError::invalid_args(format!("coordinator admission: {err}")))?;
    admit_payload.features |= extra_features;
    channel
        .send(&Envelope {
            job: config.job,
            session: config.session,
            request: RequestId(1),
            message: Message::Admit(admit_payload),
        })
        .map_err(|err| {
            HostError::internal(format!("worker {} admit send: {err:?}", config.worker.0))
        })?;
    let reply = channel.receive().map_err(|err| {
        HostError::internal(format!("worker {} admit receive: {err:?}", config.worker.0))
    })?;
    match reply.message {
        Message::Admitted(admitted) => Ok((channel, admitted)),
        Message::Fault { code, .. } => Err(fault_to_host_error(
            config.worker,
            code,
            "admission refused",
        )),
        other => Err(HostError::internal(format!(
            "worker {} did not admit: {other:?}",
            config.worker.0
        ))),
    }
}

impl NodeClient {
    /// Connect to one configured GPU worker node, perform mTLS admission, and cache its
    /// discovered hardware descriptors.
    pub fn connect(
        config: ClusterWorkerConfig,
        coordinator: &IdentityFiles,
        process: Option<WorkerProcess>,
        colocated_worker: Option<Arc<ColocatedWorkerGuard>>,
        global_completion: Arc<AtomicU64>,
    ) -> HostResult<Self> {
        Self::connect_with_features(
            config,
            coordinator,
            process,
            colocated_worker,
            global_completion,
            0,
        )
    }

    /// Connect to a remote worker or recursive sub-cluster controller with optional extra feature
    /// bits (such as [`wire::FEATURE_SUBCLUSTER`]).
    pub(super) fn connect_with_features(
        config: ClusterWorkerConfig,
        coordinator: &IdentityFiles,
        process: Option<WorkerProcess>,
        colocated_worker: Option<Arc<ColocatedWorkerGuard>>,
        global_completion: Arc<AtomicU64>,
        extra_features: u64,
    ) -> HostResult<Self> {
        let (channel, admitted) = connect_admitted_channel(&config, coordinator, extra_features)?;
        let mut partition_ordinals = BTreeMap::new();
        let mut partition_budgets = BTreeMap::new();
        let mut partition_stats = BTreeMap::new();
        let mut partition_modules = BTreeMap::new();
        for (local_index, part) in config.partitions.iter().enumerate() {
            let ordinal = part
                .device_ordinal
                .unwrap_or_else(|| u32::try_from(local_index).unwrap_or(u32::MAX));
            partition_ordinals.insert(part.id, ordinal);
            partition_budgets.insert(part.id, part.budget_bytes);
            partition_stats.insert(part.id, RuntimeStats::default());
            partition_modules.insert(part.id, BTreeSet::new());
        }
        let non_peer_pairs: BTreeSet<(u32, u32)> =
            admitted.non_peer_pairs.iter().copied().collect();
        Ok(Self {
            config,
            coordinator: coordinator.clone(),
            extra_features,
            admitted,
            channel,
            data_channels: Vec::new(),
            next_request: 1,
            global_completion,
            max_completion_seen: 0,
            unretired_completions: 0,
            next_handle_id: 0,
            free_handles: VecDeque::new(),
            next_reuse_generation: 2,
            next_artifact_id: 0,
            next_module_id: 0,
            next_launch_id: 0,
            next_peer_source_id: 0,
            next_event_id: 0,
            pending: Vec::new(),
            pending_launches: Vec::new(),
            pending_alloc_acks: VecDeque::new(),
            queued_pipelined_ops: BTreeMap::new(),
            dirty_partitions: BTreeSet::new(),
            partition_ordinals,
            partition_budgets,
            subcluster_leaf_budget: None,
            subcluster_leaf_used: 0,
            confirmed_peak_bytes: BTreeMap::new(),
            non_peer_pairs,
            modules: BTreeMap::new(),
            module_by_id: BTreeMap::new(),
            partition_modules,
            module_upload_count: 0,
            artifact_bytes_uploaded: 0,
            last_inspect: WorkerInspectSummary::default(),
            allocations: BTreeMap::new(),
            peer_sources: BTreeMap::new(),
            partition_stats,
            cross_node_sent_bytes: 0,
            cross_node_broadcast_count: 0,
            inspect_dirty: true,
            #[cfg(test)]
            inspect_rpc_count: 0,
            #[cfg(test)]
            sync_batch_count: 0,
            gpu_timing_enabled: false,
            closed: false,
            _process: process,
            _colocated_worker: colocated_worker,
        })
    }

    /// Configure per-leaf budget enforcement for a recursive sub-cluster controller client.
    pub(super) fn set_subcluster_leaf_budget(
        &mut self,
        leaf_stride: usize,
        per_leaf_budget_bytes: u64,
    ) {
        self.subcluster_leaf_budget = Some((leaf_stride.max(1) as u64, per_leaf_budget_bytes));
    }

    /// Number of unacknowledged pipelined `AllocZeroed` frames currently in flight.
    #[cfg(test)]
    #[must_use]
    pub fn pending_alloc_ack_count(&self) -> usize {
        self.pending_alloc_acks.len()
    }

    /// Number of `ModuleSource` uploads sent to this worker node.
    #[cfg(test)]
    #[must_use]
    pub const fn module_upload_count(&self) -> u64 {
        self.module_upload_count
    }

    /// Cumulative cross-node bytes sent from this worker via `BeginBroadcastPeer`.
    #[cfg(test)]
    #[must_use]
    pub const fn cross_node_sent_bytes(&self) -> u64 {
        self.cross_node_sent_bytes
    }

    /// Cumulative cross-node `BeginBroadcastPeer` operations initiated on this worker.
    #[cfg(test)]
    #[must_use]
    pub const fn cross_node_broadcast_count(&self) -> u64 {
        self.cross_node_broadcast_count
    }

    /// Cumulative `Message::Inspect` RPCs issued to this worker.
    #[cfg(test)]
    #[must_use]
    pub const fn inspect_rpc_count(&self) -> u64 {
        self.inspect_rpc_count
    }

    /// Cumulative batched sync/inspect round-trips issued to this worker.
    #[cfg(test)]
    #[must_use]
    pub const fn sync_batch_count(&self) -> u64 {
        self.sync_batch_count
    }

    /// Number of recycled handle IDs queued for reuse.
    #[cfg(test)]
    #[must_use]
    pub fn free_handle_count(&self) -> usize {
        self.free_handles.len()
    }

    /// Number of pooled auxiliary data channels currently held for this worker.
    #[cfg(test)]
    #[must_use]
    pub fn data_channel_count(&self) -> usize {
        self.data_channels.len()
    }

    /// Admitted per-partition hardware descriptors reported by this worker.
    #[must_use]
    pub fn partition_descriptors(&self) -> &[wire::PartitionDescriptor] {
        &self.admitted.partition_descriptors
    }

    /// Whether this admitted worker supports autonomous `BeginCollectivePlan` execution.
    fn supports_axis_collective(&self) -> bool {
        self.admitted.features & wire::FEATURE_AXIS_COLLECTIVE != 0
    }

    fn check_open(&self) -> HostResult<()> {
        if self.closed {
            Err(HostError::internal(format!(
                "cluster worker {} channel is closed",
                self.config.worker.0
            )))
        } else {
            Ok(())
        }
    }

    fn alloc_request(&mut self) -> HostResult<RequestId> {
        self.next_request = self
            .next_request
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster request id space exhausted"))?;
        Ok(RequestId(self.next_request))
    }

    fn alloc_completion(&mut self) -> HostResult<CompletionId> {
        let prev = self.global_completion.fetch_add(1, Ordering::AcqRel);
        let next = prev
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster completion id space exhausted"))?;
        self.max_completion_seen = self.max_completion_seen.max(next);
        self.unretired_completions = self.unretired_completions.saturating_add(1);
        Ok(CompletionId(next))
    }

    fn note_incoming_completion(&mut self, completion: CompletionId) {
        self.max_completion_seen = self.max_completion_seen.max(completion.0);
        self.unretired_completions = self.unretired_completions.saturating_add(1);
    }

    fn alloc_remote_handle(&mut self) -> HostResult<wire::RemoteHandle> {
        if let Some(id) = self.free_handles.pop_front() {
            let generation = self.next_reuse_generation;
            self.next_reuse_generation = self
                .next_reuse_generation
                .checked_add(1)
                .ok_or_else(|| HostError::internal("cluster handle generation space exhausted"))?;
            return Ok(wire::RemoteHandle {
                worker: self.config.worker,
                incarnation: self.config.incarnation,
                id,
                generation,
            });
        }
        self.next_handle_id = self
            .next_handle_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster handle id space exhausted"))?;
        Ok(wire::RemoteHandle {
            worker: self.config.worker,
            incarnation: self.config.incarnation,
            id: self.next_handle_id,
            generation: 1,
        })
    }

    fn wrap(&mut self, message: Message) -> HostResult<Envelope> {
        let request = self.alloc_request()?;
        Ok(Envelope {
            job: self.config.job,
            session: self.config.session,
            request,
            message,
        })
    }

    /// Pack any buffered `pending_launches` into a `SubmitGpuBatch` envelope inside `pending`.
    fn seal_pending_launches(&mut self) -> HostResult<()> {
        if self.pending_launches.is_empty() {
            return Ok(());
        }
        let launches = std::mem::take(&mut self.pending_launches);
        let mut handles = Vec::new();
        for launch in &launches {
            for arg in &launch.args {
                if let wire::GpuArg::Buffer { handle, .. } = arg {
                    handles.push(*handle);
                }
            }
        }
        let envelope = self.wrap(Message::SubmitGpuBatch { launches })?;
        if !handles.is_empty() {
            self.queued_pipelined_ops.insert(envelope.request, handles);
        }
        self.pending.push(envelope);
        Ok(())
    }

    /// Enqueue a non-blocking pipelined message, returning its assigned `RequestId`, and flush
    /// if the outbound threshold is reached.
    fn enqueue_pipelined(&mut self, message: Message) -> HostResult<RequestId> {
        self.check_open()?;
        self.seal_pending_launches()?;
        let tracked_handles = match &message {
            Message::Write { handle, .. } | Message::ClearRange { handle, .. } => vec![*handle],
            Message::LocalPeerCopy {
                source,
                destination,
                ..
            } => vec![*source, *destination],
            Message::SubmitSubSpan(launch) => launch
                .args
                .iter()
                .filter_map(|arg| match arg {
                    wire::GpuArg::Buffer { handle, .. } => Some(*handle),
                    wire::GpuArg::Bytes(_) => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let envelope = self.wrap(message)?;
        let request = envelope.request;
        if !tracked_handles.is_empty() {
            self.queued_pipelined_ops.insert(request, tracked_handles);
        }
        self.pending.push(envelope);
        if self.pending.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
            self.flush_pipelined()?;
        }
        Ok(request)
    }

    /// Reconcile a rejected deferred allocation out of local tracking tables.
    fn reconcile_failed_alloc(&mut self, ack: &PendingAllocAck) {
        if let Some(removed) = self.allocations.remove(&(ack.partition, ack.handle_id)) {
            if self.subcluster_leaf_budget.is_some() {
                self.subcluster_leaf_used =
                    self.subcluster_leaf_used.saturating_sub(removed.leaf_bytes);
            }
            let confirmed_peak = self
                .confirmed_peak_bytes
                .get(&ack.partition)
                .copied()
                .unwrap_or(0);
            let stats = self.partition_stats.entry(ack.partition).or_default();
            stats.live_buffers = stats.live_buffers.saturating_sub(1);
            stats.allocated_bytes = stats.allocated_bytes.saturating_sub(ack.len_bytes);
            stats.peak_allocated_bytes = confirmed_peak.max(stats.allocated_bytes);
            stats.buffer_alloc_count = stats.buffer_alloc_count.saturating_sub(1);
        }
    }

    /// Whether `request` was a queued pipelined operation referencing any rejected allocation.
    fn is_dependent_stale_fault(
        &self,
        request: RequestId,
        code: FaultCode,
        failed_handles: &[wire::RemoteHandle],
    ) -> bool {
        code == FaultCode::StaleHandle
            && self
                .queued_pipelined_ops
                .get(&request)
                .is_some_and(|handles| handles.iter().any(|h| failed_handles.contains(h)))
    }

    /// Drain all deferred `Message::Allocated` acknowledgements for pipelined `AllocZeroed` calls.
    ///
    /// Must be called after `flush_pipelined()` and before sending any ACK-bearing control frame
    /// so responses remain strictly aligned with their initiating `RequestId`s.
    ///
    /// Matching recoverable `FaultCode::Budget` replies reconcile the failed allocation's local
    /// bookkeeping, discard any dependent `StaleHandle` faults emitted by pipelined writes,
    /// clears, copies, or launches queued behind that rejected handle, and fence the control
    /// stream with `Inspect` if dependent ops were queued after the final allocation receipt so
    /// the channel stays open and synchronized for subsequent allocations on every partition.
    fn drain_pending_alloc_acks(&mut self) -> HostResult<()> {
        let mut first_recoverable: Option<HostError> = None;
        let mut failed_handles: Vec<wire::RemoteHandle> = Vec::new();
        while let Some(ack) = self.pending_alloc_acks.pop_front() {
            loop {
                let envelope = match self.channel.receive() {
                    Ok(env) => env,
                    Err(error) => {
                        self.closed = true;
                        self.channel.abort();
                        return Err(HostError::internal(format!(
                            "worker {} receive (alloc_zeroed): {error:?}",
                            self.config.worker.0
                        )));
                    }
                };
                if envelope.request < ack.request {
                    if let Message::Fault { code, .. } = envelope.message
                        && self.is_dependent_stale_fault(envelope.request, code, &failed_handles)
                    {
                        self.queued_pipelined_ops.remove(&envelope.request);
                        continue;
                    }
                    self.closed = true;
                    self.channel.abort();
                    return match envelope.message {
                        Message::Fault { code, .. } => Err(fault_to_host_error(
                            self.config.worker,
                            code,
                            "alloc_zeroed",
                        )),
                        _ => Err(HostError::internal(format!(
                            "worker {} out-of-order response for alloc_zeroed: expected {:?}, got {:?}",
                            self.config.worker.0, ack.request, envelope.request
                        ))),
                    };
                }
                if envelope.request != ack.request {
                    self.closed = true;
                    self.channel.abort();
                    return match envelope.message {
                        Message::Fault { code, .. } => Err(fault_to_host_error(
                            self.config.worker,
                            code,
                            "alloc_zeroed",
                        )),
                        _ => Err(HostError::internal(format!(
                            "worker {} out-of-order response for alloc_zeroed: expected {:?}, got {:?}",
                            self.config.worker.0, ack.request, envelope.request
                        ))),
                    };
                }
                match envelope.message {
                    Message::Allocated { handle } if handle == ack.remote => {
                        let unacked: u64 = self
                            .pending_alloc_acks
                            .iter()
                            .filter(|pending| pending.partition == ack.partition)
                            .map(|pending| pending.len_bytes)
                            .sum();
                        let live = self
                            .partition_stats
                            .get(&ack.partition)
                            .map_or(0, |s| s.allocated_bytes)
                            .saturating_sub(unacked);
                        let peak = self.confirmed_peak_bytes.entry(ack.partition).or_insert(0);
                        *peak = (*peak).max(live);
                        break;
                    }
                    Message::Fault {
                        code: FaultCode::Budget,
                        ..
                    } => {
                        self.reconcile_failed_alloc(&ack);
                        failed_handles.push(ack.remote);
                        if first_recoverable.is_none() {
                            first_recoverable = Some(fault_to_host_error(
                                self.config.worker,
                                FaultCode::Budget,
                                "alloc_zeroed",
                            ));
                        }
                        break;
                    }
                    Message::Fault { code, .. } => {
                        self.reconcile_failed_alloc(&ack);
                        self.closed = true;
                        self.channel.abort();
                        return Err(fault_to_host_error(
                            self.config.worker,
                            code,
                            "alloc_zeroed",
                        ));
                    }
                    other => {
                        self.closed = true;
                        self.channel.abort();
                        return Err(HostError::internal(format!(
                            "worker {} unexpected deferred allocate reply: {other:?}",
                            self.config.worker.0
                        )));
                    }
                }
            }
        }
        // If any pipelined operations queued after the last drained allocation referenced a
        // rejected handle, fence with `Inspect` to consume their trailing `StaleHandle` faults
        // so the control stream is completely clear before returning the recoverable OOM error.
        let has_trailing_dependent = !failed_handles.is_empty()
            && self
                .queued_pipelined_ops
                .values()
                .any(|handles| handles.iter().any(|h| failed_handles.contains(h)));
        if has_trailing_dependent {
            let fence_env = self.wrap(Message::Inspect)?;
            let fence_req = fence_env.request;
            if let Err(error) = self.channel.send(&fence_env) {
                self.closed = true;
                self.channel.abort();
                return Err(HostError::internal(format!(
                    "worker {} send recovery fence: {error:?}",
                    self.config.worker.0
                )));
            }
            loop {
                let envelope = match self.channel.receive() {
                    Ok(env) => env,
                    Err(error) => {
                        self.closed = true;
                        self.channel.abort();
                        return Err(HostError::internal(format!(
                            "worker {} receive recovery fence: {error:?}",
                            self.config.worker.0
                        )));
                    }
                };
                if envelope.request == fence_req && matches!(envelope.message, Message::Stats(_)) {
                    break;
                }
                if envelope.request < fence_req
                    && let Message::Fault { code, .. } = envelope.message
                    && self.is_dependent_stale_fault(envelope.request, code, &failed_handles)
                {
                    self.queued_pipelined_ops.remove(&envelope.request);
                    continue;
                }
                self.closed = true;
                self.channel.abort();
                return Err(HostError::internal(format!(
                    "worker {} unexpected message while fencing deferred allocation recovery: {:?}",
                    self.config.worker.0, envelope.message
                )));
            }
        }
        self.queued_pipelined_ops.clear();
        if let Some(error) = first_recoverable {
            return Err(error);
        }
        Ok(())
    }

    /// Flush all buffered outbound pipelined envelopes to the worker in one batched socket write.
    pub fn flush_pipelined(&mut self) -> HostResult<()> {
        self.check_open()?;
        self.seal_pending_launches()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(&mut self.pending);
        if let Err(error) = self.channel.send_batch(&batch) {
            self.closed = true;
            self.channel.abort();
            return Err(HostError::internal(format!(
                "worker {} send_batch: {error:?}",
                self.config.worker.0
            )));
        }
        Ok(())
    }

    /// Flush all pipelined work and drain deferred allocation receipts, then send one control
    /// message and return its `RequestId`.
    fn send_barrier(&mut self, message: Message) -> HostResult<RequestId> {
        self.flush_pipelined()?;
        self.drain_pending_alloc_acks()?;
        let envelope = self.wrap(message)?;
        let request = envelope.request;
        if let Err(error) = self.channel.send(&envelope) {
            self.closed = true;
            self.channel.abort();
            return Err(HostError::internal(format!(
                "worker {} send: {error:?}",
                self.config.worker.0
            )));
        }
        Ok(request)
    }

    /// Receive one response envelope for `expected_request`, converting wire faults into
    /// typed `HostError`s and aborting the control channel if desynchronized or terminal.
    fn receive_for(&mut self, expected_request: RequestId, op: &str) -> HostResult<Message> {
        let envelope = match self.channel.receive() {
            Ok(env) => env,
            Err(error) => {
                self.closed = true;
                self.channel.abort();
                return Err(HostError::internal(format!(
                    "worker {} receive ({op}): {error:?}",
                    self.config.worker.0
                )));
            }
        };
        if let Message::Fault { code, .. } = envelope.message {
            if code == FaultCode::ContextLost || envelope.request != expected_request {
                self.closed = true;
                self.channel.abort();
            }
            return Err(fault_to_host_error(self.config.worker, code, op));
        }
        if envelope.request != expected_request {
            self.closed = true;
            self.channel.abort();
            return Err(HostError::internal(format!(
                "worker {} out-of-order response for {op}: expected {:?}, got {:?}",
                self.config.worker.0, expected_request, envelope.request
            )));
        }
        Ok(envelope.message)
    }

    /// Retire worker completion history at a quiescent barrier when approaching table limits.
    fn maybe_retire_completions(&mut self) -> HostResult<()> {
        if self.unretired_completions < COMPLETION_RETIRE_THRESHOLD {
            return Ok(());
        }
        if self
            .data_channels
            .iter()
            .any(|(pending, _)| pending.is_some())
        {
            return Ok(());
        }
        self.retire_completions_now()
    }

    /// Flush all pipelined work and issue a quiescent `RetireCompleted` barrier so long
    /// pipelined launch streams never exhaust the worker's `MAX_COLLECTION_ITEMS` table.
    fn retire_completions_now(&mut self) -> HostResult<()> {
        if self.unretired_completions == 0 {
            return Ok(());
        }
        let through = CompletionId(self.max_completion_seen);
        let req = self.send_barrier(Message::RetireCompleted { through })?;
        match self.receive_for(req, "retire_completed")? {
            Message::Retired { through: ack } if ack == through => {
                self.unretired_completions = 0;
                self.peer_sources.clear();
                let had_dirty = !self.dirty_partitions.is_empty();
                for dirty_part in std::mem::take(&mut self.dirty_partitions) {
                    let stats = self.partition_stats.entry(dirty_part).or_default();
                    stats.command_submit_count = stats.command_submit_count.saturating_add(1);
                }
                if had_dirty {
                    self.inspect_dirty = true;
                }
                Ok(())
            }
            other => Err(HostError::internal(format!(
                "worker {} unexpected retire reply: {other:?}",
                self.config.worker.0
            ))),
        }
    }

    /// Apply a received `Message::Stats` snapshot to cached per-partition and worker telemetry.
    fn apply_inspect_stats(&mut self, stats: wire::WorkerStats) {
        self.inspect_dirty = false;
        self.last_inspect = WorkerInspectSummary {
            process_id: stats.process_id,
            resource_bytes: stats.resource_bytes,
            peak_resource_bytes: stats.peak_resource_bytes,
            allocation_calls: stats.allocation_calls,
            artifact_bytes: stats.artifact_bytes,
            read_bytes: stats.read_bytes,
            write_bytes: stats.write_bytes,
            peer_sent_bytes: stats.peer_sent_bytes,
            peer_received_bytes: stats.peer_received_bytes,
            local_transfer_bytes: stats.local_transfer_bytes,
            reduction_bytes: stats.reduction_bytes,
            sub_span_moved_bytes: stats.sub_span_moved_bytes,
            sub_span_transfers: stats.sub_span_transfers,
            sub_span_peer_bytes: stats.sub_span_peer_bytes,
            sub_span_cluster_peer_bytes: stats.sub_span_cluster_peer_bytes,
            sub_span_host_staged_bytes: stats.sub_span_host_staged_bytes,
            sub_configured_workers: stats.sub_configured_workers,
            sub_global_partitions: stats.sub_global_partitions,
            sub_max_partition_peak_bytes: stats.sub_max_partition_peak_bytes,
        };
        let mut by_part_entry_gpu: BTreeMap<u32, Vec<EntryGpuStats>> = BTreeMap::new();
        for eg in stats.entry_gpu {
            by_part_entry_gpu
                .entry(eg.partition)
                .or_default()
                .push(EntryGpuStats {
                    entry: eg.entry,
                    launches: eg.launches,
                    timed_launches: eg.timed_launches,
                    gpu_ns: eg.gpu_busy_ns,
                    gpu_us: eg.gpu_busy_ns / 1_000,
                });
        }
        for part in stats.partitions {
            let entry = self.partition_stats.entry(part.partition).or_default();
            entry.gpu_busy_ns = part.gpu_busy_ns;
            entry.gpu_launch_count = part.gpu_launch_count;
            entry.launch_count = part.gpu_launch_count;
            entry.timed_launch_count = part.timed_launch_count;
            entry.untimed_launch_count = part.untimed_launch_count;
            entry.allocated_bytes = part.allocated_bytes;
            entry.peak_allocated_bytes = entry.peak_allocated_bytes.max(part.peak_allocated_bytes);
            entry.buffer_alloc_count = part.allocation_calls;
            entry.buffer_release_count = part.release_calls;
            entry.entry_gpu = by_part_entry_gpu
                .remove(&part.partition)
                .unwrap_or_default();
            let confirmed_peak = self.confirmed_peak_bytes.entry(part.partition).or_insert(0);
            *confirmed_peak = (*confirmed_peak).max(part.peak_allocated_bytes);
        }
    }

    pub(super) fn set_gpu_timing(&mut self, enabled: bool) {
        if self.gpu_timing_enabled == enabled || self.closed {
            return;
        }
        self.gpu_timing_enabled = enabled;
        drop(self.enqueue_pipelined(Message::SetGpuTiming { enabled }));
    }

    /// Compile `source` once per worker node (deduplicated across all local GPUs).
    pub(super) fn compile_for_partition(
        &mut self,
        partition: u32,
        source: &ModuleSource,
    ) -> HostResult<ModuleId> {
        self.check_open()?;
        let key = source.cache_key();
        if let Some(existing) = self.modules.get(&key) {
            let id = existing.module_id;
            if self
                .partition_modules
                .entry(partition)
                .or_default()
                .insert(id)
                && let Some(stats) = self.partition_stats.get_mut(&partition)
            {
                stats.live_modules = stats.live_modules.saturating_add(1);
            }
            return Ok(id);
        }
        let bytes = source.source();
        if bytes.is_empty() {
            return Err(HostError::invalid_args("module source cannot be empty"));
        }
        let mut entries: Vec<String> = source.entries().to_vec();
        entries.sort();
        entries.dedup();
        if entries.is_empty() {
            return Err(HostError::invalid_args(
                "GPU module source must declare at least one entry",
            ));
        }
        self.next_artifact_id = self
            .next_artifact_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster artifact id space exhausted"))?;
        let artifact_id = wire::ArtifactId(self.next_artifact_id);
        let artifact_bytes = u64::try_from(bytes.len())
            .map_err(|_| HostError::invalid_args("module source size overflows u64"))?;
        let spec = wire::ArtifactSpec {
            id: artifact_id,
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::ModuleSource,
            bytes: artifact_bytes,
            digest: wire::Digest::of(bytes),
            entries: entries.clone(),
        };
        let prep_req = self.send_barrier(Message::Prepare(spec))?;
        match self.receive_for(prep_req, "prepare")? {
            Message::Accepted { request } if request == prep_req => {}
            other => {
                return Err(HostError::internal(format!(
                    "worker {} prepare not accepted: {other:?}",
                    self.config.worker.0
                )));
            }
        }
        let mut last_req = prep_req;
        for (chunk_idx, chunk) in bytes.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            let offset = u64::try_from(chunk_idx.saturating_mul(wire::MAX_CHUNK_BYTES))
                .map_err(|_| HostError::invalid_args("artifact chunk offset overflows u64"))?;
            last_req = self.send_barrier(Message::ArtifactChunk {
                artifact: artifact_id,
                offset,
                data: chunk.to_vec(),
            })?;
        }
        match self.receive_for(last_req, "prepared")? {
            Message::Prepared { artifact } if artifact == artifact_id => {}
            other => {
                return Err(HostError::internal(format!(
                    "worker {} artifact not prepared: {other:?}",
                    self.config.worker.0
                )));
            }
        }
        self.module_upload_count = self.module_upload_count.saturating_add(1);
        self.artifact_bytes_uploaded = self.artifact_bytes_uploaded.saturating_add(artifact_bytes);
        self.inspect_dirty = true;
        self.next_module_id = self
            .next_module_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster module id space exhausted"))?;
        let module_id = ModuleId::new(self.next_module_id);
        self.modules.insert(
            key,
            CompiledRemoteModule {
                artifact_id,
                module_id,
                entries: entries.clone(),
            },
        );
        self.module_by_id.insert(module_id, (artifact_id, entries));
        if self
            .partition_modules
            .entry(partition)
            .or_default()
            .insert(module_id)
            && let Some(stats) = self.partition_stats.get_mut(&partition)
        {
            stats.live_modules = stats.live_modules.saturating_add(1);
        }
        Ok(module_id)
    }

    pub(super) fn alloc_for_partition(
        &mut self,
        partition: u32,
        len_bytes: u64,
        zeroed: bool,
        device_class: DeviceClass,
        device_id: PhysicalDeviceId,
    ) -> HostResult<DeviceHandle> {
        self.check_open()?;
        let budget = self
            .partition_budgets
            .get(&partition)
            .copied()
            .ok_or_else(|| HostError::invalid_args("unknown cluster partition"))?;
        let current_used = self
            .partition_stats
            .get(&partition)
            .map_or(0, |s| s.allocated_bytes);
        if let Some((_, per_leaf_budget)) = self.subcluster_leaf_budget
            && self.subcluster_leaf_used.saturating_add(len_bytes) > per_leaf_budget
        {
            return Err(HostError::device_out_of_memory(
                self.subcluster_leaf_used.saturating_add(len_bytes),
                per_leaf_budget,
            ));
        }
        if current_used.saturating_add(len_bytes) > budget {
            return Err(HostError::device_out_of_memory(
                current_used.saturating_add(len_bytes),
                budget,
            ));
        }
        let remote = if len_bytes == 0 {
            None
        } else {
            let handle = self.alloc_remote_handle()?;
            let alignment = if self.config.device.wire_device_class() == wire::DeviceClass::Cuda {
                256
            } else {
                u32::try_from(BUFFER_BINDING_ALIGNMENT_BYTES).unwrap_or(16)
            };
            if zeroed || self.subcluster_leaf_budget.is_some() {
                // Drain before queueing once the deferred-ack window is full so an earlier
                // allocation failure can never orphan the new allocation.
                if self.pending_alloc_acks.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
                    self.flush_pipelined()?;
                    self.drain_pending_alloc_acks()?;
                }
                // Rule 9 pipelining: enqueue `AllocZeroed` (and hierarchical sub-cluster
                // `Allocate`) without waiting for a per-call reply; its `Allocated` receipt is
                // drained at the next flush/ordering barrier.
                let msg = if zeroed {
                    Message::AllocZeroed {
                        partition,
                        handle,
                        bytes: len_bytes,
                        alignment,
                    }
                } else {
                    Message::Allocate {
                        partition,
                        handle,
                        bytes: len_bytes,
                        alignment,
                    }
                };
                let req = self.enqueue_pipelined(msg)?;
                self.pending_alloc_acks.push_back(PendingAllocAck {
                    request: req,
                    partition,
                    handle_id: handle.id,
                    remote: handle,
                    len_bytes,
                });
                Some(handle)
            } else {
                let req = self.send_barrier(Message::Allocate {
                    partition,
                    handle,
                    bytes: len_bytes,
                    alignment,
                })?;
                match self.receive_for(req, "allocate")? {
                    Message::Allocated { handle: ack } if ack == handle => Some(handle),
                    other => {
                        return Err(HostError::internal(format!(
                            "worker {} unexpected allocate reply: {other:?}",
                            self.config.worker.0
                        )));
                    }
                }
            }
        };
        let handle_id = remote.map_or_else(
            || {
                self.next_handle_id = self.next_handle_id.saturating_add(1);
                self.next_handle_id
            },
            |h| h.id,
        );
        self.allocations.insert(
            (partition, handle_id),
            RemoteAllocation {
                remote,
                len_bytes,
                leaf_bytes: len_bytes,
            },
        );
        if self.subcluster_leaf_budget.is_some() {
            self.subcluster_leaf_used = self.subcluster_leaf_used.saturating_add(len_bytes);
        }
        let stats = self.partition_stats.entry(partition).or_default();
        stats.live_buffers = stats.live_buffers.saturating_add(1);
        stats.allocated_bytes = stats.allocated_bytes.saturating_add(len_bytes);
        stats.peak_allocated_bytes = stats.peak_allocated_bytes.max(stats.allocated_bytes);
        if len_bytes > 0 {
            stats.buffer_alloc_count = stats.buffer_alloc_count.saturating_add(1);
            if !zeroed && self.subcluster_leaf_budget.is_none() {
                let peak = self.confirmed_peak_bytes.entry(partition).or_insert(0);
                *peak = (*peak).max(stats.allocated_bytes);
            }
            self.inspect_dirty = true;
        }
        Ok(DeviceHandle {
            class: device_class,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: handle_id,
            device: device_id,
            partition: VirtualDevicePartitionId::new(u64::from(partition)),
        })
    }

    /// Allocate a contiguous slab window on a recursive sub-cluster controller.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc_slab_window_for_partition(
        &mut self,
        partition: u32,
        global_len_bytes: u64,
        spec: wire::WireSlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
        device_class: DeviceClass,
        device_id: PhysicalDeviceId,
    ) -> HostResult<DeviceHandle> {
        self.check_open()?;
        let len_bytes = extent
            .1
            .checked_sub(extent.0)
            .ok_or_else(|| HostError::invalid_args("slab window extent is inverted"))?;
        let leaf_bytes = if let Some((leaf_stride, per_leaf_budget)) = self.subcluster_leaf_budget {
            let lb = slab_max_leaf_bytes(owned, extent, &spec, leaf_stride);
            if self.subcluster_leaf_used.saturating_add(lb) > per_leaf_budget {
                return Err(HostError::device_out_of_memory(
                    self.subcluster_leaf_used.saturating_add(lb),
                    per_leaf_budget,
                ));
            }
            lb
        } else {
            len_bytes
        };
        if let Some(&budget) = self.partition_budgets.get(&partition) {
            let current_used = self
                .partition_stats
                .get(&partition)
                .map_or(0, |s| s.allocated_bytes);
            if current_used.saturating_add(len_bytes) > budget {
                return Err(HostError::device_out_of_memory(
                    current_used.saturating_add(len_bytes),
                    budget,
                ));
            }
        }
        let remote = if len_bytes == 0 {
            None
        } else {
            let handle = self.alloc_remote_handle()?;
            if self.pending_alloc_acks.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
                self.flush_pipelined()?;
                self.drain_pending_alloc_acks()?;
            }
            let req = self.enqueue_pipelined(Message::AllocSlabWindow {
                handle,
                global_len_bytes,
                spec,
                owned_lo: owned.0,
                owned_hi: owned.1,
                extent_lo: extent.0,
                extent_hi: extent.1,
                zeroed,
            })?;
            self.pending_alloc_acks.push_back(PendingAllocAck {
                request: req,
                partition,
                handle_id: handle.id,
                remote: handle,
                len_bytes,
            });
            Some(handle)
        };
        let handle_id = remote.map_or_else(
            || {
                self.next_handle_id = self.next_handle_id.saturating_add(1);
                self.next_handle_id
            },
            |h| h.id,
        );
        self.allocations.insert(
            (partition, handle_id),
            RemoteAllocation {
                remote,
                len_bytes,
                leaf_bytes,
            },
        );
        if self.subcluster_leaf_budget.is_some() {
            self.subcluster_leaf_used = self.subcluster_leaf_used.saturating_add(leaf_bytes);
        }
        let stats = self.partition_stats.entry(partition).or_default();
        stats.live_buffers = stats.live_buffers.saturating_add(1);
        stats.allocated_bytes = stats.allocated_bytes.saturating_add(len_bytes);
        stats.peak_allocated_bytes = stats.peak_allocated_bytes.max(stats.allocated_bytes);
        if len_bytes > 0 {
            stats.buffer_alloc_count = stats.buffer_alloc_count.saturating_add(1);
            self.inspect_dirty = true;
        }
        Ok(DeviceHandle {
            class: device_class,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: handle_id,
            device: device_id,
            partition: VirtualDevicePartitionId::new(u64::from(partition)),
        })
    }

    fn resolve_buffer(
        &self,
        partition: u32,
        handle_id: u64,
        offset: u64,
        len: u64,
    ) -> HostResult<Option<wire::RemoteHandle>> {
        let alloc = self
            .allocations
            .get(&(partition, handle_id))
            .ok_or_else(|| HostError::device_invalid_handle("unknown remote buffer handle"))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| HostError::invalid_args("remote buffer range overflows"))?;
        if end > alloc.len_bytes {
            return Err(HostError::invalid_args(format!(
                "remote buffer range {offset}..{end} exceeds length {}",
                alloc.len_bytes
            )));
        }
        Ok(alloc.remote)
    }

    pub(super) fn write_for_partition(
        &mut self,
        partition: u32,
        handle_id: u64,
        offset_bytes: u64,
        bytes: &[u8],
        synchronous: bool,
    ) -> HostResult<()> {
        self.check_open()?;
        let len = u64::try_from(bytes.len())
            .map_err(|_| HostError::invalid_args("write length overflows u64"))?;
        let remote = self.resolve_buffer(partition, handle_id, offset_bytes, len)?;
        if len == 0 {
            return Ok(());
        }
        let Some(remote) = remote else {
            return Err(HostError::invalid_args(
                "nonempty write into zero-byte buffer",
            ));
        };
        self.dirty_partitions.insert(partition);
        let chunks: Vec<&[u8]> = bytes.chunks(wire::MAX_CHUNK_BYTES).collect();
        let last_idx = chunks.len().saturating_sub(1);
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let chunk_off = offset_bytes
                .checked_add(
                    u64::try_from(idx.saturating_mul(wire::MAX_CHUNK_BYTES))
                        .map_err(|_| HostError::invalid_args("write offset overflows"))?,
                )
                .ok_or_else(|| HostError::invalid_args("write offset overflows"))?;
            let is_last = idx == last_idx;
            let is_last_sync = synchronous && is_last;
            let msg = Message::Write {
                handle: remote,
                offset: chunk_off,
                version: Version(0),
                data: chunk.to_vec(),
                last: is_last,
                ack: is_last_sync,
            };
            if is_last_sync {
                let req = self.send_barrier(msg)?;
                match self.receive_for(req, "write")? {
                    Message::Completed { .. } => {}
                    other => {
                        return Err(HostError::internal(format!(
                            "worker {} unexpected write reply: {other:?}",
                            self.config.worker.0
                        )));
                    }
                }
            } else {
                let _req = self.enqueue_pipelined(msg)?;
            }
        }
        let stats = self.partition_stats.entry(partition).or_default();
        stats.host_to_device_bytes = stats.host_to_device_bytes.saturating_add(len);
        self.inspect_dirty = true;
        Ok(())
    }

    pub(super) fn clear_range_for_partition(
        &mut self,
        partition: u32,
        handle_id: u64,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        self.check_open()?;
        let remote = self.resolve_buffer(partition, handle_id, offset_bytes, len_bytes)?;
        if len_bytes == 0 {
            return Ok(());
        }
        let Some(remote) = remote else {
            return Err(HostError::invalid_args(
                "nonempty clear on zero-byte buffer",
            ));
        };
        self.dirty_partitions.insert(partition);
        self.inspect_dirty = true;
        let _req = self.enqueue_pipelined(Message::ClearRange {
            handle: remote,
            offset: offset_bytes,
            bytes: len_bytes,
            version: Version(0),
        })?;
        Ok(())
    }

    /// Execute a batch of `Message::Read` requests targeting local partitions on this worker
    /// using pipelined `Channel::send_batch` round trips (up to `CONTROL_RPC_BATCH_LIMIT`
    /// reads per round trip) instead of one serial RTT per partition.
    fn read_batch_for_partitions(
        &mut self,
        requests: &[(u32, u64, u64, u64)],
    ) -> HostResult<Vec<Vec<u8>>> {
        self.check_open()?;
        let mut resolved = Vec::with_capacity(requests.len());
        for &(partition, handle_id, offset_bytes, len_bytes) in requests {
            let remote = self.resolve_buffer(partition, handle_id, offset_bytes, len_bytes)?;
            if len_bytes > 0 && remote.is_none() {
                return Err(HostError::invalid_args(
                    "nonempty read from zero-byte buffer",
                ));
            }
            resolved.push((partition, remote, offset_bytes, len_bytes));
        }
        let mut outputs: Vec<Vec<u8>> = vec![Vec::new(); resolved.len()];
        let nonzero: Vec<(usize, u32, wire::RemoteHandle, u64, u64)> = resolved
            .into_iter()
            .enumerate()
            .filter_map(|(idx, (part, remote, off, len))| {
                if len == 0 {
                    None
                } else {
                    remote.map(|h| (idx, part, h, off, len))
                }
            })
            .collect();
        if nonzero.is_empty() {
            return Ok(outputs);
        }
        self.flush_pipelined()?;
        self.drain_pending_alloc_acks()?;
        for chunk in nonzero.chunks(CONTROL_RPC_BATCH_LIMIT) {
            let mut batch = Vec::with_capacity(chunk.len());
            let mut sent = Vec::with_capacity(chunk.len());
            for &(idx, partition, remote, offset_bytes, len_bytes) in chunk {
                let was_dirty = self.dirty_partitions.remove(&partition);
                let env = self.wrap(Message::Read {
                    handle: remote,
                    offset: offset_bytes,
                    bytes: len_bytes,
                    version: Version(0),
                    after: CompletionId(0),
                })?;
                let req = env.request;
                sent.push((
                    idx,
                    partition,
                    remote,
                    offset_bytes,
                    len_bytes,
                    req,
                    was_dirty,
                ));
                batch.push(env);
            }
            if let Err(error) = self.channel.send_batch(&batch) {
                self.closed = true;
                self.channel.abort();
                return Err(HostError::internal(format!(
                    "worker {} send_batch (read): {error:?}",
                    self.config.worker.0
                )));
            }
            let mut remaining = sent.len();
            for (idx, partition, remote, offset_bytes, len_bytes, req, was_dirty) in sent {
                remaining = remaining.saturating_sub(1);
                let mut out = Vec::with_capacity(usize::try_from(len_bytes).unwrap_or(0));
                loop {
                    let msg = match self.receive_for(req, "read") {
                        Ok(msg) => msg,
                        Err(error) => {
                            if remaining > 0 && !self.closed {
                                self.closed = true;
                                self.channel.abort();
                            }
                            return Err(error);
                        }
                    };
                    match msg {
                        Message::ReadChunk {
                            handle,
                            offset,
                            data,
                            last,
                            ..
                        } if handle == remote
                            && offset == offset_bytes.saturating_add(out.len() as u64) =>
                        {
                            if (out.len() as u64).saturating_add(data.len() as u64) > len_bytes {
                                if remaining > 0 && !self.closed {
                                    self.closed = true;
                                    self.channel.abort();
                                }
                                return Err(HostError::internal(
                                    "worker read exceeded requested bytes",
                                ));
                            }
                            out.extend_from_slice(&data);
                            if last {
                                break;
                            }
                        }
                        other => {
                            if remaining > 0 && !self.closed {
                                self.closed = true;
                                self.channel.abort();
                            }
                            return Err(HostError::internal(format!(
                                "worker {} unexpected read chunk: {other:?}",
                                self.config.worker.0
                            )));
                        }
                    }
                }
                if (out.len() as u64) != len_bytes {
                    if remaining > 0 && !self.closed {
                        self.closed = true;
                        self.channel.abort();
                    }
                    return Err(HostError::internal("worker read returned truncated bytes"));
                }
                let stats = self.partition_stats.entry(partition).or_default();
                if was_dirty {
                    stats.command_submit_count = stats.command_submit_count.saturating_add(1);
                }
                stats.device_to_host_bytes = stats.device_to_host_bytes.saturating_add(len_bytes);
                outputs[idx] = out;
            }
        }
        self.inspect_dirty = true;
        self.peer_sources.clear();
        self.maybe_retire_completions()?;
        Ok(outputs)
    }

    pub(super) fn read_for_partition(
        &mut self,
        partition: u32,
        handle_id: u64,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.check_open()?;
        let remote = self.resolve_buffer(partition, handle_id, offset_bytes, len_bytes)?;
        if len_bytes == 0 {
            return Ok(Vec::new());
        }
        let Some(remote) = remote else {
            return Err(HostError::invalid_args(
                "nonempty read from zero-byte buffer",
            ));
        };
        let was_dirty = self.dirty_partitions.remove(&partition);
        let started = Instant::now();
        let req = self.send_barrier(Message::Read {
            handle: remote,
            offset: offset_bytes,
            bytes: len_bytes,
            version: Version(0),
            after: CompletionId(0),
        })?;
        let mut out = Vec::with_capacity(usize::try_from(len_bytes).unwrap_or(0));
        loop {
            match self.receive_for(req, "read")? {
                Message::ReadChunk {
                    handle,
                    offset,
                    data,
                    last,
                    ..
                } if handle == remote
                    && offset == offset_bytes.saturating_add(out.len() as u64) =>
                {
                    if (out.len() as u64).saturating_add(data.len() as u64) > len_bytes {
                        return Err(HostError::internal("worker read exceeded requested bytes"));
                    }
                    out.extend_from_slice(&data);
                    if last {
                        break;
                    }
                }
                other => {
                    return Err(HostError::internal(format!(
                        "worker {} unexpected read chunk: {other:?}",
                        self.config.worker.0
                    )));
                }
            }
        }
        if (out.len() as u64) != len_bytes {
            return Err(HostError::internal("worker read returned truncated bytes"));
        }
        let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let stats = self.partition_stats.entry(partition).or_default();
        if was_dirty {
            stats.command_submit_count = stats.command_submit_count.saturating_add(1);
        }
        stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
        stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        stats.device_to_host_bytes = stats.device_to_host_bytes.saturating_add(len_bytes);
        self.inspect_dirty = true;
        self.peer_sources.clear();
        self.maybe_retire_completions()?;
        Ok(out)
    }

    fn launch_for_partition(
        &mut self,
        partition: u32,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.check_open()?;
        let (artifact, entries) = self
            .module_by_id
            .get(&module)
            .ok_or_else(|| HostError::device_invalid_handle("unknown remote module id"))?;
        let artifact = *artifact;
        if !entries.iter().any(|candidate| candidate == entry) {
            return Err(HostError::invalid_args(format!(
                "entry `{entry}` is absent from compiled remote module"
            )));
        }
        let mut wire_args = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let remote = self
                        .resolve_buffer(partition, *id, *offset_bytes, *span_bytes)?
                        .ok_or_else(|| {
                            HostError::invalid_args("cannot bind zero-byte remote buffer")
                        })?;
                    wire_args.push(wire::GpuArg::Buffer {
                        handle: remote,
                        offset_bytes: *offset_bytes,
                        span_bytes: *span_bytes,
                        write_version: None,
                    });
                }
                Arg::Bytes(data) => {
                    wire_args.push(wire::GpuArg::Bytes((*data).to_vec()));
                }
            }
        }
        if self.unretired_completions >= COMPLETION_RETIRE_THRESHOLD {
            self.retire_completions_now()?;
        }
        let completion = self.alloc_completion()?;
        self.next_launch_id = self
            .next_launch_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster launch id space exhausted"))?;
        let launch_id = LaunchId::new(self.next_launch_id);
        let gpu_launch = wire::GpuLaunch {
            artifact,
            entry: entry.to_owned(),
            logical_call: self.next_launch_id,
            partition,
            grid: geometry.grid,
            block: geometry.block,
            args: wire_args,
            waits: Vec::new(),
            completion,
        };
        self.dirty_partitions.insert(partition);
        self.inspect_dirty = true;
        let stats = self.partition_stats.entry(partition).or_default();
        stats.gpu_launch_count = stats.gpu_launch_count.saturating_add(1);
        stats.launch_count = stats.launch_count.saturating_add(1);
        let touches_unacked_alloc = !self.pending_alloc_acks.is_empty()
            && gpu_launch.args.iter().any(|arg| {
                matches!(
                    arg,
                    wire::GpuArg::Buffer { handle, .. }
                        if self.pending_alloc_acks.iter().any(|ack| ack.remote == *handle)
                )
            });
        if touches_unacked_alloc {
            // Isolate launches referencing an unacknowledged AllocZeroed in their own
            // single-launch SubmitGpuBatch so a rejected allocation's StaleHandle fault
            // can never drop unaffected valid launches queued before or after it.
            self.seal_pending_launches()?;
            self.pending_launches.push(gpu_launch);
            self.seal_pending_launches()?;
            if self.pending.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
                self.flush_pipelined()?;
            }
        } else {
            self.pending_launches.push(gpu_launch);
            let max_batch =
                GPU_LAUNCH_BATCH_LIMIT.min(wire::Limits::default().max_inflight_commands as usize);
            if self.pending_launches.len() >= max_batch {
                self.seal_pending_launches()?;
                if self.pending.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
                    self.flush_pipelined()?;
                }
            }
        }
        Ok(launch_id)
    }

    /// Synchronize the dirty subset of `dirty_targets` in one pipelined `send_batch`,
    /// optionally appending `Message::Inspect` in the same round-trip when `refresh_stats` is
    /// requested and worker stats have changed since the previous inspection.
    ///
    /// When `record_wait` is true, attributes the single round-trip wall time to
    /// `wait_partition` so parallel worker syncs do not inflate `blocking_wait_ns`.
    fn sync_partitions(
        &mut self,
        dirty_targets: &[u32],
        refresh_stats: bool,
        record_wait: bool,
        wait_partition: u32,
    ) -> HostResult<()> {
        self.check_open()?;
        let had_pipelined_wait = !self.pending.is_empty()
            || !self.pending_launches.is_empty()
            || !self.pending_alloc_acks.is_empty();
        let started = Instant::now();
        if let Err(error) = self
            .flush_pipelined()
            .and_then(|()| self.drain_pending_alloc_acks())
        {
            if had_pipelined_wait && record_wait {
                let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let stats = self.partition_stats.entry(wait_partition).or_default();
                stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
                stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
            }
            return Err(error);
        }
        let mut to_sync = Vec::with_capacity(dirty_targets.len());
        for &part in dirty_targets {
            if self.dirty_partitions.contains(&part) && !to_sync.contains(&part) {
                to_sync.push(part);
            }
        }
        let mut retired = false;
        if !to_sync.is_empty()
            && self.unretired_completions.saturating_add(to_sync.len())
                >= COMPLETION_RETIRE_THRESHOLD
        {
            self.retire_completions_now()?;
            retired = true;
            to_sync.retain(|part| self.dirty_partitions.contains(part));
        }
        let need_inspect = refresh_stats && (self.inspect_dirty || !to_sync.is_empty());
        if to_sync.is_empty() && !need_inspect {
            if (had_pipelined_wait || retired) && record_wait {
                let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let stats = self.partition_stats.entry(wait_partition).or_default();
                stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
                stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
            }
            return Ok(());
        }
        let mut batch = Vec::with_capacity(to_sync.len().saturating_add(usize::from(need_inspect)));
        let mut sync_reqs = Vec::with_capacity(to_sync.len());
        for &part in &to_sync {
            let completion = self.alloc_completion()?;
            let env = self.wrap(Message::Sync {
                partition: part,
                completion,
            })?;
            sync_reqs.push((part, env.request, completion));
            batch.push(env);
        }
        let inspect_req = if need_inspect {
            let env = self.wrap(Message::Inspect)?;
            let req = env.request;
            batch.push(env);
            Some(req)
        } else {
            None
        };
        if let Err(error) = self.channel.send_batch(&batch) {
            self.closed = true;
            self.channel.abort();
            return Err(HostError::internal(format!(
                "worker {} send_batch (sync): {error:?}",
                self.config.worker.0
            )));
        }
        #[cfg(test)]
        {
            self.sync_batch_count = self.sync_batch_count.saturating_add(1);
            if inspect_req.is_some() {
                self.inspect_rpc_count = self.inspect_rpc_count.saturating_add(1);
            }
        }
        let mut remaining = batch.len();
        for (part, req, completion) in sync_reqs {
            remaining = remaining.saturating_sub(1);
            let reply = match self.receive_for(req, "sync") {
                Ok(msg) => msg,
                Err(error) => {
                    if remaining > 0 && !self.closed {
                        self.closed = true;
                        self.channel.abort();
                    }
                    return Err(error);
                }
            };
            match reply {
                Message::Completed { completion: ack } if ack == completion => {}
                other => {
                    if remaining > 0 && !self.closed {
                        self.closed = true;
                        self.channel.abort();
                    }
                    return Err(HostError::internal(format!(
                        "worker {} unexpected sync reply: {other:?}",
                        self.config.worker.0
                    )));
                }
            }
            self.dirty_partitions.remove(&part);
            let stats = self.partition_stats.entry(part).or_default();
            stats.command_submit_count = stats.command_submit_count.saturating_add(1);
            self.inspect_dirty = true;
        }
        if let Some(req) = inspect_req {
            match self.receive_for(req, "inspect")? {
                Message::Stats(stats) => self.apply_inspect_stats(stats),
                other => {
                    return Err(HostError::internal(format!(
                        "worker {} unexpected inspect reply: {other:?}",
                        self.config.worker.0
                    )));
                }
            }
        }
        if record_wait {
            let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let stats = self.partition_stats.entry(wait_partition).or_default();
            stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
            stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        }
        if !to_sync.is_empty() {
            self.peer_sources.clear();
        }
        Ok(())
    }

    /// Queue one recursive sub-span launch on a sub-cluster controller without blocking.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_sub_span_for_partition(
        &mut self,
        partition: u32,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: wire::WireLaunchSpan,
        unit_range: (u64, u64),
    ) -> HostResult<LaunchId> {
        self.check_open()?;
        let (artifact, entries) = self
            .module_by_id
            .get(&module)
            .ok_or_else(|| HostError::device_invalid_handle("unknown remote module id"))?;
        let artifact = *artifact;
        if !entries.iter().any(|candidate| candidate == entry) {
            return Err(HostError::invalid_args(format!(
                "entry `{entry}` is absent from compiled remote module"
            )));
        }
        let mut wire_args = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let remote = self
                        .resolve_buffer(partition, *id, *offset_bytes, *span_bytes)?
                        .ok_or_else(|| {
                            HostError::invalid_args("cannot bind zero-byte remote buffer")
                        })?;
                    wire_args.push(wire::GpuArg::Buffer {
                        handle: remote,
                        offset_bytes: *offset_bytes,
                        span_bytes: *span_bytes,
                        write_version: None,
                    });
                }
                Arg::Bytes(data) => {
                    wire_args.push(wire::GpuArg::Bytes((*data).to_vec()));
                }
            }
        }
        if self.unretired_completions >= COMPLETION_RETIRE_THRESHOLD {
            self.retire_completions_now()?;
        }
        let completion = self.alloc_completion()?;
        self.next_launch_id = self
            .next_launch_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster launch id space exhausted"))?;
        let launch_id = LaunchId::new(self.next_launch_id);
        let sub_launch = wire::SubSpanLaunch {
            artifact,
            entry: entry.to_owned(),
            logical_call: self.next_launch_id,
            grid: geometry.grid,
            block: geometry.block,
            args: wire_args,
            span,
            unit_start: unit_range.0,
            unit_end: unit_range.1,
            completion,
        };
        self.dirty_partitions.insert(partition);
        self.inspect_dirty = true;
        let _req = self.enqueue_pipelined(Message::SubmitSubSpan(sub_launch))?;
        // Push the sub-span frame onto the TCP socket immediately (non-blocking, no ACK wait)
        // so every child controller starts executing its inner tier in parallel right away.
        self.flush_pipelined()?;
        Ok(launch_id)
    }

    pub(super) fn sync_for_partition(
        &mut self,
        partition: u32,
        refresh_stats: bool,
    ) -> HostResult<()> {
        self.check_open()?;
        // Coalesce all dirty partitions on this worker into one pipelined Sync+Inspect batch so
        // `SpanningRuntime::sync()` across K local partitions pays 1 RTT per worker instead of 2*K.
        let dirty: Vec<u32> = if refresh_stats {
            self.dirty_partitions.iter().copied().collect()
        } else if self.dirty_partitions.contains(&partition) {
            vec![partition]
        } else {
            Vec::new()
        };
        self.sync_partitions(&dirty, refresh_stats, true, partition)?;
        self.maybe_retire_completions()?;
        Ok(())
    }

    /// Release a batch of local partition handles on this worker using pipelined
    /// `Channel::send_batch` round trips (up to `CONTROL_RPC_BATCH_LIMIT` releases per RTT),
    /// returning one outcome per input handle in request order.
    fn release_batch_for_partitions(
        &mut self,
        handles: &[(u32, DeviceHandle)],
    ) -> Vec<HostResult<()>> {
        let mut results: Vec<HostResult<()>> = (0..handles.len()).map(|_| Ok(())).collect();
        if let Err(error) = self.check_open() {
            for slot in &mut results {
                *slot = Err(error.clone());
            }
            return results;
        }
        let mut wire_releases: Vec<(usize, u32, u64, wire::RemoteHandle, u64)> = Vec::new();
        for (idx, (partition, handle)) in handles.iter().enumerate() {
            match handle.kind {
                DeviceHandleKind::Module => {
                    let id = ModuleId::new(handle.id);
                    if self
                        .partition_modules
                        .get_mut(partition)
                        .is_some_and(|set| set.remove(&id))
                        && let Some(stats) = self.partition_stats.get_mut(partition)
                    {
                        stats.live_modules = stats.live_modules.saturating_sub(1);
                    }
                }
                DeviceHandleKind::Buffer { .. } => {
                    let Some(entry) = self.allocations.get(&(*partition, handle.id)) else {
                        results[idx] = Err(HostError::device_invalid_handle(
                            "remote buffer handle is unknown or already released",
                        ));
                        continue;
                    };
                    let remote = entry.remote;
                    let len_bytes = entry.len_bytes;
                    if let Some(remote_handle) = remote {
                        wire_releases.push((idx, *partition, handle.id, remote_handle, len_bytes));
                    } else {
                        if let Some(removed) = self.allocations.remove(&(*partition, handle.id))
                            && self.subcluster_leaf_budget.is_some()
                        {
                            self.subcluster_leaf_used =
                                self.subcluster_leaf_used.saturating_sub(removed.leaf_bytes);
                        }
                        let stats = self.partition_stats.entry(*partition).or_default();
                        stats.live_buffers = stats.live_buffers.saturating_sub(1);
                        stats.allocated_bytes = stats.allocated_bytes.saturating_sub(len_bytes);
                    }
                }
            }
        }
        if wire_releases.is_empty() {
            self.peer_sources.clear();
            return results;
        }
        if let Err(error) = self
            .flush_pipelined()
            .and_then(|()| self.drain_pending_alloc_acks())
        {
            for &(idx, ..) in &wire_releases {
                results[idx] = Err(error.clone());
            }
            return results;
        }
        let mut abort_error: Option<HostError> = None;
        for chunk in wire_releases.chunks(CONTROL_RPC_BATCH_LIMIT) {
            if let Some(error) = &abort_error {
                for &(idx, ..) in chunk {
                    results[idx] = Err(error.clone());
                }
                continue;
            }
            let mut batch = Vec::with_capacity(chunk.len());
            let mut sent = Vec::with_capacity(chunk.len());
            for &(idx, partition, handle_id, remote_handle, len_bytes) in chunk {
                match self.wrap(Message::Release {
                    handle: remote_handle,
                }) {
                    Ok(env) => {
                        let req = env.request;
                        sent.push((idx, partition, handle_id, remote_handle, len_bytes, req));
                        batch.push(env);
                    }
                    Err(error) => {
                        abort_error = Some(error.clone());
                        results[idx] = Err(error);
                        break;
                    }
                }
            }
            if batch.is_empty() {
                if let Some(error) = &abort_error {
                    for &(idx, ..) in chunk {
                        if results[idx].is_ok() {
                            results[idx] = Err(error.clone());
                        }
                    }
                }
                continue;
            }
            if let Err(error) = self.channel.send_batch(&batch) {
                self.closed = true;
                self.channel.abort();
                let err = HostError::internal(format!(
                    "worker {} send_batch (release): {error:?}",
                    self.config.worker.0
                ));
                abort_error = Some(err.clone());
                for &(idx, ..) in chunk {
                    results[idx] = Err(err.clone());
                }
                continue;
            }
            let mut remaining = sent.len();
            for (idx, partition, handle_id, remote_handle, len_bytes, req) in sent {
                remaining = remaining.saturating_sub(1);
                if let Some(error) = &abort_error {
                    results[idx] = Err(error.clone());
                    continue;
                }
                match self.receive_for(req, "release") {
                    Ok(Message::Released { handle: ack }) if ack == remote_handle => {
                        if self.free_handles.len() < wire::MAX_COLLECTION_ITEMS {
                            self.free_handles.push_back(remote_handle.id);
                        }
                        if let Some(removed) = self.allocations.remove(&(partition, handle_id))
                            && self.subcluster_leaf_budget.is_some()
                        {
                            self.subcluster_leaf_used =
                                self.subcluster_leaf_used.saturating_sub(removed.leaf_bytes);
                        }
                        let stats = self.partition_stats.entry(partition).or_default();
                        stats.live_buffers = stats.live_buffers.saturating_sub(1);
                        stats.allocated_bytes = stats.allocated_bytes.saturating_sub(len_bytes);
                        if len_bytes > 0 {
                            stats.buffer_release_count =
                                stats.buffer_release_count.saturating_add(1);
                        }
                        self.inspect_dirty = true;
                    }
                    Ok(other) => {
                        if remaining > 0 && !self.closed {
                            self.closed = true;
                            self.channel.abort();
                        }
                        let err = HostError::internal(format!(
                            "worker {} unexpected release reply: {other:?}",
                            self.config.worker.0
                        ));
                        abort_error = Some(err.clone());
                        results[idx] = Err(err);
                    }
                    Err(error) => {
                        if self.closed {
                            abort_error = Some(error.clone());
                        }
                        results[idx] = Err(error);
                    }
                }
            }
            if let Some(error) = &abort_error {
                for &(idx, ..) in chunk {
                    if results[idx].is_ok() {
                        results[idx] = Err(error.clone());
                    }
                }
            }
        }
        self.peer_sources.clear();
        results
    }

    pub(super) fn release_for_partition(
        &mut self,
        partition: u32,
        handle: DeviceHandle,
    ) -> HostResult<()> {
        self.check_open()?;
        match handle.kind {
            DeviceHandleKind::Module => {
                let id = ModuleId::new(handle.id);
                if self
                    .partition_modules
                    .get_mut(&partition)
                    .is_some_and(|set| set.remove(&id))
                    && let Some(stats) = self.partition_stats.get_mut(&partition)
                {
                    stats.live_modules = stats.live_modules.saturating_sub(1);
                }
                Ok(())
            }
            DeviceHandleKind::Buffer { .. } => {
                let Some(entry) = self.allocations.get(&(partition, handle.id)) else {
                    return Err(HostError::device_invalid_handle(
                        "remote buffer handle is unknown or already released",
                    ));
                };
                let remote = entry.remote;
                let len_bytes = entry.len_bytes;
                if let Some(remote_handle) = remote {
                    let req = self.send_barrier(Message::Release {
                        handle: remote_handle,
                    })?;
                    match self.receive_for(req, "release")? {
                        Message::Released { handle: ack } if ack == remote_handle => {}
                        other => {
                            return Err(HostError::internal(format!(
                                "worker {} unexpected release reply: {other:?}",
                                self.config.worker.0
                            )));
                        }
                    }
                    if self.free_handles.len() < wire::MAX_COLLECTION_ITEMS {
                        self.free_handles.push_back(remote_handle.id);
                    }
                    self.inspect_dirty = true;
                }
                if let Some(removed) = self.allocations.remove(&(partition, handle.id))
                    && self.subcluster_leaf_budget.is_some()
                {
                    self.subcluster_leaf_used =
                        self.subcluster_leaf_used.saturating_sub(removed.leaf_bytes);
                }
                self.peer_sources.clear();
                let stats = self.partition_stats.entry(partition).or_default();
                stats.live_buffers = stats.live_buffers.saturating_sub(1);
                stats.allocated_bytes = stats.allocated_bytes.saturating_sub(len_bytes);
                if len_bytes > 0 {
                    stats.buffer_release_count = stats.buffer_release_count.saturating_add(1);
                }
                Ok(())
            }
        }
    }

    fn register_peer_source(
        &mut self,
        partition: u32,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<PeerSource> {
        self.check_open()?;
        let remote = self
            .resolve_buffer(partition, buffer.id, offset_bytes, len_bytes)?
            .ok_or_else(|| HostError::invalid_args("cannot peer-copy from zero-byte buffer"))?;
        self.next_peer_source_id = self
            .next_peer_source_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("peer source token space exhausted"))?;
        let token = self.next_peer_source_id;
        self.peer_sources
            .insert(token, (remote, offset_bytes, len_bytes));
        Ok(PeerSource {
            endpoint: PeerEndpoint {
                device: partition,
                context: self.config.worker.0,
            },
            address: token,
            len: len_bytes,
        })
    }

    fn enqueue_local_peer_copy(
        &mut self,
        dst_partition: u32,
        dst_buffer: &DeviceHandle,
        dst_offset: u64,
        source: &PeerSource,
    ) -> HostResult<()> {
        self.check_open()?;
        if source.endpoint.context != self.config.worker.0 {
            return Err(HostError::invalid_args(
                "cross-worker peer copy must use ClusterFabric, not local copy_from_peer",
            ));
        }
        let (src_handle, src_offset, src_len) = self
            .peer_sources
            .get(&source.address)
            .copied()
            .ok_or_else(|| HostError::device_invalid_handle("unknown local peer source token"))?;
        let dst_handle = self
            .resolve_buffer(dst_partition, dst_buffer.id, dst_offset, src_len)?
            .ok_or_else(|| HostError::invalid_args("cannot peer-copy into zero-byte buffer"))?;
        if self.unretired_completions >= COMPLETION_RETIRE_THRESHOLD {
            self.retire_completions_now()?;
        }
        let completion = self.alloc_completion()?;
        self.dirty_partitions.insert(source.endpoint.device);
        self.dirty_partitions.insert(dst_partition);
        self.inspect_dirty = true;
        let _req = self.enqueue_pipelined(Message::LocalPeerCopy {
            source: src_handle,
            destination: dst_handle,
            source_byte_offset: src_offset,
            destination_byte_offset: dst_offset,
            bytes: src_len,
            version: Version(0),
            completion,
        })?;
        Ok(())
    }

    /// Take an idle auxiliary channel from the pool, or return the connection parameters
    /// required to open a fresh one without holding the `NodeClient` lock during handshake.
    pub(super) fn owns_handle_for_partition(&self, partition: u32, handle: &DeviceHandle) -> bool {
        match handle.kind {
            DeviceHandleKind::Buffer { .. } => {
                self.allocations.contains_key(&(partition, handle.id))
            }
            DeviceHandleKind::Module => self
                .partition_modules
                .get(&partition)
                .is_some_and(|set| set.contains(&ModuleId::new(handle.id))),
        }
    }

    pub(super) fn blocking_wait_ns_for_partition(&self, partition: u32) -> u64 {
        self.partition_stats
            .get(&partition)
            .map_or(0, |stats| stats.blocking_wait_ns)
    }

    /// Snapshot aggregated runtime and inner-span telemetry reported by one sub-cluster controller.
    pub(super) fn stats_for_subcluster(
        &self,
        partition: u32,
        leaf_count: usize,
        worker_image_sha256: [u8; 32],
    ) -> RuntimeStats {
        let mut stats = self
            .partition_stats
            .get(&partition)
            .cloned()
            .unwrap_or_default();
        let inspect = self.last_inspect;
        let sub_leaves = usize::try_from(inspect.sub_global_partitions)
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(leaf_count);
        let peak_per_leaf = inspect
            .sub_max_partition_peak_bytes
            .max(stats.peak_allocated_bytes / (sub_leaves.max(1) as u64));
        let leaf_peaks = vec![peak_per_leaf; sub_leaves];
        stats.span = Some(radix_device_core::runtime::SpanStats {
            partitions: sub_leaves as u64,
            moved_bytes: inspect.sub_span_moved_bytes,
            transfers: inspect.sub_span_transfers,
            peer_bytes: inspect.sub_span_peer_bytes,
            cluster_peer_bytes: inspect.sub_span_cluster_peer_bytes,
            host_staged_bytes: inspect.sub_span_host_staged_bytes,
            capacity: Some(radix_device_core::runtime::SpanCapacity {
                sum_budget: 0,
                min_budget: 0,
                replicated_bytes: 0,
                slab_bytes: 0,
                peak_per_partition: leaf_peaks,
            }),
            ..radix_device_core::runtime::SpanStats::default()
        });
        stats.cluster = Some(ClusterStats {
            completed_logical_calls: 0,
            workers: vec![self.cluster_worker_stats()],
            worker_image_sha256,
            field_bytes: inspect.sub_span_moved_bytes,
            network_field_bytes: inspect
                .sub_span_cluster_peer_bytes
                .saturating_add(self.cross_node_sent_bytes),
            configured_workers: inspect.sub_configured_workers.max(1),
            global_partitions: sub_leaves as u64,
            global_threads: 0,
        });
        stats
    }

    fn try_checkout_data_channel(
        &mut self,
    ) -> HostResult<Result<AuxChannel, (ClusterWorkerConfig, IdentityFiles, u64)>> {
        self.check_open()?;
        if let Some(pos) = self.data_channels.iter().position(|(p, _)| p.is_none()) {
            let (_, aux) = self.data_channels.remove(pos);
            return Ok(Ok(aux));
        }
        Ok(Err((
            self.config.clone(),
            self.coordinator.clone(),
            self.extra_features,
        )))
    }

    /// Snapshot one worker's cluster telemetry without issuing network RPCs.
    fn cluster_worker_stats(&self) -> ClusterWorkerStats {
        let mut command_submit_count = 0u64;
        let mut blocking_wait_count = 0u64;
        let mut blocking_wait_ns = 0u64;
        let mut completed_launches = 0u64;
        let mut allocated_bytes = 0u64;
        let mut peak_allocated_bytes = 0u64;
        let mut allocation_calls = 0u64;
        let mut partitions = Vec::with_capacity(self.partition_stats.len());
        for (&part_id, part_stats) in &self.partition_stats {
            command_submit_count =
                command_submit_count.saturating_add(part_stats.command_submit_count);
            blocking_wait_count =
                blocking_wait_count.saturating_add(part_stats.blocking_wait_count);
            blocking_wait_ns = blocking_wait_ns.saturating_add(part_stats.blocking_wait_ns);
            completed_launches = completed_launches.saturating_add(part_stats.gpu_launch_count);
            allocated_bytes = allocated_bytes.saturating_add(part_stats.allocated_bytes);
            peak_allocated_bytes =
                peak_allocated_bytes.saturating_add(part_stats.peak_allocated_bytes);
            allocation_calls = allocation_calls.saturating_add(part_stats.buffer_alloc_count);
            partitions.push(ClusterPartitionStats {
                id: part_id,
                threads: 0,
                worker_priorities: Vec::new(),
                configured_threads: 0,
                allocated_bytes: part_stats.allocated_bytes,
                peak_allocated_bytes: part_stats.peak_allocated_bytes,
                allocation_calls: part_stats.buffer_alloc_count,
                release_calls: part_stats.buffer_release_count,
                completed_launches: part_stats.gpu_launch_count,
                gpu_busy_ns: part_stats.gpu_busy_ns,
            });
        }
        ClusterWorkerStats {
            command_submit_count,
            blocking_wait_count,
            blocking_wait_ns,
            completed_reductions: 0,
            worker_id: self.config.worker.0,
            incarnation: self.config.incarnation.0,
            process_id: self.last_inspect.process_id,
            threads: 0,
            configured_threads: 0,
            partitions,
            entries: Vec::new(),
            launches: Vec::new(),
            completed_launches,
            unlogged_launches: 0,
            allocated_bytes,
            peak_allocated_bytes: peak_allocated_bytes.max(self.last_inspect.peak_resource_bytes),
            allocation_calls: allocation_calls.max(self.last_inspect.allocation_calls),
            module_uploads: self.module_upload_count,
            artifact_bytes: self
                .last_inspect
                .artifact_bytes
                .max(self.artifact_bytes_uploaded),
            read_bytes: self.last_inspect.read_bytes,
            write_bytes: self.last_inspect.write_bytes,
            peer_sent_bytes: self
                .last_inspect
                .peer_sent_bytes
                .max(self.cross_node_sent_bytes),
            peer_received_bytes: self.last_inspect.peer_received_bytes,
            local_transfer_bytes: self.last_inspect.local_transfer_bytes,
            reduction_bytes: self.last_inspect.reduction_bytes,
        }
    }

    /// Return a healthy auxiliary channel to the reusable pool.
    fn return_data_channel(&mut self, mut aux: AuxChannel) {
        if self.closed {
            aux.channel.abort();
        } else {
            self.data_channels.push((None, aux));
        }
    }
    /// Close control and pooled auxiliary channels gracefully (idempotent).
    fn close_now(&mut self) {
        const MAX_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
        if !self.closed {
            self.closed = true;
            drop(self.channel.set_timeout(MAX_CLOSE_TIMEOUT));
            if let Ok(req) = self.alloc_request()
                && self
                    .channel
                    .send(&Envelope {
                        job: self.config.job,
                        session: self.config.session,
                        request: req,
                        message: Message::Close,
                    })
                    .is_ok()
            {
                drop(self.channel.receive());
            }
            self.channel.close();
        }
        for (_, mut aux) in self.data_channels.drain(..) {
            aux.channel.close();
        }
    }
}

impl Drop for NodeClient {
    fn drop(&mut self) {
        self.close_now();
    }
}

/// Shared cluster-level context attached to partition 0 so `SpanningRuntime::stats()`
/// reports per-worker upload, launch, and traffic telemetry in `RuntimeStats::cluster`.
struct ClusterSummaryContext {
    nodes: BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>>,
    worker_image_sha256: [u8; 32],
    configured_workers: u64,
    global_partitions: u64,
}

/// One remote GPU partition exposed to `SpanningRuntime` as a `DeviceRuntime`.
///
/// Multiple `RemotePartition` instances on the same worker node share one
/// `Arc<Mutex<NodeClient>>`. Topology checks (`peer_endpoint`, `link_to`, `discover`,
/// `open_partition`) execute strictly in-memory with zero network RPCs.
pub struct RemotePartition {
    node: Arc<Mutex<NodeClient>>,
    worker_id: wire::WorkerId,
    partition_id: u32,
    device_kind: WorkerDeviceKind,
    device_class: DeviceClass,
    device_id: PhysicalDeviceId,
    descriptor: wire::PartitionDescriptor,
    ordinal: u32,
    opened: bool,
    cluster_summary: Option<ClusterSummaryContext>,
}

impl RemotePartition {
    /// Construct one remote partition adapter bound to a shared `NodeClient`.
    #[must_use]
    pub fn new(
        node: Arc<Mutex<NodeClient>>,
        worker_id: wire::WorkerId,
        partition_id: u32,
        device_kind: WorkerDeviceKind,
        device_id: PhysicalDeviceId,
        descriptor: wire::PartitionDescriptor,
        ordinal: u32,
    ) -> Self {
        let device_class = device_class_for_kind(device_kind);
        Self {
            node,
            worker_id,
            partition_id,
            device_kind,
            device_class,
            device_id,
            descriptor,
            ordinal,
            opened: false,
            cluster_summary: None,
        }
    }

    /// Attach cluster-level node references so `stats()` populates `RuntimeStats::cluster`.
    #[must_use]
    fn with_cluster_summary(mut self, summary: ClusterSummaryContext) -> Self {
        self.cluster_summary = Some(summary);
        self
    }

    fn lock_node(&self) -> std::sync::MutexGuard<'_, NodeClient> {
        self.node.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl DeviceRuntime for RemotePartition {
    fn class(&self) -> DeviceClass {
        self.device_class
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.lock_node().set_gpu_timing(enabled);
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        let mut devices = BTreeMap::new();
        let entry = discovery_entry_for_descriptor(
            self.worker_id,
            self.device_kind,
            self.device_id.clone(),
            &self.descriptor,
        );
        devices.insert(entry.ordinal, entry);
        Ok(DeviceDiscoverySnapshot::new(
            0,
            devices,
            P2pProbeState::Attempted,
        ))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        if self.opened {
            return Err(HostError::internal("remote partition is already open"));
        }
        if partition.partition_id().get() != u64::from(self.partition_id) {
            return Err(HostError::invalid_args(format!(
                "remote partition expected id {}, got {}",
                self.partition_id,
                partition.partition_id().get()
            )));
        }
        self.opened = true;
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.lock_node()
            .compile_for_partition(self.partition_id, source)
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.lock_node().alloc_for_partition(
            self.partition_id,
            len_bytes,
            false,
            self.device_class,
            self.device_id.clone(),
        )
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.lock_node().alloc_for_partition(
            self.partition_id,
            len_bytes,
            true,
            self.device_class,
            self.device_id.clone(),
        )
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported(
            "mapped host memory cannot be wrapped on a remote cluster partition",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        self.lock_node().write_for_partition(
            self.partition_id,
            buffer.id,
            offset_bytes,
            bytes,
            true,
        )
    }

    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.lock_node().write_for_partition(
            self.partition_id,
            buffer.id,
            offset_bytes,
            bytes,
            false,
        )
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        self.lock_node().clear_range_for_partition(
            self.partition_id,
            buffer.id,
            offset_bytes,
            len_bytes,
        )
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.lock_node()
            .read_for_partition(self.partition_id, buffer.id, offset_bytes, len_bytes)
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.lock_node()
            .launch_for_partition(self.partition_id, module, entry, args, geometry)
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        Some(PeerEndpoint {
            device: self.partition_id,
            context: self.worker_id.0,
        })
    }

    fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        // Strictly zero-RPC: resolves purely from in-memory topology metadata so
        // `O(P^2)` probing at `P = 256` performs zero network traffic.
        if peer.context != self.worker_id.0 {
            return Ok(PeerLinkClass::ClusterPeer);
        }
        let node = self.lock_node();
        let peer_ordinal = node.partition_ordinals.get(&peer.device).copied();
        if peer_ordinal == Some(self.ordinal) {
            return Ok(PeerLinkClass::SameDevice);
        }
        if self.device_kind == WorkerDeviceKind::Metal {
            return Ok(PeerLinkClass::HostStaged);
        }
        if node
            .non_peer_pairs
            .contains(&(peer.device, self.partition_id))
        {
            return Ok(PeerLinkClass::HostStaged);
        }
        Ok(PeerLinkClass::Peer)
    }

    fn peer_source(
        &mut self,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<PeerSource> {
        self.lock_node()
            .register_peer_source(self.partition_id, buffer, offset_bytes, len_bytes)
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        let mut node = self.lock_node();
        node.next_event_id = node
            .next_event_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster event id space exhausted"))?;
        Ok(StreamEvent(node.next_event_id))
    }

    fn wait_event(&mut self, _event: StreamEvent) -> HostResult<()> {
        // Worker-side `LocalPeerCopy` records and waits real device stream events
        // when executing intra-node copies; no coordinator RPC is needed here.
        Ok(())
    }

    fn release_event(&mut self, _event: StreamEvent) {}

    fn copy_from_peer(
        &mut self,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        source: &PeerSource,
        _after: Option<StreamEvent>,
    ) -> HostResult<()> {
        self.lock_node()
            .enqueue_local_peer_copy(self.partition_id, buffer, offset_bytes, source)
    }

    fn sync(&mut self) -> HostResult<()> {
        self.lock_node().sync_for_partition(self.partition_id, true)
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.lock_node()
            .release_for_partition(self.partition_id, handle)
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        let node = self.lock_node();
        match handle.kind {
            DeviceHandleKind::Buffer { .. } => node
                .allocations
                .contains_key(&(self.partition_id, handle.id)),
            DeviceHandleKind::Module => node
                .partition_modules
                .get(&self.partition_id)
                .is_some_and(|set| set.contains(&ModuleId::new(handle.id))),
        }
    }

    fn blocking_wait_ns(&self) -> u64 {
        self.lock_node()
            .partition_stats
            .get(&self.partition_id)
            .map_or(0, |stats| stats.blocking_wait_ns)
    }

    fn stats(&self) -> RuntimeStats {
        let mut stats = self
            .lock_node()
            .partition_stats
            .get(&self.partition_id)
            .cloned()
            .unwrap_or_default();
        if let Some(summary) = &self.cluster_summary {
            let mut workers = Vec::with_capacity(summary.nodes.len());
            let mut network_field_bytes = 0u64;
            for node_arc in summary.nodes.values() {
                let worker = node_arc
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .cluster_worker_stats();
                network_field_bytes = network_field_bytes.saturating_add(worker.peer_sent_bytes);
                workers.push(worker);
            }
            stats.cluster = Some(ClusterStats {
                completed_logical_calls: 0,
                workers,
                worker_image_sha256: summary.worker_image_sha256,
                field_bytes: network_field_bytes,
                network_field_bytes,
                configured_workers: summary.configured_workers,
                global_partitions: summary.global_partitions,
                global_threads: 0,
            });
        }
        stats
    }
}

/// Phase-1 inter-worker transfer plane over persistent worker-to-worker mTLS peer channels.
///
/// Coalesces multi-destination broadcasts targeting the same remote worker into single-hop
/// `BeginBroadcastPeer` operations (one network transfer fanned out locally over NVLink on
/// the receiving worker) and executes cross-node transfers concurrently across source nodes.
pub struct TcpClusterFabric {
    nodes: BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>>,
    /// Maps spanning child index (`0..P`) -> `(WorkerId, global_partition_id)`.
    partition_owners: Vec<(wire::WorkerId, u32)>,
}

impl TcpClusterFabric {
    /// Construct a cross-node transfer fabric from the cluster's `NodeClient` table and
    /// child-index ownership map.
    #[must_use]
    pub fn new(
        nodes: BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>>,
        partition_owners: Vec<(wire::WorkerId, u32)>,
    ) -> Self {
        Self {
            nodes,
            partition_owners,
        }
    }
}

impl Drop for TcpClusterFabric {
    fn drop(&mut self) {
        let owned: Vec<Arc<Mutex<NodeClient>>> = std::mem::take(&mut self.nodes)
            .into_values()
            .filter(|node| Arc::strong_count(node) == 1)
            .collect();
        if owned.len() <= 1 {
            return;
        }
        // Close worker control channels in parallel so shutting down large clusters
        // (up to 2,048+ workers) does not serialize `Message::Close` round trips.
        drop(run_bounded_parallel(
            owned,
            MAX_CLUSTER_CONTROL_THREADS,
            |node_arc| {
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                node.close_now();
                Ok(())
            },
        ));
    }
}

/// Plan `ceil(log2(dest_count + 1))` binomial tree broadcast rounds.
///
/// Each round returns `(sender_idx, receiver_idx)` pairs where `0` is the source root
/// and `1..=dest_count` are the destination workers in order. Every sender already holds
/// the full payload from an earlier round and sends to at most one distinct unreached
/// receiver per round, bounding per-worker peer sockets and tree depth to `O(log W)`.
#[must_use]
pub fn plan_binomial_tree_rounds(dest_count: usize) -> Vec<Vec<(usize, usize)>> {
    let total_nodes = dest_count.saturating_add(1);
    let mut rounds = Vec::new();
    let mut reached = 1usize;
    while reached < total_nodes {
        let count = reached.min(total_nodes - reached);
        let mut round = Vec::with_capacity(count);
        for i in 0..count {
            round.push((i, reached + i));
        }
        rounds.push(round);
        reached = reached.saturating_add(count);
    }
    rounds
}

/// One directed cross-worker hop inside an `AllGather` collective round.
///
/// Worker `sender` forwards the circular block window
/// `[block_start .. block_start + block_count) mod W` directly into `receiver`'s final
/// destination offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllGatherHop {
    pub sender: usize,
    pub receiver: usize,
    pub block_start: usize,
    pub block_count: usize,
}

/// Plan `ceil(log2(worker_count))` Bruck `AllGather` rounds for any `worker_count >= 2`.
///
/// Every worker begins with its own block `w` and after round `r` (`step = 1 << r`) holds
/// circular blocks `[w .. w + min(2^(r+1), W)) mod W`. Each worker sends exact `W - 1`
/// blocks across all rounds (the bandwidth lower bound) in `ceil(log2(W))` latency steps,
/// opening at most `ceil(log2(W))` peer sockets per worker.
#[must_use]
pub fn plan_bruck_allgather_rounds(worker_count: usize) -> Vec<Vec<AllGatherHop>> {
    if worker_count <= 1 {
        return Vec::new();
    }
    let mut rounds = Vec::new();
    let mut step = 1usize;
    while step < worker_count {
        let block_count = step.min(worker_count - step);
        let mut round = Vec::with_capacity(worker_count);
        for sender in 0..worker_count {
            let receiver = (sender + worker_count - step) % worker_count;
            round.push(AllGatherHop {
                sender,
                receiver,
                block_start: sender,
                block_count,
            });
        }
        rounds.push(round);
        step = step.saturating_mul(2);
    }
    rounds
}

/// Factor a large worker count (`> 32`) into a balanced 2D or 3D virtual mesh `[a_0, ...]`
/// for multi-axis ring `AllGather` (`<= 3` persistent peer sockets per worker instead of
/// `log2(W)`), returning `None` for small (`<= 32`) or unfactorable prime counts so callers
/// use 1D Bruck `AllGather`.
#[must_use]
pub fn factor_worker_mesh(workers: usize) -> Option<Vec<usize>> {
    if workers <= 32 {
        return None;
    }
    let best_2d = |n: usize, max_axis: usize| -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        let mut b = 2usize;
        while b.saturating_mul(b) <= n {
            if n.is_multiple_of(b) {
                let a = n / b;
                if a <= max_axis && best.is_none_or(|(ba, bb)| a + b < ba + bb) {
                    best = Some((a, b));
                }
            }
            b += 1;
        }
        best
    };
    if workers > 256 {
        let mut best3: Option<(usize, usize, usize)> = None;
        let mut c = 2usize;
        while c.saturating_mul(c).saturating_mul(c) <= workers {
            if workers.is_multiple_of(c) {
                let rem = workers / c;
                let mut b = c;
                while b.saturating_mul(b) <= rem {
                    if rem.is_multiple_of(b) {
                        let a = rem / b;
                        if a <= 64 && best3.is_none_or(|(ba, bb, bc)| a + b + c < ba + bb + bc) {
                            best3 = Some((a, b, c));
                        }
                    }
                    b += 1;
                }
            }
            c += 1;
        }
        if let Some((a, b, c)) = best3 {
            return Some(vec![a, b, c]);
        }
    }
    if let Some((a, b)) = best_2d(workers, 32) {
        return Some(vec![a, b]);
    }
    None
}

/// Plan an axis-by-axis multi-dimensional ring `AllGather` over a row-major worker mesh
/// `axes` (`prod(axes) == W`).
///
/// Runs from the innermost axis (`axes.len() - 1`) to the outermost (`0`), so each hop
/// transfers one contiguous multi-block slab without wrap-around splits. Each worker sends
/// exact `W - 1` blocks (optimal bandwidth lower bound) in `sum(axis - 1)` autonomous steps
/// using at most `axes.len()` persistent outbound peer connections (`<= 3` at `W = 2,048`).
#[must_use]
pub fn plan_mesh_ring_allgather_rounds(axes: &[usize]) -> Vec<Vec<AllGatherHop>> {
    let rank = axes.len();
    if rank == 0 || axes.contains(&0) {
        return Vec::new();
    }
    let Some(total) = axes
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
    else {
        return Vec::new();
    };
    if total <= 1 {
        return Vec::new();
    }
    let mut strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1].saturating_mul(axes[d + 1]);
    }
    let mut rounds = Vec::new();
    for d in (0..rank).rev() {
        let axis_size = axes[d];
        if axis_size <= 1 {
            continue;
        }
        let unit = strides[d];
        let group_size = axis_size.saturating_mul(unit);
        for step in 0..(axis_size - 1) {
            let mut round = Vec::with_capacity(total);
            for sender in 0..total {
                let group_base = (sender / group_size) * group_size;
                let pos = (sender / unit) % axis_size;
                let intra = sender % unit;
                let receiver = group_base + ((pos + 1) % axis_size) * unit + intra;
                let chunk_pos = (pos + axis_size - step) % axis_size;
                round.push(AllGatherHop {
                    sender,
                    receiver,
                    block_start: group_base + chunk_pos * unit,
                    block_count: unit,
                });
            }
            rounds.push(round);
        }
    }
    rounds
}

/// Compute how many concurrent `(src_worker, dst_worker)` broadcast streams one source worker
/// may dispatch simultaneously without risking snapshot byte or command budget exhaustion.
#[must_use]
pub fn source_send_concurrency(
    distinct_peers: usize,
    max_inflight_bytes: u64,
    max_inflight_commands: u32,
) -> usize {
    let cmd_cap = usize::try_from(max_inflight_commands).unwrap_or(usize::MAX);
    let byte_cap = usize::try_from(max_inflight_bytes).unwrap_or(usize::MAX);
    distinct_peers
        .min(MAX_CONCURRENT_SENDS_PER_WORKER)
        .min(cmd_cap)
        .min(byte_cap)
        .max(1)
}

/// Compute a safe per-broadcast byte ceiling for a source worker given its negotiated
/// `max_inflight_bytes` and active `concurrent_peers` (`>= 1`).
///
/// Guarantees `concurrent_peers * slice_cap <= max_inflight_bytes` (when
/// `max_inflight_bytes >= concurrent_peers`) and caps each slice at `MAX_BROADCAST_SLICE_BYTES`
/// (32 MiB), aligning down to `MAX_CHUNK_BYTES` (1 MiB) whenever the share is at least 1 MiB.
#[must_use]
pub fn broadcast_slice_cap(max_inflight_bytes: u64, concurrent_peers: usize) -> u64 {
    let peers = u64::try_from(concurrent_peers.max(1)).unwrap_or(1);
    let per_stream = max_inflight_bytes / peers;
    if per_stream == 0 {
        return max_inflight_bytes.max(1);
    }
    let capped = per_stream.min(MAX_BROADCAST_SLICE_BYTES);
    let chunk = u64::try_from(wire::MAX_CHUNK_BYTES).unwrap_or(1024 * 1024);
    if capped >= chunk {
        (capped / chunk) * chunk
    } else {
        capped
    }
}

/// Split a logical multi-destination broadcast of `bytes` bytes into sequential sub-range
/// slices, each of length `<= slice_cap`, adjusting `source_byte_offset` and every
/// destination's `byte_offset` by the cumulative slice offset.
pub fn slice_broadcast_ranges(
    source: wire::RemoteHandle,
    source_byte_offset: u64,
    destinations: &[PeerTarget],
    bytes: u64,
    slice_cap: u64,
    mut alloc_completion: impl FnMut() -> HostResult<CompletionId>,
) -> HostResult<Vec<wire::BroadcastPeerRange>> {
    let cap = slice_cap.max(1);
    let mut slices = Vec::new();
    let mut offset = 0u64;
    while offset < bytes {
        let len = (bytes - offset).min(cap);
        let slice_src_offset = source_byte_offset
            .checked_add(offset)
            .ok_or_else(|| HostError::invalid_args("broadcast source offset overflows"))?;
        let mut slice_dests = Vec::with_capacity(destinations.len());
        for dst in destinations {
            let dst_offset = dst
                .byte_offset
                .checked_add(offset)
                .ok_or_else(|| HostError::invalid_args("broadcast destination offset overflows"))?;
            slice_dests.push(PeerTarget {
                handle: dst.handle,
                byte_offset: dst_offset,
            });
        }
        let completion = alloc_completion()?;
        slices.push(wire::BroadcastPeerRange {
            source,
            source_byte_offset: slice_src_offset,
            destinations: slice_dests,
            bytes: len,
            version: Version(0),
            produced: CompletionId(0),
            completion,
        });
        offset = offset.saturating_add(len);
    }
    Ok(slices)
}

/// Resolved cross-node transfer ready for coalescing into `BroadcastPeerRange`.
struct ResolvedCrossTransfer {
    src_worker: wire::WorkerId,
    dst_worker: wire::WorkerId,
    dst_partition: u32,
    source: wire::RemoteHandle,
    source_offset: u64,
    destination: wire::RemoteHandle,
    destination_offset: u64,
    len: u64,
}

impl ClusterFabric for TcpClusterFabric {
    fn transfer_batch(&mut self, transfers: &[ClusterTransfer]) -> HostResult<()> {
        if transfers.is_empty() {
            return Ok(());
        }
        let transfer_started = Instant::now();

        // Step 1: Collect participating partitions per worker (sorted by WorkerId to avoid
        // lock-order inversion) and resolve child handles to wire `RemoteHandle`s.
        let mut touched_parts: BTreeMap<wire::WorkerId, BTreeSet<u32>> = BTreeMap::new();
        for transfer in transfers {
            let &(src_worker, src_part) =
                self.partition_owners.get(transfer.from).ok_or_else(|| {
                    HostError::invalid_args("cluster transfer source partition out of range")
                })?;
            let &(dst_worker, dst_part) =
                self.partition_owners.get(transfer.to).ok_or_else(|| {
                    HostError::invalid_args("cluster transfer destination partition out of range")
                })?;
            if src_worker == dst_worker {
                return Err(HostError::invalid_args(
                    "TcpClusterFabric received a same-worker transfer",
                ));
            }
            touched_parts
                .entry(src_worker)
                .or_default()
                .insert(src_part);
            touched_parts
                .entry(dst_worker)
                .or_default()
                .insert(dst_part);
        }

        // Step 2: Flush pipelined work and sync every dirty participating partition on both
        // source and destination workers in parallel across nodes (coalesced into one Sync
        // batch per worker). `record_wait = false` avoids W× inflation; the single wall-clock
        // barrier wait is attributed once at the end of `transfer_batch`.
        let sync_nodes: Vec<(Arc<Mutex<NodeClient>>, Vec<u32>)> = touched_parts
            .iter()
            .map(|(worker_id, parts)| {
                let node_arc = self
                    .nodes
                    .get(worker_id)
                    .ok_or_else(|| HostError::internal("unknown cluster worker in fabric"))?
                    .clone();
                Ok((node_arc, parts.iter().copied().collect()))
            })
            .collect::<HostResult<Vec<_>>>()?;
        let sync_results = run_bounded_parallel(
            sync_nodes,
            MAX_CLUSTER_CONTROL_THREADS,
            |(node_arc, dirty)| {
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                node.sync_partitions(&dirty, false, false, 0)?;
                node.maybe_retire_completions()?;
                Ok(())
            },
        );
        for result in sync_results {
            result?;
        }

        // Step 3: Resolve wire RemoteHandles and coalesce transfers sharing
        // `(src_worker, src_handle, src_offset, len, dst_worker)` into single-hop broadcasts.
        let mut resolved = Vec::with_capacity(transfers.len());
        for transfer in transfers {
            let (src_worker, src_part) = self.partition_owners[transfer.from];
            let (dst_worker, dst_part) = self.partition_owners[transfer.to];
            let src_handle = {
                let node = self.nodes[&src_worker]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                node.resolve_buffer(
                    src_part,
                    transfer.source_handle.id,
                    transfer.source_offset,
                    transfer.len,
                )?
                .ok_or_else(|| {
                    HostError::invalid_args("cluster transfer from zero-byte remote buffer")
                })?
            };
            let dst_handle = {
                let node = self.nodes[&dst_worker]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                node.resolve_buffer(
                    dst_part,
                    transfer.destination_handle.id,
                    transfer.destination_offset,
                    transfer.len,
                )?
                .ok_or_else(|| {
                    HostError::invalid_args("cluster transfer into zero-byte remote buffer")
                })?
            };
            resolved.push(ResolvedCrossTransfer {
                src_worker,
                dst_worker,
                dst_partition: dst_part,
                source: src_handle,
                source_offset: transfer.source_offset,
                destination: dst_handle,
                destination_offset: transfer.destination_offset,
                len: transfer.len,
            });
        }

        // Group by logical source broadcast `(src_worker, src_handle, src_offset, bytes)` so
        // wide 1-to-many broadcasts (`> TREE_BROADCAST_MIN_PEERS` distinct destination workers)
        // execute as an `O(log W)` binomial tree rather than saturating one root worker, while
        // smaller or point-to-point batches keep 1-hop parallel fan-out.
        type SourceKey = (wire::WorkerId, u64, u64, u64, u64);
        type WorkerTargetsMap = BTreeMap<wire::WorkerId, Vec<Vec<PeerTarget>>>;
        let mut by_source: BTreeMap<SourceKey, (wire::RemoteHandle, WorkerTargetsMap)> =
            BTreeMap::new();
        let mut dst_dirty: BTreeMap<wire::WorkerId, BTreeSet<u32>> = BTreeMap::new();
        for item in resolved {
            dst_dirty
                .entry(item.dst_worker)
                .or_default()
                .insert(item.dst_partition);
            let source_key = (
                item.src_worker,
                item.source.id,
                item.source.generation,
                item.source_offset,
                item.len,
            );
            let target = PeerTarget {
                handle: item.destination,
                byte_offset: item.destination_offset,
            };
            let (_, by_dest) = by_source
                .entry(source_key)
                .or_insert_with(|| (item.source, BTreeMap::new()));
            let batches = by_dest.entry(item.dst_worker).or_default();
            if let Some(batch) = batches.iter_mut().find(|batch| {
                batch.len() < wire::MAX_COLLECTION_ITEMS
                    && !batch
                        .iter()
                        .any(|existing| existing.handle == target.handle)
            }) {
                batch.push(target);
            } else {
                batches.push(vec![target]);
            }
        }

        struct TreeBroadcast {
            root_worker: wire::WorkerId,
            root_source: wire::RemoteHandle,
            root_offset: u64,
            bytes: u64,
            dests: Vec<(wire::WorkerId, Vec<PeerTarget>)>,
        }

        type BroadcastKey = (wire::WorkerId, u64, u64, u64, u64, wire::WorkerId);
        let mut grouped: BTreeMap<BroadcastKey, (wire::RemoteHandle, Vec<Vec<PeerTarget>>)> =
            BTreeMap::new();
        let mut peers_per_source: BTreeMap<wire::WorkerId, BTreeSet<wire::WorkerId>> =
            BTreeMap::new();
        let mut tree_broadcasts: Vec<TreeBroadcast> = Vec::new();

        for ((src_worker, src_id, src_gen, src_offset, bytes), (source, by_dest)) in by_source {
            if by_dest.len() > TREE_BROADCAST_MIN_PEERS {
                let mut dests = Vec::with_capacity(by_dest.len());
                for (dst_worker, mut target_batches) in by_dest {
                    let mut batches_iter = target_batches.drain(..);
                    if let Some(primary_batch) = batches_iter.next() {
                        dests.push((dst_worker, primary_batch));
                    }
                    let extra: Vec<Vec<PeerTarget>> = batches_iter.collect();
                    if !extra.is_empty() {
                        peers_per_source
                            .entry(src_worker)
                            .or_default()
                            .insert(dst_worker);
                        grouped.insert(
                            (src_worker, src_id, src_gen, src_offset, bytes, dst_worker),
                            (source, extra),
                        );
                    }
                }
                tree_broadcasts.push(TreeBroadcast {
                    root_worker: src_worker,
                    root_source: source,
                    root_offset: src_offset,
                    bytes,
                    dests,
                });
            } else {
                for (dst_worker, target_batches) in by_dest {
                    peers_per_source
                        .entry(src_worker)
                        .or_default()
                        .insert(dst_worker);
                    grouped.insert(
                        (src_worker, src_id, src_gen, src_offset, bytes, dst_worker),
                        (source, target_batches),
                    );
                }
            }
        }

        // Execute wide broadcasts as `O(log W)` binomial trees. When all participating workers
        // advertise `FEATURE_AXIS_COLLECTIVE`, dispatch each worker's full multi-step tree
        // schedule once via `BeginCollectivePlan` so forwarding hops pipeline autonomously
        // without per-round coordinator round trips; otherwise fall back to coordinator-stepped
        // binomial rounds.
        for tree in tree_broadcasts {
            let mut tree_slice_cap = {
                let limits = self.nodes[&tree.root_worker]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .admitted
                    .limits
                    .clone();
                broadcast_slice_cap(limits.max_inflight_bytes, 1)
            };
            let mut all_autonomous = self.nodes[&tree.root_worker]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .supports_axis_collective();
            for (dst_worker, _) in &tree.dests {
                let node = self.nodes[dst_worker]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                tree_slice_cap = tree_slice_cap.min(broadcast_slice_cap(
                    node.admitted.limits.max_inflight_bytes,
                    1,
                ));
                all_autonomous &= node.supports_axis_collective();
            }
            if all_autonomous {
                let total_nodes = tree.dests.len().saturating_add(1);
                let mut node_workers = Vec::with_capacity(total_nodes);
                let mut node_sources = Vec::with_capacity(total_nodes);
                node_workers.push(tree.root_worker);
                node_sources.push((tree.root_source, tree.root_offset));
                for (dst_worker, dst_targets) in &tree.dests {
                    let Some(primary_target) = dst_targets.first().copied() else {
                        return Err(HostError::internal(
                            "binomial broadcast destination has no target buffer",
                        ));
                    };
                    node_workers.push(*dst_worker);
                    node_sources.push((primary_target.handle, primary_target.byte_offset));
                }
                let mut incoming: Vec<Vec<CompletionId>> =
                    (0..total_nodes).map(|_| Vec::new()).collect();
                let mut waited_incoming = vec![false; total_nodes];
                waited_incoming[0] = true;
                let mut node_steps: Vec<Vec<wire::CollectiveStep>> =
                    (0..total_nodes).map(|_| Vec::new()).collect();
                for round in plan_binomial_tree_rounds(tree.dests.len()) {
                    for (sender_idx, receiver_idx) in round {
                        let src_worker = node_workers[sender_idx];
                        let (src_handle, src_offset) = node_sources[sender_idx];
                        let (dst_worker, dst_targets) = &tree.dests[receiver_idx - 1];
                        let slices = slice_broadcast_ranges(
                            src_handle,
                            src_offset,
                            dst_targets,
                            tree.bytes,
                            tree_slice_cap,
                            || {
                                let completion = {
                                    let mut src_node = self.nodes[&src_worker]
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner);
                                    src_node.alloc_completion()?
                                };
                                self.nodes[dst_worker]
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .note_incoming_completion(completion);
                                Ok(completion)
                            },
                        )?;
                        let received_completions: Vec<CompletionId> =
                            slices.iter().map(|slice| slice.completion).collect();
                        let wait_completions = if waited_incoming[sender_idx] {
                            Vec::new()
                        } else {
                            waited_incoming[sender_idx] = true;
                            incoming[sender_idx].clone()
                        };
                        node_steps[sender_idx].push(wire::CollectiveStep {
                            wait_completions,
                            sends: slices,
                        });
                        incoming[receiver_idx] = received_completions;
                    }
                }
                let mut plans = Vec::with_capacity(total_nodes);
                for idx in 0..total_nodes {
                    let worker_id = node_workers[idx];
                    let plan_completion = self.nodes[&worker_id]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .alloc_completion()?;
                    let final_waits = if waited_incoming[idx] {
                        Vec::new()
                    } else {
                        std::mem::take(&mut incoming[idx])
                    };
                    plans.push((
                        worker_id,
                        wire::CollectivePlan {
                            completion: plan_completion,
                            steps: std::mem::take(&mut node_steps[idx]),
                            final_waits,
                        },
                    ));
                }
                execute_collective_plans(&self.nodes, plans)?;
                continue;
            }
            let slice_count =
                usize::try_from(tree.bytes.div_ceil(tree_slice_cap.max(1))).unwrap_or(1);
            struct TreeReadyNode {
                worker: wire::WorkerId,
                handle: wire::RemoteHandle,
                offset: u64,
                produced: Vec<CompletionId>,
            }
            let mut ready: Vec<Option<TreeReadyNode>> =
                (0..=tree.dests.len()).map(|_| None).collect();
            ready[0] = Some(TreeReadyNode {
                worker: tree.root_worker,
                handle: tree.root_source,
                offset: tree.root_offset,
                produced: vec![CompletionId(0); slice_count],
            });
            for round in plan_binomial_tree_rounds(tree.dests.len()) {
                let mut round_jobs = Vec::with_capacity(round.len());
                let mut next_ready = Vec::with_capacity(round.len());
                for (sender_idx, receiver_idx) in round {
                    let Some(sender) = ready[sender_idx].as_ref() else {
                        return Err(HostError::internal(
                            "binomial broadcast tree scheduled an unready sender",
                        ));
                    };
                    let (dst_worker, dst_targets) = &tree.dests[receiver_idx - 1];
                    let Some(primary_target) = dst_targets.first().copied() else {
                        return Err(HostError::internal(
                            "binomial broadcast destination has no target buffer",
                        ));
                    };
                    let src_worker = sender.worker;
                    let mut slices = slice_broadcast_ranges(
                        sender.handle,
                        sender.offset,
                        dst_targets,
                        tree.bytes,
                        tree_slice_cap,
                        || {
                            let completion = {
                                let mut src_node = self.nodes[&src_worker]
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                src_node.alloc_completion()?
                            };
                            self.nodes[dst_worker]
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .note_incoming_completion(completion);
                            Ok(completion)
                        },
                    )?;
                    let mut received_completions = Vec::with_capacity(slices.len());
                    for (slice, &produced) in slices.iter_mut().zip(&sender.produced) {
                        slice.produced = produced;
                        received_completions.push(slice.completion);
                    }
                    round_jobs.push((self.nodes[&src_worker].clone(), slices));
                    next_ready.push((
                        receiver_idx,
                        TreeReadyNode {
                            worker: *dst_worker,
                            handle: primary_target.handle,
                            offset: primary_target.byte_offset,
                            produced: received_completions,
                        },
                    ));
                }
                let round_results = run_bounded_parallel(
                    round_jobs,
                    MAX_CLUSTER_CONTROL_THREADS,
                    |(node_arc, broadcasts)| execute_source_broadcasts(&node_arc, broadcasts),
                );
                for result in round_results {
                    result?;
                }
                for (receiver_idx, node_state) in next_ready {
                    ready[receiver_idx] = Some(node_state);
                }
            }
        }

        // Compute per-source-worker send concurrency and safe slice cap from negotiated limits
        // so simultaneous peer broadcasts never exhaust the worker's `max_inflight_bytes` budget.
        let mut source_budgets: BTreeMap<wire::WorkerId, (usize, u64)> = BTreeMap::new();
        for (src_worker, dst_peers) in &peers_per_source {
            let limits = self.nodes[src_worker]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .admitted
                .limits
                .clone();
            let concurrency = source_send_concurrency(
                dst_peers.len(),
                limits.max_inflight_bytes,
                limits.max_inflight_commands,
            );
            let slice_cap = broadcast_slice_cap(limits.max_inflight_bytes, concurrency);
            source_budgets.insert(*src_worker, (concurrency, slice_cap));
        }

        // Step 4: Slice oversized broadcasts and group by `(src_worker, dst_worker)` so distinct
        // peers run concurrently while same-peer slices execute deterministically in order.
        let mut by_pair: BTreeMap<(wire::WorkerId, wire::WorkerId), Vec<wire::BroadcastPeerRange>> =
            BTreeMap::new();
        for ((src_worker, _, _, source_byte_offset, bytes, dst_worker), (source, target_batches)) in
            grouped
        {
            let (_, slice_cap) = source_budgets[&src_worker];
            let pair_queue = by_pair.entry((src_worker, dst_worker)).or_default();
            for destinations in target_batches {
                let slices = slice_broadcast_ranges(
                    source,
                    source_byte_offset,
                    &destinations,
                    bytes,
                    slice_cap,
                    || {
                        let completion = {
                            let mut src_node = self.nodes[&src_worker]
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner);
                            src_node.alloc_completion()?
                        };
                        self.nodes[&dst_worker]
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .note_incoming_completion(completion);
                        Ok(completion)
                    },
                )?;
                pair_queue.extend(slices);
            }
        }

        // Partition each source worker's peer streams across at most `concurrency` parallel
        // auxiliary-channel lanes while preserving strict sequential order per `(src, dst)` pair.
        let mut streams_by_source: BTreeMap<wire::WorkerId, Vec<Vec<wire::BroadcastPeerRange>>> =
            BTreeMap::new();
        for ((src_worker, _dst_worker), queue) in by_pair {
            streams_by_source.entry(src_worker).or_default().push(queue);
        }
        let mut dispatch_lanes: Vec<(wire::WorkerId, Vec<wire::BroadcastPeerRange>)> = Vec::new();
        for (src_worker, peer_streams) in streams_by_source {
            let (concurrency, _) = source_budgets[&src_worker];
            let lane_count = peer_streams.len().min(concurrency).max(1);
            let mut buckets: Vec<Vec<wire::BroadcastPeerRange>> =
                (0..lane_count).map(|_| Vec::new()).collect();
            for (idx, stream) in peer_streams.into_iter().enumerate() {
                buckets[idx % lane_count].extend(stream);
            }
            for bucket in buckets {
                if !bucket.is_empty() {
                    dispatch_lanes.push((src_worker, bucket));
                }
            }
        }

        // Step 5: Execute all `(src_worker, peer-lane)` broadcasts concurrently over pooled
        // auxiliary channels using a bounded thread pool, waiting for every `Completed` receipt
        // (upholding Invariant 2 write-before-consumer and Invariant 3 read-before-overwrite).
        if !dispatch_lanes.is_empty() {
            let lane_jobs: Vec<(Arc<Mutex<NodeClient>>, Vec<wire::BroadcastPeerRange>)> =
                dispatch_lanes
                    .into_iter()
                    .map(|(src_worker, broadcasts)| (self.nodes[&src_worker].clone(), broadcasts))
                    .collect();
            let results = run_bounded_parallel(
                lane_jobs,
                MAX_CLUSTER_CONTROL_THREADS,
                |(node_arc, broadcasts)| execute_source_broadcasts(&node_arc, broadcasts),
            );
            for result in results {
                result?;
            }
        }

        // Mark destination partitions dirty because `PeerBroadcastChunk` used `write_async`
        // + intra-worker GPU fan-out copies on their streams.
        for (dst_worker, parts) in dst_dirty {
            let mut node = self.nodes[&dst_worker]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for part in parts {
                node.dirty_partitions.insert(part);
            }
            node.inspect_dirty = true;
        }

        // Record the single wall-clock transfer+sync barrier duration once so
        // `SpanningRuntime::blocking_wait_ns()` and `host_blocked_ns` reflect true WAN wait
        // without W× inflation or misattribution to host encode time.
        let wait_ns = u64::try_from(transfer_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some((&first_worker, first_parts)) = touched_parts.iter().next()
            && let Some(&first_part) = first_parts.iter().next()
        {
            let mut node = self.nodes[&first_worker]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let stats = node.partition_stats.entry(first_part).or_default();
            stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
            stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        }
        Ok(())
    }

    fn prepare_module(&mut self, source: &ModuleSource) -> HostResult<()> {
        if self.nodes.len() <= 1 {
            return Ok(());
        }
        let mut first_part_by_worker: BTreeMap<wire::WorkerId, u32> = BTreeMap::new();
        for &(worker_id, part_id) in &self.partition_owners {
            first_part_by_worker.entry(worker_id).or_insert(part_id);
        }
        let jobs: Vec<(Arc<Mutex<NodeClient>>, u32)> = self
            .nodes
            .iter()
            .filter_map(|(worker_id, node_arc)| {
                let &first_part = first_part_by_worker.get(worker_id)?;
                Some((node_arc.clone(), first_part))
            })
            .collect();
        let results = run_bounded_parallel(
            jobs,
            MAX_CLUSTER_CONTROL_THREADS,
            |(node_arc, first_part)| {
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                node.compile_for_partition(first_part, source).map(|_| ())
            },
        );
        for result in results {
            result?;
        }
        Ok(())
    }

    fn sync_all(&mut self) -> Option<Result<(), (usize, HostError)>> {
        if self.nodes.len() <= 1 {
            return None;
        }
        let started = Instant::now();
        let mut first_child_by_worker: BTreeMap<wire::WorkerId, (usize, u32)> = BTreeMap::new();
        for (child_idx, &(worker_id, part_id)) in self.partition_owners.iter().enumerate() {
            first_child_by_worker
                .entry(worker_id)
                .or_insert((child_idx, part_id));
        }
        let jobs: Vec<(usize, Arc<Mutex<NodeClient>>, u32)> = self
            .nodes
            .iter()
            .filter_map(|(worker_id, node_arc)| {
                let &(child_idx, first_part) = first_child_by_worker.get(worker_id)?;
                Some((child_idx, node_arc.clone(), first_part))
            })
            .collect();
        let first_wait_target = jobs
            .first()
            .map(|(_, node_arc, first_part)| (node_arc.clone(), *first_part));
        let results = run_bounded_parallel(
            jobs,
            MAX_CLUSTER_CONTROL_THREADS,
            |(child_idx, node_arc, first_part)| {
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                let dirty: Vec<u32> = node.dirty_partitions.iter().copied().collect();
                let did_work = !dirty.is_empty()
                    || node.inspect_dirty
                    || !node.pending.is_empty()
                    || !node.pending_launches.is_empty()
                    || !node.pending_alloc_acks.is_empty();
                match node
                    .sync_partitions(&dirty, true, false, first_part)
                    .and_then(|()| node.maybe_retire_completions())
                {
                    Ok(()) => Ok(Ok(did_work)),
                    Err(error) => Ok(Err((child_idx, error, did_work))),
                }
            },
        );
        let mut any_work = false;
        let mut first_error: Option<(usize, HostError)> = None;
        for outer in results {
            match outer {
                Ok(Ok(did_work)) => any_work |= did_work,
                Ok(Err((child_idx, error, did_work))) => {
                    any_work |= did_work;
                    if first_error.is_none() {
                        first_error = Some((child_idx, error));
                    }
                }
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some((0, error));
                    }
                }
            }
        }
        if any_work && let Some((node_arc, first_part)) = first_wait_target {
            let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
            let stats = node.partition_stats.entry(first_part).or_default();
            stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
            stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        }
        match first_error {
            Some(err) => Some(Err(err)),
            None => Some(Ok(())),
        }
    }

    fn read_batch(
        &mut self,
        requests: &[(usize, DeviceHandle, u64, u64)],
    ) -> Option<Result<Vec<Vec<u8>>, (usize, HostError)>> {
        if requests.len() <= 1 {
            return None;
        }
        let started = Instant::now();
        let mut by_worker: BTreeMap<wire::WorkerId, Vec<(usize, usize, u32, u64, u64, u64)>> =
            BTreeMap::new();
        for (req_idx, (child, handle, offset, len)) in requests.iter().enumerate() {
            let Some(&(worker_id, part_id)) = self.partition_owners.get(*child) else {
                return Some(Err((
                    *child,
                    HostError::invalid_args("cluster read partition out of range"),
                )));
            };
            by_worker
                .entry(worker_id)
                .or_default()
                .push((req_idx, *child, part_id, handle.id, *offset, *len));
        }
        let mut first_wait_target: Option<(Arc<Mutex<NodeClient>>, u32)> = None;
        let mut jobs = Vec::with_capacity(by_worker.len());
        for (worker_id, group) in by_worker {
            let Some(node_arc) = self.nodes.get(&worker_id).cloned() else {
                let child = group.first().map_or(0, |item| item.1);
                return Some(Err((
                    child,
                    HostError::internal("unknown cluster worker in read_batch"),
                )));
            };
            if first_wait_target.is_none()
                && let Some(&(_, _, part_id, ..)) = group.first()
            {
                first_wait_target = Some((node_arc.clone(), part_id));
            }
            jobs.push((node_arc, group));
        }
        let results =
            run_bounded_parallel(jobs, MAX_CLUSTER_CONTROL_THREADS, |(node_arc, group)| {
                let first_child = group.first().map_or(0, |item| item.1);
                let wire_reqs: Vec<(u32, u64, u64, u64)> = group
                    .iter()
                    .map(|&(_, _, part_id, handle_id, off, len)| (part_id, handle_id, off, len))
                    .collect();
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                match node.read_batch_for_partitions(&wire_reqs) {
                    Ok(pieces) => {
                        let indexed: Vec<(usize, Vec<u8>)> = group
                            .into_iter()
                            .zip(pieces)
                            .map(|((req_idx, ..), data)| (req_idx, data))
                            .collect();
                        Ok(Ok(indexed))
                    }
                    Err(error) => Ok(Err((first_child, error))),
                }
            });
        let mut outputs: Vec<Vec<u8>> = vec![Vec::new(); requests.len()];
        let mut first_error: Option<(usize, HostError)> = None;
        for outer in results {
            match outer {
                Ok(Ok(indexed)) => {
                    for (req_idx, data) in indexed {
                        outputs[req_idx] = data;
                    }
                }
                Ok(Err(err)) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some((0, error));
                    }
                }
            }
        }
        if let Some((node_arc, first_part)) = first_wait_target {
            let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
            let stats = node.partition_stats.entry(first_part).or_default();
            stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
            stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        }
        match first_error {
            Some(err) => Some(Err(err)),
            None => Some(Ok(outputs)),
        }
    }

    fn release_batch(
        &mut self,
        handles: &[(usize, DeviceHandle)],
    ) -> Option<Vec<(usize, HostResult<()>)>> {
        if handles.len() <= 1 {
            return None;
        }
        let mut by_worker: BTreeMap<wire::WorkerId, Vec<(usize, usize, u32, DeviceHandle)>> =
            BTreeMap::new();
        let mut outcomes: Vec<Option<(usize, HostResult<()>)>> =
            (0..handles.len()).map(|_| None).collect();
        for (req_idx, (child, handle)) in handles.iter().enumerate() {
            let Some(&(worker_id, part_id)) = self.partition_owners.get(*child) else {
                outcomes[req_idx] = Some((
                    *child,
                    Err(HostError::invalid_args(
                        "cluster release partition out of range",
                    )),
                ));
                continue;
            };
            by_worker.entry(worker_id).or_default().push((
                req_idx,
                *child,
                part_id,
                handle.clone(),
            ));
        }
        let mut jobs = Vec::with_capacity(by_worker.len());
        for (worker_id, group) in by_worker {
            let Some(node_arc) = self.nodes.get(&worker_id).cloned() else {
                for (req_idx, child, _, _) in group {
                    outcomes[req_idx] = Some((
                        child,
                        Err(HostError::internal(
                            "unknown cluster worker in release_batch",
                        )),
                    ));
                }
                continue;
            };
            jobs.push((node_arc, group));
        }
        let results =
            run_bounded_parallel(jobs, MAX_CLUSTER_CONTROL_THREADS, |(node_arc, group)| {
                let wire_handles: Vec<(u32, DeviceHandle)> = group
                    .iter()
                    .map(|(_, _, part_id, handle)| (*part_id, handle.clone()))
                    .collect();
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                let per_handle = node.release_batch_for_partitions(&wire_handles);
                let indexed: Vec<(usize, usize, HostResult<()>)> = group
                    .into_iter()
                    .zip(per_handle)
                    .map(|((req_idx, child, _, _), res)| (req_idx, child, res))
                    .collect();
                Ok(indexed)
            });
        for outer in results {
            match outer {
                Ok(indexed) => {
                    for (req_idx, child, res) in indexed {
                        outcomes[req_idx] = Some((child, res));
                    }
                }
                Err(error) => {
                    for (req_idx, slot) in outcomes.iter_mut().enumerate() {
                        if slot.is_none() {
                            let child = handles.get(req_idx).map_or(0, |(c, _)| *c);
                            *slot = Some((child, Err(error.clone())));
                        }
                    }
                }
            }
        }
        Some(
            outcomes
                .into_iter()
                .enumerate()
                .map(|(idx, slot)| {
                    slot.unwrap_or_else(|| {
                        let child = handles.get(idx).map_or(0, |(c, _)| *c);
                        (
                            child,
                            Err(HostError::internal("missing release_batch outcome")),
                        )
                    })
                })
                .collect(),
        )
    }

    fn all_gather_buffer(
        &mut self,
        slices: &[ClusterAllGatherSlice],
        all_replicas: &[DeviceHandle],
    ) -> Option<HostResult<ClusterCollectiveStats>> {
        if self.nodes.len() <= ALLGATHER_MIN_WORKERS
            || all_replicas.len() != self.partition_owners.len()
            || slices.len() <= 1
        {
            return None;
        }
        let all_support_collective = self.nodes.values().all(|node_arc| {
            node_arc
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .supports_axis_collective()
        });
        if !all_support_collective {
            return None;
        }

        struct LocalSlice {
            part: u32,
            handle_id: u64,
            offset: u64,
            len: u64,
        }
        let mut slices_by_worker: BTreeMap<wire::WorkerId, Vec<LocalSlice>> = BTreeMap::new();
        for slice in slices {
            let &(worker_id, part) = self.partition_owners.get(slice.from)?;
            if slice.len == 0 {
                return None;
            }
            slices_by_worker
                .entry(worker_id)
                .or_default()
                .push(LocalSlice {
                    part,
                    handle_id: slice.source_handle.id,
                    offset: slice.offset,
                    len: slice.len,
                });
        }
        if slices_by_worker.len() != self.nodes.len() {
            return None;
        }

        struct WorkerBlock {
            worker_id: wire::WorkerId,
            byte_offset: u64,
            byte_len: u64,
            slices: Vec<LocalSlice>,
        }
        let mut ordered_workers = Vec::with_capacity(slices_by_worker.len());
        for (worker_id, mut local_slices) in slices_by_worker {
            local_slices.sort_by_key(|s| s.offset);
            let start = local_slices.first()?.offset;
            let mut cursor = start;
            for slice in &local_slices {
                if slice.offset != cursor {
                    return None;
                }
                cursor = cursor.checked_add(slice.len)?;
            }
            let total_len = cursor.checked_sub(start)?;
            if total_len == 0 {
                return None;
            }
            ordered_workers.push(WorkerBlock {
                worker_id,
                byte_offset: start,
                byte_len: total_len,
                slices: local_slices,
            });
        }
        ordered_workers.sort_by_key(|block| block.byte_offset);
        let global_start = ordered_workers.first()?.byte_offset;
        let mut global_cursor = global_start;
        for block in &ordered_workers {
            if block.byte_offset != global_cursor {
                return None;
            }
            global_cursor = global_cursor.checked_add(block.byte_len)?;
        }
        let global_total_bytes = global_cursor.checked_sub(global_start)?;
        if global_total_bytes == 0 {
            return None;
        }

        let mut replicas_by_worker: BTreeMap<wire::WorkerId, Vec<(u32, u64)>> = BTreeMap::new();
        for (child_idx, handle) in all_replicas.iter().enumerate() {
            let &(worker_id, part) = self.partition_owners.get(child_idx)?;
            replicas_by_worker
                .entry(worker_id)
                .or_default()
                .push((part, handle.id));
        }
        if replicas_by_worker.len() != ordered_workers.len() {
            return None;
        }

        let mut resolved_replicas: Vec<Vec<(u32, wire::RemoteHandle)>> =
            Vec::with_capacity(ordered_workers.len());
        let mut slice_cap = MAX_BROADCAST_SLICE_BYTES;
        for block in &ordered_workers {
            let raw_reps = replicas_by_worker.get(&block.worker_id)?;
            if raw_reps.is_empty() || raw_reps.len() > wire::MAX_COLLECTION_ITEMS {
                return None;
            }
            let node_arc = self.nodes.get(&block.worker_id)?;
            let node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
            slice_cap = slice_cap.min(broadcast_slice_cap(
                node.admitted.limits.max_inflight_bytes,
                1,
            ));
            let mut resolved = Vec::with_capacity(raw_reps.len());
            for &(part, handle_id) in raw_reps {
                let remote =
                    match node.resolve_buffer(part, handle_id, global_start, global_total_bytes) {
                        Ok(Some(remote)) => remote,
                        Ok(None) => return None,
                        Err(err) => return Some(Err(err)),
                    };
                resolved.push((part, remote));
            }
            resolved_replicas.push(resolved);
        }

        let started = Instant::now();

        // Stage 1: Intra-worker local gather/fan-out over NVLink + parallel partition sync so
        // every worker holds its complete contiguous worker block on all K local replicas.
        let stage1_jobs: Vec<(
            Arc<Mutex<NodeClient>>,
            Vec<LocalSlice>,
            Vec<(u32, wire::RemoteHandle)>,
        )> = ordered_workers
            .iter()
            .enumerate()
            .map(|(idx, block)| {
                let node_arc = self.nodes[&block.worker_id].clone();
                let local_slices: Vec<LocalSlice> = block
                    .slices
                    .iter()
                    .map(|s| LocalSlice {
                        part: s.part,
                        handle_id: s.handle_id,
                        offset: s.offset,
                        len: s.len,
                    })
                    .collect();
                (node_arc, local_slices, resolved_replicas[idx].clone())
            })
            .collect();
        let stage1_results = run_bounded_parallel(
            stage1_jobs,
            MAX_CLUSTER_CONTROL_THREADS,
            |(node_arc, local_slices, replicas)| {
                let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
                let mut local_transfers = 0u64;
                let mut local_peer_bytes = 0u64;
                if replicas.len() > 1 {
                    for slice in &local_slices {
                        let src_remote = node
                            .resolve_buffer(slice.part, slice.handle_id, slice.offset, slice.len)?
                            .ok_or_else(|| {
                                HostError::invalid_args(
                                    "all-gather source slice resolved to zero-byte buffer",
                                )
                            })?;
                        for &(dst_part, dst_remote) in &replicas {
                            if dst_part == slice.part {
                                continue;
                            }
                            if node.unretired_completions >= COMPLETION_RETIRE_THRESHOLD {
                                node.retire_completions_now()?;
                            }
                            let completion = node.alloc_completion()?;
                            node.dirty_partitions.insert(slice.part);
                            node.dirty_partitions.insert(dst_part);
                            node.inspect_dirty = true;
                            let _req = node.enqueue_pipelined(Message::LocalPeerCopy {
                                source: src_remote,
                                destination: dst_remote,
                                source_byte_offset: slice.offset,
                                destination_byte_offset: slice.offset,
                                bytes: slice.len,
                                version: Version(0),
                                completion,
                            })?;
                            local_transfers = local_transfers.saturating_add(1);
                            local_peer_bytes = local_peer_bytes.saturating_add(slice.len);
                        }
                    }
                }
                let worker_parts: Vec<u32> = replicas.iter().map(|&(part, _)| part).collect();
                node.sync_partitions(&worker_parts, false, false, 0)?;
                node.maybe_retire_completions()?;
                Ok((local_transfers, local_peer_bytes))
            },
        );
        let mut total_transfers = 0u64;
        let mut total_peer_bytes = 0u64;
        let mut total_cluster_peer_bytes = 0u64;
        for result in stage1_results {
            match result {
                Ok((transfers, peer_bytes)) => {
                    total_transfers = total_transfers.saturating_add(transfers);
                    total_peer_bytes = total_peer_bytes.saturating_add(peer_bytes);
                }
                Err(err) => return Some(Err(err)),
            }
        }

        // Stage 2: Autonomous worker-side `AllGather` writing directly into final offsets across
        // all W workers with local NVLink fan-out to all K replicas. Large factorable topologies
        // (`W > 32`) use a 2D/3D Mesh Ring (`<= 3` peer sockets per worker, 0 wrap-around splits),
        // while smaller or prime clusters use `ceil(log2(W))`-round Bruck `AllGather`.
        let worker_count = ordered_workers.len();
        let rounds = match factor_worker_mesh(worker_count) {
            Some(axes) => plan_mesh_ring_allgather_rounds(&axes),
            None => plan_bruck_allgather_rounds(worker_count),
        };
        let mut worker_steps: Vec<Vec<wire::CollectiveStep>> = (0..worker_count)
            .map(|_| Vec::with_capacity(rounds.len()))
            .collect();
        let mut prev_incoming: Vec<Vec<CompletionId>> =
            (0..worker_count).map(|_| Vec::new()).collect();

        for round in rounds {
            let mut next_incoming: Vec<Vec<CompletionId>> =
                (0..worker_count).map(|_| Vec::new()).collect();
            for hop in round {
                let src_worker = ordered_workers[hop.sender].worker_id;
                let dst_worker = ordered_workers[hop.receiver].worker_id;
                let Some(&(_, src_primary)) = resolved_replicas[hop.sender].first() else {
                    return Some(Err(HostError::internal(
                        "all-gather sender has no primary replica",
                    )));
                };
                let dst_replicas = &resolved_replicas[hop.receiver];
                let dst_replica_count = u64::try_from(dst_replicas.len()).unwrap_or(1);

                let mut segments: Vec<(u64, u64)> = Vec::with_capacity(2);
                let end_unwrapped = hop.block_start.saturating_add(hop.block_count);
                if end_unwrapped <= worker_count {
                    let seg_start = ordered_workers[hop.block_start].byte_offset;
                    let last = &ordered_workers[end_unwrapped - 1];
                    let seg_end = last.byte_offset.saturating_add(last.byte_len);
                    segments.push((seg_start, seg_end.saturating_sub(seg_start)));
                } else {
                    let seg1_start = ordered_workers[hop.block_start].byte_offset;
                    let last_tail = &ordered_workers[worker_count - 1];
                    let seg1_end = last_tail.byte_offset.saturating_add(last_tail.byte_len);
                    segments.push((seg1_start, seg1_end.saturating_sub(seg1_start)));

                    let wrap_count = end_unwrapped - worker_count;
                    let seg2_start = ordered_workers[0].byte_offset;
                    let last_head = &ordered_workers[wrap_count - 1];
                    let seg2_end = last_head.byte_offset.saturating_add(last_head.byte_len);
                    segments.push((seg2_start, seg2_end.saturating_sub(seg2_start)));
                }

                let mut step_sends = Vec::new();
                for (seg_start, seg_len) in segments {
                    if seg_len == 0 {
                        continue;
                    }
                    let dst_targets: Vec<PeerTarget> = dst_replicas
                        .iter()
                        .map(|&(_, handle)| PeerTarget {
                            handle,
                            byte_offset: seg_start,
                        })
                        .collect();
                    let sliced = match slice_broadcast_ranges(
                        src_primary,
                        seg_start,
                        &dst_targets,
                        seg_len,
                        slice_cap,
                        || {
                            let completion = {
                                let mut src_node = self.nodes[&src_worker]
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                src_node.alloc_completion()?
                            };
                            self.nodes[&dst_worker]
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .note_incoming_completion(completion);
                            Ok(completion)
                        },
                    ) {
                        Ok(s) => s,
                        Err(err) => return Some(Err(err)),
                    };
                    for slice in &sliced {
                        next_incoming[hop.receiver].push(slice.completion);
                    }
                    step_sends.extend(sliced);
                    total_cluster_peer_bytes = total_cluster_peer_bytes.saturating_add(seg_len);
                    total_peer_bytes = total_peer_bytes.saturating_add(
                        seg_len.saturating_mul(dst_replica_count.saturating_sub(1)),
                    );
                    total_transfers = total_transfers.saturating_add(dst_replica_count);
                }

                let wait_completions = std::mem::take(&mut prev_incoming[hop.sender]);
                worker_steps[hop.sender].push(wire::CollectiveStep {
                    wait_completions,
                    sends: step_sends,
                });
            }
            prev_incoming = next_incoming;
        }

        let mut plans = Vec::with_capacity(worker_count);
        for (idx, block) in ordered_workers.iter().enumerate() {
            let plan_completion = match self.nodes[&block.worker_id]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .alloc_completion()
            {
                Ok(cid) => cid,
                Err(err) => return Some(Err(err)),
            };
            plans.push((
                block.worker_id,
                wire::CollectivePlan {
                    completion: plan_completion,
                    steps: std::mem::take(&mut worker_steps[idx]),
                    final_waits: std::mem::take(&mut prev_incoming[idx]),
                },
            ));
        }

        if let Err(err) = execute_collective_plans(&self.nodes, plans) {
            return Some(Err(err));
        }

        for (idx, block) in ordered_workers.iter().enumerate() {
            let mut node = self.nodes[&block.worker_id]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for &(part, _) in &resolved_replicas[idx] {
                node.dirty_partitions.insert(part);
            }
            node.inspect_dirty = true;
        }

        let wait_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(first_block) = ordered_workers.first()
            && let Some(&(first_part, _)) = resolved_replicas.first().and_then(|reps| reps.first())
        {
            let mut node = self.nodes[&first_block.worker_id]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let stats = node.partition_stats.entry(first_part).or_default();
            stats.blocking_wait_count = stats.blocking_wait_count.saturating_add(1);
            stats.blocking_wait_ns = stats.blocking_wait_ns.saturating_add(wait_ns);
        }

        Some(Ok(ClusterCollectiveStats {
            transfers: total_transfers,
            peer_bytes: total_peer_bytes,
            cluster_peer_bytes: total_cluster_peer_bytes,
        }))
    }
}

/// Dispatch a multi-worker autonomous collective using a deadlock-free two-phase handshake
/// over each worker's existing primary control channel (zero extra auxiliary mTLS handshakes
/// or sockets):
///
/// 1. Phase 1 flushes any pending control ops, sends `BeginCollectivePlan` to every
///    participating worker across bounded coordinator threads, and awaits ONLY each worker's
///    immediate `Message::Accepted` receipt.
/// 2. Phase 2 awaits `Message::Completed` on every worker's control channel and updates
///    per-node transfer telemetry.
fn execute_collective_plans(
    nodes: &BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>>,
    plans: Vec<(wire::WorkerId, wire::CollectivePlan)>,
) -> HostResult<()> {
    if plans.is_empty() {
        return Ok(());
    }
    struct PendingCollective {
        node_arc: Arc<Mutex<NodeClient>>,
        worker_id: wire::WorkerId,
        request: RequestId,
        completion: CompletionId,
        sent_bytes: u64,
        sent_ops: u64,
    }
    let dispatch_jobs: Vec<(Arc<Mutex<NodeClient>>, wire::WorkerId, wire::CollectivePlan)> = plans
        .into_iter()
        .map(|(worker_id, plan)| {
            let node_arc = nodes
                .get(&worker_id)
                .ok_or_else(|| HostError::internal("unknown cluster worker in collective plan"))?
                .clone();
            Ok((node_arc, worker_id, plan))
        })
        .collect::<HostResult<Vec<_>>>()?;

    let accept_results = run_bounded_parallel(
        dispatch_jobs,
        MAX_CLUSTER_CONTROL_THREADS,
        |(node_arc, worker_id, plan)| {
            let mut sent_bytes = 0u64;
            let mut sent_ops = 0u64;
            for step in &plan.steps {
                for broadcast in &step.sends {
                    sent_bytes = sent_bytes.saturating_add(broadcast.bytes);
                    sent_ops = sent_ops.saturating_add(1);
                }
            }
            let completion = plan.completion;
            let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
            let request = node.send_barrier(Message::BeginCollectivePlan(plan))?;
            match node.receive_for(request, "BeginCollectivePlan accept")? {
                Message::Accepted { request: r } if r == request => Ok(PendingCollective {
                    node_arc: node_arc.clone(),
                    worker_id,
                    request,
                    completion,
                    sent_bytes,
                    sent_ops,
                }),
                other => {
                    node.closed = true;
                    node.channel.abort();
                    Err(HostError::internal(format!(
                        "worker {} unexpected collective ack: {other:?}",
                        worker_id.0
                    )))
                }
            }
        },
    );

    let mut pending = Vec::with_capacity(accept_results.len());
    let mut first_error: Option<HostError> = None;
    for res in accept_results {
        match res {
            Ok(item) => pending.push(item),
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }
    if let Some(err) = first_error {
        for item in pending {
            let mut node = item.node_arc.lock().unwrap_or_else(PoisonError::into_inner);
            node.closed = true;
            node.channel.abort();
        }
        return Err(err);
    }

    let wait_results = run_bounded_parallel(pending, MAX_CLUSTER_CONTROL_THREADS, |item| {
        let mut node = item.node_arc.lock().unwrap_or_else(PoisonError::into_inner);
        match node.receive_for(item.request, "BeginCollectivePlan complete")? {
            Message::Completed { completion: c } if c == item.completion => {
                node.cross_node_sent_bytes =
                    node.cross_node_sent_bytes.saturating_add(item.sent_bytes);
                node.cross_node_broadcast_count = node
                    .cross_node_broadcast_count
                    .saturating_add(item.sent_ops);
                if item.sent_ops > 0 {
                    node.inspect_dirty = true;
                }
                Ok(())
            }
            other => {
                node.closed = true;
                node.channel.abort();
                Err(HostError::internal(format!(
                    "worker {} unexpected collective completion: {other:?}",
                    item.worker_id.0
                )))
            }
        }
    });
    for res in wait_results {
        res?;
    }
    Ok(())
}

/// Send a sequence of `BeginBroadcastPeer` operations for one source worker over a pooled
/// auxiliary channel, awaiting `Accepted` and `Completed` for each.
fn execute_source_broadcasts(
    node_arc: &Arc<Mutex<NodeClient>>,
    broadcasts: Vec<wire::BroadcastPeerRange>,
) -> HostResult<()> {
    let (checkout, job, session, worker_id) = {
        let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
        (
            node.try_checkout_data_channel()?,
            node.config.job,
            node.config.session,
            node.config.worker,
        )
    };
    let mut aux = match checkout {
        Ok(aux) => aux,
        Err((config, coordinator, extra_features)) => {
            let (channel, _) = connect_admitted_channel(&config, &coordinator, extra_features)?;
            AuxChannel {
                channel,
                next_request: 1,
            }
        }
    };
    let mut sent_bytes = 0u64;
    let mut sent_ops = 0u64;
    let outcome: HostResult<()> = (|| {
        for broadcast in broadcasts {
            let bytes = broadcast.bytes;
            let completion = broadcast.completion;
            aux.next_request = aux
                .next_request
                .checked_add(1)
                .ok_or_else(|| HostError::internal("auxiliary request id overflow"))?;
            let request = RequestId(aux.next_request);
            aux.channel
                .send(&Envelope {
                    job,
                    session,
                    request,
                    message: Message::BeginBroadcastPeer(broadcast),
                })
                .map_err(|err| {
                    HostError::internal(format!(
                        "worker {} send BeginBroadcastPeer: {err:?}",
                        worker_id.0
                    ))
                })?;
            let acc = aux.channel.receive().map_err(|err| {
                HostError::internal(format!(
                    "worker {} receive BeginBroadcastPeer ack: {err:?}",
                    worker_id.0
                ))
            })?;
            match acc.message {
                Message::Accepted { request: r } if r == request => {}
                Message::Fault { code, .. } => {
                    return Err(fault_to_host_error(
                        worker_id,
                        code,
                        "BeginBroadcastPeer accept",
                    ));
                }
                other => {
                    return Err(HostError::internal(format!(
                        "worker {} unexpected broadcast ack: {other:?}",
                        worker_id.0
                    )));
                }
            }
            let done = aux.channel.receive().map_err(|err| {
                HostError::internal(format!(
                    "worker {} receive BeginBroadcastPeer completion: {err:?}",
                    worker_id.0
                ))
            })?;
            match done.message {
                Message::Completed { completion: c } if c == completion => {}
                Message::Fault { code, .. } => {
                    return Err(fault_to_host_error(
                        worker_id,
                        code,
                        "BeginBroadcastPeer complete",
                    ));
                }
                other => {
                    return Err(HostError::internal(format!(
                        "worker {} unexpected broadcast completion: {other:?}",
                        worker_id.0
                    )));
                }
            }
            sent_bytes = sent_bytes.saturating_add(bytes);
            sent_ops = sent_ops.saturating_add(1);
        }
        Ok(())
    })();
    if outcome.is_ok() {
        let mut node = node_arc.lock().unwrap_or_else(PoisonError::into_inner);
        node.cross_node_sent_bytes = node.cross_node_sent_bytes.saturating_add(sent_bytes);
        node.cross_node_broadcast_count = node.cross_node_broadcast_count.saturating_add(sent_ops);
        if sent_ops > 0 {
            node.inspect_dirty = true;
        }
        node.return_data_channel(aux);
    } else {
        aux.channel.abort();
    }
    outcome
}

/// Convert `WorkerDeviceKind` into the `radix-device-core` `DeviceClass`.
#[must_use]
pub const fn device_class_for_kind(kind: WorkerDeviceKind) -> DeviceClass {
    match kind {
        WorkerDeviceKind::Cpu => DeviceClass::Cpu,
        WorkerDeviceKind::Cuda | WorkerDeviceKind::FakeCuda => {
            DeviceClass::Backend(DeviceBackend::Cuda)
        }
        WorkerDeviceKind::Metal => DeviceClass::Backend(DeviceBackend::Metal),
    }
}

/// Build `DeviceCapabilities` from a worker's admitted `PartitionDescriptor`.
#[must_use]
pub fn capabilities_from_descriptor(descriptor: &wire::PartitionDescriptor) -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability {
            major: descriptor.compute_major,
            minor: descriptor.compute_minor,
        },
        sm_count: descriptor.sm_count,
        dtype_surface: DtypeSurface {
            f32: true,
            f64: descriptor.supports_fp64,
            f16: descriptor.supports_fp16,
            bf16: descriptor.supports_bf16,
            i8: true,
            i32: true,
        },
        max_threads_per_workgroup: descriptor.max_threads_per_workgroup.max(1),
        workgroup_shared_memory_min_bytes: descriptor.shared_memory_min_bytes,
        workgroup_shared_memory_max_bytes: descriptor
            .shared_memory_max_bytes
            .max(descriptor.shared_memory_min_bytes),
        collective_width: descriptor.collective_width.max(1),
        unified_memory: descriptor.unified_memory,
    }
}

/// Build a stable `PhysicalDeviceId` representing one remote worker partition.
#[must_use]
pub fn physical_id_for_remote_partition(
    worker: wire::WorkerId,
    partition_id: u32,
    kind: WorkerDeviceKind,
) -> PhysicalDeviceId {
    let label = format!("cluster-w{}-p{partition_id}", worker.0);
    match kind {
        WorkerDeviceKind::Cuda | WorkerDeviceKind::FakeCuda => PhysicalDeviceId::cuda(label, None),
        WorkerDeviceKind::Metal => PhysicalDeviceId::metal(label),
        WorkerDeviceKind::Cpu => PhysicalDeviceId::cpu(label),
    }
}

/// Build a `DeviceDiscoveryEntry` for one admitted remote worker partition.
pub(super) fn discovery_entry_for_descriptor(
    worker: wire::WorkerId,
    kind: WorkerDeviceKind,
    identity: PhysicalDeviceId,
    descriptor: &wire::PartitionDescriptor,
) -> DeviceDiscoveryEntry {
    let kind_label = match kind {
        WorkerDeviceKind::Cuda => "cuda",
        WorkerDeviceKind::FakeCuda => "fake-cuda",
        WorkerDeviceKind::Metal => "metal",
        WorkerDeviceKind::Cpu => "cpu",
    };
    DeviceDiscoveryEntry {
        ordinal: DeviceOrdinal::new(descriptor.id),
        identity,
        device_model: Some(format!(
            "cluster {kind_label} worker {} partition {}",
            worker.0, descriptor.id
        )),
        capabilities: capabilities_from_descriptor(descriptor),
        memory: DeviceMemory {
            tool_report_total_mib: None,
            api_total_bytes: descriptor.memory_bytes,
            available_bytes: Some(descriptor.memory_bytes),
        },
        health: DeviceHealth::Healthy,
        health_generation: DeviceHealthGeneration::initial(),
        probe_provenance: ProbeProvenance {
            probe: "cluster-worker-admission".to_owned(),
            tool_versions: format!("protocol {}", wire::PROTOCOL_VERSION),
        },
    }
}

/// Open a GPU cluster topology (`Cuda`, `Metal`, or `FakeCuda`) into a flat
/// `SpanningRuntime` over `P` `RemotePartition` children plus `TcpClusterFabric`.
///
/// Returns `(OpenedDevice, receipt, nodes)` so tests can also inspect per-node upload
/// and cross-node transfer counters directly while production callers use `(OpenedDevice, receipt)`.
pub fn open_gpu_cluster(
    config: ClusterConfig,
) -> HostResult<(
    OpenedDevice,
    String,
    BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>>,
)> {
    if config.local {
        return Err(HostError::invalid_args(
            "GPU cluster topology requires worker endpoints; in-process local CPU mode is unsupported",
        ));
    }
    let (count, _threads) = config.shape().map_err(HostError::invalid_args)?;
    let worker_count = config.workers.len();
    let device_kind = config
        .workers
        .first()
        .ok_or_else(|| HostError::invalid_args("cluster has no workers"))?
        .device;
    let device_class = device_class_for_kind(device_kind);
    let device_label = match device_kind {
        WorkerDeviceKind::Cuda => "cuda",
        WorkerDeviceKind::FakeCuda => "cuda (fake-cuda)",
        WorkerDeviceKind::Metal => "metal",
        WorkerDeviceKind::Cpu => {
            return Err(HostError::invalid_args(
                "CPU topology passed to GPU cluster opener",
            ));
        }
    };

    // Spawn all local worker subprocesses first so they initialize in parallel, then connect
    // and admit each worker with one shared global completion counter.
    let worker_image_sha256 = executable_digest()
        .map_err(|err| HostError::internal(format!("worker executable digest: {err}")))?
        .0;
    let mut spawned = Vec::with_capacity(worker_count);
    for worker_cfg in &config.workers {
        let process = if config.spawn_local {
            Some(
                WorkerProcess::spawn(worker_cfg)
                    .map_err(|err| HostError::internal(format!("spawn cluster worker: {err}")))?,
            )
        } else {
            None
        };
        spawned.push((worker_cfg, process));
    }
    let global_completion = Arc::new(AtomicU64::new(0));
    let mut colocated_worker = config.colocated_worker;
    let connect_items: Vec<(
        ClusterWorkerConfig,
        Option<WorkerProcess>,
        Option<Arc<ColocatedWorkerGuard>>,
    )> = spawned
        .into_iter()
        .map(|(worker_cfg, process)| {
            let colocated = if worker_cfg.worker.0 == 1 {
                colocated_worker.take()
            } else {
                None
            };
            (worker_cfg.clone(), process, colocated)
        })
        .collect();
    let coordinator_id = &config.coordinator;
    let connected = run_bounded_parallel(
        connect_items,
        MAX_CLUSTER_CONTROL_THREADS,
        |(worker_cfg, process, colocated)| {
            let worker_id = worker_cfg.worker;
            let client = NodeClient::connect(
                worker_cfg,
                coordinator_id,
                process,
                colocated,
                global_completion.clone(),
            )?;
            Ok((worker_id, Arc::new(Mutex::new(client))))
        },
    );
    let mut nodes: BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>> = BTreeMap::new();
    for entry in connected {
        let (worker_id, node_arc) = entry?;
        nodes.insert(worker_id, node_arc);
    }

    // Collect every partition across all workers and sort by dense global partition ID `0..P`.
    struct PartitionInit {
        global_id: u32,
        worker_id: wire::WorkerId,
        incarnation: wire::Incarnation,
        ordinal: u32,
        budget_bytes: u64,
        descriptor: wire::PartitionDescriptor,
        physical_id: PhysicalDeviceId,
    }
    let mut inits = Vec::with_capacity(count as usize);
    let mut total_budget = 0u64;
    for worker_cfg in &config.workers {
        let node = nodes[&worker_cfg.worker]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let descriptors: BTreeMap<u32, wire::PartitionDescriptor> = node
            .partition_descriptors()
            .iter()
            .cloned()
            .map(|d| (d.id, d))
            .collect();
        drop(node);
        for (local_idx, part) in worker_cfg.partitions.iter().enumerate() {
            let descriptor = descriptors.get(&part.id).cloned().ok_or_else(|| {
                HostError::internal(format!(
                    "worker {} admission omitted descriptor for partition {}",
                    worker_cfg.worker.0, part.id
                ))
            })?;
            total_budget = total_budget
                .checked_add(part.budget_bytes)
                .ok_or_else(|| HostError::invalid_args("cluster memory policy overflows"))?;
            let ordinal = part
                .device_ordinal
                .unwrap_or_else(|| u32::try_from(local_idx).unwrap_or(u32::MAX));
            let physical_id =
                physical_id_for_remote_partition(worker_cfg.worker, part.id, device_kind);
            inits.push(PartitionInit {
                global_id: part.id,
                worker_id: worker_cfg.worker,
                incarnation: worker_cfg.incarnation,
                ordinal,
                budget_bytes: part.budget_bytes,
                descriptor,
                physical_id,
            });
        }
    }
    inits.sort_by_key(|init| init.global_id);

    let mut snapshot_devices = BTreeMap::new();
    let mut virtual_devices = Vec::with_capacity(inits.len());
    let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::with_capacity(inits.len());
    let mut partition_owners = Vec::with_capacity(inits.len());

    let configured_workers = u64::try_from(worker_count)
        .map_err(|_| HostError::invalid_args("cluster worker count overflows u64"))?;
    let global_partitions = u64::from(count);

    for (child_idx, init) in inits.into_iter().enumerate() {
        let entry = discovery_entry_for_descriptor(
            init.worker_id,
            device_kind,
            init.physical_id.clone(),
            &init.descriptor,
        );
        let caps = entry.capabilities;
        snapshot_devices.insert(entry.ordinal, entry);

        let binding = WorkerEndpointBinding {
            coordinator: init.physical_id.clone(),
            worker: WorkerIdentity::new(
                CoreWorkerId::new(init.worker_id.0),
                WorkerIncarnation::new(init.incarnation.0),
            ),
            local_partition: init.global_id,
            cpu_workers: None,
        };
        let vdev = VirtualDevice::worker_endpoint(
            VirtualDevicePartitionId::new(u64::from(init.global_id)),
            device_class,
            binding,
            caps,
            MemoryBudget::new(init.budget_bytes),
            SafePhysicalLimit::new(init.budget_bytes),
        )
        .map_err(|_| HostError::invalid_args("GPU worker memory policy refused"))?;
        virtual_devices.push(vdev);

        let mut child = RemotePartition::new(
            nodes[&init.worker_id].clone(),
            init.worker_id,
            init.global_id,
            device_kind,
            init.physical_id,
            init.descriptor,
            init.ordinal,
        );
        if child_idx == 0 {
            child = child.with_cluster_summary(ClusterSummaryContext {
                nodes: nodes.clone(),
                worker_image_sha256,
                configured_workers,
                global_partitions,
            });
        }
        children.push(Box::new(child));
        partition_owners.push((init.worker_id, init.global_id));
    }

    let snapshot = DeviceDiscoverySnapshot::new(0, snapshot_devices, P2pProbeState::Attempted);
    let uniform_mesh = (worker_count > 0 && count > 0)
        .then(|| {
            let w = u32::try_from(worker_count).ok()?;
            if !count.is_multiple_of(w) {
                return None;
            }
            let k = count / w;
            let k_usize = usize::try_from(k).ok()?;
            // Only attach a rectangular `[W, K]` mesh when partitions are grouped contiguously
            // per worker in linear order (true for standard rendezvous and homogeneous configs).
            let contiguous_per_worker = partition_owners.chunks_exact(k_usize).all(|chunk| {
                chunk
                    .first()
                    .is_some_and(|&(first_w, _)| chunk.iter().all(|&(w_id, _)| w_id == first_w))
            });
            contiguous_per_worker.then(|| {
                DeviceMesh::hosts_and_devices(
                    w,
                    k,
                    MeshLinkTier::IntraPodFabric,
                    MeshLinkTier::IntraNodePeer,
                )
                .ok()
            })?
        })
        .flatten();
    let fabric = TcpClusterFabric::new(nodes.clone(), partition_owners);
    let mut spanning = match uniform_mesh {
        Some(mesh) => SpanningRuntime::from_mesh(mesh, children, Some(Box::new(fabric)))?,
        None => SpanningRuntime::from_children(children, Some(Box::new(fabric)))?,
    };
    spanning.open_partitions(&virtual_devices)?;

    let mut parts_iter = virtual_devices.into_iter();
    let device = parts_iter
        .next()
        .ok_or_else(|| HostError::invalid_args("cluster has no partitions"))?;
    let receipt = format!(
        "device: logical {device_label} cluster over {worker_count} worker endpoints ({count} partitions, declared memory budget {total_budget} bytes)"
    );
    Ok((
        OpenedDevice {
            snapshot,
            device,
            spanned: parts_iter.collect(),
            runtime: Box::new(spanning),
        },
        receipt,
        nodes,
    ))
}

#[cfg(test)]
#[path = "remote_test.rs"]
mod tests;
