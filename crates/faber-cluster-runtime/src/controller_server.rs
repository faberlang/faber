//! mTLS channel server, peer-collective execution, and stats aggregation for `faber controller`.

use super::config::{ClusterWorkerConfig, MemberConfig};
use super::subcluster::{from_wire_launch_span, from_wire_slab_spec};
use super::worker::{PeerChannelPool, WorkerError, response};
use radix_device_cluster as wire;
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::mesh::DeviceMesh;
use radix_device_core::registry::OpenedDevice;
use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchSpan, ModuleId, ModuleSource};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc, Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};
use wire::artifact::ArtifactAssembler;
use wire::transport::TransportError;
use wire::{
    ArtifactId, Channel, ChannelRole, CompletionId, Digest, FEATURE_SUBCLUSTER, FaultCode,
    MAX_CHUNK_BYTES, Message, PartitionDescriptor, RemoteHandle, RequestId, WorkerId,
};

/// Mutable state owned by one running `faber controller` daemon.
type BufferKey = (u64, u64);

fn buffer_key(handle: RemoteHandle) -> BufferKey {
    (handle.id, handle.generation)
}

pub(super) struct ControllerMeta {
    artifacts: BTreeMap<ArtifactId, ArtifactAssembler>,
    modules: BTreeMap<ArtifactId, (ModuleId, Vec<String>)>,
    buffers: BTreeMap<BufferKey, DeviceHandle>,
    completed: BTreeSet<CompletionId>,
    retired_through: CompletionId,
    closed: bool,
    artifact_bytes: u64,
    read_bytes: u64,
    write_bytes: u64,
    peer_sent_bytes: u64,
    peer_received_bytes: u64,
    allocation_calls: u64,
    completed_launches: u64,
}

impl ControllerMeta {
    pub(super) fn new() -> Self {
        Self {
            artifacts: BTreeMap::new(),
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            completed: BTreeSet::new(),
            retired_through: CompletionId(0),
            closed: false,
            artifact_bytes: 0,
            read_bytes: 0,
            write_bytes: 0,
            peer_sent_bytes: 0,
            peer_received_bytes: 0,
            allocation_calls: 0,
            completed_launches: 0,
        }
    }

    fn is_completed(&self, completion: CompletionId) -> bool {
        completion.0 == 0
            || completion.0 <= self.retired_through.0
            || self.completed.contains(&completion)
    }

    fn mark_completed(&mut self, completion: CompletionId) {
        if completion.0 > self.retired_through.0 {
            self.completed.insert(completion);
        }
    }
}

pub(super) struct ControllerState {
    pub(super) inner: Mutex<OpenedDevice>,
    pub(super) meta: Mutex<ControllerMeta>,
    pub(super) completion_notify: Condvar,
    pub(super) peer_pool: Arc<PeerChannelPool>,
    pub(super) config: ClusterWorkerConfig,
    pub(super) representative_descriptor: PartitionDescriptor,
    pub(super) mesh: DeviceMesh,
    pub(super) build: Digest,
}

impl ControllerState {
    fn wait_for_completions(&self, waits: &[CompletionId]) -> Result<(), WorkerError> {
        if waits.iter().all(|c| c.0 == 0) {
            return Ok(());
        }
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let deadline = Instant::now() + timeout;
        let mut guard = self.meta.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if guard.closed {
                return Err("controller session closed while waiting for dependency".into());
            }
            if waits.iter().all(|c| guard.is_completed(*c)) {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("controller timed out waiting for peer collective completion".into());
            }
            let (next_guard, _) = self
                .completion_notify
                .wait_timeout(guard, remaining.min(Duration::from_millis(50)))
                .unwrap_or_else(PoisonError::into_inner);
            guard = next_guard;
        }
    }

    fn lookup_buffer(&self, handle: RemoteHandle) -> Result<DeviceHandle, FaultCode> {
        if handle.worker != self.config.worker || handle.incarnation != self.config.incarnation {
            return Err(FaultCode::StaleHandle);
        }
        self.meta
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .buffers
            .get(&buffer_key(handle))
            .cloned()
            .ok_or(FaultCode::StaleHandle)
    }

    fn read_buffer_bytes(
        &self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>, FaultCode> {
        let dev = self.lookup_buffer(handle)?;
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner
            .runtime
            .read(dev, offset, bytes)
            .map_err(|_| FaultCode::Execution)
    }

    fn write_buffer_bytes(
        &self,
        handle: RemoteHandle,
        offset: u64,
        data: &[u8],
        synchronous: bool,
    ) -> Result<(), FaultCode> {
        let dev = self.lookup_buffer(handle)?;
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let result = if synchronous {
            inner.runtime.write(dev, offset, data)
        } else {
            inner.runtime.write_async(dev, offset, data)
        };
        result.map_err(|_| FaultCode::Execution)
    }

    fn controller_admission(&self, role: ChannelRole) -> Result<wire::Admission, String> {
        let mut id = self.config.identity();
        id.role = role;
        let mut desc = self.representative_descriptor.clone();
        if let Some(slot) = self.config.partitions.first() {
            desc.id = slot.id;
        }
        let mut admission = self
            .config
            .admission_with_descriptors(id, self.build, vec![desc])?;
        if role == ChannelRole::Worker {
            admission.features |= FEATURE_SUBCLUSTER;
        }
        Ok(admission)
    }
}

fn resolve_peer_member(
    config: &ClusterWorkerConfig,
    dest_worker: WorkerId,
) -> Result<&MemberConfig, WorkerError> {
    if dest_worker == config.worker {
        return Err("controller peer broadcast targeted self".into());
    }
    config
        .members
        .iter()
        .find(|m| m.worker == dest_worker)
        .ok_or_else(|| format!("unknown peer controller {}", dest_worker.0).into())
}

fn send_controller_broadcast(
    state: &Arc<ControllerState>,
    broadcast: &wire::BroadcastPeerRange,
) -> Result<(), WorkerError> {
    let dest_worker = broadcast
        .destinations
        .first()
        .ok_or("broadcast has no destinations")?
        .handle
        .worker;
    let member = resolve_peer_member(&state.config, dest_worker)?;
    state.wait_for_completions(&[broadcast.produced])?;
    let snapshot = state
        .read_buffer_bytes(
            broadcast.source,
            broadcast.source_byte_offset,
            broadcast.bytes,
        )
        .map_err(|code| format!("controller peer snapshot failed ({code:?})"))?;
    let peer_pool = state.peer_pool.clone();
    peer_pool.with_channel(&state.config, member, state.build, |pooled| {
        let request = pooled.next_request_id()?;
        let mut consumed = 0u64;
        while consumed < broadcast.bytes {
            let chunk_end = (consumed + MAX_CHUNK_BYTES as u64).min(broadcast.bytes);
            let start = usize::try_from(consumed).map_err(|_| "chunk start overflow")?;
            let end = usize::try_from(chunk_end).map_err(|_| "chunk end overflow")?;
            let last = chunk_end == broadcast.bytes;
            pooled
                .channel
                .send(&response(
                    &state.config,
                    request,
                    Message::PeerBroadcastChunk {
                        transfer: broadcast.completion,
                        destinations: broadcast.destinations.clone(),
                        chunk_offset: consumed,
                        version: broadcast.version,
                        data: snapshot[start..end].to_vec(),
                        last,
                    },
                ))
                .map_err(|err| format!("controller peer send: {err:?}"))?;
            consumed = chunk_end;
        }
        match pooled
            .channel
            .receive()
            .map_err(|err| format!("controller peer receive ack: {err:?}"))?
            .message
        {
            Message::Completed { completion } if completion == broadcast.completion => Ok(()),
            Message::Fault { code, .. } => Err(format!("peer controller fault {code:?}").into()),
            other => Err(format!("unexpected peer controller ack: {other:?}").into()),
        }
    })?;
    let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
    meta.peer_sent_bytes = meta.peer_sent_bytes.saturating_add(broadcast.bytes);
    meta.mark_completed(broadcast.completion);
    state.completion_notify.notify_all();
    Ok(())
}

fn execute_controller_collective_plan(
    state: &Arc<ControllerState>,
    plan: &wire::CollectivePlan,
) -> Result<(), WorkerError> {
    for step in &plan.steps {
        state.wait_for_completions(&step.wait_completions)?;
        if step.sends.len() <= 1 {
            for broadcast in &step.sends {
                send_controller_broadcast(state, broadcast)?;
            }
        } else {
            let outcomes: Vec<Result<(), WorkerError>> = std::thread::scope(|scope| {
                let handles: Vec<_> = step
                    .sends
                    .iter()
                    .map(|broadcast| {
                        let st = state.clone();
                        scope.spawn(move || send_controller_broadcast(&st, broadcast))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("controller collective thread panicked".into()))
                    })
                    .collect()
            });
            for outcome in outcomes {
                outcome?;
            }
        }
    }
    state.wait_for_completions(&plan.final_waits)?;
    let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
    meta.mark_completed(plan.completion);
    state.completion_notify.notify_all();
    Ok(())
}

fn build_controller_stats(state: &Arc<ControllerState>) -> wire::WorkerStats {
    let runtime_stats = {
        let inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.runtime.stats()
    };
    let meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
    let slot_id = state.config.partitions.first().map_or(0, |p| p.id);
    let span_ref = runtime_stats.span.as_ref();
    let expected_leaves = state.mesh.total_partitions();
    let sub_global_partitions = span_ref
        .map(|s| s.partitions)
        .filter(|&n| n > 0)
        .unwrap_or(expected_leaves as u64);
    let cap_ref = span_ref.and_then(|s| s.capacity.as_ref());
    let sub_max_partition_peak_bytes = cap_ref
        .and_then(|c| c.peak_per_partition.iter().copied().max())
        .unwrap_or(runtime_stats.peak_allocated_bytes);
    let sub_leaf_peak_bytes = cap_ref
        .map(|c| c.peak_per_partition.as_slice())
        .filter(|peaks| {
            sub_global_partitions == expected_leaves as u64
                && peaks.len() == expected_leaves
                && peaks.len() <= wire::MAX_COLLECTION_ITEMS
        })
        .map(<[u64]>::to_vec)
        .unwrap_or_default();
    let sub_configured_workers = runtime_stats
        .cluster
        .as_ref()
        .map_or(1, |c| c.configured_workers);
    let entry_gpu = runtime_stats
        .entry_gpu
        .iter()
        .map(|eg| wire::EntryGpuTiming {
            partition: slot_id,
            entry: eg.entry.clone(),
            launches: eg.launches,
            timed_launches: eg.timed_launches,
            gpu_busy_ns: eg.gpu_ns,
        })
        .collect();
    wire::WorkerStats {
        worker: state.config.worker,
        incarnation: state.config.incarnation,
        process_id: std::process::id(),
        configured_threads: 0,
        runtime_threads: 0,
        resource_bytes: runtime_stats.allocated_bytes,
        peak_resource_bytes: runtime_stats.peak_allocated_bytes,
        allocation_calls: meta.allocation_calls.max(runtime_stats.buffer_alloc_count),
        completed_launches: meta.completed_launches.max(runtime_stats.gpu_launch_count),
        unlogged_launches: 0,
        completed_reductions: 0,
        command_submit_count: runtime_stats.command_submit_count,
        blocking_wait_count: runtime_stats.blocking_wait_count,
        blocking_wait_ns: runtime_stats.blocking_wait_ns,
        launches: Vec::new(),
        partitions: vec![wire::PartitionStats {
            partition: slot_id,
            configured_threads: 0,
            runtime_threads: 0,
            worker_priorities: Vec::new(),
            allocated_bytes: runtime_stats.allocated_bytes,
            peak_allocated_bytes: runtime_stats.peak_allocated_bytes,
            allocation_calls: runtime_stats.buffer_alloc_count,
            release_calls: runtime_stats.buffer_release_count,
            completed_launches: runtime_stats.gpu_launch_count,
            gpu_busy_ns: runtime_stats.gpu_busy_ns,
            gpu_launch_count: runtime_stats.gpu_launch_count,
            timed_launch_count: runtime_stats.timed_launch_count,
            untimed_launch_count: runtime_stats.untimed_launch_count,
        }],
        entries: Vec::new(),
        entry_gpu,
        artifact_bytes: meta.artifact_bytes,
        read_bytes: meta.read_bytes,
        write_bytes: meta.write_bytes,
        peer_sent_bytes: meta.peer_sent_bytes,
        peer_received_bytes: meta.peer_received_bytes,
        peer_connections: state.peer_pool.connect_count(),
        local_transfer_bytes: span_ref.map_or(0, |s| s.peer_bytes),
        reduction_bytes: 0,
        sub_span_moved_bytes: span_ref.map_or(0, |s| s.moved_bytes),
        sub_span_transfers: span_ref.map_or(0, |s| s.transfers),
        sub_span_peer_bytes: span_ref.map_or(0, |s| s.peer_bytes),
        sub_span_cluster_peer_bytes: span_ref.map_or(0, |s| s.cluster_peer_bytes),
        sub_span_host_staged_bytes: span_ref.map_or(0, |s| s.host_staged_bytes),
        sub_configured_workers,
        sub_global_partitions,
        sub_max_partition_peak_bytes,
        sub_leaf_peak_bytes,
    }
}

fn authorize_controller_channel(
    channel: &mut Channel,
    state: &Arc<ControllerState>,
) -> Result<wire::Identity, String> {
    let cert = channel.peer_certificate();
    let member = state
        .config
        .members
        .iter()
        .find(|m| m.certificate_sha256 == cert)
        .ok_or_else(|| "unrecognized peer certificate".to_owned())?;
    let mut identity = state
        .config
        .member_identity(member.worker, member.incarnation);
    if member.worker.0 != 0 {
        identity.role = ChannelRole::Peer;
    }
    let mut capabilities = state.config.admission(identity, state.build)?;
    if identity.role == ChannelRole::Coordinator {
        capabilities.features |= FEATURE_SUBCLUSTER;
    }
    channel
        .authorize(wire::transport::PeerAuthorization {
            job: state.config.job,
            session: state.config.session,
            identity,
            certificate: member.certificate_sha256,
            capabilities,
        })
        .map_err(|err| format!("controller channel authorization: {err:?}"))?;
    Ok(identity)
}

fn send_fault(
    channel: &mut Channel,
    config: &ClusterWorkerConfig,
    request: RequestId,
    code: FaultCode,
) -> Result<(), String> {
    channel
        .send(&response(
            config,
            request,
            Message::Fault {
                code,
                logical_call: None,
                lane: None,
            },
        ))
        .map_err(|err| format!("controller send fault: {err:?}"))
}

pub(super) fn serve_controller_channel(
    mut channel: Channel,
    state: Arc<ControllerState>,
    stop: Arc<AtomicBool>,
    primary_claimed: Arc<AtomicBool>,
) -> Result<(), String> {
    let peer = authorize_controller_channel(&mut channel, &state)?;
    let first = channel
        .receive()
        .map_err(|err| format!("controller admit receive: {err:?}"))?;
    let Message::Admit(req_admit) = first.message else {
        return Err("controller expected Admit message".to_owned());
    };
    let reply_role = if peer.role == ChannelRole::Peer {
        ChannelRole::Peer
    } else {
        ChannelRole::Worker
    };
    let available = state.controller_admission(reply_role)?;
    if req_admit.validate_against(&available).is_err() {
        drop(send_fault(
            &mut channel,
            &state.config,
            first.request,
            FaultCode::Admission,
        ));
        return Err("controller admission validation failed".to_owned());
    }
    channel
        .send(&response(
            &state.config,
            first.request,
            Message::Admitted(available),
        ))
        .map_err(|err| format!("controller send Admitted: {err:?}"))?;

    let is_primary_coordinator = peer.role == ChannelRole::Coordinator
        && primary_claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();

    let loop_result = (|| -> Result<(), String> {
        // Reassemble multi-chunk peer broadcasts into one contiguous write per slice so
        // hierarchical controllers trigger a single inner binomial-tree fan-out instead of
        // repeating full inner broadcasts per 64 KiB wire chunk.
        const MAX_PEER_REASSEMBLY_BYTES: usize = 64 * 1024 * 1024;
        let mut peer_chunks: BTreeMap<CompletionId, Vec<u8>> = BTreeMap::new();
        while !stop.load(Ordering::Acquire) {
            let envelope = match channel
                .receive_idle(Duration::from_millis(50), || stop.load(Ordering::Acquire))
            {
                Ok(Some(env)) => env,
                Ok(None) => return Ok(()),
                Err(TransportError::Deadline) if stop.load(Ordering::Acquire) => return Ok(()),
                Err(err) => return Err(format!("controller channel receive: {err:?}")),
            };
            let req = envelope.request;
            match envelope.message {
                Message::Prepare(spec) => {
                    let assembler =
                        match ArtifactAssembler::new(spec.clone(), &wire::Limits::default()) {
                            Ok(a) => a,
                            Err(_) => {
                                send_fault(&mut channel, &state.config, req, FaultCode::Artifact)?;
                                continue;
                            }
                        };
                    state
                        .meta
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .artifacts
                        .insert(spec.id, assembler);
                    channel
                        .send(&response(
                            &state.config,
                            req,
                            Message::Accepted { request: req },
                        ))
                        .map_err(|err| format!("controller send Accepted: {err:?}"))?;
                }
                Message::ArtifactChunk {
                    artifact,
                    offset,
                    data,
                } => {
                    let finished = {
                        let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                        let Some(assembler) = meta.artifacts.get_mut(&artifact) else {
                            drop(meta);
                            send_fault(&mut channel, &state.config, req, FaultCode::Artifact)?;
                            continue;
                        };
                        if assembler.push(artifact, offset, &data).is_err() {
                            meta.artifacts.remove(&artifact);
                            drop(meta);
                            send_fault(&mut channel, &state.config, req, FaultCode::Artifact)?;
                            continue;
                        }
                        if offset.saturating_add(data.len() as u64) == assembler.spec().bytes {
                            let Some(completed) = meta.artifacts.remove(&artifact) else {
                                continue;
                            };
                            let entries = completed.spec().entries.clone();
                            match completed.finish() {
                                Ok(bytes) => {
                                    meta.artifact_bytes =
                                        meta.artifact_bytes.saturating_add(bytes.len() as u64);
                                    Some((bytes, entries))
                                }
                                Err(_) => {
                                    drop(meta);
                                    send_fault(
                                        &mut channel,
                                        &state.config,
                                        req,
                                        FaultCode::Artifact,
                                    )?;
                                    continue;
                                }
                            }
                        } else {
                            None
                        }
                    };
                    if let Some((bytes, entries)) = finished {
                        let source = ModuleSource::new(bytes, entries.clone());
                        let compiled = {
                            let mut inner =
                                state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                            inner.runtime.compile(&source)
                        };
                        match compiled {
                            Ok(module_id) => {
                                state
                                    .meta
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .modules
                                    .insert(artifact, (module_id, entries));
                                channel
                                    .send(&response(
                                        &state.config,
                                        req,
                                        Message::Prepared { artifact },
                                    ))
                                    .map_err(|err| format!("controller send Prepared: {err:?}"))?;
                            }
                            Err(_) => {
                                send_fault(&mut channel, &state.config, req, FaultCode::Artifact)?;
                            }
                        }
                    }
                }
                Message::Allocate { handle, bytes, .. } => {
                    let allocated = {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.runtime.alloc(bytes)
                    };
                    match allocated {
                        Ok(dev) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.buffers.insert(buffer_key(handle), dev);
                            meta.allocation_calls = meta.allocation_calls.saturating_add(1);
                            drop(meta);
                            channel
                                .send(&response(&state.config, req, Message::Allocated { handle }))
                                .map_err(|err| format!("controller send Allocated: {err:?}"))?;
                        }
                        Err(err) => {
                            let code =
                                if err.code == radix_device_core::error::E_DEVICE_OUT_OF_MEMORY {
                                    FaultCode::Budget
                                } else {
                                    FaultCode::Execution
                                };
                            send_fault(&mut channel, &state.config, req, code)?;
                        }
                    }
                }
                Message::AllocZeroed { handle, bytes, .. } => {
                    let allocated = {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.runtime.alloc_zeroed(bytes)
                    };
                    match allocated {
                        Ok(dev) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.buffers.insert(buffer_key(handle), dev);
                            meta.allocation_calls = meta.allocation_calls.saturating_add(1);
                            drop(meta);
                            channel
                                .send(&response(&state.config, req, Message::Allocated { handle }))
                                .map_err(|err| format!("controller send Allocated: {err:?}"))?;
                        }
                        Err(err) => {
                            let code =
                                if err.code == radix_device_core::error::E_DEVICE_OUT_OF_MEMORY {
                                    FaultCode::Budget
                                } else {
                                    FaultCode::Execution
                                };
                            send_fault(&mut channel, &state.config, req, code)?;
                        }
                    }
                }
                Message::AllocSlabWindow {
                    handle,
                    global_len_bytes,
                    spec,
                    owned_lo,
                    owned_hi,
                    extent_lo,
                    extent_hi,
                    zeroed,
                } => {
                    let core_spec = from_wire_slab_spec(spec);
                    let allocated = {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.runtime.alloc_slab_window(
                            global_len_bytes,
                            &core_spec,
                            (owned_lo, owned_hi),
                            (extent_lo, extent_hi),
                            zeroed,
                        )
                    };
                    match allocated {
                        Ok(dev) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.buffers.insert(buffer_key(handle), dev);
                            meta.allocation_calls = meta.allocation_calls.saturating_add(1);
                            drop(meta);
                            channel
                                .send(&response(&state.config, req, Message::Allocated { handle }))
                                .map_err(|err| format!("controller send Allocated: {err:?}"))?;
                        }
                        Err(err) => {
                            let code =
                                if err.code == radix_device_core::error::E_DEVICE_OUT_OF_MEMORY {
                                    FaultCode::Budget
                                } else {
                                    FaultCode::Execution
                                };
                            send_fault(&mut channel, &state.config, req, code)?;
                        }
                    }
                }
                Message::ClearRange {
                    handle,
                    offset,
                    bytes,
                    ..
                } => {
                    let cleared = state.lookup_buffer(handle).and_then(|dev| {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner
                            .runtime
                            .clear_range(dev, offset, bytes)
                            .map_err(|_| FaultCode::Execution)
                    });
                    if let Err(code) = cleared {
                        send_fault(&mut channel, &state.config, req, code)?;
                    }
                }
                Message::Write {
                    handle,
                    offset,
                    data,
                    ack,
                    ..
                } => {
                    let data_len = data.len() as u64;
                    match state.write_buffer_bytes(handle, offset, &data, ack) {
                        Ok(()) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.write_bytes = meta.write_bytes.saturating_add(data_len);
                            drop(meta);
                            if ack {
                                channel
                                    .send(&response(
                                        &state.config,
                                        req,
                                        Message::Completed {
                                            completion: CompletionId(0),
                                        },
                                    ))
                                    .map_err(|err| format!("controller write ack: {err:?}"))?;
                            }
                        }
                        Err(code) => {
                            send_fault(&mut channel, &state.config, req, code)?;
                        }
                    }
                }
                Message::Read {
                    handle,
                    offset,
                    bytes,
                    version,
                    ..
                } => match state.read_buffer_bytes(handle, offset, bytes) {
                    Ok(data) => {
                        {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.read_bytes = meta.read_bytes.saturating_add(bytes);
                        }
                        let mut sent = 0usize;
                        let total = data.len();
                        while sent < total {
                            let end = (sent + MAX_CHUNK_BYTES).min(total);
                            let last = end == total;
                            channel
                                .send(&response(
                                    &state.config,
                                    req,
                                    Message::ReadChunk {
                                        handle,
                                        offset: offset + sent as u64,
                                        version,
                                        data: data[sent..end].to_vec(),
                                        last,
                                    },
                                ))
                                .map_err(|err| format!("controller send ReadChunk: {err:?}"))?;
                            sent = end;
                        }
                    }
                    Err(code) => {
                        send_fault(&mut channel, &state.config, req, code)?;
                    }
                },
                Message::SubmitSubSpan(launch) => {
                    let resolved =
                        (|| -> Result<(ModuleId, Vec<Arg<'_>>, LaunchSpan), FaultCode> {
                            let meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            let (module_id, _) = meta
                                .modules
                                .get(&launch.artifact)
                                .ok_or(FaultCode::Artifact)?;
                            let module_id = *module_id;
                            let mut core_args = Vec::with_capacity(launch.args.len());
                            for arg in &launch.args {
                                match arg {
                                    wire::GpuArg::Buffer {
                                        handle,
                                        offset_bytes,
                                        span_bytes,
                                        ..
                                    } => {
                                        let dev = meta
                                            .buffers
                                            .get(&buffer_key(*handle))
                                            .ok_or(FaultCode::StaleHandle)?;
                                        core_args.push(Arg::Buffer {
                                            id: dev.id,
                                            offset_bytes: *offset_bytes,
                                            span_bytes: *span_bytes,
                                        });
                                    }
                                    wire::GpuArg::Bytes(bytes) => {
                                        core_args.push(Arg::Bytes(bytes.as_slice()));
                                    }
                                }
                            }
                            Ok((module_id, core_args, from_wire_launch_span(&launch.span)))
                        })();
                    let outcome = match resolved {
                        Ok((module_id, core_args, span)) => {
                            let geom = LaunchGeometry::new(launch.grid, launch.block);
                            let mut inner =
                                state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                            let dispatched = match &span {
                                LaunchSpan::Split { .. } | LaunchSpan::SplitWorkgroups { .. }
                                    if launch.unit_start < launch.unit_end =>
                                {
                                    inner.runtime.launch_sub_span(
                                        module_id,
                                        &launch.entry,
                                        &core_args,
                                        geom,
                                        &span,
                                        (launch.unit_start, launch.unit_end),
                                    )
                                }
                                _ => inner.runtime.launch_spanned(
                                    module_id,
                                    &launch.entry,
                                    &core_args,
                                    geom,
                                    &span,
                                ),
                            };
                            dispatched.map_err(|_| FaultCode::Execution)
                        }
                        Err(code) => Err(code),
                    };
                    match outcome {
                        Ok(_) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.completed_launches = meta.completed_launches.saturating_add(1);
                            meta.mark_completed(launch.completion);
                            state.completion_notify.notify_all();
                        }
                        Err(code) => {
                            send_fault(&mut channel, &state.config, req, code)?;
                        }
                    }
                }
                Message::Sync { completion, .. } => {
                    let synced = {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.runtime.sync()
                    };
                    match synced {
                        Ok(()) => {
                            let mut meta =
                                state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                            meta.mark_completed(completion);
                            state.completion_notify.notify_all();
                            drop(meta);
                            channel
                                .send(&response(
                                    &state.config,
                                    req,
                                    Message::Completed { completion },
                                ))
                                .map_err(|err| {
                                    format!("controller send Sync Completed: {err:?}")
                                })?;
                        }
                        Err(_) => {
                            send_fault(&mut channel, &state.config, req, FaultCode::Execution)?;
                        }
                    }
                }
                Message::SetGpuTiming { enabled } => {
                    let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                    inner.runtime.set_gpu_timing(enabled);
                }
                Message::BeginBroadcastPeer(broadcast) => {
                    channel
                        .send(&response(
                            &state.config,
                            req,
                            Message::Accepted { request: req },
                        ))
                        .map_err(|err| format!("controller send broadcast Accepted: {err:?}"))?;
                    match send_controller_broadcast(&state, &broadcast) {
                        Ok(()) => {
                            channel
                                .send(&response(
                                    &state.config,
                                    req,
                                    Message::Completed {
                                        completion: broadcast.completion,
                                    },
                                ))
                                .map_err(|err| {
                                    format!("controller send broadcast Completed: {err:?}")
                                })?;
                        }
                        Err(_) => {
                            send_fault(&mut channel, &state.config, req, FaultCode::Execution)?;
                        }
                    }
                }
                Message::BeginCollectivePlan(plan) => {
                    channel
                        .send(&response(
                            &state.config,
                            req,
                            Message::Accepted { request: req },
                        ))
                        .map_err(|err| format!("controller send collective Accepted: {err:?}"))?;
                    match execute_controller_collective_plan(&state, &plan) {
                        Ok(()) => {
                            channel
                                .send(&response(
                                    &state.config,
                                    req,
                                    Message::Completed {
                                        completion: plan.completion,
                                    },
                                ))
                                .map_err(|err| {
                                    format!("controller send collective Completed: {err:?}")
                                })?;
                        }
                        Err(_) => {
                            send_fault(&mut channel, &state.config, req, FaultCode::Execution)?;
                        }
                    }
                }
                Message::PeerBroadcastChunk {
                    transfer,
                    destinations,
                    chunk_offset,
                    data,
                    last,
                    ..
                } => {
                    let data_len = data.len() as u64;
                    let mut write_err = None;
                    if chunk_offset == 0 && last && !peer_chunks.contains_key(&transfer) {
                        for target in &destinations {
                            if let Err(code) = state.write_buffer_bytes(
                                target.handle,
                                target.byte_offset,
                                &data,
                                false,
                            ) {
                                write_err = Some(code);
                                break;
                            }
                        }
                    } else {
                        let buf = peer_chunks.entry(transfer).or_default();
                        if chunk_offset != buf.len() as u64
                            || buf.len().saturating_add(data.len()) > MAX_PEER_REASSEMBLY_BYTES
                        {
                            peer_chunks.remove(&transfer);
                            write_err = Some(FaultCode::Execution);
                        } else {
                            buf.extend_from_slice(&data);
                            if last && let Some(assembled) = peer_chunks.remove(&transfer) {
                                for target in &destinations {
                                    if let Err(code) = state.write_buffer_bytes(
                                        target.handle,
                                        target.byte_offset,
                                        &assembled,
                                        false,
                                    ) {
                                        write_err = Some(code);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(code) = write_err {
                        send_fault(&mut channel, &state.config, req, code)?;
                    } else {
                        let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                        meta.peer_received_bytes =
                            meta.peer_received_bytes.saturating_add(data_len);
                        if last {
                            meta.mark_completed(transfer);
                            state.completion_notify.notify_all();
                        }
                        drop(meta);
                        if last {
                            channel
                                .send(&response(
                                    &state.config,
                                    req,
                                    Message::Completed {
                                        completion: transfer,
                                    },
                                ))
                                .map_err(|err| {
                                    format!("controller send peer chunk Completed: {err:?}")
                                })?;
                        }
                    }
                }
                Message::Inspect => {
                    let stats = build_controller_stats(&state);
                    channel
                        .send(&response(&state.config, req, Message::Stats(stats)))
                        .map_err(|err| format!("controller send Stats: {err:?}"))?;
                }
                Message::Release { handle } => {
                    let removed = state
                        .meta
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .buffers
                        .remove(&buffer_key(handle));
                    let Some(dev) = removed else {
                        send_fault(&mut channel, &state.config, req, FaultCode::StaleHandle)?;
                        continue;
                    };
                    let released = {
                        let mut inner = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                        inner.runtime.release(dev)
                    };
                    match released {
                        Ok(()) => {
                            channel
                                .send(&response(&state.config, req, Message::Released { handle }))
                                .map_err(|err| format!("controller send Released: {err:?}"))?;
                        }
                        Err(_) => {
                            send_fault(&mut channel, &state.config, req, FaultCode::Execution)?;
                        }
                    }
                }
                Message::RetireCompleted { through } => {
                    let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                    if through.0 > meta.retired_through.0 {
                        meta.retired_through = through;
                        meta.completed.retain(|c| c.0 > through.0);
                    }
                    drop(meta);
                    channel
                        .send(&response(&state.config, req, Message::Retired { through }))
                        .map_err(|err| format!("controller send Retired: {err:?}"))?;
                }
                Message::Cancel => {
                    let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                    meta.closed = true;
                    state.completion_notify.notify_all();
                    drop(meta);
                    if is_primary_coordinator {
                        stop.store(true, Ordering::Release);
                    }
                    channel
                        .send(&response(&state.config, req, Message::Cancelled))
                        .map_err(|err| format!("controller send Cancelled: {err:?}"))?;
                    return Ok(());
                }
                Message::Close => {
                    if is_primary_coordinator {
                        let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
                        meta.closed = true;
                        state.completion_notify.notify_all();
                        drop(meta);
                        stop.store(true, Ordering::Release);
                    }
                    channel
                        .send(&response(&state.config, req, Message::Closed))
                        .map_err(|err| format!("controller send Closed: {err:?}"))?;
                    return Ok(());
                }
                _ => {
                    send_fault(&mut channel, &state.config, req, FaultCode::Malformed)?;
                }
            }
        }
        Ok(())
    })();

    if is_primary_coordinator {
        let mut meta = state.meta.lock().unwrap_or_else(PoisonError::into_inner);
        meta.closed = true;
        state.completion_notify.notify_all();
        drop(meta);
        stop.store(true, Ordering::Release);
    }
    loop_result
}
