//! Native worker: private CPU stores and prepared device entries behind mTLS.

use super::config::{ClusterWorkerConfig, executable_digest};
use crate::package::device::cpu_engine::{CpuImage, CpuLaneEngine};
use radix_device_cluster as wire;
use radix_device_core::backend::DeviceClass;
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{
    Arg, BufferWindow, DeviceRuntime, LaunchGeometry, LaunchWindow, ModuleId, ModuleSource,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
use wire::artifact::ArtifactAssembler;
use wire::resources::ResourceTable;
use wire::transport::PeerAuthorization;
use wire::{
    ArtifactId, Channel, ChannelRole, CompletionId, Digest, Envelope, FaultCode, Identity, Message,
    RemoteHandle, RequestId, Version,
};

#[derive(Debug)]
struct WorkerError {
    message: String,
    protocol: Option<wire::ProtocolError>,
}

impl WorkerError {
    fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            protocol: None,
        }
    }

    fn fault_code(&self, fallback: FaultCode) -> FaultCode {
        self.protocol.map_or(fallback, protocol_fault_code)
    }

    fn with_protocol(message: impl Into<String>, protocol: wire::ProtocolError) -> Self {
        Self {
            message: message.into(),
            protocol: Some(protocol),
        }
    }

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
        }
    }
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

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

struct VersionSpan {
    start: u64,
    end: u64,
    version: Version,
}
struct Allocation {
    partition: u32,
    native: DeviceHandle,
    versions: Vec<VersionSpan>,
}
struct Prepared {
    _image: Arc<CpuImage>,
    entries: Vec<String>,
    modules: BTreeMap<u32, ModuleId>,
}
struct Upload {
    assembler: ArtifactAssembler,
    received: u64,
    bytes: u64,
}
struct PeerUpload {
    destination: RemoteHandle,
    version: Version,
    next_offset: u64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct ReadLease {
    handle: RemoteHandle,
    offset: u64,
    bytes: u64,
}
struct WorkerState {
    config: ClusterWorkerConfig,
    stats: wire::WorkerStats,
    partition_completed: BTreeMap<u32, u64>,
    entry_completed: BTreeMap<(u32, String), (u64, u64)>,
    engine: Arc<CpuLaneEngine>,
    runtimes: BTreeMap<u32, Box<dyn DeviceRuntime>>,
    resources: ResourceTable<Allocation>,
    uploads: BTreeMap<ArtifactId, Upload>,
    prepared: BTreeMap<ArtifactId, Prepared>,
    completed: BTreeSet<CompletionId>,
    used_completions: BTreeSet<CompletionId>,
    retired_through: CompletionId,
    peer_uploads: BTreeMap<CompletionId, PeerUpload>,
    leased: Vec<ReadLease>,
    inflight_snapshot_bytes: u64,
    closed: bool,
}

impl Allocation {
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

impl WorkerState {
    fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        config.validate()?;
        let engine = Arc::new(CpuLaneEngine::default());
        let mut runtimes = BTreeMap::new();
        for partition in &config.partitions {
            let threads = NonZeroUsize::new(
                usize::try_from(partition.threads).map_err(|_| "worker thread count overflows")?,
            )
            .ok_or_else(|| "zero worker threads".to_owned())?;
            let mut registry = DeviceRegistry::new();
            registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
                engine.clone(),
                threads,
            )));
            let opened = registry
                .open_workers(
                    DeviceSelection::Class(DeviceClass::Cpu),
                    BudgetRequest::Declared(partition.budget_bytes),
                    NonZeroU32::new(partition.threads),
                )
                .map_err(|error| format!("worker CPU admission: {error:?}"))?;
            runtimes.insert(partition.id, opened.runtime);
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
            partition_completed: BTreeMap::new(),
            entry_completed: BTreeMap::new(),
            engine,
            runtimes,
            resources,
            uploads: BTreeMap::new(),
            prepared: BTreeMap::new(),
            completed: BTreeSet::from([CompletionId(0)]),
            used_completions: BTreeSet::new(),
            retired_through: CompletionId(0),
            peer_uploads: BTreeMap::new(),
            leased: Vec::new(),
            inflight_snapshot_bytes: 0,
            closed: false,
        })
    }

    fn complete(&mut self, completion: CompletionId) -> Result<(), String> {
        if completion <= self.retired_through
            || !self.used_completions.contains(&completion)
            || self.completed.contains(&completion)
            || self.completed.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("completion was repeated or completion budget exhausted".to_owned());
        }
        self.completed.insert(completion);
        Ok(())
    }
    fn reserve_completion(&mut self, completion: CompletionId) -> Result<(), String> {
        if completion <= self.retired_through
            || self.used_completions.contains(&completion)
            || self.completed.contains(&completion)
            || self.used_completions.len() >= wire::MAX_COLLECTION_ITEMS
        {
            return Err("completion was retired, repeated or exceeded its budget".to_owned());
        }
        self.used_completions.insert(completion);
        Ok(())
    }
    fn retire_completed(&mut self, through: CompletionId) -> Result<(), String> {
        if through < self.retired_through
            || self.runtimes.len() != self.config.partitions.len()
            || !self.peer_uploads.is_empty()
            || !self.leased.is_empty()
            || self.inflight_snapshot_bytes != 0
            || self
                .used_completions
                .iter()
                .any(|id| *id > through || !self.completed.contains(id))
        {
            return Err("completion retirement requires a drained global barrier".to_owned());
        }
        self.completed.clear();
        self.completed.insert(CompletionId(0));
        self.used_completions.clear();
        self.retired_through = through;
        Ok(())
    }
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
    fn runtime(&mut self, partition: u32) -> Result<&mut Box<dyn DeviceRuntime>, String> {
        self.runtimes
            .get_mut(&partition)
            .ok_or_else(|| "unknown private partition".to_owned())
    }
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
        self.runtime(partition)?
            .write(native, offset, data)
            .map_err(|error| format!("worker write: {error:?}"))?;
        self.resources
            .get_mut(handle, offset, len)
            .map_err(WorkerError::resource)?
            .set_version(offset, len, version)?;
        self.stats.write_bytes = self.stats.write_bytes.saturating_add(len);
        Ok(())
    }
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
        let data = self
            .runtime(partition)?
            .read(native, offset, bytes)
            .map_err(|error| format!("worker read: {error:?}"))?;
        self.stats.read_bytes = self.stats.read_bytes.saturating_add(bytes);
        Ok(data)
    }

    fn prepare(&mut self, id: ArtifactId) -> Result<(), String> {
        let bytes = self
            .uploads
            .remove(&id)
            .ok_or_else(|| "artifact upload is absent".to_owned())?
            .assembler
            .finish()
            .map_err(|error| format!("worker artifact: {error:?}"))?;
        let image = Arc::new(CpuImage::import_portable(&bytes)?);
        let entries = image.entry_names();
        if entries.is_empty() {
            return Err("portable image admits no CPU entries".to_owned());
        }
        self.engine.install(&image);
        let source = ModuleSource::new(image.artifact(), entries.clone());
        let mut modules = BTreeMap::new();
        for (partition, runtime) in &mut self.runtimes {
            modules.insert(
                *partition,
                runtime
                    .compile(&source)
                    .map_err(|error| format!("worker CPU compile: {error:?}"))?,
            );
        }
        self.prepared.insert(
            id,
            Prepared {
                _image: image,
                entries,
                modules,
            },
        );
        Ok(())
    }

    fn prepare_launch(&mut self, launch: &wire::Launch) -> Result<LaunchTask, WorkerError> {
        self.wait_for(&launch.waits)?;
        self.reserve_completion(launch.completion)?;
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
        self.entry_completed
            .entry((launch.partition, entry.clone()))
            .or_default();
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
        let runtime = self
            .runtimes
            .remove(&launch.partition)
            .ok_or("private partition is busy")?;
        Ok(LaunchTask {
            launch: launch.clone(),
            entry,
            module,
            bound,
            runtime,
        })
    }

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
        for partition in &self.config.partitions {
            if let Some(runtime) = self.runtimes.get(&partition.id) {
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
                });
            }
        }
        stats
    }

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
        // Copies between private stores cannot alias. Refuse an overlapping in-place move.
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

    fn close(&mut self) {
        for allocation in self.resources.cancel() {
            if let Some(runtime) = self.runtimes.get_mut(&allocation.partition) {
                if let Err(error) = runtime.release(allocation.native) {
                    eprintln!("worker cleanup: {error:?}");
                }
            }
        }
        self.uploads.clear();
        self.prepared.clear();
        self.closed = true;
    }
}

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
        } => {
            if alignment > radix_device_core::runtime::BUFFER_BINDING_ALIGNMENT_BYTES as u32 {
                return Err("requested alignment exceeds CPU buffer ABI".into());
            }
            let runtime = state
                .runtimes
                .get_mut(&partition)
                .ok_or("unknown private partition")?;
            let mut native_error = None;
            state
                .resources
                .allocate(handle, bytes, || {
                    let native = runtime.alloc(bytes).map_err(|error| {
                        native_error = Some(format!("worker allocate: {error:?}"));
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
                .map_err(|error| {
                    native_error.map_or_else(
                        || WorkerError::resource(error),
                        |message| WorkerError::with_protocol(message, error),
                    )
                })?;
            state.stats.peak_resource_bytes = state
                .stats
                .peak_resource_bytes
                .max(state.resources.used_bytes());
            Ok(vec![Message::Allocated { handle }])
        }
        Message::Write {
            handle,
            offset,
            version,
            data,
        } => {
            state.write(handle, offset, version, &data)?;
            Ok(vec![Message::Completed {
                completion: CompletionId(request.0),
            }])
        }
        Message::Read {
            handle,
            offset,
            bytes,
            version,
            after,
        } => {
            state.wait_for(&[after])?;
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
            state.reserve_completion(completion)?;
            let bytes = u64::from(elements)
                .checked_mul(4)
                .ok_or_else(|| "reduction extent overflows".to_owned())?;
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
        } => {
            if state.completed.contains(&transfer) {
                return Err("peer transfer already completed".into());
            }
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
                state.reserve_completion(transfer)?;
            }
            state.write(destination, offset, version, &data)?;
            state.stats.peer_received_bytes = state
                .stats
                .peer_received_bytes
                .saturating_add(data.len() as u64);
            if last {
                state.peer_uploads.remove(&transfer);
                state.complete(transfer)?;
                Ok(vec![Message::Completed {
                    completion: transfer,
                }])
            } else {
                let next_offset = offset
                    .checked_add(data.len() as u64)
                    .ok_or_else(|| "peer chunk offset overflows".to_owned())?;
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
        }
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

struct LaunchTask {
    launch: wire::Launch,
    entry: String,
    module: ModuleId,
    bound: BTreeMap<u32, DeviceHandle>,
    runtime: Box<dyn DeviceRuntime>,
}

impl LaunchTask {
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

struct BatchFailure {
    logical_call: Option<u64>,
    error: WorkerError,
}

/// One concurrent task per private partition; later work on a partition remains FIFO.
/// Native compute never runs while the shared worker-state mutex is held.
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
                            locked.runtimes.insert(task.launch.partition, task.runtime);
                        }
                        return Err(BatchFailure {
                            logical_call: Some(launch.logical_call),
                            error: message,
                        });
                    }
                }
            }
        }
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
        let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
        for outcome in outcomes {
            let (index, task, result) = outcome.map_err(|_| BatchFailure {
                logical_call: None,
                error: WorkerError::message("private executor thread failed"),
            })?;
            let LaunchTask {
                launch,
                entry,
                runtime,
                ..
            } = task;
            locked.runtimes.insert(launch.partition, runtime);
            returned.push((index, launch, entry, result));
        }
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

/// Same prepared-entry effects as a native worker, with private stores in this process.
pub(crate) struct LocalWorker {
    state: Arc<Mutex<WorkerState>>,
    request: u64,
}

impl LocalWorker {
    pub fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        Ok(Self {
            state: Arc::new(Mutex::new(WorkerState::new(config)?)),
            request: 0,
        })
    }
    pub fn abort(&mut self) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
    }
    pub fn request(&mut self, message: Message) -> Result<Vec<Message>, String> {
        self.request = self
            .request
            .checked_add(1)
            .ok_or("local request id overflow")?;
        let request = RequestId(self.request);
        if matches!(message, Message::Close | Message::Cancel) {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .close();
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
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .close();
        }
        result.map_err(|error| error.to_string())
    }
}
impl Drop for LocalWorker {
    fn drop(&mut self) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
    }
}

fn response(config: &ClusterWorkerConfig, request: RequestId, message: Message) -> Envelope {
    Envelope {
        job: config.job,
        session: config.session,
        request,
        message,
    }
}

fn authorize(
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
    let capabilities = config.admission(identity, build)?;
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

struct TransferLease {
    state: Arc<Mutex<WorkerState>>,
    source: RemoteHandle,
    bytes: u64,
    offset: u64,
}
impl Drop for TransferLease {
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

fn snapshot_transfer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    transfer: &wire::PeerRange,
) -> Result<(Vec<u8>, TransferLease), WorkerError> {
    if !config.members.iter().any(|member| {
        member.worker == transfer.destination.worker
            && member.incarnation == transfer.destination.incarnation
            && member.worker.0 != 0
            && member.worker != config.worker
    }) {
        return Err("peer destination has no current remote membership".into());
    }
    let mut locked = state.lock().unwrap_or_else(PoisonError::into_inner);
    locked.wait_for(&[transfer.produced])?;
    if locked.closed
        || transfer.completion <= locked.retired_through
        || locked.used_completions.contains(&transfer.completion)
        || locked.completed.contains(&transfer.completion)
    {
        return Err("peer transfer completion repeated or session closed".into());
    }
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
    locked.reserve_completion(transfer.completion)?;
    let data = locked.read(
        transfer.source,
        transfer.source_byte_offset,
        transfer.bytes,
        transfer.version,
    )?;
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

fn transfer_to_peer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    transfer: &wire::PeerRange,
) -> Result<(), WorkerError> {
    let (data, lease) = snapshot_transfer(state, config, transfer)?;
    let result =
        send_snapshot_to_peer(state, config, build, transfer, &data).map_err(WorkerError::from);
    drop(lease);
    result
}

fn send_snapshot_to_peer(
    state: &Arc<Mutex<WorkerState>>,
    config: &ClusterWorkerConfig,
    build: Digest,
    transfer: &wire::PeerRange,
    snapshot: &[u8],
) -> Result<(), String> {
    let member = config
        .members
        .iter()
        .find(|member| {
            member.worker == transfer.destination.worker
                && member.incarnation == transfer.destination.incarnation
        })
        .ok_or_else(|| "peer destination has no current membership".to_owned())?;
    if member.worker == config.worker || member.worker.0 == 0 {
        return Err("peer transfer requires another worker".to_owned());
    }
    let tls = config.client_tls()?;
    let mut channel = Channel::connect(
        member
            .endpoint
            .parse()
            .map_err(|_| "peer endpoint is invalid")?,
        "localhost",
        &tls,
        wire::Limits::default(),
        Duration::from_millis(config.timeout_ms),
    )
    .map_err(|error| error.to_string())?;
    let peer = authorize(&mut channel, config, build, true)?;
    if peer.worker != member.worker {
        return Err("peer endpoint certificate has another worker identity".to_owned());
    }
    let mut own = config.identity();
    own.role = ChannelRole::Peer;
    let request = RequestId(transfer.completion.0);
    channel
        .send(&response(
            config,
            request,
            Message::Admit(config.admission(own, build)?),
        ))
        .map_err(|error| error.to_string())?;
    if !matches!(
        channel
            .receive()
            .map_err(|error| error.to_string())?
            .message,
        Message::Admitted(_)
    ) {
        return Err("peer did not admit transfer channel".to_owned());
    }
    let mut consumed = 0u64;
    while consumed < transfer.bytes {
        let len = (transfer.bytes - consumed).min(wire::MAX_CHUNK_BYTES as u64);
        let from = usize::try_from(consumed).map_err(|_| "peer snapshot offset overflow")?;
        let until = usize::try_from(consumed + len).map_err(|_| "peer snapshot extent overflow")?;
        let data = snapshot
            .get(from..until)
            .ok_or("peer snapshot truncated")?
            .to_vec();
        let offset = transfer
            .destination_byte_offset
            .checked_add(consumed)
            .ok_or_else(|| "peer destination offset overflows".to_owned())?;
        consumed += len;
        channel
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
    match channel
        .receive()
        .map_err(|error| error.to_string())?
        .message
    {
        Message::Completed { completion } if completion == transfer.completion => {}
        _ => return Err("peer did not complete the transfer".to_owned()),
    }
    channel
        .send(&response(config, request, Message::Close))
        .map_err(|error| error.to_string())?;
    if !matches!(
        channel
            .receive()
            .map_err(|error| error.to_string())?
            .message,
        Message::Closed
    ) {
        return Err("peer channel did not close".to_owned());
    }
    let result = state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .complete(transfer.completion);
    if result.is_ok() {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        state.stats.peer_sent_bytes = state.stats.peer_sent_bytes.saturating_add(transfer.bytes);
    }
    result
}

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
            Message::Allocate { partition, .. } => locked.runtimes.contains_key(partition),
            Message::Write { handle, .. }
            | Message::Read { handle, .. }
            | Message::ReduceI32 { handle, .. } => {
                locked.runtimes.contains_key(&partition(*handle)?)
            }
            Message::Release { handle } => {
                partition(*handle).map_or(true, |id| locked.runtimes.contains_key(&id))
            }
            Message::PeerChunk { destination, .. } => {
                locked.runtimes.contains_key(&partition(*destination)?)
            }
            Message::Transfer(transfer) => {
                locked.runtimes.contains_key(&partition(transfer.source)?)
                    && locked
                        .runtimes
                        .contains_key(&partition(transfer.destination)?)
            }
            Message::Inspect | Message::Prepare(_) | Message::ArtifactChunk { .. } => {
                locked.runtimes.len() == locked.config.partitions.len()
            }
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

fn serve_channel(
    mut channel: Channel,
    config: ClusterWorkerConfig,
    build: Digest,
    state: Arc<Mutex<WorkerState>>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let identity = authorize(&mut channel, &config, build, true)?;
    let first = channel.receive().map_err(|error| error.to_string())?;
    if !matches!(first.message, Message::Admit(_)) {
        return Err("worker channel did not begin with admission".to_owned());
    }
    let mut own = config.identity();
    if identity.role == ChannelRole::Peer {
        own.role = ChannelRole::Peer;
    }
    channel
        .send(&response(
            &config,
            first.request,
            Message::Admitted(config.admission(own, build)?),
        ))
        .map_err(|error| error.to_string())?;
    let mut last_request = None;
    loop {
        let envelope = channel.receive().map_err(|error| error.to_string())?;
        let request = envelope.request;
        let repeatable = matches!(
            envelope.message,
            Message::ArtifactChunk { .. }
                | Message::PeerChunk { .. }
                | Message::Close
                | Message::Cancel
        );
        if last_request.is_some_and(|last| request < last || (request == last && !repeatable)) {
            return Err("worker request id was replayed or moved backward".to_owned());
        }
        last_request = Some(request);
        match envelope.message {
            Message::Close | Message::Cancel => {
                let cancelled = matches!(envelope.message, Message::Cancel);
                if identity.role == ChannelRole::Coordinator {
                    state.lock().unwrap_or_else(PoisonError::into_inner).close();
                    stop.store(true, Ordering::Release);
                }
                let message = if cancelled {
                    Message::Cancelled
                } else {
                    Message::Closed
                };
                channel
                    .send(&response(&config, request, message))
                    .map_err(|error| error.to_string())?;
                return Ok(());
            }
            Message::SubmitBatch { launches } => {
                channel
                    .send(&response(&config, request, Message::Accepted { request }))
                    .map_err(|error| error.to_string())?;
                match execute_batch(&state, launches) {
                    Ok(completed) => {
                        for completion in completed {
                            channel
                                .send(&response(
                                    &config,
                                    request,
                                    Message::Completed { completion },
                                ))
                                .map_err(|error| error.to_string())?;
                        }
                    }
                    Err(error) => {
                        channel
                            .send(&response(
                                &config,
                                request,
                                Message::Fault {
                                    code: error.error.fault_code(FaultCode::Execution),
                                    logical_call: error.logical_call,
                                    lane: None,
                                },
                            ))
                            .map_err(|error| error.to_string())?;
                        state.lock().unwrap_or_else(PoisonError::into_inner).close();
                        stop.store(true, Ordering::Release);
                        return Err(error.error.to_string());
                    }
                }
            }
            Message::BeginTransfer(transfer) => {
                if transfer.destination.worker == config.worker {
                    let messages = match dispatch_ready(
                        &state,
                        request,
                        Message::Transfer(transfer),
                        Duration::from_millis(config.timeout_ms),
                    ) {
                        Ok(messages) => messages,
                        Err(error) => {
                            channel
                                .send(&response(
                                    &config,
                                    request,
                                    Message::Fault {
                                        code: error.fault_code(FaultCode::Dependency),
                                        logical_call: None,
                                        lane: None,
                                    },
                                ))
                                .map_err(|error| error.to_string())?;
                            return Err(error.to_string());
                        }
                    };
                    channel
                        .send(&response(&config, request, Message::Accepted { request }))
                        .map_err(|error| error.to_string())?;
                    for message in messages {
                        channel
                            .send(&response(&config, request, message))
                            .map_err(|error| error.to_string())?;
                    }
                } else {
                    let (snapshot, lease) = match snapshot_transfer(&state, &config, &transfer) {
                        Ok(snapshot) => snapshot,
                        Err(error) => {
                            channel
                                .send(&response(
                                    &config,
                                    request,
                                    Message::Fault {
                                        code: error.fault_code(FaultCode::Dependency),
                                        logical_call: None,
                                        lane: None,
                                    },
                                ))
                                .map_err(|error| error.to_string())?;
                            return Err(error.to_string());
                        }
                    };
                    channel
                        .send(&response(&config, request, Message::Accepted { request }))
                        .map_err(|error| error.to_string())?;
                    let result =
                        send_snapshot_to_peer(&state, &config, build, &transfer, &snapshot);
                    drop(lease);
                    match result {
                        Ok(()) => channel
                            .send(&response(
                                &config,
                                request,
                                Message::Completed {
                                    completion: transfer.completion,
                                },
                            ))
                            .map_err(|error| error.to_string())?,
                        Err(error) => {
                            channel
                                .send(&response(
                                    &config,
                                    request,
                                    Message::Fault {
                                        code: FaultCode::Dependency,
                                        logical_call: None,
                                        lane: None,
                                    },
                                ))
                                .map_err(|error| error.to_string())?;
                            return Err(error);
                        }
                    }
                }
            }
            Message::Transfer(transfer) => {
                let result = if transfer.destination.worker == config.worker {
                    dispatch_ready(
                        &state,
                        request,
                        Message::Transfer(transfer.clone()),
                        Duration::from_millis(config.timeout_ms),
                    )
                    .map(|_| ())
                } else {
                    transfer_to_peer(&state, &config, build, &transfer)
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
                    .send(&response(&config, request, message))
                    .map_err(|error| error.to_string())?;
            }
            message => {
                let fault_code = match &message {
                    Message::Prepare(_) | Message::ArtifactChunk { .. } => FaultCode::Artifact,
                    Message::RetireCompleted { .. } => FaultCode::Dependency,
                    _ => FaultCode::Execution,
                };
                let result = dispatch_ready(
                    &state,
                    request,
                    message,
                    Duration::from_millis(config.timeout_ms),
                );
                let messages = match result {
                    Ok(messages) => messages,
                    Err(error) => {
                        eprintln!("worker operation refused: {error}");
                        vec![Message::Fault {
                            code: error.fault_code(fault_code),
                            logical_call: None,
                            lane: None,
                        }]
                    }
                };
                for message in messages {
                    channel
                        .send(&response(&config, request, message))
                        .map_err(|error| error.to_string())?;
                }
            }
        }
    }
}

struct ChannelPermit(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for ChannelPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) fn run_worker(config: ClusterWorkerConfig) -> Result<(), String> {
    config.validate()?;
    let build = executable_digest()?;
    let state = Arc::new(Mutex::new(WorkerState::new(config.clone())?));
    let stop = Arc::new(AtomicBool::new(false));
    let active_channels = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let channel_limit = config
        .members
        .len()
        .saturating_mul(2)
        .saturating_add(2)
        .min(64);
    let tls = config.server_tls()?;
    let listener = wire::Listener::bind(
        config
            .endpoint
            .parse()
            .map_err(|_| "invalid worker endpoint")?,
        config.allow_non_loopback,
    )
    .map_err(|error| error.to_string())?;
    eprintln!(
        "{}",
        serde_json::json!({"cluster_worker_ready":true,"pid":std::process::id(),"worker":config.worker.0,"endpoint":listener.local_addr().map_err(|error| error.to_string())?.to_string()})
    );
    while !stop.load(Ordering::Acquire) {
        match listener.accept_socket(Duration::from_secs(1)) {
            Ok(socket) => {
                if active_channels.fetch_add(1, Ordering::AcqRel) >= channel_limit {
                    active_channels.fetch_sub(1, Ordering::AcqRel);
                    drop(socket);
                    eprintln!("worker active channel budget exhausted");
                    continue;
                }
                let permit = ChannelPermit(active_channels.clone());
                let mut channel = match Channel::accept(
                    socket,
                    &tls,
                    wire::Limits::default(),
                    Duration::from_secs(1),
                ) {
                    Ok(channel) => channel,
                    Err(error) => {
                        eprintln!("worker TLS handshake refused: {error}");
                        continue;
                    }
                };
                channel
                    .set_timeout(Duration::from_millis(config.timeout_ms))
                    .map_err(|error| error.to_string())?;
                let (config, state, stop) = (config.clone(), state.clone(), stop.clone());
                std::thread::spawn(move || {
                    let _permit = permit;
                    let coordinator = config.members.iter().any(|member| {
                        member.worker.0 == 0
                            && member.certificate_sha256 == channel.peer_certificate()
                    });
                    if let Err(error) =
                        serve_channel(channel, config, build, state.clone(), stop.clone())
                    {
                        eprintln!("worker channel ended: {error}");
                        if coordinator {
                            state.lock().unwrap_or_else(PoisonError::into_inner).close();
                            stop.store(true, Ordering::Release);
                        }
                    }
                });
            }
            Err(wire::transport::TransportError::Deadline) => {}
            Err(error) => {
                eprintln!("worker channel refused: {error}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "worker_test.rs"]
mod tests;
