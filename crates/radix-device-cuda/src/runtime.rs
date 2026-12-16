//! [`CudaRuntime`]: a CUDA driver bound to radix-device-core's runtime
//! contract.
//!
//! The runtime owns what the contract demands and the driver does not know:
//! handle identity (class, kind, device, partition), the partition's one byte
//! budget, the compile cache, per-launch ids, and the mapping from driver
//! failures onto the contract's recoverable and fatal errors.
//!
//! **CUDA has no deferred commit.** Metal batches launches into one command
//! buffer that commits at a sync; CUDA enqueues each launch on the stream as
//! it is made and runs it asynchronously. Rule 9's "invisible laziness"
//! holds all the same: nothing observes completion except a read, a write, a
//! sync, or a module release, and those are the only points the host waits.
//! The stats count those waits, so `command_submit_count` is one per batch
//! the host observed finish, never one per launch.
//!
//! **Fault classes decide recoverability.** A bad launch configuration, a
//! refused PTX image, or an unknown entry leaves the context untouched, so
//! those are `E_INVALID_ARGS` and the session carries on. An asynchronous
//! kernel fault (illegal address, assert, hardware exception) poisons the
//! CUDA context and loses every resident buffer, so it is
//! `E_CUDA_CONTEXT_LOST`, which the session treats as fatal. The contract's
//! recoverable `E_DEVICE_KERNEL_FAULT` stays reserved for lane errors a
//! kernel reports through its status buffer, which the context survives.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::buffer_pool::BufferPool;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId};
use radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceDiscoverySnapshot,
    DeviceHealth, DeviceMemory, DtypeSurface, ProbeProvenance,
};
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::VirtualDevice;
use radix_device_core::runtime::{
    Arg, AsyncReadback, DeviceRuntime, EntryGpuStats, GpuStepStats, LaunchGeometry, LaunchId,
    LaunchWindow, MappedRegion, ModuleCacheKey, ModuleCompileTiming, ModuleId, ModuleSource,
    PeerEndpoint, PeerLinkClass, PeerSource, ReadbackToken, RuntimeStats, StreamEvent,
};

use crate::driver::{
    BufferBinding, CudaDeviceInfo, CudaDriver, CudaError, CudaErrorClass, CudaTransferId,
    DriverArg, FunctionAttributes, HandleId, check_compute_capability,
};

const CUDA_CLASS: DeviceClass = DeviceClass::Backend(DeviceBackend::Cuda);

/// Locate the printer's pointer-backed constant parameters in each PTX entry.
/// Other inline parameters remain inline, including eight-byte scalars.
fn constants_params(image: &[u8]) -> BTreeMap<String, BTreeSet<usize>> {
    let Ok(mut rest) = std::str::from_utf8(image) else {
        return BTreeMap::new();
    };
    let mut entries = BTreeMap::new();
    while let Some(pos) = rest.find(".entry") {
        rest = &rest[pos + ".entry".len()..];
        let Some(open) = rest.find('(') else { break };
        let name = rest[..open].trim();
        let Some(close) = rest[open..].find(')') else {
            break;
        };
        let params = &rest[open + 1..open + close];
        let indices = params
            .split(',')
            .enumerate()
            .filter_map(|(index, param)| {
                let symbol = param.split_whitespace().last()?;
                (param.trim_start().starts_with(".param .u64 ")
                    && symbol == format!("{name}_p{index}__radix_constants"))
                .then_some(index)
            })
            .collect();
        entries.insert(name.to_owned(), indices);
        rest = &rest[open + close + 1..];
    }
    entries
}

/// A parked driver buffer and whether it must be cleared before its next
/// reuse reads like a fresh allocation.
#[derive(Debug)]
struct Parked {
    handle: HandleId,
    dirty: bool,
}

/// A CUDA driver bound to at most one explicitly identified device partition.
pub struct CudaRuntime<D: CudaDriver> {
    driver: D,
    discovered: BTreeMap<PhysicalDeviceId, (u32, (u32, u32))>,
    partition: Option<VirtualDevice>,
    modules: BTreeSet<u64>,
    /// PTX printer marks pointer-backed constants parameters by symbol suffix.
    constants_params: BTreeMap<u64, BTreeMap<String, BTreeSet<usize>>>,
    buffers: BTreeMap<u64, (HandleId, u64)>,
    /// Released buffers parked for reuse by exact byte length (the
    /// steady-loop allocation promise; see
    /// `docs/design/allocation-and-memory-lifecycle.md`). The payload
    /// records whether the buffer still has to be cleared before its next
    /// reuse reads like a fresh allocation.
    pool: BufferPool<Parked>,
    /// The next runtime-local buffer id. Buffer ids are runtime-local so a
    /// pooled buffer comes back under a fresh id: a released id can never
    /// launch or be read back, even though its memory is reused.
    next_id: u64,
    module_cache: BTreeMap<ModuleCacheKey, u64>,
    next_launch: u64,
    pending_readbacks: BTreeMap<ReadbackToken, (CudaTransferId, u64)>,
    /// Queued launches awaiting retirement, pairing `(LaunchId, entry)` so IDs
    /// and timing entries cannot diverge.
    pending: Vec<(LaunchId, u32)>,
    /// Whether each pending launch asked for timing when it was submitted,
    /// aligned with `pending` so a later toggle never reclassifies it.
    pending_timed: Vec<bool>,
    /// Driver `command_submits` last observed by [`Self::retire`], so driver-side
    /// fallback syncs retire `pending` in lockstep.
    flushed_submits: u64,
    /// Cumulative `(launches, timed_launches, gpu_ns)` attributed to each
    /// entry, keyed by interned entry id.
    entry_ids: BTreeMap<String, u32>,
    entry_names: Vec<String>,
    entry_gpu_totals: Vec<(u64, u64, u64)>,
    gpu_timing: bool,
    timed_launches: u64,
    untimed_launches: u64,
    gpu_busy_ns: u64,
    gpu_steps: Vec<GpuStepStats>,
    stream_idle: crate::stream_bracket::StreamBracket<()>,
    allocated_bytes: u64,
    peak_allocated_bytes: u64,
    h2d_bytes: u64,
    d2h_bytes: u64,
    /// Cumulative host wall time the driver spent inside module loads. Cache
    /// hits return before the load, so they add nothing.
    compile_timing: ModuleCompileTiming,
    /// Set when an asynchronous kernel fault poisoned the context. Every
    /// resident buffer died with it, so later calls fail with the same code
    /// and a release only drops bookkeeping.
    lost: Option<CudaError>,
    /// Per-launch scratch so steady-loop launches do not allocate: the
    /// constants-parameter indices and the temporary constants-block
    /// handles clear and refill in place each launch and are put back
    /// before every return.
    launch_indices: Vec<usize>,
    launch_temporary: Vec<DeviceHandle>,
    /// Always empty between launches; inline argument borrows never outlive a launch.
    launch_driver_args: Vec<DriverArg<'static>>,
}

impl<D: CudaDriver> CudaRuntime<D> {
    /// Wrap an injectable CUDA driver. Discovery and partition binding are
    /// explicit, so nothing touches the device until they run.
    pub fn new(driver: D) -> Self {
        Self {
            driver,
            discovered: BTreeMap::new(),
            partition: None,
            modules: BTreeSet::new(),
            constants_params: BTreeMap::new(),
            buffers: BTreeMap::new(),
            pool: BufferPool::default(),
            next_id: 1,
            module_cache: BTreeMap::new(),
            next_launch: 1,
            pending_readbacks: BTreeMap::new(),
            pending: Vec::new(),
            pending_timed: Vec::new(),
            flushed_submits: 0,
            entry_ids: BTreeMap::new(),
            entry_names: Vec::new(),
            entry_gpu_totals: Vec::new(),
            gpu_timing: false,
            timed_launches: 0,
            untimed_launches: 0,
            gpu_busy_ns: 0,
            gpu_steps: Vec::new(),
            stream_idle: crate::stream_bracket::StreamBracket::default(),
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            h2d_bytes: 0,
            d2h_bytes: 0,
            compile_timing: ModuleCompileTiming::default(),
            lost: None,
            launch_indices: Vec::new(),
            launch_temporary: Vec::new(),
            launch_driver_args: Vec::new(),
        }
    }

    fn open(&self) -> HostResult<&VirtualDevice> {
        self.partition
            .as_ref()
            .ok_or_else(|| HostError::internal("no CUDA partition is open"))
    }

    /// Map a driver failure onto the contract. The class, never the raw
    /// driver result, decides whether the session survives.
    fn host_error(error: &CudaError) -> HostError {
        let message = error.message.clone();
        let host = match error.class {
            CudaErrorClass::OutOfMemory => HostError::device_out_of_memory_detail(message),
            CudaErrorClass::Rejected => HostError::invalid_args(message),
            CudaErrorClass::InvalidHandle => HostError::device_invalid_handle(message),
            CudaErrorClass::Unsupported => HostError::device_unsupported(message),
            CudaErrorClass::UnsupportedNotYet => HostError::device_not_yet(message),
            CudaErrorClass::Unavailable | CudaErrorClass::ContextLost | CudaErrorClass::Driver => {
                HostError {
                    code: error.code().to_owned(),
                    message,
                    retryable: false,
                    launch_ids: Vec::new(),
                    args: Vec::new(),
                }
            }
        };
        error.args.iter().fold(host, |host, (name, value)| {
            host.with_arg(name, value.clone())
        })
    }

    /// Attach the launches a failure is attributed to.
    fn attribute(mut error: HostError, launches: &[LaunchId]) -> HostError {
        error.launch_ids = launches.to_vec();
        error
    }

    /// A failure at a point where the host waits on the stream: any queued
    /// launch may be the culprit.
    fn wait_error(&mut self, error: &CudaError) -> HostError {
        self.note_loss(error);
        let launches: Vec<LaunchId> = self.pending.iter().map(|(id, _)| *id).collect();
        Self::attribute(Self::host_error(error), &launches)
    }

    fn note_loss(&mut self, error: &CudaError) {
        if error.class == CudaErrorClass::ContextLost && self.lost.is_none() {
            self.lost = Some(error.clone());
            // Every resident buffer died with the context; the pool's parked
            // memory is gone with them.
            self.pool.drain();
        }
    }

    /// Refuse work on a lost context with the original fault's code.
    fn alive(&self) -> HostResult<()> {
        match &self.lost {
            None => Ok(()),
            Some(fault) => Err(HostError {
                code: fault.code().to_owned(),
                message: format!("the CUDA context was lost earlier: {}", fault.message),
                retryable: false,
                launch_ids: Vec::new(),
                args: Vec::new(),
            }
            .with_arg("reason", "context_lost_earlier")),
        }
    }

    fn validate_handle(&self, handle: &DeviceHandle, kind: DeviceHandleKind) -> HostResult<()> {
        let partition = self.open()?;
        let device = partition
            .bound_device()
            .ok_or_else(|| HostError::internal("CUDA partition has no physical binding"))?;
        if handle.class != CUDA_CLASS
            || handle.kind != kind
            || handle.device != *device
            || handle.partition != partition.partition_id()
        {
            return Err(HostError::device_invalid_handle(
                "CUDA handle identity, partition, backend, or kind mismatch",
            ));
        }
        Ok(())
    }

    /// The buffer length behind `handle`, after validating its identity and
    /// that this runtime still holds it.
    fn buffer_len(&self, handle: &DeviceHandle) -> HostResult<u64> {
        let declared = handle
            .len_bytes()
            .ok_or_else(|| HostError::device_invalid_handle("handle is not a buffer"))?;
        self.validate_handle(
            handle,
            DeviceHandleKind::Buffer {
                len_bytes: declared,
            },
        )?;
        self.buffers
            .get(&handle.id)
            .map(|(_, len)| *len)
            .ok_or_else(|| {
                HostError::device_invalid_handle(format!(
                    "CUDA handle {} is unknown or released",
                    handle.id
                ))
            })
    }

    /// Refuse a view that leaves its allocation; overflow is a refusal, never
    /// a clamp.
    fn validate_view(what: &str, offset: u64, len: u64, allocation: u64) -> HostResult<()> {
        offset
            .checked_add(len)
            .filter(|end| *end <= allocation)
            .map(|_| ())
            .ok_or_else(|| HostError::invalid_args(format!("CUDA buffer {what} is out of range")))
    }

    fn handle(&self, id: u64, kind: DeviceHandleKind) -> HostResult<DeviceHandle> {
        let partition = self.open()?;
        Ok(DeviceHandle {
            class: CUDA_CLASS,
            kind,
            id,
            device: partition
                .bound_device()
                .ok_or_else(|| HostError::internal("CUDA partition has no physical binding"))?
                .clone(),
            partition: partition.partition_id(),
        })
    }

    /// Retire `pending` if the driver performed a fallback context sync (e.g.
    /// when ordering-event creation failed inside `write_async` or `clear`).
    fn sync_driver_retirement(&mut self) {
        let submits = self.driver.counters().command_submits;
        if submits > self.flushed_submits {
            self.retire();
        }
    }

    /// Clear a parked buffer before its reuse hands it out. A failed clear
    /// must not hand out dirty memory: the buffer is freed for real and the
    /// clear's error is returned, with the free's own failure carried as
    /// `free_error` so it is not lost but never replaces the clear's code.
    fn clear_parked(&mut self, handle: HandleId) -> HostResult<()> {
        if let Err(error) = self.driver.clear(handle) {
            let freed = self.driver.release(handle);
            let error = self.wait_error(&error);
            self.sync_driver_retirement();
            return Err(match freed {
                Ok(()) => error,
                Err(free) => error.with_arg("free_error", self.wait_error(&free).code),
            });
        }
        // A clear that found no ordering event retired the queue itself; keep
        // the pending list in lockstep with the driver.
        self.sync_driver_retirement();
        Ok(())
    }

    /// Every blocking call that returns successfully has retired the queue.
    fn retire(&mut self) {
        self.flushed_submits = self.driver.counters().command_submits;
        if self.pending.is_empty() {
            return;
        }
        let step = self.driver.last_step_gpu_timing();
        let mut step_busy_ns = 0_u64;
        let mut step_timed_launches = 0_u64;
        for (index, (_launch, entry)) in self.pending.iter().enumerate() {
            let timing = self.pending_timed[index]
                .then_some(())
                .and(step.as_ref())
                .and_then(|step| step.launches.get(index))
                .copied()
                .flatten();
            let totals = &mut self.entry_gpu_totals[*entry as usize];
            totals.0 = totals.0.saturating_add(1);
            if let Some(timing) = timing {
                totals.1 = totals.1.saturating_add(1);
                totals.2 = totals.2.saturating_add(timing.gpu_ns);
                step_busy_ns = step_busy_ns.saturating_add(timing.gpu_ns);
                step_timed_launches = step_timed_launches.saturating_add(1);
                self.timed_launches = self.timed_launches.saturating_add(1);
            } else {
                self.untimed_launches = self.untimed_launches.saturating_add(1);
            }
        }
        let launch_count = u64::try_from(self.pending.len()).unwrap_or(u64::MAX);
        let wall_ns = step.as_ref().and_then(|step| step.wall_ns);
        let idle_ns = (step_timed_launches == launch_count)
            .then(|| wall_ns.map(|wall| wall.saturating_sub(step_busy_ns)))
            .flatten();
        let gap = self.driver.last_stream_gap_ns();
        self.stream_idle.retire(Some(()), idle_ns, |_| gap);
        if self.pending_timed.iter().any(|timed| *timed) {
            self.gpu_steps.push(GpuStepStats {
                launches: launch_count,
                timed_launches: step_timed_launches,
                gpu_busy_ns: step_busy_ns,
                wall_ns,
                idle_ns,
            });
        }
        self.gpu_busy_ns = self.gpu_busy_ns.saturating_add(step_busy_ns);
        self.pending.clear();
        self.pending_timed.clear();
    }

    /// The discovery row for one probed device. A device that could not be
    /// fully probed is `Degraded`, never described with zeros, so the
    /// registry refuses it loudly.
    fn discovery_entry(info: &CudaDeviceInfo) -> DeviceDiscoveryEntry {
        let identity = if info.uuid.is_empty() {
            PhysicalDeviceId::cuda(format!("GPU-unknown-{}", info.ordinal), None)
        } else {
            PhysicalDeviceId::cuda(format!("GPU-{}", info.uuid), Some(info.uuid.clone()))
        };
        let version = info.driver_version;
        DeviceDiscoveryEntry {
            ordinal: DeviceOrdinal::new(info.ordinal),
            identity,
            device_model: (!info.name.is_empty()).then(|| info.name.clone()),
            capabilities: DeviceCapabilities {
                compute_capability: ComputeCapability {
                    major: info.compute_capability.0,
                    minor: info.compute_capability.1,
                },
                sm_count: info.sm_count,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: info.max_threads_per_block,
                workgroup_shared_memory_min_bytes: info.shared_memory_min_bytes,
                workgroup_shared_memory_max_bytes: info.shared_memory_max_bytes,
                collective_width: info.warp_size,
                unified_memory: info.integrated,
            },
            memory: DeviceMemory {
                tool_report_total_mib: None,
                api_total_bytes: info.total_bytes,
                // cuMemGetInfo needs a context; discovery-time CUDA knows the
                // total only.
                available_bytes: None,
            },
            health: info
                .degraded
                .clone()
                .map_or(DeviceHealth::Healthy, DeviceHealth::Degraded),
            health_generation: DeviceHealthGeneration::initial(),
            probe_provenance: ProbeProvenance {
                probe: "cuDeviceGetCount + cuDeviceGetAttribute".into(),
                tool_versions: format!(
                    "CUDA driver API {}.{}",
                    version / 1000,
                    (version % 1000) / 10
                ),
            },
        }
    }

    /// Resolve one buffer argument to a driver binding, validating that the
    /// handle is live and the view stays within its allocation.
    fn bind_buffer(&self, id: u64, offset: u64, span: u64) -> HostResult<DriverArg<'static>> {
        let (handle, len) = self.buffers.get(&id).copied().ok_or_else(|| {
            HostError::device_invalid_handle(format!("CUDA handle {id} is not a live buffer"))
        })?;
        Self::validate_view("launch argument", offset, span, len)?;
        Ok(DriverArg::Buffer(BufferBinding {
            handle,
            offset,
            span,
        }))
    }

    /// The driver handle behind a live buffer id of this runtime.
    fn driver_buffer(&self, id: u64) -> HostResult<HandleId> {
        self.buffers
            .get(&id)
            .map(|(handle, _)| *handle)
            .ok_or_else(|| {
                HostError::device_invalid_handle(format!("CUDA handle {id} is not a live buffer"))
            })
    }

    /// The next runtime-local buffer id.
    fn mint_buffer_id(&mut self) -> HostResult<u64> {
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("CUDA buffer id space exhausted"))?;
        Ok(id)
    }

    /// The compiled kernel's resource use for one loaded module entry, as the
    /// driver reports it. Module ids are the driver's own, so the query goes
    /// straight through.
    ///
    /// # Errors
    ///
    /// As [`CudaDriver::function_attributes`], mapped to a host error; an
    /// unknown module id is a host invalid-handle error.
    pub fn function_attributes(
        &mut self,
        module: ModuleId,
        entry: &str,
    ) -> HostResult<FunctionAttributes> {
        self.alive()?;
        if !self.modules.contains(&module.get()) {
            return Err(HostError::device_invalid_handle(format!(
                "CUDA handle {} is not a live module",
                module.get()
            )));
        }
        self.driver
            .function_attributes(HandleId(module.get()), entry)
            .map_err(|error| Self::host_error(&error))
    }

    /// Test seam: the driver handle behind a live runtime buffer. Buffer ids
    /// are runtime-local (a pooled buffer returns under a fresh id), so a test
    /// that checks what the driver encoded resolves the handle through here
    /// instead of assuming the two id spaces coincide.
    #[cfg(test)]
    fn driver_buffer_id_for_test(&self, handle: &DeviceHandle) -> HostResult<HandleId> {
        self.driver_buffer(handle.id)
    }
}

impl<D: CudaDriver> DeviceRuntime for CudaRuntime<D> {
    fn begin_stream_idle(&mut self) -> HostResult<()> {
        self.stream_idle.open();
        // A batch already in flight can mix earlier launches with the first
        // streamed chunk. Do not attribute their wall time to the stream.
        if !self.pending.is_empty() {
            self.stream_idle.retire(None, None, |_| None);
        }
        self.driver.begin_stream_idle();
        Ok(())
    }

    fn end_stream_idle(&mut self) -> HostResult<Option<u64>> {
        let flush = if self.pending.is_empty() {
            Ok(())
        } else {
            self.sync()
        };
        self.driver.end_stream_idle();
        let idle = self.stream_idle.close().1;
        flush.map(|()| idle)
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
        self.driver.set_gpu_timing(enabled);
    }

    fn class(&self) -> DeviceClass {
        CUDA_CLASS
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        let devices = self
            .driver
            .discover()
            .map_err(|error| Self::host_error(&error))?;
        let entries: Vec<_> = devices.iter().map(Self::discovery_entry).collect();
        self.discovered = entries
            .iter()
            .map(|entry| {
                (
                    entry.identity.clone(),
                    (
                        entry.ordinal.get(),
                        (
                            entry.capabilities.compute_capability.major,
                            entry.capabilities.compute_capability.minor,
                        ),
                    ),
                )
            })
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
            .min(u128::from(u64::MAX));
        Ok(DeviceDiscoverySnapshot::from_enumerated(
            u64::try_from(nanos).unwrap_or(u64::MAX),
            entries,
        ))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        if self.partition.is_some() {
            return Err(
                HostError::internal("exactly one CUDA partition per runtime")
                    .with_arg("reason", "partition_already_open"),
            );
        }
        let identity = partition.bound_device().ok_or_else(|| {
            HostError::invalid_args("CUDA partition has no physical device identity")
        })?;
        if identity.class() != CUDA_CLASS {
            return Err(HostError::invalid_args(format!(
                "partition identity {identity} is not a CUDA device"
            )));
        }
        let Some(&(ordinal, (major, minor))) = self.discovered.get(identity) else {
            return Err(HostError::invalid_args(format!(
                "CUDA partition identity {identity} was not explicitly discovered"
            )));
        };
        check_compute_capability(major, minor).map_err(|error| Self::host_error(&error))?;
        if self
            .driver
            .bound_ordinal()
            .is_some_and(|bound| bound != ordinal)
        {
            return Err(HostError::invalid_args(format!(
                "CUDA driver is bound to a different device than {identity}"
            )));
        }
        self.driver
            .bind(ordinal)
            .map_err(|error| Self::host_error(&error))?;
        self.partition = Some(partition.clone());
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.open()?;
        self.alive()?;
        let key = source.cache_key();
        if let Some(id) = self.module_cache.get(&key) {
            return Ok(ModuleId::new(*id));
        }
        let unique: BTreeSet<_> = source.entries().iter().collect();
        if unique.len() != source.entries().len() || unique.is_empty() {
            return Err(HostError::invalid_args(
                "CUDA module entries must be nonempty and unique",
            ));
        }
        let load_started = std::time::Instant::now();
        let loaded = self
            .driver
            .load_module(source.source(), source.entries())
            .map_err(|error| Self::host_error(&error));
        self.compile_timing.driver_module_load_ns = self
            .compile_timing
            .driver_module_load_ns
            .saturating_add(u64::try_from(load_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let loaded = loaded?;
        self.modules.insert(loaded.id.0);
        self.constants_params
            .insert(loaded.id.0, constants_params(source.source()));
        self.module_cache.insert(key, loaded.id.0);
        Ok(ModuleId::new(loaded.id.0))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let budget = self.open()?.budget().bytes();
        self.alive()?;
        // A parked buffer of this exact length backs no live handle and holds
        // its device memory already, so handing it out allocates and frees
        // nothing — the steady kernel loop lives on this path. Its clear,
        // when it was parked dirty, happens here: a release parks without
        // moving a driver call.
        if let Some(Parked { handle, dirty }) = self.pool.take(len_bytes) {
            if dirty {
                self.clear_parked(handle)?;
            }
            let id = self.mint_buffer_id()?;
            self.buffers.insert(id, (handle, len_bytes));
            self.allocated_bytes += len_bytes;
            self.peak_allocated_bytes = self.peak_allocated_bytes.max(self.allocated_bytes);
            return self.handle(id, DeviceHandleKind::Buffer { len_bytes });
        }
        // The driver must hand us new memory: give parked buffers back
        // (largest first, as real releases) until the demand fits the budget.
        let live_plus_need = self.allocated_bytes.saturating_add(len_bytes);
        let driver = &mut self.driver;
        self.pool
            .evict_for(live_plus_need, budget, &mut |_, parked| {
                driver
                    .release(parked.handle)
                    .map_err(|error| Self::host_error(&error))
            })?;
        let total = self
            .allocated_bytes
            .checked_add(len_bytes)
            .filter(|total| *total <= budget)
            .ok_or_else(|| HostError::device_out_of_memory(len_bytes, budget))?;
        let id = match self.driver.alloc(len_bytes) {
            Ok(id) => id,
            Err(error) if error.class == CudaErrorClass::OutOfMemory => {
                // The driver refused: the budget is a limit, not free memory,
                // so ask the driver what is actually free.
                let (free, total) = self
                    .driver
                    .memory_info()
                    .map_or((None, None), |(free, total)| (Some(free), Some(total)));
                return Err(HostError::device_out_of_memory_driver(
                    len_bytes, free, total, budget,
                ));
            }
            Err(error) => return Err(Self::host_error(&error)),
        };
        let runtime_id = self.mint_buffer_id()?;
        self.buffers.insert(runtime_id, (id, len_bytes));
        self.allocated_bytes = total;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(total);
        self.handle(runtime_id, DeviceHandleKind::Buffer { len_bytes })
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        self.open()?;
        Err(HostError::device_not_yet(
            "wrap_mapped is unsupported until the core-norma fs leaf lands (decision 1)",
        ))
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        // `cuMemAlloc` does not zero and the driver's `alloc` clears a fresh
        // allocation; a pooled buffer is cleared once when it is taken. Either
        // way the handle comes back zeroed, so a second clear here would be
        // the same memset twice.
        self.alloc(len_bytes)
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        let len = self.buffer_len(&buffer)?;
        self.alive()?;
        Self::validate_view("write", offset_bytes, bytes.len() as u64, len)?;
        let driver = self.driver_buffer(buffer.id)?;
        if let Err(error) = self.driver.write(driver, offset_bytes, bytes) {
            return Err(self.wait_error(&error));
        }
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
        self.retire();
        Ok(())
    }

    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        let len = self.buffer_len(&buffer)?;
        self.alive()?;
        Self::validate_view("write", offset_bytes, bytes.len() as u64, len)?;
        let driver = self.driver_buffer(buffer.id)?;
        if let Err(error) = self.driver.write_async(driver, offset_bytes, bytes) {
            return Err(self.wait_error(&error));
        }
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
        self.sync_driver_retirement();
        Ok(())
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        let size = self.buffer_len(&buffer)?;
        self.alive()?;
        Self::validate_view("clear", offset_bytes, len_bytes, size)?;
        let driver = self.driver_buffer(buffer.id)?;
        if let Err(error) = self.driver.clear_range(driver, offset_bytes, len_bytes) {
            return Err(self.wait_error(&error));
        }
        self.sync_driver_retirement();
        Ok(())
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        let size = self.buffer_len(&buffer)?;
        self.alive()?;
        Self::validate_view("read", offset_bytes, len_bytes, size)?;
        let driver = self.driver_buffer(buffer.id)?;
        match self.driver.read(driver, offset_bytes, len_bytes) {
            Ok(bytes) => {
                self.d2h_bytes = self.d2h_bytes.saturating_add(len_bytes);
                self.retire();
                Ok(bytes)
            }
            Err(error) => Err(self.wait_error(&error)),
        }
    }

    fn read_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<AsyncReadback> {
        let size = self.buffer_len(&buffer)?;
        self.alive()?;
        Self::validate_view("read", offset_bytes, len_bytes, size)?;
        let driver = self.driver_buffer(buffer.id)?;
        let transfer = self
            .driver
            .read_async(driver, offset_bytes, len_bytes)
            .map_err(|error| self.wait_error(&error))?;
        let readback = AsyncReadback::pending()?;
        let Some(token) = readback.token() else {
            return Err(HostError::internal("pending readback carries no token"));
        };
        self.pending_readbacks.insert(token, (transfer, len_bytes));
        self.d2h_bytes = self.d2h_bytes.saturating_add(len_bytes);
        Ok(readback)
    }

    fn complete_readback(&mut self, readback: AsyncReadback) -> HostResult<Vec<u8>> {
        let Some(token) = readback.token() else {
            return readback
                .into_completed()
                .ok_or_else(|| HostError::invalid_args("readback has no completion payload"));
        };
        self.alive()?;
        let Some(&(transfer, expected_len)) = self.pending_readbacks.get(&token) else {
            return Err(HostError::device_invalid_handle(
                "readback token is unknown or already completed",
            ));
        };
        match self.driver.complete_readback(transfer) {
            Ok(bytes) => {
                self.pending_readbacks.remove(&token);
                if bytes.len() as u64 != expected_len {
                    return Err(HostError::internal(format!(
                        "CUDA readback returned {} bytes; expected {expected_len}",
                        bytes.len()
                    )));
                }
                Ok(bytes)
            }
            Err(error) => Err(self.wait_error(&error)),
        }
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let max_threads = u64::from(self.open()?.capabilities().max_threads_per_workgroup);
        self.alive()?;
        if !self.modules.contains(&module.get()) {
            return Err(HostError::device_invalid_handle(format!(
                "CUDA handle {} is not a live module",
                module.get()
            )));
        }
        let id = self.next_launch;
        self.next_launch = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("CUDA launch id space exhausted"))?;
        let launch_id = LaunchId::new(id);

        if geometry.grid.contains(&0) || geometry.block.contains(&0) {
            return Err(Self::attribute(
                HostError::invalid_args("grid and block dimensions must be non-zero"),
                &[launch_id],
            ));
        }
        // Three `u32` dimensions can multiply past `u64`; a product that does not fit
        // is over any device limit, not a small number after wrapping.
        let threads = geometry
            .block
            .iter()
            .try_fold(1_u64, |threads, &dim| threads.checked_mul(u64::from(dim)));
        if max_threads > 0 && threads.is_none_or(|threads| threads > max_threads) {
            let shown = threads.map_or_else(|| "more than 2^64".to_owned(), |t| t.to_string());
            return Err(Self::attribute(
                HostError::invalid_args(format!(
                    "block of {shown} threads exceeds the device limit of {max_threads}"
                )),
                &[launch_id],
            ));
        }

        // Spanning has already patched the inline block for this partition.
        // Upload it on the same stream, then park its buffer after submission;
        // a subsequent reuse is ordered after the kernel that reads it.
        // Both scratch vectors clear and refill in place so a constants
        // entry does not allocate per launch; each is put back before every
        // return below. The index set only fills for entries with a
        // constants parameter, so constants-free launches stay alloc-free.
        let mut indices = std::mem::take(&mut self.launch_indices);
        indices.clear();
        if let Some(set) = self
            .constants_params
            .get(&module.get())
            .and_then(|entries| entries.get(entry))
        {
            indices.extend(set.iter().copied());
        }
        let mut temporary = std::mem::take(&mut self.launch_temporary);
        temporary.clear();
        let mut driver_args = std::mem::take(&mut self.launch_driver_args);
        let prepared = (|| {
            for (index, arg) in args.iter().enumerate() {
                let driver_arg = match arg {
                    Arg::Buffer {
                        id,
                        offset_bytes,
                        span_bytes,
                    } => self.bind_buffer(*id, *offset_bytes, *span_bytes)?,
                    Arg::Bytes(bytes) if indices.contains(&index) => {
                        if bytes.is_empty() {
                            return Err(HostError::invalid_args("CUDA constants block is empty"));
                        }
                        let handle = self.alloc(bytes.len() as u64)?;
                        temporary.push(handle.clone());
                        self.write_async(handle.clone(), 0, bytes)?;
                        self.bind_buffer(handle.id, 0, bytes.len() as u64)?
                    }
                    Arg::Bytes(bytes) => DriverArg::Bytes(bytes),
                };
                driver_args.push(driver_arg);
            }
            Ok::<_, HostError>(())
        })();
        if let Err(mut error) = prepared {
            driver_args.clear();
            // SAFETY: the vector is empty, so it contains no borrowed bytes.
            self.launch_driver_args = unsafe {
                std::mem::transmute::<Vec<DriverArg<'_>>, Vec<DriverArg<'static>>>(driver_args)
            };
            for handle in temporary.drain(..) {
                if let Err(cleanup) = self.release(handle) {
                    error = error.with_arg("cleanup_error", cleanup.code);
                }
            }
            self.launch_indices = indices;
            self.launch_temporary = temporary;
            return Err(Self::attribute(error, &[launch_id]));
        }

        let (entry_id, new_entry) = if let Some(id) = self.entry_ids.get(entry) {
            (*id, false)
        } else {
            let Ok(id) = u32::try_from(self.entry_names.len()) else {
                driver_args.clear();
                // SAFETY: the vector is empty and contains no borrowed bytes.
                self.launch_driver_args = unsafe {
                    std::mem::transmute::<Vec<DriverArg<'_>>, Vec<DriverArg<'static>>>(driver_args)
                };
                let mut error = HostError::internal("CUDA entry intern ids exhausted");
                for handle in temporary.drain(..) {
                    if let Err(cleanup) = self.release(handle) {
                        error = error.with_arg("cleanup_error", cleanup.code);
                    }
                }
                self.launch_indices = indices;
                self.launch_temporary = temporary;
                return Err(error);
            };
            (id, true)
        };

        let submitted = self.driver.launch(
            HandleId(module.get()),
            entry,
            &driver_args,
            geometry.grid,
            geometry.block,
        );
        driver_args.clear();
        // SAFETY: the vector is empty and contains no borrowed bytes.
        self.launch_driver_args = unsafe {
            std::mem::transmute::<Vec<DriverArg<'_>>, Vec<DriverArg<'static>>>(driver_args)
        };
        let mut cleanup_error = None;
        for handle in temporary.drain(..) {
            if let Err(error) = self.release(handle) {
                cleanup_error = Some(error);
            }
        }
        if let Err(error) = submitted {
            // A rejected launch changed nothing. A lost context fails every
            // queued launch with it, so those are attributed too.
            let mut attributed = vec![launch_id];
            if error.class == CudaErrorClass::ContextLost {
                attributed.splice(0..0, self.pending.iter().map(|(id, _)| *id));
                self.note_loss(&error);
            }
            self.launch_indices = indices;
            self.launch_temporary = temporary;
            return Err(Self::attribute(Self::host_error(&error), &attributed));
        }
        if new_entry {
            self.entry_ids.insert(entry.to_owned(), entry_id);
            self.entry_names.push(entry.to_owned());
            self.entry_gpu_totals.push((0, 0, 0));
        }
        self.pending.push((launch_id, entry_id));
        self.pending_timed.push(self.gpu_timing);
        self.launch_indices = indices;
        self.launch_temporary = temporary;
        if let Some(error) = cleanup_error {
            return Err(Self::attribute(error, &[launch_id]));
        }
        Ok(launch_id)
    }

    fn launch_windowed(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        window: &LaunchWindow,
    ) -> HostResult<LaunchId> {
        validate_private_window(args, geometry, window)?;
        self.launch(module, entry, args, geometry)
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        self.partition.as_ref()?;
        self.driver.peer_endpoint()
    }

    fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        self.open()?;
        self.alive()?;
        self.driver
            .link_to_peer(peer)
            .map_err(|error| Self::host_error(&error))
    }

    fn peer_source(
        &mut self,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<PeerSource> {
        let size = self.buffer_len(buffer)?;
        self.alive()?;
        Self::validate_view("peer source", offset_bytes, len_bytes, size)?;
        let driver = self.driver_buffer(buffer.id)?;
        self.driver
            .peer_source(driver, offset_bytes, len_bytes)
            .map_err(|error| Self::host_error(&error))
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        self.open()?;
        self.alive()?;
        match self.driver.record_event() {
            Ok(event) => Ok(event),
            Err(error) => Err(self.wait_error(&error)),
        }
    }

    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        self.open()?;
        self.alive()?;
        match self.driver.wait_event(event) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.wait_error(&error)),
        }
    }

    fn release_event(&mut self, event: StreamEvent) {
        self.driver.release_event(event);
    }

    fn copy_from_peer(
        &mut self,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> HostResult<()> {
        let size = self.buffer_len(buffer)?;
        self.alive()?;
        Self::validate_view("peer copy", offset_bytes, source.len, size)?;
        let driver = self.driver_buffer(buffer.id)?;
        match self
            .driver
            .copy_from_peer(driver, offset_bytes, source, after)
        {
            Ok(()) => Ok(()),
            Err(error) => Err(self.wait_error(&error)),
        }
    }

    fn sync(&mut self) -> HostResult<()> {
        self.alive()?;
        if let Err(error) = self.driver.sync() {
            return Err(self.wait_error(&error));
        }
        self.retire();
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        let kind = handle.kind;
        self.validate_handle(&handle, kind)?;
        let known = match kind {
            DeviceHandleKind::Module => self.modules.contains(&handle.id),
            DeviceHandleKind::Buffer { .. } => self.buffers.contains_key(&handle.id),
        };
        if !known {
            return Err(HostError::device_invalid_handle(format!(
                "CUDA handle {} is unknown or released",
                handle.id
            )));
        }
        match kind {
            DeviceHandleKind::Module => {
                // On a lost context the resource is already gone; dropping the
                // bookkeeping is the whole release, and it lets a session
                // tear down to zero live handles.
                if self.lost.is_none() {
                    if let Err(error) = self.driver.release(HandleId(handle.id)) {
                        return Err(self.wait_error(&error));
                    }
                    self.retire();
                }
                self.modules.remove(&handle.id);
                self.constants_params.remove(&handle.id);
                self.module_cache.retain(|_, id| *id != handle.id);
            }
            DeviceHandleKind::Buffer { .. } => {
                let Some((driver, len_bytes)) = self.buffers.remove(&handle.id) else {
                    return Err(HostError::device_invalid_handle(format!(
                        "CUDA handle {} is unknown or released",
                        handle.id
                    )));
                };
                self.allocated_bytes -= len_bytes;
                // Park for reuse instead of freeing (a lost context already
                // took the memory), with no clear here: the buffer parks
                // dirty and is cleared once when it is taken, so a reuse
                // reads exactly like a fresh allocation while the release
                // itself moves no device work. The budget evicts it for real
                // if its memory is later needed.
                if self.lost.is_none() {
                    self.pool.park(
                        len_bytes,
                        Parked {
                            handle: driver,
                            dirty: true,
                        },
                    );
                }
            }
        }
        Ok(())
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        match handle.kind {
            DeviceHandleKind::Module => self.modules.contains(&handle.id),
            DeviceHandleKind::Buffer { .. } => self.buffers.contains_key(&handle.id),
        }
    }

    fn command_submit_count(&self) -> u64 {
        self.driver.counters().command_submits
    }

    fn blocking_wait_ns(&self) -> u64 {
        self.driver.counters().blocking_wait_ns
    }

    fn module_compile_timing(&self) -> ModuleCompileTiming {
        self.compile_timing
    }

    fn stats(&self) -> RuntimeStats {
        let counters = self.driver.counters();
        let step_timing = self.driver.last_step_gpu_timing();
        let (last_encoder_gpu_start_us, last_encoder_gpu_us): (Vec<_>, Vec<_>) = step_timing
            .as_ref()
            .map(|step| {
                step.launches
                    .iter()
                    .map(|timing| timing.map_or((0, 0), |timing| (timing.start_us, timing.gpu_us)))
                    .unzip()
            })
            .unwrap_or_default();
        RuntimeStats {
            command_submit_count: counters.command_submits,
            blocking_wait_count: counters.blocking_waits,
            cpu_launch_count: 0,
            gpu_launch_count: counters.launches,
            launch_count: counters.launches,
            blocking_wait_ns: counters.blocking_wait_ns,
            gpu_busy_ns: self.gpu_busy_ns,
            live_modules: self.modules.len() as u64,
            live_buffers: self.buffers.len() as u64,
            allocated_bytes: self.allocated_bytes,
            peak_allocated_bytes: self.peak_allocated_bytes,
            // The driver's own counters: real allocation and release calls,
            // never logical receipts. A pooled reuse moves none of them.
            buffer_alloc_count: counters.buffer_allocations,
            buffer_release_count: counters.buffer_releases,
            buffer_pool_hits: self.pool.hits(),
            buffer_pool_buffers: self.pool.parked_buffers(),
            buffer_pool_bytes: self.pool.parked_bytes(),
            host_to_device_bytes: self.h2d_bytes,
            device_to_host_bytes: self.d2h_bytes,
            span: None,
            cpu_partitions: None,
            cluster: None,
            peer: counters.peer,
            last_encoder_gpu_us,
            last_encoder_gpu_start_us,
            entry_gpu: self
                .entry_names
                .iter()
                .enumerate()
                .filter_map(|(id, entry)| {
                    let (launches, timed_launches, gpu_ns) = self.entry_gpu_totals[id];
                    (launches > 0).then(|| EntryGpuStats {
                        entry: entry.clone(),
                        launches,
                        timed_launches,
                        gpu_ns,
                        gpu_us: gpu_ns / 1_000,
                    })
                })
                .collect(),
            timed_launch_count: self.timed_launches,
            untimed_launch_count: self.untimed_launches,
            gpu_steps: self.gpu_steps.clone(),
            gpu_timer_available: self.driver.gpu_timer_available(),
            gpu_sample_launch_capacity: None,
        }
    }
}

fn validate_private_window(
    args: &[Arg<'_>],
    geometry: LaunchGeometry,
    window: &LaunchWindow,
) -> HostResult<()> {
    let refuse = || {
        HostError::invalid_args("CUDA private launch window is malformed")
            .with_arg("refusal", "private_window_abi_invalid")
    };
    if window.lane_start > window.lane_end
        || window.lane_end > u64::from(u32::MAX)
        || geometry.grid[0] == 0
        || geometry.block[0] == 0
        || geometry.grid[1..] != [1, 1]
        || geometry.block[1..] != [1, 1]
        || u64::from(geometry.grid[0])
            .checked_mul(u64::from(geometry.block[0]))
            .is_none_or(|threads| threads < window.lane_end - window.lane_start)
    {
        return Err(refuse());
    }
    let mut bindings = BTreeSet::new();
    for descriptor in &window.buffers {
        let Some(Arg::Buffer {
            offset_bytes,
            span_bytes,
            ..
        }) = args.get(descriptor.binding as usize)
        else {
            return Err(refuse());
        };
        if !bindings.insert(descriptor.binding)
            || *offset_bytes != 0
            || *span_bytes == 0
            || descriptor
                .origin_bytes
                .checked_add(*span_bytes)
                .is_none_or(|end| end > descriptor.logical_bytes)
        {
            return Err(refuse());
        }
    }
    if bindings.is_empty() {
        return Err(refuse());
    }
    Ok(())
}

#[cfg(test)]
#[path = "runtime_test.rs"]
mod tests;
