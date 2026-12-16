//! [`AmdRuntime`]: an AMD HIP driver bound to radix-device-core's runtime
//! contract.
//!
//! The runtime owns what the contract demands and the driver does not know:
//! handle identity (class, kind, device, partition), the partition's one byte
//! budget, the compile cache, per-launch ids, and the mapping from driver
//! failures onto the contract's recoverable and fatal errors. It is the AMD
//! runtime's twin: the same laws over a different driver.
//!
//! **HIP has no deferred commit.** Metal batches launches into one command
//! buffer that commits at a sync; HIP enqueues each launch on the stream as it
//! is made and runs it asynchronously. Rule 9's "invisible laziness" holds all
//! the same: nothing observes completion except a read, a write, a sync, or a
//! release, and those are the only points the host waits. The stats count
//! those waits, so `command_submit_count` is one per batch the host observed
//! finish, never one per launch.
//!
//! **Fault classes decide recoverability.** A bad launch configuration, a
//! refused code object, or an unknown entry leaves the context untouched, so
//! those are `E_INVALID_ARGS` and the session carries on. An asynchronous
//! kernel fault (illegal address, assert, launch failure) leaves the context
//! unusable and loses every resident buffer, so it is `E_AMD_CONTEXT_LOST`,
//! which the session treats as fatal. The contract's recoverable
//! `E_DEVICE_KERNEL_FAULT` stays reserved for lane errors a kernel reports
//! through its status buffer, which the context survives.
//!
//! **Identity and capability.** A device is identified by its PCI bus id
//! (corroborated by the HIP UUID when the device reports one). Its
//! "compute capability" is the `gfx` IP version (`9.4` for `gfx942`), which is
//! the only version-like fact an AMD device has and is not comparable with a
//! AMD capability. The collective width is the device's wavefront size (64 on
//! gfx942, 32 on RDNA), read from the device.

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
    LaunchWindow, MappedRegion, ModuleCacheKey, ModuleId, ModuleSource, PeerEndpoint,
    PeerLinkClass, PeerSource, ReadbackToken, RuntimeStats, StreamEvent,
};

use crate::driver::{
    AmdDeviceInfo, AmdDriver, AmdError, AmdErrorClass, AmdTransferId, BufferBinding, DriverArg,
    HandleId, gfx_target,
};

const AMD_CLASS: DeviceClass = DeviceClass::Backend(DeviceBackend::Amd);

/// A AMD driver bound to at most one explicitly identified device partition.
pub struct AmdRuntime<D: AmdDriver> {
    driver: D,
    discovered: BTreeMap<PhysicalDeviceId, u32>,
    partition: Option<VirtualDevice>,
    modules: BTreeSet<u64>,
    global_buffers: BTreeMap<u64, BTreeMap<String, Vec<usize>>>,
    buffers: BTreeMap<u64, (HandleId, u64)>,
    /// Released buffers parked for reuse by exact byte length (the
    /// steady-loop allocation promise; see
    /// `docs/design/allocation-and-memory-lifecycle.md`).
    pool: BufferPool<HandleId>,
    /// The next runtime-local buffer id. Buffer ids are runtime-local so a
    /// pooled buffer comes back under a fresh id: a released id can never
    /// launch or be read back, even though its memory is reused.
    next_id: u64,
    module_cache: BTreeMap<ModuleCacheKey, u64>,
    next_launch: u64,
    pending_readbacks: BTreeMap<ReadbackToken, (AmdTransferId, u64)>,
    pending_launches: Vec<LaunchId>,
    pending_entries: Vec<String>,
    /// Cumulative `(launches, timed_launches, gpu_ns)` attributed to each entry.
    entry_gpu: BTreeMap<String, (u64, u64, u64)>,
    timed_launches: u64,
    untimed_launches: u64,
    gpu_busy_ns: u64,
    gpu_steps: Vec<GpuStepStats>,
    allocated_bytes: u64,
    peak_allocated_bytes: u64,
    h2d_bytes: u64,
    d2h_bytes: u64,
    /// Set when an asynchronous kernel fault poisoned the context. Every
    /// resident buffer died with it, so later calls fail with the same code
    /// and a release only drops bookkeeping.
    lost: Option<AmdError>,
}

impl<D: AmdDriver> AmdRuntime<D> {
    /// Wrap an injectable AMD driver. Discovery and partition binding are
    /// explicit, so nothing touches the device until they run.
    pub fn new(driver: D) -> Self {
        Self {
            driver,
            discovered: BTreeMap::new(),
            partition: None,
            modules: BTreeSet::new(),
            global_buffers: BTreeMap::new(),
            buffers: BTreeMap::new(),
            pool: BufferPool::default(),
            next_id: 1,
            module_cache: BTreeMap::new(),
            next_launch: 1,
            pending_readbacks: BTreeMap::new(),
            pending_launches: Vec::new(),
            pending_entries: Vec::new(),
            entry_gpu: BTreeMap::new(),
            timed_launches: 0,
            untimed_launches: 0,
            gpu_busy_ns: 0,
            gpu_steps: Vec::new(),
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            h2d_bytes: 0,
            d2h_bytes: 0,
            lost: None,
        }
    }

    fn open(&self) -> HostResult<&VirtualDevice> {
        self.partition
            .as_ref()
            .ok_or_else(|| HostError::internal("no AMD partition is open"))
    }

    /// Map a driver failure onto the contract. The class, never the raw
    /// driver result, decides whether the session survives.
    fn host_error(error: &AmdError) -> HostError {
        let message = error.message.clone();
        let host = match error.class {
            AmdErrorClass::OutOfMemory => HostError::device_out_of_memory(0, 0),
            AmdErrorClass::Rejected => HostError::invalid_args(message),
            AmdErrorClass::InvalidHandle => HostError::device_invalid_handle(message),
            AmdErrorClass::Unsupported => HostError::device_unsupported(message),
            AmdErrorClass::UnsupportedNotYet => HostError::device_not_yet(message),
            AmdErrorClass::Unavailable | AmdErrorClass::ContextLost | AmdErrorClass::Driver => {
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
    fn wait_error(&mut self, error: &AmdError) -> HostError {
        self.note_loss(error);
        Self::attribute(Self::host_error(error), &self.pending_launches)
    }

    fn note_loss(&mut self, error: &AmdError) {
        if error.class == AmdErrorClass::ContextLost && self.lost.is_none() {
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
                message: format!("the AMD context was lost earlier: {}", fault.message),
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
            .ok_or_else(|| HostError::internal("AMD partition has no physical binding"))?;
        if handle.class != AMD_CLASS
            || handle.kind != kind
            || handle.device != *device
            || handle.partition != partition.partition_id()
        {
            return Err(HostError::device_invalid_handle(
                "AMD handle identity, partition, backend, or kind mismatch",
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
                    "AMD handle {} is unknown or released",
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
            .ok_or_else(|| HostError::invalid_args(format!("AMD buffer {what} is out of range")))
    }

    fn handle(&self, id: u64, kind: DeviceHandleKind) -> HostResult<DeviceHandle> {
        let partition = self.open()?;
        Ok(DeviceHandle {
            class: AMD_CLASS,
            kind,
            id,
            device: partition
                .bound_device()
                .ok_or_else(|| HostError::internal("AMD partition has no physical binding"))?
                .clone(),
            partition: partition.partition_id(),
        })
    }

    /// Every blocking call that returns successfully has retired the queue.
    fn retire(&mut self) {
        if self.pending_launches.is_empty() {
            return;
        }
        let step = self.driver.last_step_gpu_timing();
        let mut step_busy_ns = 0_u64;
        let mut step_timed_launches = 0_u64;
        for (index, (entry, _launch)) in self
            .pending_entries
            .iter()
            .zip(&self.pending_launches)
            .enumerate()
        {
            let timing = step
                .as_ref()
                .and_then(|step| step.launches.get(index))
                .copied()
                .flatten();
            let totals = self.entry_gpu.entry(entry.clone()).or_default();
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
        let launch_count = u64::try_from(self.pending_launches.len()).unwrap_or(u64::MAX);
        let wall_ns = step.as_ref().and_then(|step| step.wall_ns);
        let idle_ns = (step_timed_launches == launch_count)
            .then(|| wall_ns.map(|wall| wall.saturating_sub(step_busy_ns)))
            .flatten();
        self.gpu_steps.push(GpuStepStats {
            launches: launch_count,
            timed_launches: step_timed_launches,
            gpu_busy_ns: step_busy_ns,
            wall_ns,
            idle_ns,
        });
        self.gpu_busy_ns = self.gpu_busy_ns.saturating_add(step_busy_ns);
        self.pending_launches.clear();
        self.pending_entries.clear();
    }

    /// The discovery row for one probed device. A device that could not be
    /// fully probed is `Degraded`, never described with zeros, so the
    /// registry refuses it loudly.
    fn discovery_entry(info: &AmdDeviceInfo) -> DeviceDiscoveryEntry {
        let identity = if info.pci_bus_id.is_empty() {
            PhysicalDeviceId::amd(format!("unknown-{}", info.ordinal), None)
        } else {
            PhysicalDeviceId::amd(
                info.pci_bus_id.clone(),
                (!info.uuid.is_empty()).then(|| info.uuid.clone()),
            )
        };
        // The gfx IP version stands in for a compute capability. A device
        // whose architecture name does not parse has none to report, which is
        // a degraded probe, not a zero.
        let target = gfx_target(&info.gcn_arch);
        let degraded = info.degraded.clone().or_else(|| {
            target
                .is_none()
                .then(|| format!("gfx architecture `{}` is not recognised", info.gcn_arch))
        });
        let version = info.driver_version;
        DeviceDiscoveryEntry {
            ordinal: DeviceOrdinal::new(info.ordinal),
            identity,
            device_model: (!info.name.is_empty()).then(|| info.name.clone()),
            capabilities: DeviceCapabilities {
                compute_capability: ComputeCapability {
                    major: target.as_ref().map_or(0, |target| target.major),
                    minor: target.as_ref().map_or(0, |target| target.minor),
                },
                // Compute units play the role of streaming multiprocessors.
                sm_count: info.compute_units,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: info.max_threads_per_block,
                workgroup_shared_memory_min_bytes: info.shared_memory_min_bytes,
                workgroup_shared_memory_max_bytes: info.shared_memory_max_bytes,
                // The wavefront width, 64 on CDNA and 32 on RDNA: read, never
                // assumed.
                collective_width: info.warp_size,
                unified_memory: info.integrated,
            },
            memory: DeviceMemory {
                tool_report_total_mib: None,
                api_total_bytes: info.total_bytes,
                // hipMemGetInfo needs a current device; discovery-time AMD
                // knows the total only.
                available_bytes: None,
            },
            health: degraded.map_or(DeviceHealth::Healthy, DeviceHealth::Degraded),
            health_generation: DeviceHealthGeneration::initial(),
            probe_provenance: ProbeProvenance {
                probe: "hipGetDeviceCount + hipGetDeviceProperties".into(),
                tool_versions: format!(
                    "HIP runtime {}.{}.{}",
                    version / 10_000_000,
                    (version / 100_000) % 100,
                    version % 100_000
                ),
            },
        }
    }

    /// Resolve one buffer argument to a driver binding, validating that the
    /// handle is live and the view stays within its allocation.
    fn bind_buffer(&self, id: u64, offset: u64, span: u64) -> HostResult<DriverArg<'static>> {
        let (handle, len) = self.buffers.get(&id).copied().ok_or_else(|| {
            HostError::device_invalid_handle(format!("AMD handle {id} is not a live buffer"))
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
                HostError::device_invalid_handle(format!("AMD handle {id} is not a live buffer"))
            })
    }

    /// The next runtime-local buffer id.
    fn mint_buffer_id(&mut self) -> HostResult<u64> {
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("AMD buffer id space exhausted"))?;
        Ok(id)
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

impl<D: AmdDriver> DeviceRuntime for AmdRuntime<D> {
    fn class(&self) -> DeviceClass {
        AMD_CLASS
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        let devices = self
            .driver
            .discover()
            .map_err(|error| Self::host_error(&error))?;
        let entries: Vec<_> = devices.iter().map(Self::discovery_entry).collect();
        self.discovered = entries
            .iter()
            .map(|entry| (entry.identity.clone(), entry.ordinal.get()))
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
            return Err(HostError::internal("exactly one AMD partition per runtime")
                .with_arg("reason", "partition_already_open"));
        }
        let identity = partition.bound_device().ok_or_else(|| {
            HostError::invalid_args("AMD partition has no physical device identity")
        })?;
        if identity.class() != AMD_CLASS {
            return Err(HostError::invalid_args(format!(
                "partition identity {identity} is not a AMD device"
            )));
        }
        let Some(&ordinal) = self.discovered.get(identity) else {
            return Err(HostError::invalid_args(format!(
                "AMD partition identity {identity} was not explicitly discovered"
            )));
        };
        if self
            .driver
            .bound_ordinal()
            .is_some_and(|bound| bound != ordinal)
        {
            return Err(HostError::invalid_args(format!(
                "AMD driver is bound to a different device than {identity}"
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
                "AMD module entries must be nonempty and unique",
            ));
        }
        let loaded = self
            .driver
            .load_module(source.source(), source.entries())
            .map_err(|error| Self::host_error(&error))?;
        if let Ok(object) = crate::codeobject::parse(source.source()) {
            self.global_buffers
                .insert(loaded.id.0, object.global_buffers);
        }
        self.modules.insert(loaded.id.0);
        self.module_cache.insert(key, loaded.id.0);
        Ok(ModuleId::new(loaded.id.0))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        let budget = self.open()?.budget().bytes();
        self.alive()?;
        // A parked buffer of this exact length backs no live handle and holds
        // its device memory already, so handing it out moves no driver call —
        // the steady kernel loop lives on this path.
        if let Some(driver) = self.pool.take(len_bytes) {
            let id = self.mint_buffer_id()?;
            self.buffers.insert(id, (driver, len_bytes));
            self.allocated_bytes += len_bytes;
            self.peak_allocated_bytes = self.peak_allocated_bytes.max(self.allocated_bytes);
            return self.handle(id, DeviceHandleKind::Buffer { len_bytes });
        }
        // The driver must hand us new memory: give parked buffers back
        // (largest first, as real releases) until the demand fits the budget.
        let live_plus_need = self.allocated_bytes.saturating_add(len_bytes);
        let driver = &mut self.driver;
        self.pool
            .evict_for(live_plus_need, budget, &mut |_, handle| {
                driver
                    .release(handle)
                    .map_err(|error| Self::host_error(&error))
            })?;
        let total = self
            .allocated_bytes
            .checked_add(len_bytes)
            .filter(|total| *total <= budget)
            .ok_or_else(|| HostError::device_out_of_memory(len_bytes, budget))?;
        let id = self.driver.alloc(len_bytes).map_err(|error| {
            if error.class == AmdErrorClass::OutOfMemory {
                HostError::device_out_of_memory(len_bytes, budget)
            } else {
                Self::host_error(&error)
            }
        })?;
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
                        "AMD readback returned {} bytes; expected {expected_len}",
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
                "AMD handle {} is not a live module",
                module.get()
            )));
        }
        let id = self.next_launch;
        self.next_launch = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("AMD launch id space exhausted"))?;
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

        // The dispatcher patches inline blocks per partition before launch. Global
        // pointer arguments need stream-ordered device storage, unlike by-value words.
        let pointers = self
            .global_buffers
            .get(&module.get())
            .and_then(|entries| entries.get(entry))
            .cloned()
            .unwrap_or_default();
        let mut temporary = Vec::new();
        let prepared = (|| {
            let mut driver_args = Vec::with_capacity(args.len());
            for (index, arg) in args.iter().enumerate() {
                let arg = match arg {
                    Arg::Buffer {
                        id,
                        offset_bytes,
                        span_bytes,
                    } => self.bind_buffer(*id, *offset_bytes, *span_bytes)?,
                    Arg::Bytes(bytes) if pointers.contains(&index) => {
                        if bytes.is_empty() {
                            return Err(HostError::invalid_args(
                                "AMD pointer-backed argument is empty",
                            ));
                        }
                        let handle = self.alloc(bytes.len() as u64)?;
                        temporary.push(handle.clone());
                        self.write_async(handle.clone(), 0, bytes)?;
                        self.bind_buffer(handle.id, 0, bytes.len() as u64)?
                    }
                    Arg::Bytes(bytes) => DriverArg::Bytes(bytes),
                };
                driver_args.push(arg);
            }
            Ok::<_, HostError>(driver_args)
        })();
        let driver_args = match prepared {
            Ok(args) => args,
            Err(mut error) => {
                for handle in temporary {
                    if let Err(cleanup) = self.release(handle) {
                        error = error.with_arg("cleanup_error", cleanup.code);
                    }
                }
                return Err(Self::attribute(error, &[launch_id]));
            }
        };

        let submitted = self.driver.launch(
            HandleId(module.get()),
            entry,
            &driver_args,
            geometry.grid,
            geometry.block,
        );
        let mut cleanup_error = None;
        for handle in temporary {
            if let Err(error) = self.release(handle) {
                cleanup_error = Some(error);
            }
        }
        if let Err(error) = submitted {
            // A rejected launch changed nothing. A lost context fails every
            // queued launch with it, so those are attributed too.
            let mut attributed = vec![launch_id];
            if error.class == AmdErrorClass::ContextLost {
                attributed.splice(0..0, self.pending_launches.iter().copied());
                self.note_loss(&error);
            }
            return Err(Self::attribute(Self::host_error(&error), &attributed));
        }
        self.pending_launches.push(launch_id);
        self.pending_entries.push(entry.to_owned());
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
                "AMD handle {} is unknown or released",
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
                self.global_buffers.remove(&handle.id);
                self.module_cache.retain(|_, id| *id != handle.id);
            }
            DeviceHandleKind::Buffer { .. } => {
                let Some((driver, len_bytes)) = self.buffers.remove(&handle.id) else {
                    return Err(HostError::device_invalid_handle(format!(
                        "AMD handle {} is unknown or released",
                        handle.id
                    )));
                };
                self.allocated_bytes -= len_bytes;
                // Park for reuse instead of freeing (a lost context already
                // took the memory): clear first, stream-ordered after the
                // launches that used it, so a reused allocation reads exactly
                // like a fresh one; the budget evicts it for real if its
                // memory is later needed.
                if self.lost.is_none()
                    && let Err(error) = self.driver.clear(driver)
                {
                    // A buffer whose clear failed must not be parked dirty;
                    // free it for real and surface the clear failure. The
                    // free's own failure is carried as an argument so it is
                    // not lost, but it never replaces the clear's code.
                    let freed = self.driver.release(driver);
                    let error = self.wait_error(&error);
                    return Err(match freed {
                        Ok(()) => error,
                        Err(free) => error.with_arg("free_error", self.wait_error(&free).code),
                    });
                }
                if self.lost.is_none() {
                    self.pool.park(len_bytes, driver);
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
                .entry_gpu
                .iter()
                .map(
                    |(entry, (launches, timed_launches, gpu_ns))| EntryGpuStats {
                        entry: entry.clone(),
                        launches: *launches,
                        timed_launches: *timed_launches,
                        gpu_ns: *gpu_ns,
                        gpu_us: *gpu_ns / 1_000,
                    },
                )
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
        HostError::invalid_args("AMD private launch window is malformed")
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
