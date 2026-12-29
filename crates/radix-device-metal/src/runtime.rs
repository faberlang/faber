//! Binding from the C1-a Metal driver to radix-device-core's runtime contract.
use crate::{
    BufferBinding, DriverArg, HandleId, MetalDeviceInfo, MetalDriver, MetalError,
    E_METAL_OUT_OF_MEMORY,
};
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::buffer_pool::BufferPool;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId};
use radix_device_core::discovery::{
    DeviceCapabilities, DeviceDiscoveryEntry, DeviceDiscoverySnapshot, DeviceHealth, DeviceMemory,
    DtypeSurface, ProbeProvenance,
};
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::VirtualDevice;
use radix_device_core::runtime::{
    Arg, DeviceRuntime, EntryGpuStats, LaunchGeometry, LaunchId, LaunchWindow, MappedRegion,
    ModuleCacheKey, ModuleId, ModuleSource, PeerCopyStats, RuntimeStats, ShareLaunch,
    BUFFER_BINDING_ALIGNMENT_BYTES,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

/// A buffer parked in the pool. `Dirty` still has to be cleared before its
/// next reuse reads like a fresh allocation; `Clean` reads zeros already
/// (a fresh allocation the runtime never dirtied, or one the take cleared).
enum Parked {
    Clean(HandleId),
    Dirty(HandleId),
}

/// How an allocation obtained its memory. Every provenance reads zeros at
/// birth; only [`BufferProvenance::ReusedDirty`] needed a clear on the way
/// out of the pool.
enum BufferProvenance {
    /// A brand-new driver allocation.
    Fresh,
    /// A parked buffer that was parked clean.
    Clean,
    /// A parked dirty buffer, cleared by the take.
    ReusedDirty,
}

/// A Metal driver bound to one discovered device with a shared allocation owner.
pub struct MetalRuntime<D: MetalDriver> {
    driver: D,
    discovered: BTreeMap<PhysicalDeviceId, DeviceOrdinal>,
    partition: Option<VirtualDevice>,
    budget_bytes: u64,
    modules: BTreeMap<u64, HandleId>,
    buffers: BTreeMap<u64, (HandleId, u64)>,
    /// Released buffers parked for reuse by exact byte length (the
    /// steady-loop allocation promise; see
    /// `docs/design/allocation-and-memory-lifecycle.md`). The payload
    /// records whether the buffer still has to be cleared before its next
    /// reuse reads like a fresh allocation.
    pool: BufferPool<Parked>,
    /// Live buffers the runtime has dirtied since they became live: a host
    /// write filled them, or a launch bound them (a kernel may write its
    /// buffer arguments). A live buffer absent here reads zeros, so its
    /// release parks [`Parked::Clean`] and its reuse needs no clear.
    dirty: BTreeSet<u64>,
    module_cache: BTreeMap<ModuleCacheKey, u64>,
    next_id: u64,
    next_launch: u64,
    /// Encoded launches awaiting commit/settle, pairing `(LaunchId, entry_id)`
    /// in one vector so launch IDs and entry timing slots can never diverge.
    pending: Vec<(LaunchId, usize)>,
    entry_ids: BTreeMap<String, usize>,
    /// Cumulative `(launches, timed_launches, gpu_us)` attributed to each entry.
    entry_gpu_totals: Vec<(u64, u64, u64)>,
    timed_launches: u64,
    untimed_launches: u64,
    allocated_bytes: u64,
    peak_allocated_bytes: u64,
    h2d_bytes: u64,
    d2h_bytes: u64,
    submit_count: u64,
    wait_count: u64,
    blocking_wait_ns: u64,
    live_modules: u64,
    live_buffers: u64,
    buffer_peak: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

impl<D: MetalDriver> MetalRuntime<D> {
    /// Wrap an injectable Metal driver. Discovery and partition binding are explicit.
    pub fn new(driver: D) -> Self {
        Self {
            driver,
            discovered: BTreeMap::new(),
            partition: None,
            budget_bytes: 0,
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            dirty: BTreeSet::new(),
            pool: BufferPool::default(),
            module_cache: BTreeMap::new(),
            next_id: 1,
            next_launch: 1,
            pending: Vec::new(),
            entry_ids: BTreeMap::new(),
            entry_gpu_totals: Vec::new(),
            timed_launches: 0,
            untimed_launches: 0,
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            h2d_bytes: 0,
            d2h_bytes: 0,
            submit_count: 0,
            wait_count: 0,
            blocking_wait_ns: 0,
            live_modules: 0,
            live_buffers: 0,
            buffer_peak: None,
        }
    }

    /// Attach a per-runtime high-water counter for live logical buffers.
    pub fn with_buffer_peak(mut self, peak: std::sync::Arc<std::sync::atomic::AtomicU64>) -> Self {
        self.buffer_peak = Some(peak);
        self
    }

    fn record_buffer_peak(&self) {
        if let Some(peak) = &self.buffer_peak {
            peak.fetch_max(self.live_buffers, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Test seam: the injected driver, for knobs with no runtime contract.
    pub fn driver_mut(&mut self) -> &mut D {
        &mut self.driver
    }

    fn host_error(error: MetalError) -> HostError {
        if error.code == E_METAL_OUT_OF_MEMORY {
            HostError::device_out_of_memory(0, 0)
        } else if error.code == crate::E_METAL_INVALID_HANDLE {
            HostError::device_invalid_handle(error.to_string())
        } else if error.code == crate::E_METAL_COMPILE {
            // Like CUDA's and AMD's rejected module: the source was refused and the device is
            // intact, so the session survives and the caller may compile another module.
            HostError::invalid_args(error.to_string())
        } else {
            HostError::internal(error.to_string())
        }
    }

    fn open(&self) -> HostResult<&VirtualDevice> {
        self.partition
            .as_ref()
            .ok_or_else(|| HostError::internal("no Metal partition is open"))
    }

    /// Check the partition a launch resolves against: an open partition and a
    /// physical binding. A launch resolves handles without minting one, so it
    /// checks these once instead of through [`Self::handle`] per handle.
    fn resolve_partition(&self) -> HostResult<()> {
        let partition = self.open()?;
        partition
            .bound_device()
            .ok_or_else(|| HostError::internal("Metal partition has no physical binding"))?;
        Ok(())
    }

    fn validate_handle(&self, handle: &DeviceHandle, kind: DeviceHandleKind) -> HostResult<()> {
        let partition = self.open()?;
        let device = partition
            .bound_device()
            .ok_or_else(|| HostError::internal("Metal partition has no physical binding"))?;
        if handle.class != DeviceClass::Backend(DeviceBackend::Metal)
            || handle.kind != kind
            || handle.device != *device
            || handle.partition != partition.partition_id()
        {
            return Err(HostError::device_invalid_handle(
                "Metal handle identity, partition, backend, or kind mismatch",
            ));
        }
        Ok(())
    }

    fn driver_id(&self, handle: &DeviceHandle, kind: DeviceHandleKind) -> HostResult<HandleId> {
        self.validate_handle(handle, kind)?;
        let id = match kind {
            DeviceHandleKind::Module => self.modules.get(&handle.id),
            DeviceHandleKind::Buffer { .. } => self.buffers.get(&handle.id).map(|entry| &entry.0),
        };
        id.copied().ok_or_else(|| {
            HostError::device_invalid_handle(format!(
                "Metal handle {} is unknown or released",
                handle.id
            ))
        })
    }

    fn mint(&mut self) -> HostResult<u64> {
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("Metal runtime id space exhausted"))?;
        Ok(id)
    }

    fn handle(&self, id: u64, kind: DeviceHandleKind) -> HostResult<DeviceHandle> {
        let partition = self.open()?;
        Ok(DeviceHandle {
            class: DeviceClass::Backend(DeviceBackend::Metal),
            kind,
            id,
            device: partition
                .bound_device()
                .ok_or_else(|| HostError::internal("Metal partition has no physical binding"))?
                .clone(),
            partition: partition.partition_id(),
        })
    }

    fn intern_entry(&mut self, entry: &str) -> usize {
        if let Some(id) = self.entry_ids.get(entry) {
            return *id;
        }
        let id = self.entry_gpu_totals.len();
        self.entry_ids.insert(entry.to_owned(), id);
        self.entry_gpu_totals.push((0, 0, 0));
        id
    }

    fn flush_stats(&mut self) {
        let counters = self.driver.counters();
        let committed = counters.command_submits > self.submit_count;
        self.submit_count = counters.command_submits;
        self.wait_count = counters.blocking_waits;
        self.blocking_wait_ns = counters.blocking_wait_ns;
        if committed && !self.pending.is_empty() {
            let gpu_times = self.driver.last_step_gpu_times();
            // Metal resolves samples from slot zero; a short vector is the
            // successfully sampled launch prefix. Excess samples violate the
            // current command buffer's contract and may be stale.
            let sampled_count = if gpu_times.len() <= self.pending.len() {
                gpu_times.len()
            } else {
                0
            };
            for (index, (_, entry_id)) in self.pending.iter().enumerate() {
                let row = &mut self.entry_gpu_totals[*entry_id];
                row.0 = row.0.saturating_add(1);
                if let Some((_, gpu_us)) = (index < sampled_count)
                    .then(|| gpu_times.get(index))
                    .flatten()
                {
                    row.1 = row.1.saturating_add(1);
                    row.2 = row.2.saturating_add(*gpu_us);
                }
            }
            self.timed_launches = self.timed_launches.saturating_add(sampled_count as u64);
            self.untimed_launches = self
                .untimed_launches
                .saturating_add((self.pending.len() - sampled_count) as u64);
            self.pending.clear();
        }
    }

    fn attribute_error(&self, error: MetalError) -> HostError {
        let launches: Vec<LaunchId> = self.pending.iter().map(|(id, _)| *id).collect();
        Self::attribute_ids(Self::host_error(error), &launches)
    }

    fn attribute_ids(mut error: HostError, launches: &[LaunchId]) -> HostError {
        error.launch_ids = launches.to_vec();
        error
    }

    fn discovery_entry(info: MetalDeviceInfo, ordinal: u32) -> DeviceDiscoveryEntry {
        let tensor_ops = crate::MetalTensorOps::probe(info.macos_major, info.apple_gpu_family);
        DeviceDiscoveryEntry {
            ordinal: DeviceOrdinal::new(ordinal),
            identity: PhysicalDeviceId::metal(info.registry_id.to_string()),
            device_model: Some(info.name),
            capabilities: DeviceCapabilities {
                compute_capability: tensor_ops.compute_capability(),
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: info.max_threads_per_workgroup,
                workgroup_shared_memory_min_bytes: info.workgroup_shared_memory_min_bytes,
                workgroup_shared_memory_max_bytes: info.workgroup_shared_memory_max_bytes,
                collective_width: info.collective_width,
                unified_memory: info.unified_memory,
            },
            memory: DeviceMemory {
                tool_report_total_mib: None,
                api_total_bytes: info.api_total_bytes,
                // Metal's api_total_bytes IS the recommended working set, so
                // the same number is the availability report.
                available_bytes: Some(info.api_total_bytes),
            },
            health: DeviceHealth::Healthy,
            health_generation: DeviceHealthGeneration::initial(),
            probe_provenance: ProbeProvenance {
                probe: "Metal device enumeration".into(),
                tool_versions: "Metal device capability and memory queries".into(),
            },
        }
    }

    /// Resolve one buffer argument to a driver binding, marking the buffer
    /// dirty (a kernel may write any buffer it is bound to). The binding
    /// invariant is enforced here so a caller that bypasses `DeviceSession`
    /// is refused before anything is encoded. The allocation base is at
    /// least 16-byte aligned (`MTLBuffer.contents`; pinned by
    /// `tests/metal_binding_alignment.rs`), so an aligned offset makes the
    /// whole binding aligned.
    fn bind_buffer(
        &mut self,
        id: u64,
        offset_bytes: u64,
        span_bytes: u64,
    ) -> HostResult<DriverArg<'static>> {
        if !offset_bytes.is_multiple_of(BUFFER_BINDING_ALIGNMENT_BYTES) {
            return Err(HostError::invalid_args(format!(
                "launch binds byte offset {offset_bytes}, which is not a multiple \
                 of {BUFFER_BINDING_ALIGNMENT_BYTES}: bind an aligned base and pass \
                 the residual as an inline uniform"
            )));
        }
        let driver = self
            .buffers
            .get(&id)
            .map(|(driver, _)| *driver)
            .ok_or_else(|| {
                HostError::device_invalid_handle(format!(
                    "Metal handle {id} is unknown or released"
                ))
            })?;
        self.dirty.insert(id);
        Ok(DriverArg::Buffer(BufferBinding {
            handle: driver,
            offset: offset_bytes,
            span: span_bytes,
        }))
    }

    /// Take a parked buffer of exactly `len_bytes`, if one is parked,
    /// clearing it when it was parked dirty and reporting how its memory
    /// was obtained. `zero_on_device` selects `clear_on_device` for that
    /// clear (`alloc_zeroed`'s device fill is ordered after anything
    /// already encoded; the host blit is not). A buffer cleared here is
    /// clean from then on, so releasing it parks [`Parked::Clean`].
    ///
    /// # Errors
    ///
    /// The clear's error. The buffer is freed for real first, and the
    /// free's own failure is carried on the clear's error as `release_error`
    /// so it is not lost but never replaces the clear's code.
    fn take_parked(
        &mut self,
        len_bytes: u64,
        zero_on_device: bool,
    ) -> HostResult<Option<(HandleId, BufferProvenance)>> {
        let Some(parked) = self.pool.take(len_bytes) else {
            return Ok(None);
        };
        let (driver, provenance) = match parked {
            Parked::Clean(driver) => (driver, BufferProvenance::Clean),
            Parked::Dirty(driver) => {
                let cleared = if zero_on_device {
                    self.driver
                        .clear_on_device(driver)
                        .map_err(Self::host_error)
                } else {
                    self.driver.clear(driver).map_err(Self::host_error)
                };
                if let Err(error) = cleared {
                    // The buffer must not leak; its release failure is
                    // carried on the clear's error rather than replacing it.
                    let freed = self.driver.release(driver).map_err(Self::host_error);
                    return Err(match freed {
                        Ok(()) => error,
                        Err(free) => error.with_arg("release_error", free.code),
                    });
                }
                (driver, BufferProvenance::ReusedDirty)
            }
        };
        Ok(Some((driver, provenance)))
    }

    /// The allocation body shared by `alloc` and `alloc_zeroed`, returning
    /// the handle and how its memory was obtained so `alloc_zeroed` can
    /// skip a clear that the take already made redundant.
    fn alloc_inner(
        &mut self,
        len_bytes: u64,
        zero_on_device: bool,
    ) -> HostResult<(DeviceHandle, BufferProvenance)> {
        let budget = self.open().map(|_| self.budget_bytes)?;
        // A parked buffer of this exact length backs no live handle and holds
        // its device memory already, so handing it out moves no driver call —
        // the steady kernel loop lives on this path. Its clear, when it was
        // parked dirty, happens here: a release never encodes a clear into a
        // caller's serial compute encoder.
        if let Some((driver, provenance)) = self.take_parked(len_bytes, zero_on_device)? {
            let id = self.mint()?;
            self.buffers.insert(id, (driver, len_bytes));
            self.allocated_bytes += len_bytes;
            self.peak_allocated_bytes = self.peak_allocated_bytes.max(self.allocated_bytes);
            self.live_buffers += 1;
            self.record_buffer_peak();
            let handle = self.handle(id, DeviceHandleKind::Buffer { len_bytes })?;
            return Ok((handle, provenance));
        }
        // The driver must hand us new memory: give parked buffers back
        // (largest first, as real releases) until the demand fits the budget.
        let live_plus_need = self.allocated_bytes.saturating_add(len_bytes);
        let driver = &mut self.driver;
        self.pool
            .evict_for(live_plus_need, budget, &mut |_, parked| {
                // Evicting makes no clear call: the buffer is freed as it
                // lies, clean or dirty.
                let handle = match parked {
                    Parked::Clean(handle) | Parked::Dirty(handle) => handle,
                };
                driver.release(handle).map_err(Self::host_error)
            })?;
        let total = self
            .allocated_bytes
            .checked_add(len_bytes)
            .filter(|total| *total <= budget)
            .ok_or_else(|| HostError::device_out_of_memory(len_bytes, budget))?;
        let size = usize::try_from(len_bytes)
            .map_err(|_| HostError::device_out_of_memory(len_bytes, budget))?;
        let driver = self.driver.alloc(size).map_err(Self::host_error)?;
        let id = self.mint()?;
        self.buffers.insert(id, (driver, len_bytes));
        self.allocated_bytes = total;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(total);
        self.live_buffers += 1;
        self.record_buffer_peak();
        let handle = self.handle(id, DeviceHandleKind::Buffer { len_bytes })?;
        Ok((handle, BufferProvenance::Fresh))
    }
}

/// Whether dropping runtimes report their driver counters. Set explicitly by
/// the product layer from the `faber run` debug flag; off by default.
static REPORT_COUNTERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable or disable the driver-counter report printed when a runtime drops.
pub fn set_report_counters(enabled: bool) {
    REPORT_COUNTERS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a dropping runtime prints its driver counters.
pub fn report_counters_enabled() -> bool {
    REPORT_COUNTERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Driver counters are printed once, when the runtime is dropped, if the
/// caller enabled them with [`set_report_counters`] (the `--stats` JSON has no
/// device section).
impl<D: MetalDriver> Drop for MetalRuntime<D> {
    fn drop(&mut self) {
        if !report_counters_enabled() {
            return;
        }
        let c = self.driver.counters();
        eprintln!(
            "metal-counters: launches={} command_submits={} blocking_waits={} blocking_wait_ms={:.3} buffer_allocations={} buffer_releases={}",
            c.launches,
            c.command_submits,
            c.blocking_waits,
            c.blocking_wait_ns as f64 / 1e6,
            c.buffer_allocations,
            c.buffer_releases
        );
    }
}

impl<D: MetalDriver> DeviceRuntime for MetalRuntime<D> {
    fn class(&self) -> DeviceClass {
        DeviceClass::Backend(DeviceBackend::Metal)
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.driver.set_gpu_timing(enabled);
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        let report = self.driver.discover().map_err(Self::host_error)?;
        let entries: Vec<_> = report
            .devices
            .into_iter()
            .zip(0u32..)
            .map(|(info, i)| Self::discovery_entry(info, i))
            .collect();
        self.discovered = entries
            .iter()
            .map(|entry| (entry.identity.clone(), entry.ordinal))
            .collect();
        let nanos = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        )
        .unwrap_or(u64::MAX);
        Ok(DeviceDiscoverySnapshot::from_enumerated(nanos, entries))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        if self.partition.is_some() {
            return Err(HostError::internal(
                "exactly one Metal partition per runtime",
            ));
        }
        let identity = partition.bound_device().ok_or_else(|| {
            HostError::invalid_args("Metal partition has no physical device identity")
        })?;
        if identity.class() != DeviceClass::Backend(DeviceBackend::Metal)
            || !self.discovered.contains_key(identity)
        {
            return Err(HostError::invalid_args(format!(
                "Metal partition identity {identity} was not explicitly discovered"
            )));
        }
        if self
            .driver
            .selected_registry_id()
            .is_some_and(|id| *identity != PhysicalDeviceId::metal(id.to_string()))
        {
            return Err(HostError::invalid_args(format!(
                "Metal driver is bound to a different registry identity than {identity}"
            )));
        }
        self.partition = Some(partition.clone());
        self.budget_bytes = partition.budget().bytes();
        Ok(())
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if self.partition.is_some() {
            return Err(HostError::internal(
                "exactly one Metal partition per runtime",
            ));
        }
        if partitions.is_empty() {
            return Err(HostError::invalid_args("zero partitions requested"));
        }

        let mut ids = BTreeSet::new();
        let mut budget_bytes = 0_u64;
        let mut identity: Option<PhysicalDeviceId> = None;
        for partition in partitions {
            if partition.class() != DeviceClass::Backend(DeviceBackend::Metal) {
                return Err(HostError::invalid_args(format!(
                    "partition is a {} partition, not metal",
                    partition.class()
                )));
            }
            let bound_device = partition
                .bound_device()
                .ok_or_else(|| HostError::invalid_args("partition binds no physical device"))?;
            if bound_device.class() != DeviceClass::Backend(DeviceBackend::Metal)
                || !self.discovered.contains_key(bound_device)
            {
                return Err(HostError::invalid_args(format!(
                    "Metal partition identity {bound_device} was not explicitly discovered"
                )));
            }
            if self
                .driver
                .selected_registry_id()
                .is_some_and(|id| *bound_device != PhysicalDeviceId::metal(id.to_string()))
            {
                return Err(HostError::invalid_args(format!(
                    "Metal driver is bound to a different registry identity than {bound_device}"
                )));
            }
            if identity.as_ref().is_some_and(|first| first != bound_device) {
                return Err(HostError::invalid_args(
                    "Metal partitions must bind the same physical device",
                ));
            }
            identity.get_or_insert_with(|| bound_device.clone());

            if !ids.insert(partition.partition_id()) {
                return Err(HostError::invalid_args(format!(
                    "partition {} is named twice",
                    partition.partition_id()
                )));
            }
            budget_bytes = budget_bytes
                .checked_add(partition.budget().bytes())
                .ok_or_else(|| HostError::invalid_args("Metal partition budgets overflow"))?;
        }

        self.partition = Some(partitions[0].clone());
        self.budget_bytes = budget_bytes;
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.open()?;
        let key = source.cache_key();
        if let Some(id) = self.module_cache.get(&key) {
            return Ok(ModuleId::new(*id));
        }
        let entries: BTreeSet<_> = source.entries().iter().cloned().collect();
        if entries.len() != source.entries().len() || entries.is_empty() {
            return Err(HostError::invalid_args(
                "Metal module entries must be nonempty and unique",
            ));
        }
        let parsed = crate::msl_kernel_entry_names(
            std::str::from_utf8(source.source())
                .map_err(|_| HostError::invalid_args("Metal source is not UTF-8"))?,
        )
        .ok_or_else(|| HostError::invalid_args("Metal source contains no kernel entry"))?;
        if parsed.into_iter().collect::<BTreeSet<_>>() != entries {
            return Err(HostError::invalid_args(
                "declared Metal entries do not match source kernel entries",
            ));
        }
        let driver = self
            .driver
            .load_module(source.source())
            .map_err(Self::host_error)?;
        let id = self.mint()?;
        self.modules.insert(id, driver);
        self.module_cache.insert(key, id);
        self.live_modules += 1;
        Ok(ModuleId::new(id))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.alloc_inner(len_bytes, false).map(|(handle, _)| handle)
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        self.open()?;
        Err(HostError::device_not_yet(
            "wrap_mapped is unsupported until the core-norma fs leaf lands (decision 1)",
        ))
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        // The take clears a dirty reuse exactly once — with the device-side
        // blit, ordered after anything already encoded — and a fresh or
        // clean buffer reads zeros already, so nothing is cleared twice.
        self.alloc_inner(len_bytes, true).map(|(handle, _)| handle)
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        let driver = self.driver_id(
            &buffer,
            DeviceHandleKind::Buffer {
                len_bytes: buffer.len_bytes().unwrap_or(0),
            },
        )?;
        let len = buffer
            .len_bytes()
            .ok_or_else(|| HostError::device_invalid_handle("write target is not a buffer"))?;
        offset_bytes
            .checked_add(bytes.len() as u64)
            .filter(|end| *end <= len)
            .ok_or_else(|| HostError::invalid_args("Metal buffer write is out of range"))?;
        self.driver
            .write(
                driver,
                usize::try_from(offset_bytes)
                    .map_err(|_| HostError::invalid_args("write offset exceeds address space"))?,
                bytes,
            )
            .map_err(Self::host_error)?;
        // The host filled the buffer, so it may hold non-zero bytes now.
        self.dirty.insert(buffer.id);
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
        if self.driver.counters().command_submits > self.submit_count {
            self.flush_stats();
        }
        Ok(())
    }

    fn write_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        let driver = self.driver_id(
            &buffer,
            DeviceHandleKind::Buffer {
                len_bytes: buffer.len_bytes().unwrap_or(0),
            },
        )?;
        let len = buffer
            .len_bytes()
            .ok_or_else(|| HostError::device_invalid_handle("write target is not a buffer"))?;
        offset_bytes
            .checked_add(bytes.len() as u64)
            .filter(|end| *end <= len)
            .ok_or_else(|| HostError::invalid_args("Metal buffer write is out of range"))?;
        self.driver
            .write_async(
                driver,
                usize::try_from(offset_bytes)
                    .map_err(|_| HostError::invalid_args("write offset exceeds address space"))?,
                bytes,
            )
            .map_err(Self::host_error)?;
        // The host filled the buffer, so it may hold non-zero bytes now.
        self.dirty.insert(buffer.id);
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes.len() as u64);
        if self.driver.counters().command_submits > self.submit_count {
            self.flush_stats();
        }
        Ok(())
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        let driver = self.driver_id(
            &buffer,
            DeviceHandleKind::Buffer {
                len_bytes: buffer.len_bytes().unwrap_or(0),
            },
        )?;
        let len = buffer
            .len_bytes()
            .ok_or_else(|| HostError::device_invalid_handle("clear target is not a buffer"))?;
        offset_bytes
            .checked_add(len_bytes)
            .filter(|end| *end <= len)
            .ok_or_else(|| HostError::invalid_args("Metal buffer clear is out of range"))?;
        let offset = usize::try_from(offset_bytes)
            .map_err(|_| HostError::invalid_args("clear offset exceeds address space"))?;
        let clear_len = usize::try_from(len_bytes)
            .map_err(|_| HostError::invalid_args("clear length exceeds address space"))?;
        self.driver
            .clear_range(driver, offset, clear_len)
            .map_err(Self::host_error)?;
        if self.driver.counters().command_submits > self.submit_count {
            self.flush_stats();
        }
        Ok(())
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        let driver = self.driver_id(
            &buffer,
            DeviceHandleKind::Buffer {
                len_bytes: buffer.len_bytes().unwrap_or(0),
            },
        )?;
        let size = buffer
            .len_bytes()
            .ok_or_else(|| HostError::device_invalid_handle("read target is not a buffer"))?;
        let end = offset_bytes
            .checked_add(len_bytes)
            .filter(|end| *end <= size)
            .ok_or_else(|| HostError::invalid_args("Metal buffer read is out of range"))?;
        let result = self.driver.read(
            driver,
            usize::try_from(offset_bytes)
                .map_err(|_| HostError::invalid_args("read offset exceeds address space"))?,
            usize::try_from(end - offset_bytes)
                .map_err(|_| HostError::invalid_args("read length exceeds address space"))?,
        );
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                let attributed = self.attribute_error(error);
                self.flush_stats();
                return Err(attributed);
            }
        };
        self.d2h_bytes = self.d2h_bytes.saturating_add(len_bytes);
        self.flush_stats();
        self.pending.clear();
        Ok(bytes)
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.resolve_partition()?;
        let module_id = module.get();
        let module_driver = self.modules.get(&module_id).copied().ok_or_else(|| {
            HostError::device_invalid_handle(format!(
                "Metal handle {module_id} is unknown or released"
            ))
        })?;
        let mut driver_args = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => driver_args.push(self.bind_buffer(*id, *offset_bytes, *span_bytes)?),
                Arg::Bytes(bytes) => driver_args.push(DriverArg::Bytes(bytes)),
            }
        }
        let id = self.next_launch;
        self.next_launch = id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("Metal launch id space exhausted"))?;
        if let Err(error) = self.driver.launch(
            module_driver,
            entry.as_bytes(),
            &driver_args,
            geometry.grid,
            geometry.block,
        ) {
            return Err(Self::attribute_ids(
                Self::host_error(error),
                &[LaunchId::new(id)],
            ));
        }
        let launch_id = LaunchId::new(id);
        let entry_id = self.intern_entry(entry);
        self.pending.push((launch_id, entry_id));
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

    /// Resolve common Metal arguments once for a logical same-entry batch.
    /// Child IDs, pending timing entries and driver dispatches remain physical
    /// per-share records. A failed batch keeps its encoded prefix, consumes the
    /// failed attempted ID, and restores only the unattempted suffix. If the
    /// contiguous ID reservation cannot represent that behavior, the ordinary
    /// per-share loop preserves the existing partial-exhaustion semantics.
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
        if shares.is_empty() {
            return Ok(());
        }
        let count = u64::try_from(shares.len())
            .map_err(|_| HostError::internal("Metal launch batch exceeds the id space"))?;
        let Some(next_after) = self.next_launch.checked_add(count) else {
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
            return Ok(());
        };
        // One resolution for the whole batch: every share binds the same
        // buffers and runs the same module.
        self.resolve_partition()?;
        let module_id = module.get();
        let module_driver = self.modules.get(&module_id).copied().ok_or_else(|| {
            HostError::device_invalid_handle(format!(
                "Metal handle {module_id} is unknown or released"
            ))
        })?;
        let mut driver_args = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => driver_args.push(self.bind_buffer(*id, *offset_bytes, *span_bytes)?),
                Arg::Bytes(bytes) => driver_args.push(DriverArg::Bytes(bytes)),
            }
        }
        let first = self.next_launch;
        self.next_launch = next_after;
        let mut driver_encoded = 0;
        let result = self.driver.launch_same_entry(
            module_driver,
            entry.as_bytes(),
            &driver_args,
            range_arg,
            block,
            shares,
            &mut driver_encoded,
        );
        if driver_encoded > shares.len() {
            return Err(HostError::internal(
                "Metal driver reported an invalid encoded prefix",
            ));
        }
        let entry_id = self.intern_entry(entry);
        for index in 0..driver_encoded {
            let id = LaunchId::new(first + index as u64);
            self.pending.push((id, entry_id));
            encoded.push(id);
        }
        if let Err(error) = result {
            let attempted = first + driver_encoded as u64;
            self.next_launch = attempted + 1;
            return Err(Self::attribute_ids(
                Self::host_error(error),
                &[LaunchId::new(attempted)],
            ));
        }
        if driver_encoded != shares.len() {
            return Err(HostError::internal(
                "Metal driver returned a short successful batch",
            ));
        }
        Ok(())
    }

    fn submit(&mut self) -> HostResult<()> {
        if let Err(error) = self.driver.submit() {
            return Err(self.attribute_error(error));
        }
        Ok(())
    }

    fn sync(&mut self) -> HostResult<()> {
        if let Err(error) = self.driver.sync() {
            let attributed = self.attribute_error(error);
            self.flush_stats();
            return Err(attributed);
        }
        self.flush_stats();
        self.pending.clear();
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        let kind = handle.kind;
        let driver = self.driver_id(&handle, kind)?;
        match kind {
            DeviceHandleKind::Module => {
                self.driver.release(driver).map_err(Self::host_error)?;
                self.modules.remove(&handle.id);
                self.module_cache.retain(|_, id| *id != handle.id);
                self.live_modules -= 1;
            }
            DeviceHandleKind::Buffer { len_bytes } => {
                self.buffers.remove(&handle.id);
                self.allocated_bytes -= len_bytes;
                self.live_buffers -= 1;
                // Park for reuse instead of freeing — with no clear here: a
                // release may sit inside a caller's serial compute encoder,
                // so the clear waits for the take (`take_parked`). A buffer
                // the runtime never dirtied since it became live reads zeros
                // already and parks clean; a dirty one parks dirty and is
                // cleared when it is taken. The budget evicts either for
                // real if its memory is later needed.
                let parked = if self.dirty.remove(&handle.id) {
                    Parked::Dirty(driver)
                } else {
                    Parked::Clean(driver)
                };
                self.pool.park(len_bytes, parked);
            }
        }
        self.flush_stats();
        Ok(())
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        match handle.kind {
            DeviceHandleKind::Module => self.modules.contains_key(&handle.id),
            DeviceHandleKind::Buffer { .. } => self.buffers.contains_key(&handle.id),
        }
    }

    fn command_submit_count(&self) -> u64 {
        self.submit_count
    }

    fn blocking_wait_ns(&self) -> u64 {
        // Read the driver's own counter, not the flushed copy: a launch does
        // not flush, and a commit inside it must be seen at once.
        self.driver.counters().blocking_wait_ns
    }

    fn module_compile_timing(&self) -> radix_device_core::runtime::ModuleCompileTiming {
        self.driver.module_compile_timing()
    }

    fn stats(&self) -> RuntimeStats {
        let gpu_times = self.driver.last_step_gpu_times();
        let counters = self.driver.counters();
        RuntimeStats {
            command_submit_count: self.submit_count,
            blocking_wait_count: self.wait_count,
            // The driver counts GPU launches as they are encoded, before command-buffer stats flush.
            cpu_launch_count: 0,
            gpu_launch_count: counters.launches,
            launch_count: counters.launches,
            blocking_wait_ns: self.blocking_wait_ns,
            gpu_busy_ns: self.driver.gpu_busy_ns(),
            live_modules: self.live_modules,
            live_buffers: self.live_buffers,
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
            peer: PeerCopyStats::default(),
            last_encoder_gpu_us: gpu_times.iter().map(|(_, gpu_us)| *gpu_us).collect(),
            last_encoder_gpu_start_us: gpu_times.iter().map(|(start_us, _)| *start_us).collect(),
            entry_gpu: self
                .entry_ids
                .iter()
                .filter_map(|(entry, id)| {
                    let (launches, timed_launches, gpu_us) = self.entry_gpu_totals[*id];
                    (launches > 0).then(|| EntryGpuStats {
                        entry: entry.clone(),
                        launches,
                        timed_launches,
                        gpu_ns: gpu_us.saturating_mul(1_000),
                        gpu_us,
                    })
                })
                .collect(),
            timed_launch_count: self.timed_launches,
            untimed_launch_count: self.untimed_launches,
            gpu_steps: Vec::new(),
            gpu_timer_available: self.driver.gpu_timer_available(),
            gpu_sample_launch_capacity: self.driver.gpu_sample_launch_capacity(),
        }
    }
}

fn validate_private_window(
    args: &[Arg<'_>],
    geometry: LaunchGeometry,
    window: &LaunchWindow,
) -> HostResult<()> {
    let refuse = || {
        HostError::invalid_args("Metal private launch window is malformed")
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

#[cfg(test)]
#[path = "gated_dispatch_test.rs"]
mod gated_dispatch_test;
