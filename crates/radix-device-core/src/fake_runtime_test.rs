//! In-crate fake `DeviceRuntime` for registry/admission tests (the C1-b
//! `done_when` names "registry/admission tests over an in-crate fake
//! `DeviceRuntime`"). Test-only; the product fake drivers live with their
//! driver crates.

use crate::backend::DeviceClass;
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::DeviceDiscoverySnapshot;
use crate::error::{HostError, HostResult};
use crate::partition::{MemoryBudget, VirtualDevice};
use crate::runtime::{
    Arg, DeviceRuntime, LaunchGeometry, LaunchId, MappedRegion, ModuleCacheKey, ModuleId,
    ModuleSource, RuntimeStats, sole_partition,
};
use std::collections::{BTreeMap, BTreeSet};

/// Sequencing fake: canned discovery snapshot, one open partition, budget
/// enforcement, range-limited reads, released-id fail-closed, encode-only
/// launches (commits only at sync/readback).
pub(crate) struct FakeRuntime {
    class: DeviceClass,
    snapshot: DeviceDiscoverySnapshot,
    partition: Option<VirtualDevice>,
    budget: MemoryBudget,
    allocated_bytes: u64,
    peak_allocated_bytes: u64,
    buffers: BTreeMap<u64, Vec<u8>>,
    modules: BTreeSet<u64>,
    module_cache: BTreeMap<ModuleCacheKey, u64>,
    next_id: u64,
    next_launch: u64,
    submit_count: u64,
    wait_count: u64,
    /// Force `open_partition` to fail (fail-closed handover test).
    pub fail_open_partition: bool,
    /// Force `discover` to fail (fail-closed selection test).
    pub fail_discovery: bool,
    /// Span like a runtime whose partitions are distinct physical devices:
    /// advertises both spanning capabilities and accepts any number of
    /// partitions, recording them in `opened`.
    pub spans_physical: bool,
    /// Every partition `open_partitions` accepted, in order.
    pub opened: Vec<VirtualDevice>,
    /// Successful launch geometry and inline arguments, in encoding order.
    pub launches: Vec<(LaunchGeometry, Vec<Vec<u8>>)>,
    /// One-based successful-launch attempt at which to inject an encode error.
    pub fail_launch_at: Option<usize>,
}

impl FakeRuntime {
    pub(crate) fn new(class: impl Into<DeviceClass>, snapshot: DeviceDiscoverySnapshot) -> Self {
        Self {
            class: class.into(),
            snapshot,
            partition: None,
            budget: MemoryBudget::new(0),
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            buffers: BTreeMap::new(),
            modules: BTreeSet::new(),
            module_cache: BTreeMap::new(),
            next_id: 1,
            next_launch: 1,
            submit_count: 0,
            wait_count: 0,
            fail_open_partition: false,
            fail_discovery: false,
            spans_physical: false,
            opened: Vec::new(),
            launches: Vec::new(),
            fail_launch_at: None,
        }
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn handle(&self, kind: DeviceHandleKind, id: u64) -> DeviceHandle {
        let partition = self
            .partition
            .as_ref()
            .expect("open_partition ran before handles were minted");
        let device = partition.bound_device().cloned().expect("physical binding");
        DeviceHandle {
            class: self.class,
            kind,
            id,
            device,
            partition: partition.partition_id(),
        }
    }

    fn live_buffer(&self, id: u64) -> HostResult<&Vec<u8>> {
        self.buffers.get(&id).ok_or_else(|| {
            HostError::device_invalid_handle(format!(
                "buffer id {id} is unknown or released; a released id can never launch or be read back"
            ))
        })
    }

    fn flush(&mut self) {
        // One commit + one wait per flush (sync or readback), never per launch.
        self.submit_count += 1;
        self.wait_count += 1;
    }
}

impl DeviceRuntime for FakeRuntime {
    fn class(&self) -> DeviceClass {
        self.class
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        if self.fail_discovery {
            return Err(HostError::internal("forced discovery failure"));
        }
        Ok(self.snapshot.clone())
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        if self.fail_open_partition {
            return Err(HostError::internal("forced open_partition failure"));
        }
        if self.partition.is_some() {
            return Err(HostError::internal(
                "exactly one partition per runtime (rule 18)",
            ));
        }
        let identity = partition
            .bound_device()
            .ok_or_else(|| HostError::invalid_args("partition binds no physical device"))?;
        let known = self
            .snapshot
            .devices()
            .values()
            .any(|entry| entry.identity == *identity);
        if !known {
            return Err(HostError::invalid_args(format!(
                "partition binds {identity}, which this runtime did not discover (rule 16: explicit identity)"
            )));
        }
        self.partition = Some(partition.clone());
        self.budget = partition.budget();
        Ok(())
    }

    /// The CPU class spans: every partition must name a discovered
    /// identity, and the one buffer store draws the summed budget. Other
    /// classes keep the trait default (exactly one partition).
    fn spans_partitions(&self) -> bool {
        self.spans_physical
    }

    fn spans_physical_devices(&self) -> bool {
        self.spans_physical
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if self.spans_physical {
            let first = partitions
                .first()
                .ok_or_else(|| HostError::invalid_args("zero partitions requested"))?;
            self.open_partition(first)?;
            self.opened = partitions.to_vec();
            return Ok(());
        }
        if self.class != DeviceClass::Cpu {
            return self.open_partition(sole_partition(self.class, partitions)?);
        }
        let (first, rest) = partitions
            .split_first()
            .ok_or_else(|| HostError::invalid_args("zero partitions requested"))?;
        self.open_partition(first)?;
        for partition in rest {
            if partition.bound_device() != first.bound_device() {
                return Err(HostError::invalid_args(
                    "spanned partitions bind different devices",
                ));
            }
            self.budget = MemoryBudget::new(self.budget.bytes() + partition.budget().bytes());
        }
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        if self.partition.is_none() {
            return Err(HostError::internal("no partition open"));
        }
        let key = source.cache_key();
        if let Some(id) = self.module_cache.get(&key) {
            return Ok(ModuleId::new(*id));
        }
        let id = self.next_id();
        self.modules.insert(id);
        self.module_cache.insert(key, id);
        Ok(ModuleId::new(id))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        if self.partition.is_none() {
            return Err(HostError::internal("no partition open"));
        }
        let total = self
            .allocated_bytes
            .checked_add(len_bytes)
            .filter(|total| *total <= self.budget.bytes())
            .ok_or_else(|| HostError::device_out_of_memory(len_bytes, self.budget.bytes()))?;
        self.allocated_bytes = total;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(total);
        let id = self.next_id();
        self.buffers
            .insert(id, vec![0; usize::try_from(len_bytes).unwrap_or(0)]);
        Ok(self.handle(DeviceHandleKind::Buffer { len_bytes }, id))
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported(
            "wrap_mapped is unsupported until the core-norma fs leaf lands (decision 1)",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        let len =
            u64::try_from(bytes.len()).map_err(|_| HostError::invalid_args("write too large"))?;
        let end = offset_bytes
            .checked_add(len)
            .ok_or_else(|| HostError::invalid_args("write range overflows"))?;
        let target = self.live_buffer(buffer.id)?.clone();
        if end > u64::try_from(target.len()).unwrap_or(u64::MAX) {
            return Err(HostError::invalid_args(format!(
                "write [{offset_bytes}, {end}) is out of range for buffer {} of {} B",
                buffer.id,
                target.len()
            )));
        }
        let start = usize::try_from(offset_bytes).unwrap_or(0);
        self.buffers
            .get_mut(&buffer.id)
            .expect("live checked above")[start..start + bytes.len()]
            .copy_from_slice(bytes);
        Ok(())
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        let end = offset_bytes
            .checked_add(len_bytes)
            .ok_or_else(|| HostError::invalid_args("read range overflows"))?;
        let target = self.live_buffer(buffer.id)?.clone();
        if end > u64::try_from(target.len()).unwrap_or(u64::MAX) {
            return Err(HostError::invalid_args(format!(
                "read [{offset_bytes}, {end}) is out of range for buffer {} of {} B",
                buffer.id,
                target.len()
            )));
        }
        let start = usize::try_from(offset_bytes).unwrap_or(0);
        let stop = start + usize::try_from(len_bytes).unwrap_or(0);
        let out = target[start..stop].to_vec();
        self.flush(); // readback is the sync point
        Ok(out)
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        if !self.modules.contains(&module.get()) {
            return Err(HostError::device_invalid_handle(format!(
                "module {module} is unknown or released"
            )));
        }
        if entry.is_empty() {
            return Err(HostError::invalid_args("entry name must be non-empty"));
        }
        for arg in args {
            if let Arg::Buffer {
                id,
                offset_bytes,
                span_bytes,
            } = arg
            {
                let buffer = self.live_buffer(*id)?;
                let end = offset_bytes
                    .checked_add(*span_bytes)
                    .ok_or_else(|| HostError::invalid_args("binding range overflows"))?;
                if end > u64::try_from(buffer.len()).unwrap_or(u64::MAX) {
                    return Err(HostError::invalid_args(format!(
                        "binding [{offset_bytes}, {end}) is out of range for buffer {id}"
                    )));
                }
            }
        }
        if self.fail_launch_at == Some(self.launches.len() + 1) {
            return Err(HostError::invalid_args("injected launch failure"));
        }
        let id = self.next_launch;
        self.next_launch += 1;
        self.launches.push((
            geometry,
            args.iter()
                .filter_map(|arg| match arg {
                    Arg::Bytes(bytes) => Some(bytes.to_vec()),
                    Arg::Buffer { .. } => None,
                })
                .collect(),
        ));
        // Encode only: no submit, no wait (invisible laziness).
        Ok(LaunchId::new(id))
    }

    fn sync(&mut self) -> HostResult<()> {
        self.flush();
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        match handle.kind {
            DeviceHandleKind::Module => {
                if self.modules.remove(&handle.id) {
                    Ok(())
                } else {
                    Err(HostError::device_invalid_handle(format!(
                        "module handle {} is unknown or released",
                        handle.id
                    )))
                }
            }
            DeviceHandleKind::Buffer { .. } => {
                if let Some(buffer) = self.buffers.remove(&handle.id) {
                    self.allocated_bytes -= buffer.len() as u64;
                    Ok(())
                } else {
                    Err(HostError::device_invalid_handle(format!(
                        "buffer handle {} is unknown or released",
                        handle.id
                    )))
                }
            }
        }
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
            cpu_launch_count: 0,
            gpu_launch_count: 0,
            launch_count: 0,
            blocking_wait_ns: 0,
            gpu_busy_ns: 0,
            allocated_bytes: self.allocated_bytes,
            peak_allocated_bytes: self.peak_allocated_bytes,
            buffer_alloc_count: 0,
            buffer_release_count: 0,
            buffer_pool_hits: 0,
            buffer_pool_buffers: 0,
            buffer_pool_bytes: 0,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            span: None,
            cpu_partitions: None,
            cluster: None,
            peer: Default::default(),
        }
    }
}

/// Convenience: a one-healthy-metal-device discovery snapshot for tests.
pub(crate) fn metal_snapshot(identity: &str) -> DeviceDiscoverySnapshot {
    one_device_snapshot(
        PhysicalDeviceId::metal(identity),
        "Apple M-series (fake)",
        1024,
        36_123_000_000,
        true,
    )
}

/// Convenience: a one-healthy-discrete-device discovery snapshot whose API
/// total is `api_total_bytes` and whose availability is unreported, so the
/// budget policy takes the discrete 9/10 arm.
pub(crate) fn budget_snapshot(identity: &str, api_total_bytes: u64) -> DeviceDiscoverySnapshot {
    one_device_snapshot(
        PhysicalDeviceId::metal(identity),
        "Discrete GPU (fake)",
        1024,
        api_total_bytes,
        false,
    )
}

/// Convenience: a one-healthy-cpu-package discovery snapshot whose worker
/// cap (`max_threads_per_workgroup`) is `workers`.
pub(crate) fn cpu_snapshot(model: &str, workers: u32) -> DeviceDiscoverySnapshot {
    one_device_snapshot(
        PhysicalDeviceId::cpu(model),
        "Host CPU (fake)",
        workers,
        36_123_000_000,
        true,
    )
}

fn one_device_snapshot(
    identity: PhysicalDeviceId,
    device_model: &str,
    max_threads_per_workgroup: u32,
    api_total_bytes: u64,
    unified_memory: bool,
) -> DeviceDiscoverySnapshot {
    use crate::device_identity::{DeviceHealthGeneration, DeviceOrdinal};
    use crate::discovery::{
        ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceHealth, DeviceMemory,
        DtypeSurface, ProbeProvenance,
    };

    DeviceDiscoverySnapshot::from_enumerated(
        1_000,
        [DeviceDiscoveryEntry {
            ordinal: DeviceOrdinal::new(0),
            identity,
            device_model: Some(device_model.to_owned()),
            capabilities: DeviceCapabilities {
                compute_capability: ComputeCapability { major: 0, minor: 0 },
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup,
                workgroup_shared_memory_min_bytes: 32_768,
                workgroup_shared_memory_max_bytes: 32_768,
                collective_width: 32,
                unified_memory,
            },
            memory: DeviceMemory {
                tool_report_total_mib: None,
                api_total_bytes,
                available_bytes: None,
            },
            health: DeviceHealth::Healthy,
            health_generation: DeviceHealthGeneration::initial(),
            probe_provenance: ProbeProvenance {
                probe: "fake".to_owned(),
                tool_versions: "fake 1.0".to_owned(),
            },
        }],
    )
}
