//! Product adapter from compiler-owned access facts to private worker stores.

use super::client::{ClusterConfig, WorkerClient, WorkerProcess};
use super::local::LocalClient;
use crate::package::device::cpu_engine::CpuLaneEngine;
use radix_device_cluster as wire;
use radix_device_core::backend::DeviceClass;
use radix_device_core::cluster_plan as plan;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::discovery::DeviceDiscoverySnapshot;
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::VirtualDevice;
use radix_device_core::runtime::{
    Arg, DeviceRuntime, LaunchGeometry, LaunchId, MappedRegion, ModuleId, ModuleSource,
    PartitionBinding, PartitionOperation, RuntimeStats, SpanStats,
};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

mod admission;
mod buffers;
mod endpoint;
mod launch;
mod lifecycle;
mod stats;
mod versions;
use endpoint::Endpoint;
use versions::RangeVersion;

fn failure(error: impl std::fmt::Display) -> HostError {
    HostError::internal(format!("cluster: {error}"))
}

#[derive(Clone)]
struct Physical {
    worker: usize,
    partition: u32,
    remote: wire::RemoteHandle,
    origin: u64,
    bytes: u64,
    owned: std::ops::Range<u64>,
    version: u64,
    after: u64,
    halo_waits: Vec<wire::CompletionId>,
    versions: Vec<RangeVersion>,
}

struct Distributed {
    width: u64,
    elements: u64,
    ownership: Option<plan::OwnershipMap>,
    valid: Vec<plan::VersionedRange>,
    physical: Vec<Physical>,
    version: u64,
    radius: u64,
    fault: bool,
}

struct LogicalBuffer {
    handle: DeviceHandle,
    staging: Option<Vec<u8>>,
    distributed: Option<Distributed>,
}

struct Module {
    entries: BTreeMap<String, u32>,
    artifact: wire::ArtifactId,
}

pub(crate) struct ClusterRuntime {
    config: ClusterConfig,
    probe: radix_device_cpu::CpuRuntime,
    partitions: Vec<VirtualDevice>,
    placement: Option<plan::ClusterPlacement>,
    endpoints: Vec<Endpoint>,
    processes: Vec<WorkerProcess>,
    modules: BTreeMap<u64, Module>,
    buffers: BTreeMap<u64, LogicalBuffer>,
    operations: BTreeMap<(u64, String), PartitionOperation>,
    next: u64,
    stats: RuntimeStats,
    failed: bool,
    first_error: Option<HostError>,
    receipts: Vec<wire::WorkerStats>,
    image_digest: [u8; 32],
    retired_through: u64,
    next_logical_call: u64,
    completed_logical_calls: u64,
    completed_stage: Option<(u64, String)>,
}

impl ClusterRuntime {
    pub(crate) fn new(config: ClusterConfig) -> HostResult<Self> {
        config.shape().map_err(failure)?;
        Ok(Self {
            config,
            probe: radix_device_cpu::CpuRuntime::new(
                Arc::new(radix_device_cpu::ClosureEngine::new()),
                NonZeroUsize::MIN,
            ),
            partitions: vec![],
            placement: None,
            endpoints: vec![],
            processes: vec![],
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            operations: BTreeMap::new(),
            next: 1,
            stats: RuntimeStats::default(),
            failed: false,
            first_error: None,
            receipts: vec![],
            image_digest: [0; 32],
            retired_through: 0,
            next_logical_call: 1,
            completed_logical_calls: 0,
            completed_stage: None,
        })
    }
    fn id(&mut self) -> HostResult<u64> {
        let id = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| failure("identity space exhausted"))?;
        Ok(id)
    }
    fn active(&self) -> HostResult<()> {
        if let Some(error) = &self.first_error {
            return Err(error.clone());
        }
        if self.failed || self.partitions.is_empty() {
            Err(failure("job is not open or has failed"))
        } else {
            Ok(())
        }
    }
    fn placement(&self) -> HostResult<&plan::ClusterPlacement> {
        self.placement
            .as_ref()
            .ok_or_else(|| failure("job placement is absent"))
    }
    fn native_handle(&self, id: u64, kind: DeviceHandleKind) -> HostResult<DeviceHandle> {
        let partition = self
            .partitions
            .first()
            .ok_or_else(|| failure("job is not open"))?;
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind,
            id,
            device: partition
                .bound_device()
                .ok_or_else(|| failure("partition has no physical CPU"))?
                .clone(),
            partition: partition.partition_id(),
        })
    }
    fn endpoint_for_partition(&self, partition: u32) -> HostResult<usize> {
        self.config
            .workers
            .iter()
            .position(|worker| worker.partitions.iter().any(|entry| entry.id == partition))
            .ok_or_else(|| failure("partition has no worker"))
    }
    fn close_all(&mut self) {
        for endpoint in &mut self.endpoints {
            if let Err(error) = endpoint.close() {
                eprintln!("cluster cleanup: {error}");
            }
        }
        self.endpoints.clear();
        self.processes.clear();
    }
}

impl Drop for ClusterRuntime {
    fn drop(&mut self) {
        if self.failed {
            self.abort_all();
        } else {
            self.close_all();
        }
    }
}

impl DeviceRuntime for ClusterRuntime {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }
    fn spans_partitions(&self) -> bool {
        true
    }
    fn owns_private_partitions(&self) -> bool {
        true
    }
    fn requires_private_partition_facts(&self) -> bool {
        true
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.probe.discover()
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.open_partitions(std::slice::from_ref(partition))
    }
    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        self.admit(partitions)
    }
    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.active()?;
        let engine = CpuLaneEngine::shared();
        let bytes = engine.export_module(source).map_err(failure)?;
        self.image_digest = wire::Digest::of(&bytes).0;
        let entries = engine.module_entries(source).map_err(failure)?;
        let id = self.id()?;
        let artifact = wire::ArtifactId(id);
        for endpoint in &mut self.endpoints {
            endpoint.prepare(artifact, &bytes).map_err(failure)?;
        }
        let entries = entries
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                u32::try_from(index)
                    .map(|index| (name, index))
                    .map_err(failure)
            })
            .collect::<HostResult<_>>()?;
        self.modules.insert(id, Module { entries, artifact });
        Ok(ModuleId::new(id))
    }
    fn alloc(&mut self, bytes: u64) -> HostResult<DeviceHandle> {
        self.allocate_logical(bytes)
    }
    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported(
            "cluster mapped buffers are unavailable",
        ))
    }
    fn write(&mut self, handle: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        let result = self.write_logical(&handle, offset, bytes);
        self.finish_effect(result)
    }
    fn read(&mut self, handle: DeviceHandle, offset: u64, bytes: u64) -> HostResult<Vec<u8>> {
        let result = self.read_logical(&handle, offset, bytes);
        self.finish_effect(result)
    }
    fn configure_partitioned_launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        operation: PartitionOperation,
    ) -> HostResult<()> {
        self.active()?;
        if !self
            .modules
            .get(&module.get())
            .is_some_and(|module| module.entries.contains_key(entry))
        {
            return Err(failure("entry is not compiled"));
        }
        self.operations
            .insert((module.get(), entry.to_owned()), operation);
        Ok(())
    }
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.active()?;
        let operation = self
            .operations
            .remove(&(module.get(), entry.to_owned()))
            .ok_or_else(|| {
                HostError::device_unsupported(
                    "cluster launch has no compiler-owned partition operation",
                )
            })?;
        let id = self.id()?;
        let counted = !matches!(operation, PartitionOperation::CompletedStage { .. });
        let logical_call = if counted {
            let call = self.next_logical_call;
            self.next_logical_call = call
                .checked_add(1)
                .ok_or_else(|| failure("logical call identity space exhausted"))?;
            call
        } else {
            0
        };
        let previous_stage = self.completed_stage.take();
        let sum_producer = matches!(operation, PartitionOperation::SumI32 { .. });
        let result = match operation {
            PartitionOperation::Lanes {
                lanes,
                bindings,
                fault_binding,
            } => self.launch_lanes(
                logical_call,
                module,
                entry,
                args,
                lanes,
                &bindings,
                fault_binding,
            ),
            PartitionOperation::SumI32 {
                source,
                destination,
                elements,
            } => self.launch_sum(args, source, destination, elements),
            PartitionOperation::CompletedStage { producer_entry } => {
                if previous_stage == Some((module.get(), producer_entry)) {
                    Ok(())
                } else {
                    Err(HostError::device_unsupported(
                        "collective completion has no matching completed producer",
                    ))
                }
            }
        };
        if result.is_ok() && sum_producer {
            self.completed_stage = Some((module.get(), entry.to_owned()));
        }
        if result.is_ok() && counted {
            self.completed_logical_calls = self
                .completed_logical_calls
                .checked_add(1)
                .ok_or_else(|| failure("completed logical call count overflows"))?;
        }
        let result = result.and_then(|()| self.retire_quiescent());
        if let Err(error) = result {
            return Err(self.mark_failed(error));
        }
        self.stats.launch_count += 1;
        Ok(LaunchId::new(id))
    }
    fn sync(&mut self) -> HostResult<()> {
        self.active()?;
        let result = self.refresh();
        self.finish_effect(result)
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        if handle.class != DeviceClass::Cpu {
            return Err(failure("handle belongs to another device class"));
        }
        if self.failed {
            self.buffers.remove(&handle.id);
            self.modules.remove(&handle.id);
            return Ok(());
        }
        let result = match handle.kind {
            DeviceHandleKind::Buffer { .. } => self.release_buffer(handle.id),
            DeviceHandleKind::Module => {
                self.modules
                    .remove(&handle.id)
                    .ok_or_else(|| failure("unknown module"))?;
                Ok(())
            }
        };
        self.finish_effect(result)
    }
    fn stats(&self) -> RuntimeStats {
        let mut stats = self.stats.clone();
        stats.live_modules = self.modules.len() as u64;
        stats.live_buffers = self.buffers.len() as u64;
        stats
    }
}

#[cfg(test)]
#[path = "runtime/runtime_test.rs"]
mod tests;
