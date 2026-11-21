//! Logical CPU runtime over private local or network worker stores.
//!
//! The package device-session route supplies CPU partitions, prepared-module inputs, logical
//! buffers, and compiler-owned `PartitionOperation` facts. This adapter exports a prepared
//! artifact to each endpoint and maps logical handles to private allocations; it does not
//! derive ownership by inspecting kernel code or substitute another device class.
//!
//! `admission` binds endpoint order to declared dense partition IDs. `buffers` owns staging,
//! materialization, halo movement, and gather; `launch` turns access facts into lane windows
//! or checked reductions; `versions` tracks replica byte ranges. `lifecycle` handles terminal
//! failure and dependency retirement, and `stats` projects worker receipts.
//!
//! Launches are synchronous at this boundary even where halo transport overlaps interior
//! work. Version publication follows observed completion, and mapped host buffers are
//! unsupported. Effect failures can preserve the first terminal error and abort all owned
//! endpoints/processes; recoverable host-effect errors are returned without that transition.
//! Normal drop requests orderly closure, logging cleanup errors to stderr. Logical handles
//! belong to the coordinator CPU identity, while storage remains private to each endpoint.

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

/// Translate protocol/string failures into internal host errors with cluster context.
fn failure(error: impl std::fmt::Display) -> HostError {
    HostError::internal(format!("cluster: {error}"))
}

/// One materialized partition allocation and its logical-to-private byte mapping.
///
/// Shards include halo capacity; replicas own the entire logical range. Clone copies metadata,
/// not storage or remote ownership.
#[derive(Clone)]
struct Physical {
    /// Index into the identically ordered configured workers and runtime endpoints.
    worker: usize,
    /// Dense global partition ID, also used to locate its configured private store.
    partition: u32,
    /// Worker/incarnation-scoped allocation token; generation is currently one.
    remote: wire::RemoteHandle,
    /// Logical byte address represented by private byte zero.
    origin: u64,
    /// Private allocation capacity in bytes, including any halo cells.
    bytes: u64,
    /// Authoritative half-open logical byte range, excluding halo capacity.
    owned: std::ops::Range<u64>,
    /// Current authoritative publication version; replicas additionally track individual ranges.
    version: u64,
    /// Last producing launch completion; zero means no outstanding producer dependency.
    after: u64,
    /// Observed halo completions still named as boundary-launch dependencies; empty means none.
    halo_waits: Vec<wire::CompletionId>,
    /// Private byte-range versions for replicas; whole-shard versioning uses `version`.
    versions: Vec<RangeVersion>,
}

/// Established typed layout and validity state for one logical buffer.
///
/// Element ranges in ownership/validity are distinct from byte ranges in `Physical`.
struct Distributed {
    /// Nonzero element width in bytes established at materialization.
    width: u64,
    /// Logical element count; width times count must equal the handle extent.
    elements: u64,
    /// `Some` is contiguous sharding; `None` is a full replica in each nonempty store.
    ownership: Option<plan::OwnershipMap>,
    /// Known valid store/element ranges for halo planning, invalidated by authoritative writes.
    valid: Vec<plan::VersionedRange>,
    /// Allocations for nonempty owned ranges, in placement order.
    physical: Vec<Physical>,
    /// Current authoritative publication version; replicas additionally track individual ranges.
    version: u64,
    /// Materialized halo radius in elements; sharded reuse can grow it through re-layout,
    /// and the allocation itself never shrinks.
    radius: u64,
    /// Observe replicas as aligned u32 fault words, choosing the lowest nonzero word.
    fault: bool,
}

/// Explicit two-state backing of a logical buffer: either coordinator staging
/// bytes before materialization, or materialized private-store metadata.
///
/// Makes both "neither staging nor distributed" and "both at once"
/// unrepresentable.
enum BufferBacking {
    Staging(Vec<u8>),
    Distributed(Distributed),
}

/// Coordinator handle plus its explicit staging or materialized backing.
///
/// Allocation begins in [`BufferBacking::Staging`]. Successful materialization
/// transitions to [`BufferBacking::Distributed`] only after initial uploads
/// complete.
struct LogicalBuffer {
    /// Exact coordinator handle checked by host I/O; its extent remains the logical byte length.
    handle: DeviceHandle,
    backing: BufferBacking,
}

impl LogicalBuffer {
    fn staging(&self) -> Option<&[u8]> {
        match &self.backing {
            BufferBacking::Staging(bytes) => Some(bytes),
            BufferBacking::Distributed(_) => None,
        }
    }

    fn distributed(&self) -> Option<&Distributed> {
        match &self.backing {
            BufferBacking::Staging(_) => None,
            BufferBacking::Distributed(distributed) => Some(distributed),
        }
    }

    fn distributed_mut(&mut self) -> Option<&mut Distributed> {
        match &mut self.backing {
            BufferBacking::Staging(_) => None,
            BufferBacking::Distributed(distributed) => Some(distributed),
        }
    }
}

/// Prepared artifact identity and name-to-entry indices shared by all admitted endpoints.
struct Module {
    /// Indices from CPU engine entry enumeration, not independently assigned wire names.
    entries: BTreeMap<String, u32>,
    /// Prepared artifact token used on every endpoint; matches this runtime's module ID.
    artifact: wire::ArtifactId,
}

/// One job's coordinator-side runtime state and ownership of endpoint/process resources.
///
/// Use `new` then admit partitions before module/buffer effects. IDs are runtime-local, checked
/// monotonic numbers shared by resources and dependency completions, while logical calls use
/// a separate counter. Private partition facts are mandatory; generic geometry is not enough.
pub(crate) struct ClusterRuntime {
    // Validated declarations; worker vector order is also the endpoint-index namespace.
    config: ClusterConfig,
    // Used only for the coordinator identity snapshot, never to discover worker budgets.
    probe: radix_device_cpu::CpuRuntime,
    // Empty before successful admission; thereafter indexed by dense global partition ID.
    partitions: Vec<VirtualDevice>,
    // Absent until every endpoint has opened successfully.
    placement: Option<plan::ClusterPlacement>,
    // One per configured worker on successful admission; cleared during both cleanup paths.
    endpoints: Vec<Endpoint>,
    // Only subprocesses started by this runtime, never externally managed workers.
    processes: Vec<WorkerProcess>,
    modules: BTreeMap<u64, Module>,
    buffers: BTreeMap<u64, LogicalBuffer>,
    // One-shot compiler facts keyed by module ID and entry, consumed at launch.
    operations: BTreeMap<(u64, String), PartitionOperation>,
    // Starts at one: zero is reserved as the ready dependency sentinel.
    next: u64,
    stats: RuntimeStats,
    failed: bool,
    // Once set, this error wins over secondary execution and cleanup failures.
    first_error: Option<HostError>,
    // Last complete inspection set; empty before any successful refresh.
    receipts: Vec<wire::WorkerStats>,
    // Latest exported module image; all zeroes before compilation.
    image_digest: [u8; 32],
    // Acknowledged dependency frontier; zero means no nonzero IDs retired yet.
    retired_through: u64,
    // Separate from resource IDs so allocations and completion markers do not renumber calls.
    next_logical_call: u64,
    // Successful lane/reduction operations only; completed-stage markers do not add a call.
    completed_logical_calls: u64,
    // One-shot reduction producer consumed by the next launch, whether a marker or other work.
    completed_stage: Option<(u64, String)>,
}

impl ClusterRuntime {
    /// Construct an unopened runtime with a local identity probe, but no worker connections.
    ///
    /// The caller must supply validated topology; only aggregate count overflow is checked here.
    ///
    /// # Errors
    /// Returns invalid aggregate shape errors. Endpoint initialization is deferred to admission.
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

    /// Reserve a non-reused runtime-local resource/completion ID, failing before counter overflow.
    fn id(&mut self) -> HostResult<u64> {
        let id = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| failure("identity space exhausted"))?;
        Ok(id)
    }

    /// Refuse effects before admission or after failure, preserving the first terminal error.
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

    /// Borrow admitted partition-to-store placement, or fail if admission has not established it.
    fn placement(&self) -> HostResult<&plan::ClusterPlacement> {
        self.placement
            .as_ref()
            .ok_or_else(|| failure("job placement is absent"))
    }

    /// Attach a logical handle to the first admitted partition's coordinator CPU identity.
    ///
    /// This identifies control ownership, not the worker where a particular byte is stored.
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

    /// Resolve a global configured partition ID to the matching worker/endpoint vector index.
    fn endpoint_for_partition(&self, partition: u32) -> HostResult<usize> {
        self.config
            .workers
            .iter()
            .position(|worker| worker.partitions.iter().any(|entry| entry.id == partition))
            .ok_or_else(|| failure("partition has no worker"))
    }

    /// Best-effort orderly endpoint closure, followed by dropping only owned child processes.
    ///
    /// Cleanup errors go to stderr and do not replace a run result.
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
    /// Never wait for orderly worker receipts after terminal failure has already been latched.
    fn drop(&mut self) {
        if self.failed {
            self.abort_all();
        } else {
            self.close_all();
        }
    }
}

impl DeviceRuntime for ClusterRuntime {
    /// Keep explicit cluster placement in the CPU device class.
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    /// Expose one logical runtime across all admitted worker partitions.
    fn spans_partitions(&self) -> bool {
        true
    }

    /// Require private physical stores rather than a single shared host allocation.
    fn owns_private_partitions(&self) -> bool {
        true
    }

    /// Require compiler-owned access/layout facts before executing partitioned work.
    fn requires_private_partition_facts(&self) -> bool {
        true
    }

    /// Probe the coordinator CPU identity only; this does not enumerate remote hardware.
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.probe.discover()
    }

    /// Use the same admission rules for a one-partition topology as for a span.
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.open_partitions(std::slice::from_ref(partition))
    }

    /// Admit the configured workers against the supplied CPU partition declarations.
    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        self.admit(partitions)
    }

    /// Export and prepare one CPU artifact on every endpoint, retaining its named entry indices.
    ///
    /// `source` must be an installed CPU image token; its owner must retain a strong image
    /// reference while the shared engine resolves it for export and entry enumeration.
    /// The runtime must be active. Export, entry enumeration, upload, and ID errors propagate;
    /// partial preparation on earlier workers is not rolled back here. The latest exported image
    /// digest is retained for statistics, not used as the module ID.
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

    /// Create a zeroed coordinator staging buffer within the aggregate logical budget.
    ///
    /// Private native allocations are deferred until compiler layout facts are available.
    fn alloc(&mut self, bytes: u64) -> HostResult<DeviceHandle> {
        self.allocate_logical(bytes)
    }

    /// Reject mapped host memory because worker stores cannot alias coordinator address space.
    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        // target: a worker store cannot alias the coordinator's address space
        Err(HostError::device_impossible(
            "cluster mapped buffers are unavailable",
        ))
    }

    /// Publish a checked logical byte range and apply the host-effect failure policy.
    fn write(&mut self, handle: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        let result = self.write_logical(&handle, offset, bytes);
        self.finish_effect(result)
    }

    /// Gather a checked logical byte range and apply the host-effect failure policy.
    fn read(&mut self, handle: DeviceHandle, offset: u64, bytes: u64) -> HostResult<Vec<u8>> {
        let result = self.read_logical(&handle, offset, bytes);
        self.finish_effect(result)
    }

    /// Store compiler-owned operation facts for a compiled entry, replacing any prior facts.
    ///
    /// The next `launch` consumes this record even if execution fails; facts are not inferred from
    /// arguments. Returns an error for inactive state or an uncompiled module/entry.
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

    /// Consume one partition operation, execute it to completion, then consider dependency
    /// retirement.
    ///
    /// Generic launch geometry is ignored: lane domains and reduction extents come from the
    /// configured operation. A completed-stage marker must name the preceding launch's reduction
    /// producer in the same module, is consumed once, and does not count as a logical call.
    /// Execution-result and retirement-barrier errors terminally fail the job. State, lookup,
    /// and counter checks that return early do not pass through that failure transition.
    /// Success increments the public launch count.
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
                HostError::device_not_yet(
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
        self.stats.cpu_launch_count += 1;
        self.stats.launch_count += 1;
        Ok(LaunchId::new(id))
    }

    /// Inspect all workers and refresh measured statistics; launches already wait for completion.
    ///
    /// Requires active state and applies terminal/recoverable host-effect failure policy.
    fn sync(&mut self) -> HostResult<()> {
        self.active()?;
        let result = self.refresh();
        self.finish_effect(result)
    }

    /// Release buffer storage or forget a module, applying host-effect failure policy.
    ///
    /// After terminal failure, release only removes matching logical IDs and succeeds for absent
    /// IDs; another device class is still refused. Live buffer release refreshes worker receipts.
    /// For a live module, forgetting its ID does not send a per-artifact unload request.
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

    /// Clone the latest statistics, replacing live module/buffer counts from current side tables.
    ///
    /// This performs no I/O; worker measurements remain those from the last successful refresh.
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
