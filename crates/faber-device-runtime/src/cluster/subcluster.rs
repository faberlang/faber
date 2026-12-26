//! Recursive sub-cluster client adapter (`RemoteSubCluster`) and hierarchical opener.
//!
//! Each `RemoteSubCluster` wraps a `NodeClient` connection to one child `faber controller`
//! daemon and implements [`DeviceRuntime`] with [`DeviceRuntime::spans_partitions`] = `true`.
//! Composed inside a parent [`SpanningRuntime::from_nested_mesh`] over [`TcpClusterFabric`],
//! arbitrary N-dimensional meshes (`[P, W, K]`, `[Z, P, W, K]`, ...) keep control fan-out
//! bounded by each axis extent while exchanging inter-pod halos and collectives directly
//! controller-to-controller over mTLS.

use super::client::ClusterConfig;
use super::config::{WorkerDeviceKind, executable_digest};
use super::remote::{
    MAX_CLUSTER_CONTROL_THREADS, NodeClient, TcpClusterFabric, capabilities_from_descriptor,
    device_class_for_kind, discovery_entry_for_descriptor, physical_id_for_remote_partition,
    run_bounded_parallel,
};
use radix_device_cluster as wire;
use radix_device_core::backend::DeviceClass;
use radix_device_core::cluster_plan::{
    WorkerId as CoreWorkerId, WorkerIdentity, WorkerIncarnation,
};
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::discovery::{DeviceDiscoverySnapshot, P2pProbeState};
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::mesh::DeviceMesh;
use radix_device_core::partition::{
    MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId, WorkerEndpointBinding,
};
use radix_device_core::registry::OpenedDevice;
use radix_device_core::runtime::{
    Arg, BindingWriteRange, DeviceRuntime, InlineWord, LaunchGeometry, LaunchId, LaunchSpan,
    MappedRegion, ModuleId, ModuleSource, PeerEndpoint, PeerLinkClass, RuntimeStats, SlabBinding,
    SlabReadWindow, SlabSpec, SpanFallback, UnitExtent, UnitWrite,
};
use radix_device_core::span::SpanningRuntime;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError, atomic::AtomicU64};

/// Validated hierarchical cluster topology whose direct children are recursive
/// `faber controller` daemons covering the outermost axis of `mesh`.
#[derive(Debug, Clone)]
pub struct SubClusterMeshConfig {
    /// Full N-dimensional mesh (`rank >= 3` at root, or `rank >= 2` at any tier).
    pub mesh: DeviceMesh,
    /// Uniform backend hosted at the leaf workers (`cuda`, `metal`, `fake-cuda`).
    pub device: WorkerDeviceKind,
    /// Validated `ClusterConfig` with one 1-slot `ClusterWorkerConfig` per direct child controller.
    pub cluster: ClusterConfig,
    /// Inner mesh shape owned by each direct child controller (`mesh.split_outer().1.shape()`).
    pub child_mesh_shape: Vec<u32>,
    /// Minimum per-leaf memory budget across the cluster.
    pub per_partition_budget_bytes: u64,
    /// Aggregate memory budget across all leaf partitions.
    pub total_budget_bytes: u64,
}

/// Convert core [`SlabSpec`] to wire [`wire::WireSlabSpec`].
#[must_use]
pub const fn to_wire_slab_spec(spec: &SlabSpec) -> wire::WireSlabSpec {
    wire::WireSlabSpec {
        row_bytes: spec.row_bytes,
        align_rows: spec.align_rows,
        halo_bytes: spec.halo_bytes,
    }
}

/// Convert wire [`wire::WireSlabSpec`] back to core [`SlabSpec`].
#[must_use]
pub const fn from_wire_slab_spec(spec: wire::WireSlabSpec) -> SlabSpec {
    SlabSpec {
        row_bytes: spec.row_bytes,
        align_rows: spec.align_rows,
        halo_bytes: spec.halo_bytes,
    }
}

fn to_u32_index(index: usize, label: &str) -> HostResult<u32> {
    u32::try_from(index)
        .map_err(|_| HostError::invalid_args(format!("sub-cluster {label} index overflows u32")))
}

fn to_wire_inline_word(word: InlineWord) -> HostResult<wire::WireInlineWord> {
    Ok(wire::WireInlineWord {
        argument: to_u32_index(word.argument, "argument")?,
        offset_bytes: to_u32_index(word.offset_bytes, "offset_bytes")?,
    })
}

fn from_wire_inline_word(word: wire::WireInlineWord) -> InlineWord {
    InlineWord {
        argument: word.argument as usize,
        offset_bytes: word.offset_bytes as usize,
    }
}

fn to_wire_unit_extent(extent: UnitExtent) -> wire::WireUnitExtent {
    match extent {
        UnitExtent::Whole => wire::WireUnitExtent::Whole,
        UnitExtent::Clipped(n) => wire::WireUnitExtent::Clipped(n),
        UnitExtent::Mirrored(n) => wire::WireUnitExtent::Mirrored(n),
        UnitExtent::Tiled {
            rows,
            columns,
            stride_bytes,
            total,
        } => wire::WireUnitExtent::Tiled {
            rows,
            columns,
            stride_bytes,
            total,
        },
    }
}

fn from_wire_unit_extent(extent: wire::WireUnitExtent) -> UnitExtent {
    match extent {
        wire::WireUnitExtent::Whole => UnitExtent::Whole,
        wire::WireUnitExtent::Clipped(n) => UnitExtent::Clipped(n),
        wire::WireUnitExtent::Mirrored(n) => UnitExtent::Mirrored(n),
        wire::WireUnitExtent::Tiled {
            rows,
            columns,
            stride_bytes,
            total,
        } => UnitExtent::Tiled {
            rows,
            columns,
            stride_bytes,
            total,
        },
    }
}

fn to_wire_unit_write(write: &UnitWrite) -> HostResult<wire::WireUnitWrite> {
    Ok(wire::WireUnitWrite {
        argument: to_u32_index(write.argument, "unit write argument")?,
        base_bytes: write.base_bytes,
        bytes_per_unit: write.bytes_per_unit,
        extent: to_wire_unit_extent(write.extent),
    })
}

fn from_wire_unit_write(write: &wire::WireUnitWrite) -> UnitWrite {
    UnitWrite {
        argument: write.argument as usize,
        base_bytes: write.base_bytes,
        bytes_per_unit: write.bytes_per_unit,
        extent: from_wire_unit_extent(write.extent),
    }
}

fn to_wire_slab_binding(binding: &SlabBinding) -> HostResult<wire::WireSlabBinding> {
    let read_window = binding.read_window.map(|w| match w {
        SlabReadWindow::LocalHalo {
            bytes_per_unit,
            before_bytes,
            after_bytes,
            align_units,
        } => wire::WireSlabReadWindow::LocalHalo {
            bytes_per_unit,
            before_bytes,
            after_bytes,
            align_units,
        },
        SlabReadWindow::ExplicitGather {
            offset_bytes,
            len_bytes,
        } => wire::WireSlabReadWindow::ExplicitGather {
            offset_bytes,
            len_bytes,
        },
    });
    Ok(wire::WireSlabBinding {
        argument: to_u32_index(binding.argument, "slab binding argument")?,
        origin_argument: to_wire_inline_word(binding.origin_argument)?,
        element_bytes: binding.element_bytes,
        local_stride: binding.local_stride,
        read_window,
    })
}

fn from_wire_slab_binding(binding: &wire::WireSlabBinding) -> SlabBinding {
    let read_window = binding.read_window.map(|w| match w {
        wire::WireSlabReadWindow::LocalHalo {
            bytes_per_unit,
            before_bytes,
            after_bytes,
            align_units,
        } => SlabReadWindow::LocalHalo {
            bytes_per_unit,
            before_bytes,
            after_bytes,
            align_units,
        },
        wire::WireSlabReadWindow::ExplicitGather {
            offset_bytes,
            len_bytes,
        } => SlabReadWindow::ExplicitGather {
            offset_bytes,
            len_bytes,
        },
    });
    SlabBinding {
        argument: binding.argument as usize,
        origin_argument: from_wire_inline_word(binding.origin_argument),
        element_bytes: binding.element_bytes,
        local_stride: binding.local_stride,
        read_window,
    }
}

const fn to_wire_fallback(reason: SpanFallback) -> wire::WireSpanFallback {
    match reason {
        SpanFallback::WritesNotLaneLocal => wire::WireSpanFallback::WritesNotLaneLocal,
        SpanFallback::Recipe => wire::WireSpanFallback::Recipe,
        SpanFallback::Staged => wire::WireSpanFallback::Staged,
        SpanFallback::NoLaneRange => wire::WireSpanFallback::NoLaneRange,
        SpanFallback::NotLinear => wire::WireSpanFallback::NotLinear,
        SpanFallback::Unstated => wire::WireSpanFallback::Unstated,
    }
}

const fn from_wire_fallback(reason: wire::WireSpanFallback) -> SpanFallback {
    match reason {
        wire::WireSpanFallback::WritesNotLaneLocal => SpanFallback::WritesNotLaneLocal,
        wire::WireSpanFallback::Recipe => SpanFallback::Recipe,
        wire::WireSpanFallback::Staged => SpanFallback::Staged,
        wire::WireSpanFallback::NoLaneRange => SpanFallback::NoLaneRange,
        wire::WireSpanFallback::NotLinear => SpanFallback::NotLinear,
        wire::WireSpanFallback::Unstated => SpanFallback::Unstated,
    }
}

/// Convert core [`LaunchSpan`] to wire [`wire::WireLaunchSpan`].
///
/// # Errors
/// Returns [`HostError::invalid_args`] if any argument index overflows `u32`.
pub fn to_wire_launch_span(span: &LaunchSpan) -> HostResult<wire::WireLaunchSpan> {
    match span {
        LaunchSpan::Split {
            lane_range_arg,
            lanes,
            own_writes,
            min_nonzero_u32,
            fault_records,
            slab_bindings,
        } => Ok(wire::WireLaunchSpan::Split {
            lane_range_arg: to_wire_inline_word(*lane_range_arg)?,
            lanes: *lanes,
            own_writes: own_writes
                .iter()
                .map(to_wire_unit_write)
                .collect::<HostResult<Vec<_>>>()?,
            min_nonzero_u32: min_nonzero_u32
                .iter()
                .map(|&idx| to_u32_index(idx, "min_nonzero_u32"))
                .collect::<HostResult<Vec<_>>>()?,
            fault_records: fault_records
                .iter()
                .map(|&idx| to_u32_index(idx, "fault_records"))
                .collect::<HostResult<Vec<_>>>()?,
            slab_bindings: slab_bindings
                .iter()
                .map(to_wire_slab_binding)
                .collect::<HostResult<Vec<_>>>()?,
        }),
        LaunchSpan::SplitWorkgroups {
            range_arg,
            workgroups_per_unit,
            own_writes,
            min_nonzero_u32,
            slab_bindings,
        } => Ok(wire::WireLaunchSpan::SplitWorkgroups {
            range_arg: to_wire_inline_word(*range_arg)?,
            workgroups_per_unit: *workgroups_per_unit,
            own_writes: own_writes
                .iter()
                .map(to_wire_unit_write)
                .collect::<HostResult<Vec<_>>>()?,
            min_nonzero_u32: min_nonzero_u32
                .iter()
                .map(|&idx| to_u32_index(idx, "min_nonzero_u32"))
                .collect::<HostResult<Vec<_>>>()?,
            slab_bindings: slab_bindings
                .iter()
                .map(to_wire_slab_binding)
                .collect::<HostResult<Vec<_>>>()?,
        }),
        LaunchSpan::Replicate => Ok(wire::WireLaunchSpan::Replicate),
        LaunchSpan::First {
            written,
            local,
            reason,
        } => Ok(wire::WireLaunchSpan::First {
            written: written
                .iter()
                .map(|w| {
                    Ok(wire::WireBindingWriteRange {
                        argument: to_u32_index(w.argument, "first written argument")?,
                        offset_bytes: w.offset_bytes,
                        len_bytes: w.len_bytes,
                    })
                })
                .collect::<HostResult<Vec<_>>>()?,
            local: local
                .iter()
                .map(|&idx| to_u32_index(idx, "first local argument"))
                .collect::<HostResult<Vec<_>>>()?,
            reason: to_wire_fallback(*reason),
        }),
    }
}

/// Convert wire [`wire::WireLaunchSpan`] back to core [`LaunchSpan`].
#[must_use]
pub fn from_wire_launch_span(span: &wire::WireLaunchSpan) -> LaunchSpan {
    match span {
        wire::WireLaunchSpan::Split {
            lane_range_arg,
            lanes,
            own_writes,
            min_nonzero_u32,
            fault_records,
            slab_bindings,
        } => LaunchSpan::Split {
            lane_range_arg: from_wire_inline_word(*lane_range_arg),
            lanes: *lanes,
            own_writes: own_writes.iter().map(from_wire_unit_write).collect(),
            min_nonzero_u32: min_nonzero_u32.iter().map(|&idx| idx as usize).collect(),
            fault_records: fault_records.iter().map(|&idx| idx as usize).collect(),
            slab_bindings: slab_bindings.iter().map(from_wire_slab_binding).collect(),
        },
        wire::WireLaunchSpan::SplitWorkgroups {
            range_arg,
            workgroups_per_unit,
            own_writes,
            min_nonzero_u32,
            slab_bindings,
        } => LaunchSpan::SplitWorkgroups {
            range_arg: from_wire_inline_word(*range_arg),
            workgroups_per_unit: *workgroups_per_unit,
            own_writes: own_writes.iter().map(from_wire_unit_write).collect(),
            min_nonzero_u32: min_nonzero_u32.iter().map(|&idx| idx as usize).collect(),
            slab_bindings: slab_bindings.iter().map(from_wire_slab_binding).collect(),
        },
        wire::WireLaunchSpan::Replicate => LaunchSpan::Replicate,
        wire::WireLaunchSpan::First {
            written,
            local,
            reason,
        } => LaunchSpan::First {
            written: written
                .iter()
                .map(|w| BindingWriteRange {
                    argument: w.argument as usize,
                    offset_bytes: w.offset_bytes,
                    len_bytes: w.len_bytes,
                })
                .collect(),
            local: local.iter().map(|&idx| idx as usize).collect(),
            reason: from_wire_fallback(*reason),
        },
    }
}

/// One remote recursive `faber controller` exposed to a parent `SpanningRuntime` as a
/// spanning [`DeviceRuntime`].
pub struct RemoteSubCluster {
    node: Arc<Mutex<NodeClient>>,
    worker_id: wire::WorkerId,
    controller_slot: u32,
    leaf_count: usize,
    device_kind: WorkerDeviceKind,
    device_class: DeviceClass,
    device_id: PhysicalDeviceId,
    descriptor: wire::PartitionDescriptor,
    worker_image_sha256: [u8; 32],
    opened: bool,
}

impl RemoteSubCluster {
    fn lock_node(&self) -> std::sync::MutexGuard<'_, NodeClient> {
        self.node.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl DeviceRuntime for RemoteSubCluster {
    fn class(&self) -> DeviceClass {
        self.device_class
    }

    fn spans_partitions(&self) -> bool {
        true
    }

    fn spans_physical_devices(&self) -> bool {
        true
    }

    fn owns_private_partitions(&self) -> bool {
        true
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
        self.open_partitions(std::slice::from_ref(partition))
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        if self.opened {
            return Err(HostError::internal("remote sub-cluster is already open"));
        }
        if partitions.len() != self.leaf_count {
            return Err(HostError::invalid_args(format!(
                "remote sub-cluster controller {} expected {} leaf partitions, got {}",
                self.worker_id.0,
                self.leaf_count,
                partitions.len()
            )));
        }
        self.opened = true;
        Ok(())
    }

    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.lock_node()
            .compile_for_partition(self.controller_slot, source)
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.lock_node().alloc_for_partition(
            self.controller_slot,
            len_bytes,
            false,
            self.device_class,
            self.device_id.clone(),
        )
    }

    fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.lock_node().alloc_for_partition(
            self.controller_slot,
            len_bytes,
            true,
            self.device_class,
            self.device_id.clone(),
        )
    }

    fn alloc_slab_window(
        &mut self,
        global_len_bytes: u64,
        spec: &SlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
    ) -> HostResult<DeviceHandle> {
        self.lock_node().alloc_slab_window_for_partition(
            self.controller_slot,
            global_len_bytes,
            to_wire_slab_spec(spec),
            owned,
            extent,
            zeroed,
            self.device_class,
            self.device_id.clone(),
        )
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported(
            "remote sub-cluster controllers do not wrap host-mapped regions",
        ))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        self.lock_node().write_for_partition(
            self.controller_slot,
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
            self.controller_slot,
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
            self.controller_slot,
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
        self.lock_node().read_for_partition(
            self.controller_slot,
            buffer.id,
            offset_bytes,
            len_bytes,
        )
    }

    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let written: Vec<wire::WireBindingWriteRange> = args
            .iter()
            .enumerate()
            .filter_map(|(argument, arg)| match arg {
                Arg::Buffer { span_bytes, .. } => {
                    u32::try_from(argument)
                        .ok()
                        .map(|arg_idx| wire::WireBindingWriteRange {
                            argument: arg_idx,
                            offset_bytes: 0,
                            len_bytes: *span_bytes,
                        })
                }
                Arg::Bytes(_) => None,
            })
            .collect();
        self.lock_node().submit_sub_span_for_partition(
            self.controller_slot,
            module,
            entry,
            args,
            geometry,
            wire::WireLaunchSpan::First {
                written,
                local: Vec::new(),
                reason: wire::WireSpanFallback::Unstated,
            },
            (0, 0),
        )
    }

    fn launch_spanned(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: &LaunchSpan,
    ) -> HostResult<LaunchId> {
        let wire_span = to_wire_launch_span(span)?;
        self.lock_node().submit_sub_span_for_partition(
            self.controller_slot,
            module,
            entry,
            args,
            geometry,
            wire_span,
            (0, 0),
        )
    }

    fn launch_sub_span(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: &LaunchSpan,
        unit_range: (u64, u64),
    ) -> HostResult<LaunchId> {
        let wire_span = to_wire_launch_span(span)?;
        self.lock_node().submit_sub_span_for_partition(
            self.controller_slot,
            module,
            entry,
            args,
            geometry,
            wire_span,
            unit_range,
        )
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        Some(PeerEndpoint {
            device: self.controller_slot,
            context: self.worker_id.0,
        })
    }

    fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        if peer.context == self.worker_id.0 {
            Ok(PeerLinkClass::SameDevice)
        } else {
            Ok(PeerLinkClass::ClusterPeer)
        }
    }

    fn sync(&mut self) -> HostResult<()> {
        self.lock_node()
            .sync_for_partition(self.controller_slot, true)
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.lock_node()
            .release_for_partition(self.controller_slot, handle)
    }

    fn owns_handle(&self, handle: &DeviceHandle) -> bool {
        self.lock_node()
            .owns_handle_for_partition(self.controller_slot, handle)
    }

    fn blocking_wait_ns(&self) -> u64 {
        self.lock_node()
            .blocking_wait_ns_for_partition(self.controller_slot)
    }

    fn stats(&self) -> RuntimeStats {
        self.lock_node().stats_for_subcluster(
            self.controller_slot,
            self.leaf_count,
            self.worker_image_sha256,
        )
    }
}

/// Open a recursive multi-tier mesh cluster over `D_0` child `faber controller` daemons
/// into a [`SpanningRuntime::from_nested_mesh`] backed by [`TcpClusterFabric`].
///
/// # Errors
/// Returns host errors for invalid mesh shapes, connection/admission failures, or runtime open failures.
pub fn open_subcluster_mesh(config: SubClusterMeshConfig) -> HostResult<(OpenedDevice, String)> {
    let outer_count = config.cluster.workers.len();
    let Some((outer_axis, _)) = config.mesh.split_outer() else {
        return Err(HostError::invalid_args(
            "sub-cluster mesh requires rank >= 2",
        ));
    };
    let expected_outer = usize::try_from(outer_axis.size())
        .map_err(|_| HostError::invalid_args("outer axis extent overflows usize"))?;
    if outer_count != expected_outer {
        return Err(HostError::invalid_args(format!(
            "sub-cluster mesh expects {expected_outer} child controllers, got {outer_count}"
        )));
    }
    let leaf_stride = config.mesh.strides()[0];
    let total_partitions = config.mesh.total_partitions();
    let device_kind = config.device;
    let device_class = device_class_for_kind(device_kind);
    let device_label = match device_kind {
        WorkerDeviceKind::Cuda => "cuda",
        WorkerDeviceKind::FakeCuda => "cuda (fake-cuda)",
        WorkerDeviceKind::Metal => "metal",
        WorkerDeviceKind::Cpu => {
            return Err(HostError::invalid_args(
                "CPU topology is unsupported by GPU sub-cluster controller opener",
            ));
        }
    };
    let worker_image_sha256 = executable_digest()
        .map_err(|err| HostError::internal(format!("controller executable digest: {err}")))?
        .0;
    let global_completion = Arc::new(AtomicU64::new(0));
    let coordinator_id = &config.cluster.coordinator;
    let connect_items: Vec<_> = config.cluster.workers.clone();
    let per_leaf_budget_bytes = config.per_partition_budget_bytes;
    let connected =
        run_bounded_parallel(connect_items, MAX_CLUSTER_CONTROL_THREADS, |worker_cfg| {
            let worker_id = worker_cfg.worker;
            let mut client = NodeClient::connect_with_features(
                worker_cfg,
                coordinator_id,
                None,
                None,
                global_completion.clone(),
                wire::FEATURE_SUBCLUSTER,
            )?;
            client.set_subcluster_leaf_budget(leaf_stride, per_leaf_budget_bytes);
            Ok((worker_id, Arc::new(Mutex::new(client))))
        });
    let mut nodes: BTreeMap<wire::WorkerId, Arc<Mutex<NodeClient>>> = BTreeMap::new();
    for entry in connected {
        let (worker_id, node_arc) = entry?;
        nodes.insert(worker_id, node_arc);
    }

    let mut snapshot_devices = BTreeMap::new();
    let mut virtual_devices = Vec::with_capacity(total_partitions);
    let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::with_capacity(outer_count);
    let mut partition_owners = Vec::with_capacity(outer_count);

    for (controller_idx, worker_cfg) in config.cluster.workers.iter().enumerate() {
        let controller_slot = worker_cfg
            .partitions
            .first()
            .map_or(u32::try_from(controller_idx).unwrap_or(u32::MAX), |p| p.id);
        let descriptor = {
            let node = nodes[&worker_cfg.worker]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut desc = node
                .partition_descriptors()
                .first()
                .cloned()
                .ok_or_else(|| {
                    HostError::internal(format!(
                        "controller {} admission omitted representative descriptor",
                        worker_cfg.worker.0
                    ))
                })?;
            desc.id = controller_slot;
            desc
        };
        let physical_id =
            physical_id_for_remote_partition(worker_cfg.worker, controller_slot, device_kind);
        let entry = discovery_entry_for_descriptor(
            worker_cfg.worker,
            device_kind,
            physical_id.clone(),
            &descriptor,
        );
        let caps = capabilities_from_descriptor(&descriptor);
        snapshot_devices.insert(entry.ordinal, entry);

        let base_leaf = controller_idx.saturating_mul(leaf_stride);
        for local_leaf in 0..leaf_stride {
            let global_id = u32::try_from(base_leaf.saturating_add(local_leaf))
                .map_err(|_| HostError::invalid_args("sub-cluster leaf partition id overflows"))?;
            let binding = WorkerEndpointBinding {
                coordinator: physical_id.clone(),
                worker: WorkerIdentity::new(
                    CoreWorkerId::new(worker_cfg.worker.0),
                    WorkerIncarnation::new(worker_cfg.incarnation.0),
                ),
                local_partition: global_id,
                cpu_workers: None,
            };
            let vdev = VirtualDevice::worker_endpoint(
                VirtualDevicePartitionId::new(u64::from(global_id)),
                device_class,
                binding,
                caps,
                MemoryBudget::new(config.per_partition_budget_bytes),
                SafePhysicalLimit::new(config.per_partition_budget_bytes),
            )
            .map_err(|_| HostError::invalid_args("sub-cluster leaf memory policy refused"))?;
            virtual_devices.push(vdev);
        }

        children.push(Box::new(RemoteSubCluster {
            node: nodes[&worker_cfg.worker].clone(),
            worker_id: worker_cfg.worker,
            controller_slot,
            leaf_count: leaf_stride,
            device_kind,
            device_class,
            device_id: physical_id,
            descriptor,
            worker_image_sha256,
            opened: false,
        }));
        partition_owners.push((worker_cfg.worker, controller_slot));
    }

    let snapshot = DeviceDiscoverySnapshot::new(0, snapshot_devices, P2pProbeState::Attempted);
    let fabric = TcpClusterFabric::new(nodes, partition_owners);
    let mesh_shape_text = config
        .mesh
        .shape()
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let mut spanning =
        SpanningRuntime::from_nested_mesh(config.mesh, children, Some(Box::new(fabric)))?;
    spanning.open_partitions(&virtual_devices)?;

    let mut parts_iter = virtual_devices.into_iter();
    let device = parts_iter
        .next()
        .ok_or_else(|| HostError::invalid_args("sub-cluster mesh has no partitions"))?;
    let receipt = format!(
        "device: logical {device_label} mesh [{mesh_shape_text}] over {outer_count} sub-cluster controllers ({total_partitions} partitions, declared memory budget {} bytes)",
        config.total_budget_bytes
    );
    Ok((
        OpenedDevice {
            snapshot,
            device,
            spanned: parts_iter.collect(),
            runtime: Box::new(spanning),
        },
        receipt,
    ))
}
