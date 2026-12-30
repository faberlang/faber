//! Cluster-spanning foundations: `clear_range` forwarding, pre-built
//! `from_children` cluster topologies, batched `ClusterFabric` transfers,
//! pipelined `slab_read`, and sparse `SpanStats::links` at high partition counts.

use super::*;
use crate::backend::DeviceBackend;
use crate::cluster_plan::{WorkerId, WorkerIdentity, WorkerIncarnation};
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use crate::partition::{
    MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId, WorkerEndpointBinding,
};
use crate::runtime::{EntryGpuStats, ReadbackToken};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    ClearRange { child: usize, offset: u64, len: u64 },
    Write { child: usize, offset: u64, len: u64 },
    ReadAsync { child: usize, offset: u64, len: u64 },
    CompleteReadback { child: usize, len: u64 },
    PeerCopy { from: usize, to: usize, len: u64 },
    ClusterBatch(Vec<(usize, usize, u64, u64, u64)>),
    Launch { child: usize, entry: String },
}

#[derive(Clone)]
struct ClusterRig {
    events: Arc<Mutex<Vec<Event>>>,
    entry_gpu: Arc<Mutex<BTreeMap<usize, Vec<EntryGpuStats>>>>,
    /// Shared per-child buffer storage indexed by `(child, handle_id)` so the
    /// mock `ClusterFabric` and local `Peer` copies can move real bytes.
    storage: Arc<Mutex<BTreeMap<(usize, u64), Vec<u8>>>>,
    peer_wire: Arc<Mutex<BTreeMap<u64, Vec<u8>>>>,
    next_id: Arc<AtomicU64>,
    per_node: usize,
    fail_fabric: Arc<Mutex<Option<HostError>>>,
    fail_read_async_child: Arc<Mutex<Option<(usize, HostError)>>>,
    fail_complete_readback_child: Arc<Mutex<Option<(usize, HostError)>>>,
}

impl ClusterRig {
    fn new(per_node: usize) -> Self {
        Self {
            events: Arc::default(),
            entry_gpu: Arc::default(),
            storage: Arc::default(),
            peer_wire: Arc::default(),
            next_id: Arc::new(AtomicU64::new(1)),
            per_node: per_node.max(1),
            fail_fabric: Arc::default(),
            fail_read_async_child: Arc::default(),
            fail_complete_readback_child: Arc::default(),
        }
    }

    fn events(&self) -> Vec<Event> {
        self.events.lock().expect("events").clone()
    }

    fn clear_events(&self) {
        self.events.lock().expect("events").clear();
    }

    fn note(&self, event: Event) {
        self.events.lock().expect("events").push(event);
    }

    fn node_of(&self, child: usize) -> usize {
        child / self.per_node
    }
}

struct MockClusterFabric {
    rig: ClusterRig,
}

impl ClusterFabric for MockClusterFabric {
    fn transfer_batch(&mut self, transfers: &[ClusterTransfer]) -> HostResult<()> {
        if let Some(err) = self.rig.fail_fabric.lock().expect("fail_fabric").take() {
            return Err(err);
        }
        let summary: Vec<(usize, usize, u64, u64, u64)> = transfers
            .iter()
            .map(|t| (t.from, t.to, t.source_offset, t.destination_offset, t.len))
            .collect();
        self.rig.note(Event::ClusterBatch(summary));

        let mut store = self.rig.storage.lock().expect("storage");
        // Snapshot all sources before writing destinations so concurrent
        // bidirectional transfers observe consistent pre-transfer bytes.
        let mut payloads = Vec::with_capacity(transfers.len());
        for t in transfers {
            let src = store
                .get(&(t.from, t.source_handle.id))
                .ok_or_else(|| HostError::device_invalid_handle("cluster fabric: missing src"))?;
            let start = usize::try_from(t.source_offset).expect("offset");
            let end = start + usize::try_from(t.len).expect("len");
            payloads.push(src[start..end].to_vec());
        }
        for (t, bytes) in transfers.iter().zip(payloads) {
            let dst = store
                .get_mut(&(t.to, t.destination_handle.id))
                .ok_or_else(|| HostError::device_invalid_handle("cluster fabric: missing dst"))?;
            let start = usize::try_from(t.destination_offset).expect("offset");
            let end = start + bytes.len();
            dst[start..end].copy_from_slice(&bytes);
        }
        Ok(())
    }
}

struct MockClusterChild {
    rig: ClusterRig,
    class: DeviceClass,
    index: usize,
    partition: Option<VirtualDevice>,
    next_handle: u64,
    pending_readbacks: BTreeMap<ReadbackToken, Vec<u8>>,
    gpu_timing: bool,
    enable_links: bool,
}

impl MockClusterChild {
    fn new(rig: ClusterRig, class: DeviceClass, index: usize, enable_links: bool) -> Self {
        Self {
            rig,
            class,
            index,
            partition: None,
            next_handle: 0,
            pending_readbacks: BTreeMap::new(),
            gpu_timing: false,
            enable_links,
        }
    }

    fn read_bytes(&self, handle: &DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        let store = self.rig.storage.lock().expect("storage");
        let buf = store
            .get(&(self.index, handle.id))
            .ok_or_else(|| HostError::device_invalid_handle("unknown child buffer"))?;
        let start = usize::try_from(offset).expect("offset");
        let end = start + usize::try_from(len).expect("len");
        if end > buf.len() {
            return Err(HostError::invalid_args("read out of range"));
        }
        Ok(buf[start..end].to_vec())
    }
}

impl DeviceRuntime for MockClusterChild {
    fn class(&self) -> DeviceClass {
        self.class
    }

    fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        Ok(())
    }

    fn open_partitions(&mut self, partitions: &[VirtualDevice]) -> HostResult<()> {
        self.partition = partitions.first().cloned();
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.next_handle += 1;
        let id = self.next_handle;
        self.rig.storage.lock().expect("storage").insert(
            (self.index, id),
            vec![0; usize::try_from(len_bytes).expect("len")],
        );
        let partition = self.partition.as_ref().expect("open");
        Ok(DeviceHandle {
            class: self.class,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id,
            device: partition.bound_device().cloned().expect("bound"),
            partition: partition.partition_id(),
        })
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_not_yet("mock wrap_mapped"))
    }

    fn write(&mut self, buffer: DeviceHandle, offset_bytes: u64, bytes: &[u8]) -> HostResult<()> {
        self.rig.note(Event::Write {
            child: self.index,
            offset: offset_bytes,
            len: bytes.len() as u64,
        });
        let mut store = self.rig.storage.lock().expect("storage");
        let buf = store
            .get_mut(&(self.index, buffer.id))
            .ok_or_else(|| HostError::device_invalid_handle("unknown buffer"))?;
        let start = usize::try_from(offset_bytes).expect("offset");
        let end = start + bytes.len();
        if end > buf.len() {
            return Err(HostError::invalid_args("write out of range"));
        }
        buf[start..end].copy_from_slice(bytes);
        Ok(())
    }

    fn clear_range(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        self.rig.note(Event::ClearRange {
            child: self.index,
            offset: offset_bytes,
            len: len_bytes,
        });
        let mut store = self.rig.storage.lock().expect("storage");
        let buf = store
            .get_mut(&(self.index, buffer.id))
            .ok_or_else(|| HostError::device_invalid_handle("unknown buffer"))?;
        let start = usize::try_from(offset_bytes).expect("offset");
        let end = start + usize::try_from(len_bytes).expect("len");
        if end > buf.len() {
            return Err(HostError::invalid_args("clear out of range"));
        }
        buf[start..end].fill(0);
        Ok(())
    }

    fn read(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.read_bytes(&buffer, offset_bytes, len_bytes)
    }

    fn read_async(
        &mut self,
        buffer: DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<AsyncReadback> {
        self.rig.note(Event::ReadAsync {
            child: self.index,
            offset: offset_bytes,
            len: len_bytes,
        });
        if let Some((target, err)) = self
            .rig
            .fail_read_async_child
            .lock()
            .expect("fail_read")
            .clone()
            && target == self.index
        {
            return Err(err);
        }
        let bytes = self.read_bytes(&buffer, offset_bytes, len_bytes)?;
        let readback = AsyncReadback::pending()?;
        let token = readback.token().expect("pending token");
        self.pending_readbacks.insert(token, bytes);
        Ok(readback)
    }

    fn complete_readback(&mut self, readback: AsyncReadback) -> HostResult<Vec<u8>> {
        let token = readback
            .token()
            .ok_or_else(|| HostError::invalid_args("expected pending token"))?;
        let bytes = self
            .pending_readbacks
            .remove(&token)
            .ok_or_else(|| HostError::invalid_args("unknown readback token"))?;
        self.rig.note(Event::CompleteReadback {
            child: self.index,
            len: bytes.len() as u64,
        });
        if let Some((target, err)) = self
            .rig
            .fail_complete_readback_child
            .lock()
            .expect("fail_complete")
            .clone()
            && target == self.index
        {
            return Err(err);
        }
        Ok(bytes)
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.rig.note(Event::Launch {
            child: self.index,
            entry: entry.to_owned(),
        });
        let mut store = self.rig.storage.lock().expect("storage");
        match entry {
            "fill_lane" => {
                // Arg 0: output buffer, Arg 1: [first: u32, end: u32]
                let Arg::Buffer { id, .. } = args[0] else {
                    return Err(HostError::invalid_args("expected buffer"));
                };
                let Arg::Bytes(range) = args[1] else {
                    return Err(HostError::invalid_args("expected range"));
                };
                let first = u32::from_le_bytes(range[0..4].try_into().expect("first"));
                let end = u32::from_le_bytes(range[4..8].try_into().expect("end"));
                let buf = store.get_mut(&(self.index, id)).expect("buffer");
                for lane in first..end {
                    let pos = (lane as usize) * 4;
                    buf[pos..pos + 4].copy_from_slice(&(lane * 5 + 3).to_le_bytes());
                }
            }
            "write_first_word" => {
                let Arg::Buffer { id, .. } = args[0] else {
                    return Err(HostError::invalid_args("expected buffer"));
                };
                let buf = store.get_mut(&(self.index, id)).expect("buffer");
                buf[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            }
            "set_fault" => {
                // Write a nonzero u32 fault word at byte 0 on each partition.
                let Arg::Buffer { id, .. } = args[0] else {
                    return Err(HostError::invalid_args("expected buffer"));
                };
                let buf = store.get_mut(&(self.index, id)).expect("buffer");
                let word = (self.index as u32) + 10;
                buf[0..4].copy_from_slice(&word.to_le_bytes());
            }
            "stencil_slab" => {
                // Arg 0: src slab, Arg 1: dst slab, Arg 2: [first, end] lane range,
                // Arg 3: src slab origin [base_bytes: u64, len_bytes: u64],
                // Arg 4: dst slab origin [base_bytes: u64, len_bytes: u64].
                let Arg::Buffer { id: src_id, .. } = args[0] else {
                    return Err(HostError::invalid_args("expected src"));
                };
                let Arg::Buffer { id: dst_id, .. } = args[1] else {
                    return Err(HostError::invalid_args("expected dst"));
                };
                let Arg::Bytes(range) = args[2] else {
                    return Err(HostError::invalid_args("expected range"));
                };
                let Arg::Bytes(src_origin_bytes) = args[3] else {
                    return Err(HostError::invalid_args("expected src origin"));
                };
                let Arg::Bytes(dst_origin_bytes) = args[4] else {
                    return Err(HostError::invalid_args("expected dst origin"));
                };
                let first = u32::from_le_bytes(range[0..4].try_into().expect("first"));
                let end = u32::from_le_bytes(range[4..8].try_into().expect("end"));
                let src_origin =
                    u64::from_le_bytes(src_origin_bytes[0..8].try_into().expect("base"));
                let dst_origin =
                    u64::from_le_bytes(dst_origin_bytes[0..8].try_into().expect("base"));
                let src_buf = store.get(&(self.index, src_id)).expect("src").clone();
                let dst_buf = store.get_mut(&(self.index, dst_id)).expect("dst");
                let total_lanes = 16u32;
                for lane in first..end {
                    let read_u32 = |idx: u32| -> u32 {
                        let local =
                            usize::try_from((u64::from(idx) - src_origin) * 4).expect("local");
                        u32::from_le_bytes(src_buf[local..local + 4].try_into().expect("word"))
                    };
                    let left = if lane == 0 {
                        read_u32(0)
                    } else {
                        read_u32(lane - 1)
                    };
                    let center = read_u32(lane);
                    let right = if lane + 1 >= total_lanes {
                        read_u32(total_lanes - 1)
                    } else {
                        read_u32(lane + 1)
                    };
                    let out = left + center + right;
                    let dst_local =
                        usize::try_from((u64::from(lane) - dst_origin) * 4).expect("dst_local");
                    dst_buf[dst_local..dst_local + 4].copy_from_slice(&out.to_le_bytes());
                }
            }
            "noop" => {}
            other => return Err(HostError::invalid_args(format!("unknown entry {other}"))),
        }
        Ok(LaunchId::new(
            self.rig.next_id.fetch_add(1, Ordering::Relaxed),
        ))
    }

    fn sync(&mut self) -> HostResult<()> {
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        if let DeviceHandleKind::Buffer { .. } = handle.kind {
            self.rig
                .storage
                .lock()
                .expect("storage")
                .remove(&(self.index, handle.id));
        }
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats {
            entry_gpu: self
                .rig
                .entry_gpu
                .lock()
                .unwrap()
                .get(&self.index)
                .cloned()
                .unwrap_or_default(),
            live_modules: 1,
            last_encoder_gpu_us: vec![11],
            last_encoder_gpu_start_us: vec![3],
            ..RuntimeStats::default()
        }
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        self.enable_links.then_some(PeerEndpoint {
            device: u32::try_from(self.index).expect("idx"),
            context: (self.index as u64) + 1,
        })
    }

    fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        if !self.enable_links {
            return Ok(PeerLinkClass::HostStaged);
        }
        let from = peer.device as usize;
        if self.rig.node_of(from) == self.rig.node_of(self.index) {
            Ok(PeerLinkClass::Peer)
        } else {
            Ok(PeerLinkClass::ClusterPeer)
        }
    }

    fn peer_source(
        &mut self,
        buffer: &DeviceHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<PeerSource> {
        let bytes = self.read_bytes(buffer, offset_bytes, len_bytes)?;
        let token = self.rig.next_id.fetch_add(1, Ordering::Relaxed);
        self.rig
            .peer_wire
            .lock()
            .expect("wire")
            .insert(token, bytes);
        Ok(PeerSource {
            endpoint: self.peer_endpoint().expect("endpoint"),
            address: token,
            len: len_bytes,
        })
    }

    fn copy_from_peer(
        &mut self,
        destination: &DeviceHandle,
        destination_offset_bytes: u64,
        source: &PeerSource,
        _after: Option<StreamEvent>,
    ) -> HostResult<()> {
        let from = source.endpoint.device as usize;
        self.rig.note(Event::PeerCopy {
            from,
            to: self.index,
            len: source.len,
        });
        let bytes = self
            .rig
            .peer_wire
            .lock()
            .expect("wire")
            .get(&source.address)
            .cloned()
            .ok_or_else(|| HostError::invalid_args("missing peer source token"))?;
        let mut store = self.rig.storage.lock().expect("storage");
        let dst = store
            .get_mut(&(self.index, destination.id))
            .ok_or_else(|| HostError::device_invalid_handle("missing dst"))?;
        let start = usize::try_from(destination_offset_bytes).expect("offset");
        dst[start..start + bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        Ok(StreamEvent(
            self.rig.next_id.fetch_add(1, Ordering::Relaxed),
        ))
    }

    fn wait_event(&mut self, _event: StreamEvent) -> HostResult<()> {
        Ok(())
    }

    fn release_event(&mut self, _event: StreamEvent) {}
}

fn worker_partitions(count: usize, per_node: usize, class: DeviceClass) -> Vec<VirtualDevice> {
    let coordinator = PhysicalDeviceId::cpu("coordinator");
    let caps = DeviceCapabilities {
        compute_capability: ComputeCapability { major: 9, minor: 0 },
        sm_count: 132,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 49_152,
        workgroup_shared_memory_max_bytes: 232_448,
        collective_width: 32,
        unified_memory: false,
    };
    let budget = MemoryBudget::new(1 << 20);
    let safe_limit = SafePhysicalLimit::new(1 << 20);
    (0..count)
        .map(|index| {
            let node = index / per_node.max(1);
            let local = u32::try_from(index % per_node.max(1)).expect("local");
            let binding = WorkerEndpointBinding {
                coordinator: coordinator.clone(),
                worker: WorkerIdentity::new(
                    WorkerId::new(u64::try_from(node + 1).expect("node")),
                    WorkerIncarnation::new([u8::try_from((node + 1) & 0xFF).expect("byte"); 16]),
                ),
                local_partition: local,
                cpu_workers: None,
            };
            VirtualDevice::worker_endpoint(
                VirtualDevicePartitionId::new(u64::try_from(index + 1).expect("idx")),
                class,
                binding,
                caps.clone(),
                budget,
                safe_limit,
            )
            .expect("admit worker endpoint")
        })
        .collect()
}

fn open_cluster(
    count: usize,
    per_node: usize,
    class: DeviceClass,
) -> (SpanningRuntime, ModuleId, ClusterRig) {
    let rig = ClusterRig::new(per_node);
    let children: Vec<Box<dyn DeviceRuntime>> = (0..count)
        .map(|i| {
            Box::new(MockClusterChild::new(rig.clone(), class, i, true)) as Box<dyn DeviceRuntime>
        })
        .collect();
    let fabric = Box::new(MockClusterFabric { rig: rig.clone() });
    let mut runtime =
        SpanningRuntime::from_children(children, Some(fabric)).expect("from_children");
    let partitions = worker_partitions(count, per_node, class);
    runtime
        .open_partitions(&partitions)
        .expect("open_partitions");
    let module = runtime
        .compile(&ModuleSource::new(
            "mock-ptx",
            vec![
                "fill_lane".to_owned(),
                "write_first_word".to_owned(),
                "set_fault".to_owned(),
                "stencil_slab".to_owned(),
                "noop".to_owned(),
            ],
        ))
        .expect("compile");
    (runtime, module, rig)
}

#[test]
fn clear_range_delegates_to_children_for_shared_replica_and_slab_with_zero_host_bytes() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);

    // 1. Shared mode delegates directly to child 0 with zero host writes.
    let shared_rig = ClusterRig::new(1);
    let child = Box::new(MockClusterChild::new(shared_rig.clone(), cuda, 0, false));
    let mut shared = SpanningRuntime::shared(child);
    let parts = worker_partitions(2, 2, cuda);
    shared.open_partitions(&parts).expect("open shared");
    let buf = shared.alloc(16).expect("alloc");
    shared.write(buf.clone(), 0, &[0xAA; 16]).expect("write");
    shared_rig.clear_events();
    shared.clear_range(buf.clone(), 4, 8).expect("clear shared");
    assert_eq!(
        shared_rig.events(),
        vec![Event::ClearRange {
            child: 0,
            offset: 4,
            len: 8
        }]
    );
    let got = shared.read(buf, 0, 16).expect("read");
    assert_eq!(
        got,
        [
            0xAA, 0xAA, 0xAA, 0xAA, 0, 0, 0, 0, 0, 0, 0, 0, 0xAA, 0xAA, 0xAA, 0xAA
        ]
    );

    // 2. Private replica mode delegates to every child, settles deferred faults,
    // updates residency, and records zero host bytes.
    let (mut runtime, module, rig) = open_cluster(4, 2, cuda);
    let replica = runtime.alloc(32).expect("alloc replica");
    runtime
        .write(replica.clone(), 0, &[0x55; 32])
        .expect("seed");
    let stats_before = runtime.stats();
    // Leave a deferred fault on [0..16] across partitions.
    runtime
        .launch_spanned(
            module,
            "set_fault",
            &[
                Arg::Buffer {
                    id: replica.id,
                    offset_bytes: 0,
                    span_bytes: 16,
                },
                Arg::Bytes(&[0u8; 8]),
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 4,
                own_writes: Vec::new(),
                min_nonzero_u32: vec![0],
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("fault launch");
    rig.clear_events();
    // Clearing [0..16) fully covers the deferred fault range, so no host
    // combine write occurs and every child receives only ClearRange.
    runtime
        .clear_range(replica.clone(), 0, 16)
        .expect("clear replica");
    let events = rig.events();
    assert_eq!(
        events,
        vec![
            Event::ClearRange {
                child: 0,
                offset: 0,
                len: 16
            },
            Event::ClearRange {
                child: 1,
                offset: 0,
                len: 16
            },
            Event::ClearRange {
                child: 2,
                offset: 0,
                len: 16
            },
            Event::ClearRange {
                child: 3,
                offset: 0,
                len: 16
            },
        ]
    );
    let stats_after = runtime.stats();
    assert_eq!(
        stats_after.host_to_device_bytes, stats_before.host_to_device_bytes,
        "clear_range must not count host_to_device_bytes"
    );
    assert_eq!(
        stats_after.span.as_ref().expect("span").replica_write_bytes,
        stats_before
            .span
            .as_ref()
            .expect("span")
            .replica_write_bytes,
        "clear_range must not count replica_write_bytes"
    );
    // Out-of-bounds clear fails closed.
    assert!(runtime.clear_range(replica.clone(), 24, 16).is_err());
    // Reading back shows cleared prefix and untouched tail (and no stale fault).
    let read = runtime.read(replica, 0, 32).expect("read replica");
    assert_eq!(&read[0..16], &[0u8; 16]);
    assert_eq!(&read[16..32], &[0x55u8; 16]);

    // 3. Private slab mode delegates only to intersecting partition extents
    // (including halos) with zero host bytes.
    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 4,
    });
    let slab = runtime
        .alloc_laid_out(64, &slab_layout)
        .expect("alloc slab");
    runtime
        .write(slab.clone(), 0, &[0x77; 64])
        .expect("seed slab");
    let before_slab = runtime.stats();
    rig.clear_events();
    // Clear bytes [12..24]: intersects partition 0's share+right halo [0..20)
    // and partition 1's left halo+share [12..36), not partitions 2 or 3.
    runtime
        .clear_range(slab.clone(), 12, 12)
        .expect("clear slab");
    let slab_events = rig.events();
    assert_eq!(
        slab_events,
        vec![
            Event::ClearRange {
                child: 0,
                offset: 12,
                len: 8
            },
            Event::ClearRange {
                child: 1,
                offset: 0,
                len: 12
            },
        ]
    );
    let after_slab = runtime.stats();
    assert_eq!(
        after_slab.host_to_device_bytes,
        before_slab.host_to_device_bytes
    );
    assert_eq!(
        after_slab.span.as_ref().expect("span").host_scatters,
        before_slab.span.as_ref().expect("span").host_scatters
    );
    let slab_read = runtime.read(slab.clone(), 0, 64).expect("read slab");
    assert_eq!(&slab_read[0..12], &[0x77u8; 12]);
    assert_eq!(&slab_read[12..24], &[0u8; 12]);
    assert_eq!(&slab_read[24..64], &[0x77u8; 40]);
    assert!(runtime.clear_range(slab, 60, 8).is_err());
}

#[test]
fn from_children_validates_invariants_and_supports_worker_endpoints_and_mixed_peer_cluster_links() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);

    // Empty children rejected.
    assert!(SpanningRuntime::from_children(Vec::new(), None).is_err());

    // Mixed device classes rejected.
    let rig_mix = ClusterRig::new(1);
    let mixed: Vec<Box<dyn DeviceRuntime>> = vec![
        Box::new(MockClusterChild::new(rig_mix.clone(), cuda, 0, false)),
        Box::new(MockClusterChild::new(rig_mix, DeviceClass::Cpu, 1, false)),
    ];
    assert!(SpanningRuntime::from_children(mixed, None).is_err());

    // Partition count mismatch rejected at open_partitions.
    let rig_count = ClusterRig::new(2);
    let two: Vec<Box<dyn DeviceRuntime>> = (0..2)
        .map(|i| {
            Box::new(MockClusterChild::new(rig_count.clone(), cuda, i, false))
                as Box<dyn DeviceRuntime>
        })
        .collect();
    let mut rt_count = SpanningRuntime::from_children(two, None).expect("from_children");
    assert!(
        rt_count
            .open_partitions(&worker_partitions(4, 2, cuda))
            .is_err()
    );

    // ClusterPeer link without a ClusterFabric fails closed during probe_links.
    let rig_nofab = ClusterRig::new(1);
    let two_nodes: Vec<Box<dyn DeviceRuntime>> = (0..2)
        .map(|i| {
            Box::new(MockClusterChild::new(rig_nofab.clone(), cuda, i, true))
                as Box<dyn DeviceRuntime>
        })
        .collect();
    let mut rt_nofab = SpanningRuntime::from_children(two_nodes, None).expect("from_children");
    assert!(
        rt_nofab
            .open_partitions(&worker_partitions(2, 1, cuda))
            .is_err()
    );

    // 2 nodes x 2 GPUs = 4 partitions: intra-node Peer, inter-node ClusterPeer.
    let (mut runtime, module, rig) = open_cluster(4, 2, cuda);
    assert_eq!(runtime.class(), cuda);
    assert!(runtime.spans_partitions());
    assert!(runtime.owns_private_partitions());
    assert!(!runtime.requires_private_partition_facts());
    assert!(runtime.spans_physical_devices());

    let buf = runtime.alloc(64).expect("alloc");
    rig.clear_events();

    // 1. Split launch: 16 lanes (4 lanes/partition) with own-write gather.
    let range_bytes = [0u8; 8];
    runtime
        .launch_spanned(
            module,
            "fill_lane",
            &[
                Arg::Buffer {
                    id: buf.id,
                    offset_bytes: 0,
                    span_bytes: 64,
                },
                Arg::Bytes(&range_bytes),
            ],
            LaunchGeometry::new([1, 1, 1], [16, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 16,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split launch");

    // Verify all 4 partitions received all 16 lanes correctly.
    let expected: Vec<u8> = (0u32..16).flat_map(|l| (l * 5 + 3).to_le_bytes()).collect();
    for child in 0..4 {
        assert_eq!(
            runtime
                .read_child(child, buf.id, 0, 64)
                .expect("child read"),
            expected,
            "partition {child} replica mismatch"
        );
    }

    // Intra-node copies went through PeerCopy (0<->1, 2<->3 = 4 copies).
    // Inter-node copies arrived in ONE batched ClusterBatch (8 cross-node pairs).
    let events = rig.events();
    let peer_copies = events
        .iter()
        .filter(|e| matches!(e, Event::PeerCopy { .. }))
        .count();
    let cluster_batches: Vec<&Vec<(usize, usize, u64, u64, u64)>> = events
        .iter()
        .filter_map(|e| match e {
            Event::ClusterBatch(batch) => Some(batch),
            _ => None,
        })
        .collect();
    assert_eq!(peer_copies, 4);
    assert_eq!(cluster_batches.len(), 1);
    assert_eq!(cluster_batches[0].len(), 8);

    // 2. First launch: writes word 0 on partition 0, broadcasts locally via Peer
    // (0->1) and remotely via ClusterBatch (0->2, 0->3 in one batch).
    rig.clear_events();
    runtime
        .launch_spanned(
            module,
            "write_first_word",
            &[Arg::Buffer {
                id: buf.id,
                offset_bytes: 0,
                span_bytes: 64,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 0,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("first launch");
    for child in 0..4 {
        assert_eq!(
            runtime.read_child(child, buf.id, 0, 4).expect("word 0"),
            0xDEAD_BEEFu32.to_le_bytes()
        );
    }
    let first_batches: Vec<usize> = rig
        .events()
        .iter()
        .filter_map(|e| match e {
            Event::ClusterBatch(batch) => Some(batch.len()),
            _ => None,
        })
        .collect();
    assert_eq!(first_batches, vec![2]);

    // 3. Replicate and SplitWorkgroups launches execute across all 4 partitions.
    runtime
        .launch_spanned(
            module,
            "noop",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("replicate");
    runtime
        .launch_spanned(
            module,
            "noop",
            &[Arg::Bytes(&range_bytes)],
            LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
            &LaunchSpan::SplitWorkgroups {
                range_arg: InlineWord {
                    argument: 0,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("split workgroups");

    // Verify SpanStats accurately separates Peer vs ClusterPeer vs HostStaged.
    let span = runtime.stats().span.expect("span stats");
    assert_eq!(span.partitions, 4);
    assert_eq!(span.host_staged_bytes, 0);
    assert_eq!(span.peer_bytes, 4 * 16 + 4);
    assert_eq!(span.cluster_peer_bytes, 8 * 16 + 2 * 4);
    assert_eq!(
        span.peer_bytes + span.cluster_peer_bytes + span.host_staged_bytes,
        span.moved_bytes
    );
    let sync_peer_sum: u64 = span.syncs.iter().map(|s| s.peer_bytes).sum();
    let sync_cluster_sum: u64 = span.syncs.iter().map(|s| s.cluster_peer_bytes).sum();
    assert_eq!(
        sync_peer_sum, span.peer_bytes,
        "syncs[].peer_bytes must count only local Peer/SameDevice bytes"
    );
    assert_eq!(
        sync_cluster_sum, span.cluster_peer_bytes,
        "syncs[].cluster_peer_bytes must count only ClusterPeer bytes"
    );
    assert!(
        span.syncs
            .iter()
            .all(|s| s.kind != SpanSyncKind::HostWaitAll),
        "no HostWaitAll when all links are Peer or ClusterPeer"
    );
    assert_eq!(span.links.len(), 12);
    assert_eq!(
        span.links
            .iter()
            .filter(|l| l.class == PeerLinkClass::Peer)
            .count(),
        4
    );
    assert_eq!(
        span.links
            .iter()
            .filter(|l| l.class == PeerLinkClass::ClusterPeer)
            .count(),
        8
    );
}

#[test]
fn slab_halo_exchange_uses_cluster_fabric_for_inter_node_seams_and_peer_for_intra_node_seams() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, module, rig) = open_cluster(4, 2, cuda);
    let layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 4,
    });
    let a = runtime.alloc_laid_out(64, &layout).expect("a");
    let b = runtime.alloc_laid_out(64, &layout).expect("b");
    let init: Vec<u8> = (1u32..=16).flat_map(u32::to_le_bytes).collect();
    runtime.write(a.clone(), 0, &init).expect("init a");

    let step = |rt: &mut SpanningRuntime, src: u64, dst: u64| {
        let range = [0u8; 8];
        let origin = [0u8; 16];
        rt.launch_spanned(
            module,
            "stencil_slab",
            &[
                Arg::Buffer {
                    id: src,
                    offset_bytes: 0,
                    span_bytes: 64,
                },
                Arg::Buffer {
                    id: dst,
                    offset_bytes: 0,
                    span_bytes: 64,
                },
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
                Arg::Bytes(&origin),
            ],
            LaunchGeometry::new([1, 1, 1], [16, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                lanes: 16,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: Some(SlabReadWindow::LocalHalo {
                            bytes_per_unit: 4,
                            before_bytes: 4,
                            after_bytes: 4,
                            align_units: 1,
                        }),
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: InlineWord {
                            argument: 4,
                            offset_bytes: 0,
                        },
                        element_bytes: 4,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("stencil step");
    };

    // Step 1 writes b (each partition owns its 4-lane share of b; halos of b are stale).
    step(&mut runtime, a.id, b.id);
    rig.clear_events();
    // Step 2 reads b with halo=4 bytes, triggering 6 seam transfers:
    // intra-node (0<->1, 2<->3 = 4 PeerCopy) + inter-node (1<->2 = 2 in 1 ClusterBatch).
    step(&mut runtime, b.id, a.id);

    let events = rig.events();
    let peer_copies = events
        .iter()
        .filter(|e| matches!(e, Event::PeerCopy { .. }))
        .count();
    let cluster_batches: Vec<&Vec<(usize, usize, u64, u64, u64)>> = events
        .iter()
        .filter_map(|e| match e {
            Event::ClusterBatch(batch) => Some(batch),
            _ => None,
        })
        .collect();
    assert_eq!(peer_copies, 4);
    assert_eq!(cluster_batches.len(), 1);
    assert_eq!(cluster_batches[0].len(), 2);

    // Check numerical correctness of two 3-point stencil steps.
    let cpu_step = |src: &[u32]| -> Vec<u32> {
        (0..src.len())
            .map(|i| {
                let l = src[i.saturating_sub(1)];
                let c = src[i];
                let r = src[(i + 1).min(src.len() - 1)];
                l + c + r
            })
            .collect()
    };
    let expected_u32 = cpu_step(&cpu_step(&(1u32..=16).collect::<Vec<_>>()));
    let expected_bytes: Vec<u8> = expected_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(runtime.read(a, 0, 64).expect("read a"), expected_bytes);
}

#[test]
fn slab_read_pipelines_read_async_across_owners_and_drains_on_error() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, _, rig) = open_cluster(4, 2, cuda);
    let layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 0,
    });
    let slab = runtime.alloc_laid_out(64, &layout).expect("slab");
    let data: Vec<u8> = (0u8..64).collect();
    runtime.write(slab.clone(), 0, &data).expect("write slab");

    rig.clear_events();
    let got = runtime.read(slab.clone(), 0, 64).expect("slab read");
    assert_eq!(got, data);
    // All 4 ReadAsync calls must precede the first CompleteReadback call.
    let events = rig.events();
    assert_eq!(events.len(), 8);
    assert!(
        events[0..4]
            .iter()
            .all(|e| matches!(e, Event::ReadAsync { .. }))
    );
    assert!(
        events[4..8]
            .iter()
            .all(|e| matches!(e, Event::CompleteReadback { .. }))
    );

    // Inject a recoverable failure on child 2's read_async: children 0 and 1 must be drained cleanly.
    rig.clear_events();
    *rig.fail_read_async_child.lock().expect("fail") =
        Some((2, HostError::device_out_of_memory(64, 32)));
    let err = runtime
        .read(slab.clone(), 0, 64)
        .expect_err("recoverable read_async error");
    assert!(err.is_recoverable());
    let fail_events = rig.events();
    let drained = fail_events
        .iter()
        .filter(|e| matches!(e, Event::CompleteReadback { .. }))
        .count();
    assert_eq!(
        drained, 2,
        "already-submitted readbacks must be drained on error"
    );
    // Span remains usable after a recoverable error with clean drains.
    *rig.fail_read_async_child.lock().expect("fail") = None;
    assert_eq!(
        runtime.read(slab.clone(), 0, 64).expect("recovered read"),
        data
    );

    // Inject a recoverable failure on child 2's read_async AND a fatal failure while draining
    // child 0's readback: the fatal error must be surfaced and poison the span.
    rig.clear_events();
    *rig.fail_read_async_child.lock().expect("fail") =
        Some((2, HostError::device_out_of_memory(64, 32)));
    *rig.fail_complete_readback_child.lock().expect("fail_drain") =
        Some((0, HostError::internal("device lost during drain")));
    let fatal = runtime
        .read(slab, 0, 64)
        .expect_err("fatal drain error must not be hidden");
    assert!(!fatal.is_recoverable());
    assert!(
        runtime.sync().is_err(),
        "fatal error during readback drain must poison the span"
    );
}

#[test]
fn from_children_single_child_preserves_private_partition_ownership() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, module, rig) = open_cluster(1, 1, cuda);
    assert_eq!(runtime.class(), cuda);
    assert!(runtime.spans_partitions());
    assert!(
        runtime.owns_private_partitions(),
        "single pre-built cluster child must retain private partition ownership"
    );
    assert!(!runtime.requires_private_partition_facts());
    assert!(runtime.spans_physical_devices());

    let buf = runtime.alloc(16).expect("alloc");
    runtime.write(buf.clone(), 0, &[0xCC; 16]).expect("write");
    rig.clear_events();
    runtime.clear_range(buf.clone(), 4, 8).expect("clear");
    assert_eq!(
        rig.events(),
        vec![Event::ClearRange {
            child: 0,
            offset: 4,
            len: 8
        }]
    );
    assert_eq!(
        runtime.read(buf, 0, 16).expect("read"),
        [
            0xCC, 0xCC, 0xCC, 0xCC, 0, 0, 0, 0, 0, 0, 0, 0, 0xCC, 0xCC, 0xCC, 0xCC
        ]
    );

    // configure_partitioned_launch delegates cleanly without leaving a stale slot.
    runtime
        .configure_partitioned_launch(
            module,
            "noop",
            PartitionOperation::CompletedStage {
                producer_entry: "noop".to_owned(),
            },
        )
        .expect("configure 1");
    runtime
        .launch_spanned(
            module,
            "noop",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("launch 1");
    runtime
        .configure_partitioned_launch(
            module,
            "noop",
            PartitionOperation::CompletedStage {
                producer_entry: "noop".to_owned(),
            },
        )
        .expect("configure 2");
}

#[test]
fn fatal_cluster_fabric_error_poisons_span_and_invalidates_partitions() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, module, rig) = open_cluster(2, 1, cuda);
    let buf = runtime.alloc(16).expect("alloc");
    *rig.fail_fabric.lock().expect("fail") = Some(HostError::internal("remote CUDA context lost"));
    let err = runtime
        .launch_spanned(
            module,
            "write_first_word",
            &[Arg::Buffer {
                id: buf.id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 0,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect_err("fatal fabric error");
    assert!(!err.is_recoverable());
    // Subsequent calls observe the poisoned fatal error immediately.
    assert!(runtime.sync().is_err());
}

#[test]
fn span_stats_links_are_sparse_above_threshold_partitions() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    // 20 partitions (> 16 threshold): zero-transfer pairs are omitted from SpanStats::links.
    let (mut runtime, module, _) = open_cluster(20, 4, cuda);
    let initial = runtime.stats().span.expect("span");
    assert!(
        initial.links.is_empty(),
        "above threshold, zero-transfer links must be omitted (got {})",
        initial.links.len()
    );

    let buf = runtime.alloc(16).expect("alloc");
    runtime
        .launch_spanned(
            module,
            "write_first_word",
            &[Arg::Buffer {
                id: buf.id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 0,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("broadcast");
    let after = runtime.stats().span.expect("span");
    // Only the 19 active links (0 -> 1..20) appear, not all 20*19 = 380 pairs.
    assert_eq!(after.links.len(), 19);
    assert!(after.links.iter().all(|l| l.from == 0 && l.transfers == 1));
}

#[test]
fn from_children_single_child_reports_span_stats_and_h2d_d2h_bytes() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, _module, _rig) = open_cluster(1, 1, cuda);
    let buf = runtime.alloc(32).expect("alloc");
    runtime.write(buf.clone(), 0, &[7u8; 32]).expect("write");
    let got = runtime.read(buf.clone(), 0, 32).expect("read");
    assert_eq!(got, vec![7u8; 32]);

    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, 32);
    assert_eq!(stats.device_to_host_bytes, 32);
    let span = stats
        .span
        .expect("1x1 prebuilt cluster must emit span stats");
    assert_eq!(span.partitions, 1);
    let capacity = span.capacity.expect("1x1 capacity");
    assert_eq!(capacity.replicated_bytes, 32);
    assert_eq!(capacity.slab_bytes, 0);
    assert_eq!(capacity.peak_per_partition.len(), 1);
    assert_eq!(span.placement.len(), 1);
    assert_eq!(span.placement[0].bytes, 32);

    // Releasing all buffers (teardown) preserves peak capacity & placement.
    runtime.release(buf).expect("release");
    let after_teardown = runtime.stats().span.expect("span after teardown");
    let after_cap = after_teardown.capacity.expect("capacity after teardown");
    assert_eq!(after_cap.replicated_bytes, 32);
    assert_eq!(after_teardown.placement.len(), 1);
    assert_eq!(after_teardown.placement[0].bytes, 32);
}

#[test]
fn merge_entry_gpu_sums_nanoseconds_and_timed_launches_without_truncation_drift() {
    let mut totals = vec![EntryGpuStats {
        entry: "step".to_owned(),
        launches: 2,
        timed_launches: 1,
        gpu_ns: 600,
        gpu_us: 0,
    }];
    let other = vec![EntryGpuStats {
        entry: "step".to_owned(),
        launches: 2,
        timed_launches: 2,
        gpu_ns: 700,
        gpu_us: 0,
    }];
    let mut index = [("step".to_owned(), 0)].into_iter().collect();
    merge_entry_gpu(&mut totals, &mut index, other);
    assert_eq!(totals.len(), 1);
    assert_eq!(totals[0].launches, 4);
    assert_eq!(totals[0].timed_launches, 3);
    assert_eq!(totals[0].gpu_ns, 1_300);
    assert_eq!(totals[0].gpu_us, 1);
}

#[test]
fn post_launch_slab_readback_wait_is_not_attributed_to_last_kernel_entry() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (mut runtime, module, _rig) = open_cluster(2, 1, cuda);
    let layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 0,
    });
    let slab = runtime.alloc_laid_out(32, &layout).expect("slab");
    runtime.write(slab.clone(), 0, &[1u8; 32]).expect("write");
    runtime
        .launch_spanned(
            module,
            "noop",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("launch");
    // Host slab readback performs a HostWaitAll after the launch completed.
    let bytes = runtime.read(slab, 0, 32).expect("slab read");
    assert_eq!(bytes, vec![1u8; 32]);

    let span = runtime.stats().span.expect("span stats");
    assert!(
        span.syncs
            .iter()
            .any(|s| s.kind == SpanSyncKind::HostWaitAll && s.count == 1),
        "top-level span.syncs must still record the readback HostWaitAll"
    );
    let last_kernel = span
        .entries
        .iter()
        .find(|e| e.entry == "noop")
        .expect("noop entry");
    assert!(
        last_kernel
            .syncs
            .iter()
            .all(|s| s.kind != SpanSyncKind::HostWaitAll),
        "post-launch readback HostWaitAll must not be attributed to last_kernel: {:?}",
        last_kernel.syncs
    );
    assert!(
        span.entries.iter().all(|e| !e.entry.is_empty()),
        "unscoped readback waits must not synthesize an empty entry row"
    );
}

#[test]
fn multi_child_stats_sum_live_modules_and_clear_single_child_encoder_timings() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let (runtime, _module, _rig) = open_cluster(3, 1, cuda);
    let stats = runtime.stats();
    assert_eq!(
        stats.live_modules, 3,
        "live_modules must sum across all children"
    );
    assert!(
        stats.last_encoder_gpu_us.is_empty(),
        "stale child-0 last_encoder_gpu_us must be cleared on multi-child spans"
    );
    assert!(
        stats.last_encoder_gpu_start_us.is_empty(),
        "stale child-0 last_encoder_gpu_start_us must be cleared on multi-child spans"
    );
}

/// A small frozen base (64 bytes) and changing adapter (64 bytes). The mock
/// kernel supplies a deterministic single-worker control; it does not model training.
#[test]
fn frozen_base_placement_receipts_match_single_worker() {
    use crate::runtime::LayoutKind;

    fn run(count: usize, base_layout: Layout) -> (Vec<u8>, Vec<u8>) {
        let (mut rt, module, _) = open_cluster(count, 2, DeviceClass::Backend(DeviceBackend::Cuda));
        let base = rt.alloc_laid_out(64, &base_layout).expect("base");
        let adapter = rt.alloc(64).expect("adapter");
        let original: Vec<u8> = (1u32..=16).flat_map(u32::to_le_bytes).collect();
        rt.write(base.clone(), 0, &original).expect("base init");
        rt.write(adapter.clone(), 0, &[0; 64])
            .expect("adapter init");
        let range = [0u8; 8];
        rt.launch_spanned(
            module,
            "fill_lane",
            &[
                Arg::Buffer {
                    id: adapter.id,
                    offset_bytes: 0,
                    span_bytes: 64,
                },
                Arg::Bytes(&range),
            ],
            LaunchGeometry::new([1, 1, 1], [16, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 16,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("adapter update");
        let span = rt.stats().span.expect("span receipt");
        let check = |id, layout, shares: Vec<u64>| {
            let rows: Vec<_> = span.placement.iter().filter(|p| p.buffer == id).collect();
            assert_eq!(rows.len(), 1, "missing or duplicate placement");
            assert_eq!(rows[0].bytes, 64);
            assert_eq!(rows[0].layout, layout);
            assert_eq!(rows[0].shares, shares);
        };
        let owned = matches!(base_layout, Layout::Slab(_));
        check(
            base.id,
            if owned {
                LayoutKind::Slab
            } else {
                LayoutKind::Replica
            },
            if owned {
                vec![64 / count as u64; count]
            } else {
                vec![64; count]
            },
        );
        check(adapter.id, LayoutKind::Replica, vec![64; count]);
        let cap = span.capacity.as_ref().expect("capacity receipt");
        assert_eq!(cap.slab_bytes, if owned { 64 } else { 0 });
        assert_eq!(cap.replicated_bytes, if owned { 64 } else { 128 });
        if count == 4 {
            assert_eq!(span.peer_bytes, 64);
            assert_eq!(span.cluster_peer_bytes, 128);
            assert_eq!(span.host_staged_bytes, 0);
            assert_eq!(span.moved_bytes, 192);
            for source in 0..4 {
                let links: Vec<_> = span
                    .links
                    .iter()
                    .filter(|l| l.from == source && l.transfers > 0)
                    .collect();
                assert_eq!(links.len(), 3);
                assert_eq!(links.iter().map(|l| l.bytes).sum::<u64>(), 48);
            }
            for child in 0..4 {
                assert_eq!(
                    rt.read_child(child, adapter.id, 0, 64).expect("replica"),
                    (0u32..16)
                        .flat_map(|i| (i * 5 + 3).to_le_bytes())
                        .collect::<Vec<_>>()
                );
            }
        }
        let base_after = rt.read(base, 0, 64).expect("base read");
        let adapter_after = rt.read(adapter, 0, 64).expect("adapter read");
        assert_eq!(base_after, original);
        assert_ne!(adapter_after, vec![0; 64]);
        (base_after, adapter_after)
    }
    // Single-worker scalar reference for the mock fill kernel.
    let control = (
        (1u32..=16).flat_map(u32::to_le_bytes).collect(),
        (0u32..16).flat_map(|i| (i * 5 + 3).to_le_bytes()).collect(),
    );
    assert_eq!(run(4, Layout::replica()), control);
    assert_eq!(
        run(
            4,
            Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0
            })
        ),
        control
    );
}

#[test]
fn stats_merge_many_gpu_entries_in_first_seen_order() {
    for n in [128, 256] {
        let (runtime, _, rig) = open_cluster(3, 1, DeviceClass::Backend(DeviceBackend::Cuda));
        let make = |i: usize, ns, us, count| EntryGpuStats {
            entry: format!("entry-{i}"),
            launches: count,
            timed_launches: count,
            gpu_ns: ns,
            gpu_us: us,
        };
        let mut children = rig.entry_gpu.lock().unwrap();
        children.insert(0, (0..n).map(|i| make(i, 600, 0, 1)).collect());
        children.insert(1, (0..n * 2).map(|i| make(i, 700, 0, 1)).collect());
        children.insert(2, vec![make(0, 0, u64::MAX, u64::MAX), make(n, 0, 2, 1)]);
        drop(children);
        let entries = runtime.stats().entry_gpu;
        assert_eq!(entries.len(), n * 2);
        for (i, entry) in entries.iter().enumerate() {
            assert_eq!(entry.entry, format!("entry-{i}"));
        }
        assert_eq!(
            (
                entries[0].launches,
                entries[0].timed_launches,
                entries[0].gpu_ns,
                entries[0].gpu_us
            ),
            (u64::MAX, u64::MAX, u64::MAX, u64::MAX / 1000)
        );
        assert_eq!((entries[1].gpu_ns, entries[1].gpu_us), (1300, 1));
        assert_eq!((entries[n].gpu_ns, entries[n].gpu_us), (2700, 2));
    }
}

#[test]
fn gpu_entry_index_scales_with_distinct_names() {
    for n in [128, 256] {
        let input: Vec<_> = (0..n)
            .map(|i| EntryGpuStats {
                entry: format!("entry-{i}"),
                launches: 1,
                timed_launches: 0,
                gpu_ns: 0,
                gpu_us: 0,
            })
            .collect();
        // Count the original linear scan's comparisons on the same fixture.
        let mut old_names: Vec<&str> = Vec::new();
        let mut comparisons = 0;
        for entry in &input {
            if !old_names.iter().any(|name| {
                comparisons += 1;
                *name == entry.entry
            }) {
                old_names.push(&entry.entry);
            }
        }
        assert_eq!(comparisons, n * (n - 1) / 2);
        let mut index = std::collections::HashMap::new();
        let mut totals = Vec::new();
        merge_entry_gpu(&mut totals, &mut index, input);
        assert_eq!(index.len(), n);
        assert_eq!(totals.len(), n);
    }
}

#[test]
fn mesh_placement_span_stats_match_modeled_communication_counts() {
    // 2 x 2 cluster mesh (2 hosts x 2 GPUs per host) with 6 uneven rows aligned
    // by `align_rows = 2` (`row_bytes = 16`, `halo_bytes = 16`, total `96 B`,
    // `3` aligned chunks across `4` leaf partitions).
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let mesh = crate::mesh::DeviceMesh::hosts_and_devices(
        2,
        2,
        crate::mesh::MeshLinkTier::IntraPodFabric,
        crate::mesh::MeshLinkTier::IntraNodePeer,
    )
    .expect("2x2 mesh");
    let rig = ClusterRig::new(2);
    let children: Vec<Box<dyn DeviceRuntime>> = (0..4)
        .map(|i| {
            Box::new(MockClusterChild::new(rig.clone(), cuda, i, true)) as Box<dyn DeviceRuntime>
        })
        .collect();
    let fabric = Box::new(MockClusterFabric { rig: rig.clone() });
    let mut runtime =
        SpanningRuntime::from_mesh(mesh.clone(), children, Some(fabric)).expect("from_mesh");
    let partitions = worker_partitions(4, 2, cuda);
    runtime
        .open_partitions(&partitions)
        .expect("open_partitions");
    let module = runtime
        .compile(&ModuleSource::new(
            "mock-ptx",
            vec!["fill_lane".to_owned(), "noop".to_owned()],
        ))
        .expect("compile");

    let placement =
        crate::mesh::AxisPlacement::leaf_balanced(&mesh, "row", 2).expect("leaf_balanced");
    // Chunks = ceil(6 / 2) = 3 across 4 leaves -> leaf chunk shares `[(0, 1), (1, 2), (2, 3), (3, 3)]`,
    // leaving partition 3 empty (`[6, 6)` rows) and outer axis shares `[(0, 4), (4, 6)]`.
    assert_eq!(placement.shares(6), vec![(0, 4), (4, 6)]);

    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 16,
        align_rows: 2,
        halo_bytes: 16,
    });
    let len_bytes = 6 * 16;
    let src = runtime
        .alloc_laid_out(len_bytes, &slab_layout)
        .expect("src");
    let dst = runtime
        .alloc_laid_out(len_bytes, &slab_layout)
        .expect("dst");
    let init = vec![1u8; len_bytes as usize];
    runtime.write(src.clone(), 0, &init).expect("init src");

    // Verify SpanStats placement metadata reflects LeafBalanced alignment shares
    // (partitions 0..=2 own 32 B each; partition 3 is an empty owner `[96, 96)`).
    let pre_stats = runtime.stats().span.expect("pre span stats");
    assert_eq!(pre_stats.partitions, 4);
    assert_eq!(pre_stats.host_scatters, 1);
    let src_place = pre_stats
        .placement
        .iter()
        .find(|p| p.buffer == src.id)
        .expect("src placement");
    assert_eq!(src_place.shares, vec![32, 32, 32, 0]);
    assert_eq!(src_place.align_rows, Some(2));

    let run_stencil = |rt: &mut SpanningRuntime, in_id: u64, out_id: u64| {
        let range = [0u8; 8];
        let origin = [0u8; 16];
        rt.launch_spanned(
            module,
            "noop",
            &[
                Arg::Buffer {
                    id: in_id,
                    offset_bytes: 0,
                    span_bytes: len_bytes,
                },
                Arg::Buffer {
                    id: out_id,
                    offset_bytes: 0,
                    span_bytes: len_bytes,
                },
                Arg::Bytes(&range),
                Arg::Bytes(&origin),
                Arg::Bytes(&origin),
            ],
            LaunchGeometry::new([1, 1, 1], [3, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 2,
                    offset_bytes: 0,
                },
                lanes: 3,
                own_writes: vec![UnitWrite {
                    argument: 1,
                    base_bytes: 0,
                    bytes_per_unit: 32,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![
                    SlabBinding {
                        argument: 0,
                        origin_argument: InlineWord {
                            argument: 3,
                            offset_bytes: 0,
                        },
                        element_bytes: 16,
                        local_stride: 0,
                        read_window: Some(SlabReadWindow::LocalHalo {
                            bytes_per_unit: 32,
                            before_bytes: 16,
                            after_bytes: 16,
                            align_units: 1,
                        }),
                    },
                    SlabBinding {
                        argument: 1,
                        origin_argument: InlineWord {
                            argument: 4,
                            offset_bytes: 0,
                        },
                        element_bytes: 16,
                        local_stride: 0,
                        read_window: None,
                    },
                ],
            },
        )
        .expect("stencil launch");
    };

    // Step 1 writes `dst` across active partitions `0..=2` (0 peer transfers).
    run_stencil(&mut runtime, src.id, dst.id);
    let after_write = runtime.stats().span.expect("after write");
    assert_eq!(after_write.split_launches, 1);
    assert_eq!(after_write.replicated_launches, 0);
    assert_eq!(after_write.moved_bytes, 0);
    assert_eq!(after_write.transfers, 0);

    // Step 2 reads `dst` with 16 B halos across non-empty owners `0, 1, 2`:
    // - Seam (0 <-> 1) on host 0 (`PeerLinkClass::Peer`): 2 transfers * 16 B = 32 B `peer_bytes`.
    // - Seam (1 <-> 2) across hosts 0 <-> 1 (`PeerLinkClass::ClusterPeer`): 2 transfers * 16 B = 32 B `cluster_peer_bytes`.
    // - Partition 3 owns `(96, 96)` empty share -> zero halo transfers.
    run_stencil(&mut runtime, dst.id, src.id);
    let after_halo = runtime.stats().span.expect("after halo");
    assert_eq!(after_halo.split_launches, 2);
    assert_eq!(after_halo.transfers, 4);
    assert_eq!(after_halo.peer_bytes, 32);
    assert_eq!(after_halo.cluster_peer_bytes, 32);
    assert_eq!(after_halo.host_staged_bytes, 0);
    assert_eq!(
        after_halo.moved_bytes,
        after_halo.peer_bytes + after_halo.cluster_peer_bytes + after_halo.host_staged_bytes
    );
    assert_eq!(after_halo.moved_bytes, 64);

    // Now test replica-backed `OwnWrite` gather over the same 2 x 2 mesh:
    // Launching `fill_lane` with 6 lanes on a 4-partition replica copies each
    // partition's owned slice (`2, 2, 1, 1` lanes * 4 B) to the 3 sibling replicas:
    // Total transfers = 4 * 3 = 12; total moved bytes = 24 B * 3 = 72 B
    // (`peer_bytes` for intra-host pairs (0<->1, 2<->3) = 24 B;
    //  `cluster_peer_bytes` for cross-host pairs = 48 B).
    let replica = runtime
        .alloc_laid_out(24, &Layout::replica())
        .expect("replica");
    let range = [0u8; 8];
    runtime
        .launch_spanned(
            module,
            "fill_lane",
            &[
                Arg::Buffer {
                    id: replica.id,
                    offset_bytes: 0,
                    span_bytes: 24,
                },
                Arg::Bytes(&range),
            ],
            LaunchGeometry::new([1, 1, 1], [6, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes: 6,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .expect("fill_lane split");
    let _gathered = runtime
        .read(replica, 0, 24)
        .expect("readback triggers gather");
    let after_gather = runtime.stats().span.expect("after gather");
    assert_eq!(after_gather.transfers - after_halo.transfers, 12);
    assert_eq!(after_gather.peer_bytes - after_halo.peer_bytes, 24);
    assert_eq!(
        after_gather.cluster_peer_bytes - after_halo.cluster_peer_bytes,
        48
    );
    assert_eq!(after_gather.host_staged_bytes, 0);
    assert_eq!(after_gather.moved_bytes - after_halo.moved_bytes, 72);
}

struct SubClusterStatsChild {
    id: usize,
    peak_allocated_bytes: u64,
    leaf_peaks: Option<Vec<u64>>,
    partitions: u64,
}

impl DeviceRuntime for SubClusterStatsChild {
    fn class(&self) -> DeviceClass {
        DeviceClass::Backend(DeviceBackend::Cuda)
    }

    fn spans_partitions(&self) -> bool {
        true
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }

    fn open_partition(&mut self, _partition: &VirtualDevice) -> HostResult<()> {
        Ok(())
    }

    fn open_partitions(&mut self, _partitions: &[VirtualDevice]) -> HostResult<()> {
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        unreachable!("stats test does not compile")
    }

    fn alloc(&mut self, _len_bytes: u64) -> HostResult<DeviceHandle> {
        unreachable!("stats test does not alloc")
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        unreachable!("stats test does not wrap_mapped")
    }

    fn write(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        _bytes: &[u8],
    ) -> HostResult<()> {
        unreachable!("stats test does not write")
    }

    fn read(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        _len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        unreachable!("stats test does not read")
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        _args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        unreachable!("stats test does not launch")
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        Some(PeerEndpoint {
            device: u32::try_from(self.id).expect("child id"),
            context: self.id as u64,
        })
    }

    fn link_to(&mut self, _peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        Ok(PeerLinkClass::ClusterPeer)
    }

    fn sync(&mut self) -> HostResult<()> {
        Ok(())
    }

    fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        let capacity = self.leaf_peaks.as_ref().map(|peaks| SpanCapacity {
            sum_budget: 0,
            min_budget: 0,
            replicated_bytes: 0,
            slab_bytes: 0,
            peak_per_partition: peaks.clone(),
        });
        RuntimeStats {
            peak_allocated_bytes: self.peak_allocated_bytes,
            span: Some(SpanStats {
                partitions: self.partitions,
                capacity,
                ..SpanStats::default()
            }),
            ..RuntimeStats::default()
        }
    }
}

fn nested_stats_runtime(
    children_peaks: [(u64, Option<Vec<u64>>); 2],
    leaf_budgets: [u64; 4],
) -> SpanningRuntime {
    let mesh = DeviceMesh::parse("2x2").expect("2x2 mesh");
    let children: Vec<Box<dyn DeviceRuntime>> = children_peaks
        .into_iter()
        .enumerate()
        .map(|(id, (peak_allocated_bytes, leaf_peaks))| {
            Box::new(SubClusterStatsChild {
                id,
                peak_allocated_bytes,
                leaf_peaks,
                partitions: 2,
            }) as Box<dyn DeviceRuntime>
        })
        .collect();
    let vdevs: Vec<VirtualDevice> = leaf_budgets
        .into_iter()
        .enumerate()
        .map(|(idx, budget)| {
            let device = PhysicalDeviceId::cuda(format!("cuda:test-{idx}"), None);
            let binding = WorkerEndpointBinding {
                coordinator: device,
                worker: WorkerIdentity::new(
                    WorkerId::new((idx / 2) as u64 + 1),
                    WorkerIncarnation::new([1; 16]),
                ),
                local_partition: u32::try_from(idx).expect("idx"),
                cpu_workers: None,
            };
            let caps = DeviceCapabilities {
                compute_capability: ComputeCapability { major: 8, minor: 0 },
                sm_count: 1,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 32,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 32,
                unified_memory: false,
            };
            VirtualDevice::worker_endpoint(
                VirtualDevicePartitionId::new(idx as u64),
                DeviceClass::Backend(DeviceBackend::Cuda),
                binding,
                caps,
                MemoryBudget::new(budget),
                SafePhysicalLimit::new(budget),
            )
            .expect("vdev")
        })
        .collect();
    let mut rt = SpanningRuntime::from_nested_mesh(
        mesh,
        children,
        Some(Box::new(MockClusterFabric {
            rig: ClusterRig::new(1),
        })),
    )
    .expect("nested runtime");
    rt.open_partitions(&vdevs).expect("open partitions");
    rt
}

#[test]
fn nested_mesh_preserves_asymmetric_leaf_peaks_and_never_fabricates_missing_leaves() {
    // Two controllers with asymmetric peaks [100, 1] and [7, 42] preserve order and budgets.
    let rt = nested_stats_runtime(
        [(101, Some(vec![100, 1])), (49, Some(vec![7, 42]))],
        [512, 256, 512, 1024],
    );
    let cap = rt.stats().span.expect("span").capacity.expect("capacity");
    assert_eq!(cap.peak_per_partition, vec![100, 1, 7, 42]);
    assert_eq!(cap.sum_budget, 2304);
    assert_eq!(cap.min_budget, 256);

    // Missing inner peaks on second controller must yield empty vector (no manufactured fallback).
    let missing_second = nested_stats_runtime(
        [(101, Some(vec![100, 1])), (49, Some(Vec::new()))],
        [512, 256, 512, 1024],
    );
    let cap = missing_second
        .stats()
        .span
        .expect("span")
        .capacity
        .expect("capacity");
    assert!(cap.peak_per_partition.is_empty());
    assert_eq!(cap.sum_budget, 2304);
    assert_eq!(cap.min_budget, 256);

    // Missing capacity on first controller must also yield empty vector.
    let missing_first = nested_stats_runtime(
        [(101, None), (49, Some(vec![7, 42]))],
        [512, 256, 512, 1024],
    );
    let cap = missing_first
        .stats()
        .span
        .expect("span")
        .capacity
        .expect("capacity");
    assert!(cap.peak_per_partition.is_empty());

    // Wrong cardinality (1 peak for leaf_stride = 2) must yield empty vector.
    let wrong_len = nested_stats_runtime(
        [(101, Some(vec![100, 1])), (49, Some(vec![7]))],
        [512, 256, 512, 1024],
    );
    let cap = wrong_len
        .stats()
        .span
        .expect("span")
        .capacity
        .expect("capacity");
    assert!(cap.peak_per_partition.is_empty());

    // Flat 2-partition cluster and single-leaf controls report per-child peaks directly.
    let flat_children: Vec<Box<dyn DeviceRuntime>> = [100u64, 1u64]
        .into_iter()
        .enumerate()
        .map(|(id, peak_allocated_bytes)| {
            Box::new(SubClusterStatsChild {
                id,
                peak_allocated_bytes,
                leaf_peaks: None,
                partitions: 1,
            }) as Box<dyn DeviceRuntime>
        })
        .collect();
    let mut flat = SpanningRuntime::from_children(
        flat_children,
        Some(Box::new(MockClusterFabric {
            rig: ClusterRig::new(1),
        })),
    )
    .expect("flat runtime");
    flat.open_partitions(&worker_partitions(
        2,
        1,
        DeviceClass::Backend(DeviceBackend::Cuda),
    ))
    .expect("open flat partitions");
    let flat_cap = flat
        .stats()
        .span
        .expect("flat span")
        .capacity
        .expect("flat capacity");
    assert_eq!(flat_cap.peak_per_partition, vec![100, 1]);

    let single_child: Vec<Box<dyn DeviceRuntime>> = vec![Box::new(SubClusterStatsChild {
        id: 0,
        peak_allocated_bytes: 64,
        leaf_peaks: None,
        partitions: 1,
    })];
    let mut single = SpanningRuntime::from_children(single_child, None).expect("single runtime");
    single
        .open_partitions(&worker_partitions(
            1,
            1,
            DeviceClass::Backend(DeviceBackend::Cuda),
        ))
        .expect("open single partition");
    let single_cap = single
        .stats()
        .span
        .expect("single span")
        .capacity
        .expect("single capacity");
    assert_eq!(single_cap.peak_per_partition, vec![64]);
}
