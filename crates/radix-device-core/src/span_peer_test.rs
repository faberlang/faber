//! Spanning runtime over peer-capable toy children.
//!
//! A [`PeerToy`] child keeps its own buffers, runs one lane kernel, and has
//! the device-to-device operations a CUDA child has: an endpoint, a link
//! class per pair, stream events and copies from a peer's bytes. Every call
//! the host or the device order makes lands in one shared log, so the tests
//! prove the transport by what was called, not by what was computed: no host
//! read, write or wait between the launches; each copy ordered after its
//! producer by an event; each producer held back by an event until its
//! readers' copies are done.
//!
//! Entry `k`: lane `l` (grid position plus the range's first lane) below the
//! range end writes `3 l + 1` at its own `u32` element of argument 0.
//! Entry `row4`: writes 55 into word 1 of argument 0.

use super::*;
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use crate::partition::{DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// One call a child saw, in the order the host made it (the order inside one
/// child's stream is the order its own calls are logged).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Launch(u32),
    HostWait(u32),
    HostRead(u32),
    HostWrite(u32),
    Record(u32, u64),
    Wait(u32, u64),
    Copy { to: u32, from: u32, len: u64 },
}

/// The class a pair of children is linked with, by `(from, to)`.
type LinkRule = fn(u32, u32) -> PeerLinkClass;

#[derive(Clone)]
struct Rig {
    log: Arc<Mutex<Vec<Call>>>,
    wire: Arc<Mutex<BTreeMap<u64, Vec<u8>>>>,
    next: Arc<AtomicU64>,
    children: Arc<AtomicU64>,
    link: LinkRule,
    probe_calls: Arc<Mutex<Vec<(u32, u32)>>>,
    probe_failure: Arc<Mutex<Option<(u32, u32)>>>,
}

impl Rig {
    fn new(link: LinkRule) -> Self {
        Self {
            log: Arc::default(),
            wire: Arc::default(),
            next: Arc::new(AtomicU64::new(1)),
            children: Arc::default(),
            link,
            probe_calls: Arc::default(),
            probe_failure: Arc::default(),
        }
    }

    fn calls(&self) -> Vec<Call> {
        self.log.lock().expect("log").clone()
    }
}

struct PeerToy {
    rig: Rig,
    index: u32,
    partition: Option<VirtualDevice>,
    buffers: BTreeMap<u64, Vec<u8>>,
    next_handle: u64,
}

impl PeerToy {
    fn note(&self, call: Call) {
        self.rig.log.lock().expect("log").push(call);
    }

    fn data(&mut self, handle: &DeviceHandle) -> HostResult<&mut Vec<u8>> {
        self.buffers
            .get_mut(&handle.id)
            .ok_or_else(|| HostError::device_invalid_handle("peer toy: unknown buffer"))
    }
}

impl DeviceRuntime for PeerToy {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }

    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }

    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.next_handle += 1;
        self.buffers
            .insert(self.next_handle, vec![0; len_bytes as usize]);
        let partition = self.partition.as_ref().expect("open");
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: self.next_handle,
            device: partition.bound_device().cloned().expect("bound"),
            partition: partition.partition_id(),
        })
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("peer toy"))
    }

    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.note(Call::HostWrite(self.index));
        let data = self.data(&buffer)?;
        data[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.note(Call::HostRead(self.index));
        let data = self.data(&buffer)?;
        Ok(data[offset as usize..(offset + len) as usize].to_vec())
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.note(Call::Launch(self.index));
        let Some(Arg::Buffer {
            id, offset_bytes, ..
        }) = args.first()
        else {
            panic!("peer toy ABI");
        };
        let data = self.buffers.get_mut(id).expect("live buffer");
        let at = *offset_bytes as usize;
        if entry == "row4" {
            data[at + 4..at + 8].copy_from_slice(&55u32.to_le_bytes());
            return Ok(LaunchId::new(1));
        }
        let Some(Arg::Bytes(range)) = args.get(1) else {
            panic!("peer toy range ABI");
        };
        let first = u32::from_le_bytes([range[0], range[1], range[2], range[3]]);
        let end = u32::from_le_bytes([range[4], range[5], range[6], range[7]]);
        let lanes = (data.len() / 4) as u64;
        for thread in 0..geometry.grid[0] * geometry.block[0] {
            let lane = u64::from(first) + u64::from(thread);
            if lane >= u64::from(end) || lane >= lanes {
                continue;
            }
            let slot = at + lane as usize * 4;
            data[slot..slot + 4].copy_from_slice(&((3 * lane + 1) as u32).to_le_bytes());
        }
        Ok(LaunchId::new(1))
    }

    fn sync(&mut self) -> HostResult<()> {
        self.note(Call::HostWait(self.index));
        Ok(())
    }

    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.buffers.remove(&handle.id);
        Ok(())
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        Some(PeerEndpoint {
            device: self.index,
            context: 1000 + u64::from(self.index),
        })
    }

    fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
        let pair = (peer.device, self.index);
        self.rig.probe_calls.lock().unwrap().push(pair);
        if *self.rig.probe_failure.lock().unwrap() == Some(pair) {
            return Err(HostError::internal("injected link probe failure"));
        }
        Ok((self.rig.link)(peer.device, self.index))
    }

    fn peer_source(
        &mut self,
        buffer: &DeviceHandle,
        offset: u64,
        len: u64,
    ) -> HostResult<PeerSource> {
        let bytes = self.data(buffer)?[offset as usize..(offset + len) as usize].to_vec();
        let address = self.rig.next.fetch_add(1, Ordering::Relaxed);
        self.rig.wire.lock().expect("wire").insert(address, bytes);
        Ok(PeerSource {
            endpoint: self.peer_endpoint().expect("endpoint"),
            address,
            len,
        })
    }

    fn record_event(&mut self) -> HostResult<StreamEvent> {
        let event = self.rig.next.fetch_add(1, Ordering::Relaxed);
        self.note(Call::Record(self.index, event));
        Ok(StreamEvent(event))
    }

    fn wait_event(&mut self, event: StreamEvent) -> HostResult<()> {
        self.note(Call::Wait(self.index, event.0));
        Ok(())
    }

    fn copy_from_peer(
        &mut self,
        buffer: &DeviceHandle,
        offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> HostResult<()> {
        if let Some(event) = after {
            self.note(Call::Wait(self.index, event.0));
        }
        let bytes = self
            .rig
            .wire
            .lock()
            .expect("wire")
            .get(&source.address)
            .cloned()
            .expect("named source");
        self.data(buffer)?[offset as usize..offset as usize + bytes.len()].copy_from_slice(&bytes);
        self.note(Call::Copy {
            to: self.index,
            from: source.endpoint.device,
            len: source.len,
        });
        Ok(())
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats {
            live_buffers: self.buffers.len() as u64,
            ..RuntimeStats::default()
        }
    }
}

fn partitions(count: u64) -> Vec<VirtualDevice> {
    (0..count)
        .map(|index| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(index + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("toy-{index}"))),
                DeviceCapabilities {
                    compute_capability: ComputeCapability { major: 0, minor: 0 },
                    sm_count: 0,
                    dtype_surface: DtypeSurface::empty(),
                    max_threads_per_workgroup: 4,
                    workgroup_shared_memory_min_bytes: 0,
                    workgroup_shared_memory_max_bytes: 0,
                    collective_width: 1,
                    unified_memory: true,
                },
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .expect("admitted")
        })
        .collect()
}

fn open(count: u64, link: LinkRule) -> (SpanningRuntime, ModuleId, Rig) {
    let rig = Rig::new(link);
    let made = rig.clone();
    let mut runtime = SpanningRuntime::new(Box::new(move || {
        let index = made.children.fetch_add(1, Ordering::Relaxed) as u32;
        Ok(Box::new(PeerToy {
            rig: made.clone(),
            index,
            partition: None,
            buffers: BTreeMap::new(),
            next_handle: 0,
        }) as Box<dyn DeviceRuntime>)
    }))
    .expect("first child");
    runtime.discover().expect("discover");
    runtime.open_partitions(&partitions(count)).expect("open");
    let module = runtime
        .compile(&ModuleSource::new(
            "peer-toy",
            vec!["k".to_owned(), "row4".to_owned()],
        ))
        .expect("compile");
    (runtime, module, rig)
}

const WHOLE: [u8; 8] = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];

fn buffer(handle: &DeviceHandle, span_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id,
        offset_bytes: 0,
        span_bytes,
    }
}

fn split(lanes: u64) -> LaunchSpan {
    LaunchSpan::Split {
        lane_range_arg: crate::runtime::InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    }
}

fn all_peer(_from: u32, _to: u32) -> PeerLinkClass {
    PeerLinkClass::Peer
}

fn all_host(_from: u32, _to: u32) -> PeerLinkClass {
    PeerLinkClass::HostStaged
}

/// Only partition 0 reaches partition 1 directly.
fn one_way(from: u32, to: u32) -> PeerLinkClass {
    if from == 0 && to == 1 {
        PeerLinkClass::Peer
    } else {
        PeerLinkClass::HostStaged
    }
}

fn expected(lanes: u64) -> Vec<u8> {
    (0..lanes)
        .flat_map(|lane| ((3 * lane + 1) as u32).to_le_bytes())
        .collect()
}

/// Two split launches in a row, then the host's only read.
fn run_two_splits(
    count: u64,
    lanes: u64,
    link: LinkRule,
) -> (Vec<Vec<u8>>, SpanningRuntime, Rig, usize) {
    let (mut runtime, module, rig) = open(count, link);
    let out = runtime.alloc(lanes * 4).expect("out");
    let groups = u32::try_from(lanes.div_ceil(4)).expect("groups");
    let args = [buffer(&out, lanes * 4), Arg::Bytes(&WHOLE)];
    let geometry = LaunchGeometry::new([groups, 1, 1], [4, 1, 1]);
    for _ in 0..2 {
        runtime
            .launch_spanned(module, "k", &args, geometry, &split(lanes))
            .expect("launch");
    }
    let before_reads = rig.calls().len();
    let replicas = (0..count as usize)
        .map(|child| {
            runtime
                .read_child(child, out.id, 0, lanes * 4)
                .expect("replica")
        })
        .collect();
    (replicas, runtime, rig, before_reads)
}

fn host_calls(calls: &[Call]) -> Vec<&Call> {
    calls
        .iter()
        .filter(|call| {
            matches!(
                call,
                Call::HostWait(_) | Call::HostRead(_) | Call::HostWrite(_)
            )
        })
        .collect()
}

/// A spanned run whose every pair has a device-to-device link moves every
/// byte by peer copies ordered by events: no host read, write or wait occurs
/// between the launches and the host's own read, the audit counts the bytes
/// as peer bytes, and every replica holds the bytes an unsplit run writes.
#[test]
fn a_device_to_device_run_issues_peer_copies_and_no_host_round_trip() {
    for count in [2, 3, 4] {
        let (replicas, runtime, rig, before_reads) = run_two_splits(count, 40, all_peer);
        for (child, replica) in replicas.iter().enumerate() {
            assert_eq!(
                replica,
                &expected(40),
                "{count} partitions, replica {child}"
            );
        }
        let calls = rig.calls();
        assert!(
            host_calls(&calls[..before_reads]).is_empty(),
            "{count} partitions: a host call between the launches: {:?}",
            host_calls(&calls[..before_reads])
        );
        let copies = calls
            .iter()
            .filter(|call| matches!(call, Call::Copy { .. }))
            .count() as u64;
        // Each launch gathers every partition's share into every other one.
        assert_eq!(copies, 2 * count * (count - 1), "{count} partitions");
        let stats = runtime.stats();
        let span = stats.span.expect("span stats");
        assert_eq!(span.peer_bytes, span.moved_bytes);
        assert!(span.peer_bytes > 0);
        assert_eq!(span.host_staged_bytes, 0);
        assert!(
            span.syncs
                .iter()
                .all(|row| row.kind != SpanSyncKind::HostWaitAll),
            "no host wait counted: {:?}",
            span.syncs
        );
        assert!(span.links.iter().all(|link| {
            link.class == PeerLinkClass::Peer && link.transfers > 0 && link.bytes > 0
        }));
        assert_eq!(span.links.len() as u64, count * (count - 1));
        assert_eq!(
            span.links.iter().map(|link| link.bytes).sum::<u64>(),
            span.moved_bytes
        );
        for row in span.syncs.iter().filter(|row| row.kind.moves_bytes()) {
            assert_eq!(row.peer_bytes, row.bytes, "{:?}", row.kind);
        }
    }
}

/// Every peer copy is ordered by events: it waits for an event its source
/// recorded, and its source waits for an event its destination recorded
/// after the copy before the source's next launch.
#[test]
fn every_peer_copy_is_ordered_by_events_both_ways() {
    let (_, _, rig, _) = run_two_splits(3, 40, all_peer);
    let calls = rig.calls();
    let recorder = |event: u64| {
        calls.iter().find_map(|call| match call {
            Call::Record(child, id) if *id == event => Some(*child),
            _ => None,
        })
    };
    for (position, call) in calls.iter().enumerate() {
        let Call::Copy { to, from, .. } = call else {
            continue;
        };
        // Before the copy, `to` waited on an event `from` recorded.
        let waited_for_source = calls[..position].iter().any(|earlier| {
            matches!(earlier, Call::Wait(child, event)
                if child == to && recorder(*event) == Some(*from))
        });
        assert!(waited_for_source, "copy {from}->{to} has no producer event");
        // After it, `from` waits on an event `to` recorded, with no launch of
        // `from` in between.
        let held = calls[position..].iter().find(|later| match later {
            Call::Wait(child, event) => child == from && recorder(*event) == Some(*to),
            Call::Launch(child) => child == from,
            _ => false,
        });
        assert!(
            matches!(held, Some(Call::Wait(..))),
            "{from} may overwrite what {to}'s copy reads: {held:?}"
        );
    }
}

/// A pair with no peer access takes the host-staged path: the result is the
/// same, the bytes count as host-staged, the host waits before it reads, and
/// the audit names the class per pair.
#[test]
fn a_pair_without_peer_access_falls_back_to_the_host_staged_path() {
    let (replicas, runtime, rig, _) = run_two_splits(2, 40, all_host);
    for replica in &replicas {
        assert_eq!(replica, &expected(40));
    }
    let calls = rig.calls();
    assert!(!calls.iter().any(|call| matches!(call, Call::Copy { .. })));
    assert!(calls.iter().any(|call| matches!(call, Call::HostWait(_))));
    let span = runtime.stats().span.expect("span stats");
    assert_eq!(span.peer_bytes, 0);
    assert_eq!(span.host_staged_bytes, span.moved_bytes);
    assert!(span.host_staged_bytes > 0);
    assert!(
        span.links
            .iter()
            .all(|link| link.class == PeerLinkClass::HostStaged)
    );
    assert!(
        span.syncs
            .iter()
            .any(|row| row.kind == SpanSyncKind::HostWaitAll)
    );
}

/// Pairs of mixed class each take their own transport and the bytes split
/// between the two counters; the result is unchanged.
#[test]
fn mixed_links_split_the_bytes_between_peer_and_host_staged() {
    let (replicas, runtime, _, _) = run_two_splits(2, 40, one_way);
    for replica in &replicas {
        assert_eq!(replica, &expected(40));
    }
    let span = runtime.stats().span.expect("span stats");
    assert!(span.peer_bytes > 0 && span.host_staged_bytes > 0);
    assert_eq!(span.peer_bytes + span.host_staged_bytes, span.moved_bytes);
    let class = |from, to| {
        span.links
            .iter()
            .find(|link| link.from == from && link.to == to)
            .map(|link| link.class)
    };
    assert_eq!(class(0, 1), Some(PeerLinkClass::Peer));
    assert_eq!(class(1, 0), Some(PeerLinkClass::HostStaged));
}

/// A first-partition launch's broadcast rides the same peer path: the other
/// partitions wait for the first one's event, copy, and the first partition
/// is held until they are done; the host waits for nothing.
#[test]
fn a_first_launch_broadcasts_by_peer_copies_without_a_host_wait() {
    let (mut runtime, module, rig) = open(3, all_peer);
    let out = runtime.alloc(16).expect("out");
    runtime
        .launch_spanned(
            module,
            "row4",
            &[buffer(&out, 16)],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            &LaunchSpan::First {
                written: vec![BindingWriteRange {
                    argument: 0,
                    offset_bytes: 4,
                    len_bytes: 4,
                }],
                local: Vec::new(),
                reason: SpanFallback::Recipe,
            },
        )
        .expect("first launch");
    let calls = rig.calls();
    assert!(host_calls(&calls).is_empty(), "{:?}", host_calls(&calls));
    assert_eq!(
        calls
            .iter()
            .filter(|call| matches!(call, Call::Copy { from: 0, .. }))
            .count(),
        2
    );
    for child in 0..3 {
        assert_eq!(
            runtime.read_child(child, out.id, 4, 4).expect("replica"),
            55u32.to_le_bytes(),
            "partition {child}"
        );
    }
    let span = runtime.stats().span.expect("span stats");
    assert_eq!(span.peer_bytes, 8);
    assert_eq!(span.host_staged_bytes, 0);
}

/// The class of every pair is chosen once, at open.
#[test]
fn links_are_probed_once_when_the_logical_device_opens() {
    let (runtime, _, rig) = open(2, all_peer);
    let span = runtime.stats().span.expect("span stats");
    assert_eq!(span.links.len(), 2);
    assert!(span.links.iter().all(|link| link.transfers == 0));
    assert!(rig.calls().is_empty(), "probing issues no stream call");
}

#[test]
fn failed_link_probe_keeps_published_topology_and_retry_probes_in_order() {
    let (mut runtime, _, rig) = open(3, one_way);
    let before = runtime.links.clone();
    let before_host = runtime.any_host_staged;
    runtime.links.set_counter(0, 1, (7, 9));
    let before_with_counter = runtime.links.clone();
    rig.probe_calls.lock().unwrap().clear();
    *rig.probe_failure.lock().unwrap() = Some((1, 2));
    assert!(runtime.probe_links().is_err());
    assert_eq!(
        *rig.probe_calls.lock().unwrap(),
        [(0, 1), (0, 2), (1, 0), (1, 2)]
    );
    assert_eq!(runtime.links, before_with_counter);
    assert_eq!(runtime.any_host_staged, before_host);
    assert_eq!(runtime.links.counter(0, 1), (7, 9));
    *rig.probe_failure.lock().unwrap() = None;
    rig.probe_calls.lock().unwrap().clear();
    runtime.probe_links().unwrap();
    assert_eq!(
        *rig.probe_calls.lock().unwrap(),
        [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    );
    assert_eq!(runtime.links, before);
    assert_eq!(runtime.links.counter(0, 1), (0, 0));
}

#[test]
fn sparse_link_matrix_probes_same_context_and_one_cross_context_pair() {
    struct NoopFabric;
    impl ClusterFabric for NoopFabric {
        fn transfer_batch(&mut self, _transfers: &[ClusterTransfer]) -> HostResult<()> {
            Ok(())
        }
    }

    struct GroupedToy {
        index: u32,
        context: u64,
        probes: Arc<Mutex<Vec<(u32, u32)>>>,
    }

    impl DeviceRuntime for GroupedToy {
        fn class(&self) -> DeviceClass {
            DeviceClass::Cpu
        }
        fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
            Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
        }
        fn open_partition(&mut self, _partition: &VirtualDevice) -> HostResult<()> {
            Ok(())
        }
        fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
            Ok(ModuleId::new(1))
        }
        fn alloc(&mut self, _len_bytes: u64) -> HostResult<DeviceHandle> {
            Err(HostError::device_unsupported("unused"))
        }
        fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
            Err(HostError::device_unsupported("unused"))
        }
        fn write(&mut self, _buffer: DeviceHandle, _offset: u64, _bytes: &[u8]) -> HostResult<()> {
            Ok(())
        }
        fn read(&mut self, _buffer: DeviceHandle, _offset: u64, _len: u64) -> HostResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn launch(
            &mut self,
            _module: ModuleId,
            _entry: &str,
            _args: &[Arg<'_>],
            _geometry: LaunchGeometry,
        ) -> HostResult<LaunchId> {
            Ok(LaunchId::new(1))
        }
        fn sync(&mut self) -> HostResult<()> {
            Ok(())
        }
        fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
            Ok(())
        }
        fn peer_endpoint(&self) -> Option<PeerEndpoint> {
            Some(PeerEndpoint {
                device: self.index,
                context: self.context,
            })
        }
        fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
            self.probes.lock().unwrap().push((peer.device, self.index));
            if peer.context == self.context {
                Ok(PeerLinkClass::Peer)
            } else {
                Ok(PeerLinkClass::ClusterPeer)
            }
        }
        fn stats(&self) -> RuntimeStats {
            RuntimeStats::default()
        }
    }

    // 20 partitions across 4 contexts (5 per context) exceeds SPARSE_LINKS_PARTITION_THRESHOLD (16).
    let probes = Arc::new(Mutex::new(Vec::new()));
    let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::new();
    let mut vdevs = Vec::new();
    for index in 0..20u32 {
        let context = u64::from(index / 5);
        children.push(Box::new(GroupedToy {
            index,
            context,
            probes: probes.clone(),
        }));
        vdevs.push(
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(u64::from(index)),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("g-{index}"))),
                DeviceCapabilities {
                    compute_capability: ComputeCapability { major: 0, minor: 0 },
                    sm_count: 1,
                    dtype_surface: DtypeSurface::empty(),
                    max_threads_per_workgroup: 64,
                    workgroup_shared_memory_min_bytes: 0,
                    workgroup_shared_memory_max_bytes: 0,
                    collective_width: 1,
                    unified_memory: false,
                },
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .unwrap(),
        );
    }
    let mut runtime = SpanningRuntime::from_children(children, Some(Box::new(NoopFabric))).unwrap();
    runtime.open_partitions(&vdevs).unwrap();

    // 4 contexts * (5 * 4 intra-context pairs) + 1 representative cross-context probe = 81,
    // strictly smaller than the dense O(P^2) probe count of 20 * 19 = 380.
    assert_eq!(probes.lock().unwrap().len(), 81);
    assert!(!runtime.any_host_staged);
    assert_eq!(runtime.link_class(0, 1), PeerLinkClass::Peer);
    assert_eq!(runtime.link_class(0, 5), PeerLinkClass::ClusterPeer);
    assert_eq!(runtime.link_class(12, 19), PeerLinkClass::ClusterPeer);
    assert!(runtime.stats().span.unwrap().links.is_empty());

    runtime.links.record(0, 5, 4096);
    runtime.links.record(10, 11, 256);
    let links = runtime.stats().span.unwrap().links;
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].from, 0);
    assert_eq!(links[0].to, 5);
    assert_eq!(links[0].class, PeerLinkClass::ClusterPeer);
    assert_eq!(links[0].bytes, 4096);
    assert_eq!(links[1].from, 10);
    assert_eq!(links[1].to, 11);
    assert_eq!(links[1].class, PeerLinkClass::Peer);
    assert_eq!(links[1].bytes, 256);
}

#[test]
fn mesh_link_matrix_probes_once_per_outer_axis_and_skips_probes_for_single_mesh() {
    struct NoopFabric;
    impl ClusterFabric for NoopFabric {
        fn transfer_batch(&mut self, _transfers: &[ClusterTransfer]) -> HostResult<()> {
            Ok(())
        }
    }

    struct MeshToy {
        index: u32,
        host_id: u64,
        probes: Arc<Mutex<Vec<(u32, u32)>>>,
    }

    impl DeviceRuntime for MeshToy {
        fn class(&self) -> DeviceClass {
            DeviceClass::Cpu
        }
        fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
            Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
        }
        fn open_partition(&mut self, _partition: &VirtualDevice) -> HostResult<()> {
            Ok(())
        }
        fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
            Ok(ModuleId::new(1))
        }
        fn alloc(&mut self, _len_bytes: u64) -> HostResult<DeviceHandle> {
            Err(HostError::device_unsupported("unused"))
        }
        fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
            Err(HostError::device_unsupported("unused"))
        }
        fn write(&mut self, _buffer: DeviceHandle, _offset: u64, _bytes: &[u8]) -> HostResult<()> {
            Ok(())
        }
        fn read(&mut self, _buffer: DeviceHandle, _offset: u64, _len: u64) -> HostResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn launch(
            &mut self,
            _module: ModuleId,
            _entry: &str,
            _args: &[Arg<'_>],
            _geometry: LaunchGeometry,
        ) -> HostResult<LaunchId> {
            Ok(LaunchId::new(1))
        }
        fn sync(&mut self) -> HostResult<()> {
            Ok(())
        }
        fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
            Ok(())
        }
        fn peer_endpoint(&self) -> Option<PeerEndpoint> {
            Some(PeerEndpoint {
                device: self.index,
                context: self.host_id,
            })
        }
        fn link_to(&mut self, peer: PeerEndpoint) -> HostResult<PeerLinkClass> {
            self.probes.lock().unwrap().push((peer.device, self.index));
            if peer.context == self.host_id {
                Ok(PeerLinkClass::Peer)
            } else {
                Ok(PeerLinkClass::ClusterPeer)
            }
        }
        fn stats(&self) -> RuntimeStats {
            RuntimeStats::default()
        }
    }

    let make_vdev = |index: u32| {
        VirtualDevice::implicit_local(
            VirtualDevicePartitionId::new(u64::from(index)),
            DeviceClass::Cpu,
            DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("m-{index}"))),
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 0, minor: 0 },
                sm_count: 1,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 64,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 1,
                unified_memory: false,
            },
            MemoryBudget::new(1 << 20),
            SafePhysicalLimit::new(1 << 20),
        )
        .unwrap()
    };

    // Case 1: degenerate [1] single mesh runs zero link probes.
    let single_probes = Arc::new(Mutex::new(Vec::new()));
    let mut single_rt = SpanningRuntime::from_mesh(
        crate::mesh::DeviceMesh::single(),
        vec![Box::new(MeshToy {
            index: 0,
            host_id: 0,
            probes: single_probes.clone(),
        })],
        None,
    )
    .unwrap();
    single_rt.open_partitions(&[make_vdev(0)]).unwrap();
    assert!(single_rt.mesh().unwrap().is_single());
    assert!(single_probes.lock().unwrap().is_empty());

    // Case 2: 3D mesh [2, 3, 4] = 24 partitions (2 pods x 3 hosts x 4 devices).
    // Probes: 6 hosts * (4 * 3 intra-host pairs) + 1 intra-pod + 1 inter-pod = 74
    // instead of 24 * 23 = 552 dense probes.
    let mesh = crate::mesh::DeviceMesh::parse("2x3x4").unwrap();
    let probes = Arc::new(Mutex::new(Vec::new()));
    let mut children: Vec<Box<dyn DeviceRuntime>> = Vec::new();
    let mut vdevs = Vec::new();
    for index in 0..24u32 {
        children.push(Box::new(MeshToy {
            index,
            host_id: u64::from(index / 4),
            probes: probes.clone(),
        }));
        vdevs.push(make_vdev(index));
    }
    let mut runtime =
        SpanningRuntime::from_mesh(mesh.clone(), children, Some(Box::new(NoopFabric))).unwrap();
    runtime.open_partitions(&vdevs).unwrap();
    assert_eq!(runtime.mesh(), Some(&mesh));
    assert_eq!(probes.lock().unwrap().len(), 74);
    assert!(!runtime.any_host_staged);
    if let LinkMatrix::Mesh { intra_inner, .. } = &runtime.links {
        assert!(
            intra_inner.is_empty(),
            "homogeneous mesh links must not populate O(P*K) intra_inner overrides"
        );
    } else {
        panic!("expected LinkMatrix::Mesh");
    }
    assert_eq!(runtime.link_class(0, 0), PeerLinkClass::SameDevice);
    assert_eq!(runtime.link_class(0, 3), PeerLinkClass::Peer);
    assert_eq!(runtime.link_class(0, 4), PeerLinkClass::ClusterPeer);
    assert_eq!(runtime.link_class(0, 12), PeerLinkClass::ClusterPeer);
    assert!(runtime.stats().span.unwrap().links.is_empty());

    runtime.links.record(0, 12, 8192);
    let links = runtime.stats().span.unwrap().links;
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].from, 0);
    assert_eq!(links[0].to, 12);
    assert_eq!(links[0].class, PeerLinkClass::ClusterPeer);
    assert_eq!(links[0].bytes, 8192);
}
