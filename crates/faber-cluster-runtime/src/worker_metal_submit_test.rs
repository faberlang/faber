#![cfg(feature = "private-tests")]
use super::*;
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::discovery::DeviceDiscoverySnapshot;
use radix_device_core::error::HostResult;
use radix_device_core::partition::VirtualDevice;
use radix_device_core::runtime::{
    Arg, LaunchGeometry, LaunchId, MappedRegion, ModuleId, ModuleSource, RuntimeStats,
};

struct RecordingRuntime {
    partition: u32,
    inner: Box<dyn DeviceRuntime>,
    events: Arc<Mutex<Vec<(u32, &'static str)>>>,
}

impl DeviceRuntime for RecordingRuntime {
    fn class(&self) -> radix_device_core::DeviceClass {
        self.inner.class()
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        self.inner.discover()
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.inner.open_partition(partition)
    }
    fn compile(&mut self, source: &ModuleSource) -> HostResult<ModuleId> {
        self.inner.compile(source)
    }
    fn alloc(&mut self, len_bytes: u64) -> HostResult<DeviceHandle> {
        self.inner.alloc(len_bytes)
    }
    fn wrap_mapped(&mut self, region: &MappedRegion) -> HostResult<DeviceHandle> {
        self.inner.wrap_mapped(region)
    }
    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.inner.write(buffer, offset, bytes)
    }
    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        self.events.lock().unwrap().push((self.partition, "read"));
        self.inner.read(buffer, offset, len)
    }
    fn launch(
        &mut self,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.inner.launch(module, entry, args, geometry)
    }
    fn submit(&mut self) -> HostResult<()> {
        self.events.lock().unwrap().push((self.partition, "submit"));
        Ok(())
    }
    fn sync(&mut self) -> HostResult<()> {
        self.events.lock().unwrap().push((self.partition, "sync"));
        self.inner.sync()
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.inner.release(handle)
    }
    fn stats(&self) -> RuntimeStats {
        self.inner.stats()
    }
}

fn recording_worker(
    device: WorkerDeviceKind,
) -> (
    WorkerState,
    ClusterWorkerConfig,
    Arc<Mutex<Vec<(u32, &'static str)>>>,
    Incarnation,
) {
    let incarnation = Incarnation([1; 16]);
    let peer_inc = Incarnation([2; 16]);
    let partition = |id| PartitionConfig {
        id,
        threads: 1,
        budget_bytes: 1 << 16,
        device_ordinal: Some(0),
    };
    let member = |worker, inc, endpoint, byte| MemberConfig {
        worker: WorkerId(worker),
        incarnation: inc,
        endpoint,
        certificate_sha256: Digest([byte; 32]),
        server_name: None,
    };
    let config = ClusterWorkerConfig {
        job: JobId([51; 16]),
        session: SessionId([52; 16]),
        worker: WorkerId(1),
        incarnation,
        endpoint: "127.0.0.1:19101".to_owned(),
        device,
        partitions: vec![partition(0), partition(1)],
        identity: IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        members: vec![
            member(0, Incarnation([0; 16]), String::new(), 0),
            member(1, incarnation, "127.0.0.1:19101".to_owned(), 1),
            member(2, peer_inc, "127.0.0.1:19102".to_owned(), 2),
        ],
        allow_non_loopback: false,
        timeout_ms: 5_000,
    };
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut state = WorkerState::new(ClusterWorkerConfig {
        device: WorkerDeviceKind::FakeCuda,
        ..config.clone()
    })
    .expect("worker state");
    for id in [0, 1] {
        let inner = state.runtimes.checkout(id).expect("runtime");
        state.runtimes.insert_idle(
            id,
            Box::new(RecordingRuntime {
                partition: id,
                inner,
                events: events.clone(),
            }),
        );
    }
    state.config.device = device;
    (state, config, events, peer_inc)
}

fn assert_flushed_both_first(events: &Arc<Mutex<Vec<(u32, &'static str)>>>, path: &str) {
    let log = std::mem::take(&mut *events.lock().unwrap());
    let first_block = log
        .iter()
        .position(|&(_, op)| op == "sync" || op == "read")
        .unwrap_or_else(|| panic!("{path}: expected a blocking op, got {log:?}"));
    let submits: BTreeSet<u32> = log[..first_block]
        .iter()
        .filter_map(|&(part, op)| (op == "submit").then_some(part))
        .collect();
    assert_eq!(
        submits,
        BTreeSet::from([0, 1]),
        "{path}: expected both partitions submitted before first blocking op, got {log:?}"
    );
}

#[test]
fn metal_pending_submits_flush_both_partitions_before_host_reads() {
    let (mut state, config, events, peer_inc) = recording_worker(WorkerDeviceKind::Metal);
    let (src, dst_local) = (handle(&state, 1), handle(&state, 2));
    let dst_remote = RemoteHandle {
        worker: WorkerId(2),
        incarnation: peer_inc,
        id: 3,
        generation: 1,
    };
    for (partition, h) in [(0, src), (1, dst_local)] {
        dispatch(
            &mut state,
            RequestId(1),
            Message::Allocate {
                partition,
                handle: h,
                bytes: 16,
                alignment: 16,
            },
        )
        .expect("alloc");
    }
    let payload: Vec<u8> = [1i32, 2, 3, 4]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    state.write(src, 0, Version(1), &payload).expect("seed");
    let prod = CompletionId(10);
    state.reserve_completion(prod).expect("reserve prod");
    state.record_gpu_completion(prod, &[0]);
    state.complete(prod).expect("complete prod");
    events.lock().unwrap().clear();

    state.metal_pending_submit = true;
    let reply = dispatch(
        &mut state,
        RequestId(2),
        Message::ReduceI32 {
            handle: src,
            offset_bytes: 0,
            elements: 4,
            version: Version(1),
            after: prod,
            completion: CompletionId(11),
        },
    )
    .expect("reduce");
    assert_eq!(
        reply,
        vec![Message::ReducedI64 {
            completion: CompletionId(11),
            value: 10,
        }]
    );
    assert_flushed_both_first(&events, "ReduceI32");

    state.metal_pending_submit = true;
    state
        .transfer_local(&wire::PeerRange {
            source: src,
            destination: dst_local,
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 16,
            version: Version(1),
            produced: prod,
            consumers: Vec::new(),
            completion: CompletionId(12),
        })
        .expect("transfer_local");
    assert_flushed_both_first(&events, "transfer_local");

    let shared = Arc::new(Mutex::new(state));
    shared.lock().unwrap().metal_pending_submit = true;
    let (snap, lease) = snapshot_transfer(
        &shared,
        &config,
        &wire::PeerRange {
            source: src,
            destination: dst_remote,
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 16,
            version: Version(1),
            produced: prod,
            consumers: Vec::new(),
            completion: CompletionId(13),
        },
    )
    .expect("snapshot_transfer");
    assert_eq!(snap, payload);
    drop(lease);
    assert_flushed_both_first(&events, "snapshot_transfer");

    shared.lock().unwrap().metal_pending_submit = true;
    let (bsnap, blease) = snapshot_broadcast_transfer(
        &shared,
        &config,
        &wire::BroadcastPeerRange {
            source: src,
            source_byte_offset: 0,
            destinations: vec![PeerTarget {
                handle: dst_remote,
                byte_offset: 0,
            }],
            bytes: 16,
            version: Version(1),
            produced: prod,
            completion: CompletionId(14),
        },
    )
    .expect("snapshot_broadcast_transfer");
    assert_eq!(bsnap, payload);
    drop(blease);
    assert_flushed_both_first(&events, "snapshot_broadcast_transfer");

    {
        let mut locked = shared.lock().unwrap();
        locked.metal_pending_submit = true;
        assert_eq!(
            dispatch(
                &mut locked,
                RequestId(3),
                Message::Read {
                    handle: src,
                    offset: 0,
                    bytes: 16,
                    version: Version(1),
                    after: prod,
                },
            )
            .expect("read")
            .len(),
            1
        );
    }
    assert_flushed_both_first(&events, "Read");

    {
        let mut locked = shared.lock().unwrap();
        locked.record_gpu_completion(prod, &[0]);
        locked.metal_pending_submit = true;
    }
    let stop = Arc::new(AtomicBool::new(false));
    wait_for_completions(
        &shared,
        &stop,
        &[prod],
        std::time::Instant::now() + Duration::from_secs(1),
        true,
    )
    .expect("collective wait");
    assert_flushed_both_first(&events, "wait_for_completions");

    let (mut cuda_state, _, cuda_events, _) = recording_worker(WorkerDeviceKind::FakeCuda);
    let ch = handle(&cuda_state, 1);
    dispatch(
        &mut cuda_state,
        RequestId(1),
        Message::Allocate {
            partition: 0,
            handle: ch,
            bytes: 16,
            alignment: 16,
        },
    )
    .expect("cuda alloc");
    cuda_state
        .write(ch, 0, Version(1), &payload)
        .expect("cuda seed");
    cuda_events.lock().unwrap().clear();
    cuda_state.metal_pending_submit = true;
    let _ = cuda_state.read(ch, 0, 16, Version(1)).expect("cuda read");
    assert!(
        !cuda_events
            .lock()
            .unwrap()
            .iter()
            .any(|&(_, op)| op == "submit"),
        "non-Metal worker must not trigger Metal batch submit"
    );
}
