use super::*;
use crate::package::cluster::config::{MemberConfig, PartitionConfig};
use radix_device_core::runtime::{BindingWriteRange, LaunchSpan, Layout, SlabSpec};

struct TestChildGuard(Option<std::process::Child>);

impl TestChildGuard {
    fn wait_success(&mut self) {
        if let Some(mut child) = self.0.take() {
            let status = child.wait().expect("wait worker child");
            assert!(status.success(), "worker child exited with {status:?}");
        }
    }
}

impl Drop for TestChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn spawn_two_by_four_fake_cuda() -> (
    ClusterConfig,
    tempfile::TempDir,
    TestChildGuard,
    TestChildGuard,
) {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let coord_id = identity_files("coordinator");
    let w1_id = identity_files("worker");
    let w2_id = identity_files("worker2");
    let coord_fp = wire::Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let w1_fp = wire::Digest::of(&std::fs::read(&w1_id.certificate).unwrap());
    let w2_fp = wire::Digest::of(&std::fs::read(&w2_id.certificate).unwrap());

    let l1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let w1_addr = l1.local_addr().unwrap().to_string();
    let w2_addr = l2.local_addr().unwrap().to_string();
    drop(l1);
    drop(l2);

    let job = wire::JobId([42; 16]);
    let session = wire::SessionId([99; 16]);
    let w1_inc = wire::Incarnation([1; 16]);
    let w2_inc = wire::Incarnation([2; 16]);
    let members = vec![
        MemberConfig {
            worker: wire::WorkerId(0),
            incarnation: wire::Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coord_fp,
            server_name: None,
        },
        MemberConfig {
            worker: wire::WorkerId(1),
            incarnation: w1_inc,
            endpoint: w1_addr.clone(),
            certificate_sha256: w1_fp,
            server_name: None,
        },
        MemberConfig {
            worker: wire::WorkerId(2),
            incarnation: w2_inc,
            endpoint: w2_addr.clone(),
            certificate_sha256: w2_fp,
            server_name: None,
        },
    ];
    let make_parts = |base: u32| -> Vec<PartitionConfig> {
        (0..4u32)
            .map(|local| PartitionConfig {
                id: base + local,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(local),
            })
            .collect()
    };
    let w1_cfg = ClusterWorkerConfig {
        job,
        session,
        worker: wire::WorkerId(1),
        incarnation: w1_inc,
        device: WorkerDeviceKind::FakeCuda,
        endpoint: w1_addr,
        allow_non_loopback: false,
        timeout_ms: 10_000,
        partitions: make_parts(0),
        identity: w1_id,
        members: members.clone(),
    };
    let w2_cfg = ClusterWorkerConfig {
        job,
        session,
        worker: wire::WorkerId(2),
        incarnation: w2_inc,
        device: WorkerDeviceKind::FakeCuda,
        endpoint: w2_addr,
        allow_non_loopback: false,
        timeout_ms: 10_000,
        partitions: make_parts(4),
        identity: w2_id,
        members,
    };

    let dir = tempfile::tempdir().unwrap();
    let w1_path = dir.path().join("w1.json");
    let w2_path = dir.path().join("w2.json");
    std::fs::write(&w1_path, serde_json::to_vec(&w1_cfg).unwrap()).unwrap();
    std::fs::write(&w2_path, serde_json::to_vec(&w2_cfg).unwrap()).unwrap();

    let exe = std::env::current_exe().unwrap();
    let spawn = |path: &std::path::Path| {
        std::process::Command::new(&exe)
            .args([
                "--exact",
                "package::cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn fake-cuda worker subprocess")
    };
    let child1 = TestChildGuard(Some(spawn(&w1_path)));
    let child2 = TestChildGuard(Some(spawn(&w2_path)));
    let config = ClusterConfig {
        coordinator: coord_id,
        workers: vec![w1_cfg, w2_cfg],
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    (config, dir, child1, child2)
}

#[test]
fn open_gpu_cluster_two_by_four_fake_cuda_pipelines_100_launches_and_deduplicates_modules() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, receipt, nodes) = open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    assert_eq!(
        opened.runtime.class(),
        DeviceClass::Backend(DeviceBackend::Cuda)
    );
    assert!(opened.runtime.spans_partitions());
    assert!(!opened.runtime.requires_private_partition_facts());
    assert_eq!(opened.spanned.len(), 7);
    assert!(receipt.contains("2 worker endpoints (8 partitions"));

    // Compile one PTX module across 8 partitions: must upload only ONCE per worker node (2 total).
    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_step(.param .u64 p0, .param .u64 p1) { ret; }\n";
    let source = ModuleSource::new(ptx.to_vec(), vec!["k_step".to_owned()]);
    let module = opened.runtime.compile(&source).expect("compile module");
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .module_upload_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .module_upload_count(),
        1
    );
    // Recompiling the same module hits the node-wide cache with zero new uploads.
    let module_again = opened.runtime.compile(&source).expect("cached compile");
    assert_eq!(module_again, module);
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .module_upload_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .module_upload_count(),
        1
    );

    // Allocate a zeroed replica buffer: Rule 9 enqueues AllocZeroed without waiting per call,
    // leaving 4 deferred Allocated acks per worker until the next ordering barrier.
    let buf = opened
        .runtime
        .alloc_zeroed(4096)
        .expect("alloc_zeroed replica");
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .pending_alloc_ack_count(),
        4,
        "alloc_zeroed must pipeline without waiting for per-partition Allocated replies"
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .pending_alloc_ack_count(),
        4
    );
    opened
        .runtime
        .write_async(buf.clone(), 0, &[0x5A; 64])
        .expect("write_async");
    opened
        .runtime
        .clear_range(buf.clone(), 32, 32)
        .expect("clear_range");

    let args = [
        Arg::Buffer {
            id: buf.id,
            offset_bytes: 0,
            span_bytes: 4096,
        },
        Arg::Bytes(&[0u8; 8]),
    ];
    let geom = LaunchGeometry::new([1, 1, 1], [32, 1, 1]);
    for _ in 0..100 {
        opened
            .runtime
            .launch_spanned(module, "k_step", &args, geom, &LaunchSpan::Replicate)
            .expect("launch_spanned");
    }

    let readback = opened.runtime.read(buf.clone(), 0, 64).expect("read");
    assert_eq!(&readback[0..32], &[0x5A; 32]);
    assert_eq!(&readback[32..64], &[0u8; 32]);
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .pending_alloc_ack_count(),
        0,
        "ordering barrier must drain deferred Allocated replies"
    );
    opened.runtime.sync().expect("sync all partitions");

    let stats = opened.runtime.stats();
    assert_eq!(stats.gpu_launch_count, 800);
    assert_eq!(
        stats.command_submit_count, 8,
        "100 pipelined launches + 1 sync/read must commit once per GPU (8), not 100 per GPU"
    );

    // Recoverable OOM check: over-budget allocation returns E_DEVICE_OUT_OF_MEMORY without poisoning.
    let oom = opened.runtime.alloc(2 << 20);
    assert!(oom.is_err());
    assert_eq!(
        oom.unwrap_err().code,
        radix_device_core::error::E_DEVICE_OUT_OF_MEMORY
    );
    let still_ok = opened
        .runtime
        .read(buf.clone(), 0, 16)
        .expect("still usable");
    assert_eq!(&still_ok, &[0x5A; 16]);
    opened.runtime.release(buf).expect("release");

    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn open_gpu_cluster_routes_intra_node_peer_and_cross_node_single_hop_broadcast() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _receipt, nodes) =
        open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_first(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_first".to_owned()]))
        .expect("compile");

    let buf = opened.runtime.alloc_zeroed(1024).expect("alloc replica");
    let step1_bytes = vec![0x3Cu8; 256];
    opened
        .runtime
        .write(buf.clone(), 0, &step1_bytes)
        .expect("write step 1");

    // Step 1: First-partition launch declares a write of [0..256), broadcasting partition 0 ->
    // partitions 1..4 via intra-node Peer (3 * 256 B, 0 TCP) and partitions 4..8 via
    // ClusterPeer single-hop node fan-out (1 network broadcast of 256 B, 4 * 256 B logical).
    let args = [Arg::Buffer {
        id: buf.id,
        offset_bytes: 0,
        span_bytes: 1024,
    }];
    let geom = LaunchGeometry::new([1, 1, 1], [32, 1, 1]);
    let span1 = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: 256,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    opened
        .runtime
        .launch_spanned(module, "k_first", &args, geom, &span1)
        .expect("step 1 first broadcast");

    // Step 2: Second broadcast on [256..512) proves auxiliary data channels and worker peer
    // connections reuse cleanly across consecutive steps.
    let step2_bytes = vec![0x7Eu8; 256];
    opened
        .runtime
        .write(buf.clone(), 256, &step2_bytes)
        .expect("write step 2");
    let span2 = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 256,
            len_bytes: 256,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    opened
        .runtime
        .launch_spanned(module, "k_first", &args, geom, &span2)
        .expect("step 2 first broadcast");

    let span_stats = opened.runtime.stats().span.expect("span stats");
    assert_eq!(span_stats.partitions, 8);
    assert_eq!(span_stats.peer_bytes, 2 * 3 * 256);
    assert_eq!(span_stats.cluster_peer_bytes, 2 * 4 * 256);
    assert_eq!(span_stats.host_staged_bytes, 0);

    // Single-hop node fan-out: worker 1 sent 256 B once per step (512 B across 2 steps),
    // NOT 4 * 256 B per step!
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .cross_node_broadcast_count(),
        2
    );
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .cross_node_sent_bytes(),
        2 * 256
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .cross_node_sent_bytes(),
        0
    );

    // Also verify a slab allocation + write + pipelined gather read across all 8 GPUs on 2 workers.
    let slab = opened
        .runtime
        .alloc_laid_out_zeroed(
            2048,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 4,
                halo_bytes: 0,
            }),
        )
        .expect("alloc slab");
    let pattern: Vec<u8> = (0..2048usize).map(|i| (i % 251) as u8).collect();
    opened
        .runtime
        .write(slab.clone(), 0, &pattern)
        .expect("write slab");
    let gathered = opened
        .runtime
        .read(slab.clone(), 0, 2048)
        .expect("read slab");
    assert_eq!(gathered, pattern);

    opened.runtime.release(slab).expect("release slab");
    opened.runtime.release(buf).expect("release buf");

    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn open_gpu_cluster_retires_completions_during_launch_stream_exceeding_collection_limit() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _receipt, nodes) =
        open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_long(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_long".to_owned()]))
        .expect("compile");
    let buf = opened.runtime.alloc_zeroed(256).expect("alloc_zeroed");
    let args = [Arg::Buffer {
        id: buf.id,
        offset_bytes: 0,
        span_bytes: 256,
    }];
    let geom = LaunchGeometry::new([1, 1, 1], [32, 1, 1]);

    // 4,200 Replicate calls * 4 GPUs per worker = 16,800 completions per worker (> 16,384
    // MAX_COLLECTION_ITEMS) with ZERO intermediate reads or syncs.
    let steps = (wire::MAX_COLLECTION_ITEMS / 4) + 104;
    for _ in 0..steps {
        opened
            .runtime
            .launch_spanned(module, "k_long", &args, geom, &LaunchSpan::Replicate)
            .expect("pipelined launch beyond MAX_COLLECTION_ITEMS");
    }
    opened.runtime.sync().expect("final sync");
    let stats = opened.runtime.stats();
    assert_eq!(stats.gpu_launch_count, (steps as u64) * 8);
    assert!(
        stats.command_submit_count <= 32,
        "command submits ({}) must stay proportional to retirement barriers, not launches",
        stats.command_submit_count
    );

    opened.runtime.release(buf).expect("release");
    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn deferred_alloc_zeroed_worker_budget_fault_preserves_channel_and_recovers() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _receipt, nodes) =
        open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    // Relax only the coordinator's local budget pre-check on worker 1 partition 0 so the
    // oversized AllocZeroed actually goes over the wire and triggers a worker-side Budget fault,
    // followed by pipelined work referencing the rejected handle both before and after a valid
    // sibling allocation.
    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_dep(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_dep".to_owned()]))
        .expect("compile");
    {
        let mut node = nodes[&wire::WorkerId(1)].lock().unwrap();
        let dev_id =
            physical_id_for_remote_partition(wire::WorkerId(1), 0, WorkerDeviceKind::FakeCuda);
        let sibling_dev =
            physical_id_for_remote_partition(wire::WorkerId(1), 1, WorkerDeviceKind::FakeCuda);
        // Allocate one already-acknowledged buffer on partition 1 so we can queue a valid
        // launch immediately behind the rejected-handle launch and verify it is NOT dropped.
        let existing = node
            .alloc_for_partition(
                1,
                128,
                false,
                DeviceClass::Backend(DeviceBackend::Cuda),
                sibling_dev.clone(),
            )
            .expect("acknowledged buffer on partition 1");
        node.partition_budgets.insert(0, 8 << 20);
        let oversized = node
            .alloc_for_partition(
                0,
                2 << 20,
                true,
                DeviceClass::Backend(DeviceBackend::Cuda),
                dev_id.clone(),
            )
            .expect("pipelined alloc_zeroed queues before worker reply");
        assert_eq!(node.pending_alloc_ack_count(), 1);
        // Queue dependent write, clear, and launch referencing the rejected handle BEFORE the
        // sibling allocation, followed immediately by a valid launch on partition 1.
        node.write_for_partition(0, oversized.id, 0, &[0x11u8; 32], false)
            .expect("queued write behind failed alloc");
        node.clear_range_for_partition(0, oversized.id, 0, 16)
            .expect("queued clear behind failed alloc");
        let dep_args = [Arg::Buffer {
            id: oversized.id,
            offset_bytes: 0,
            span_bytes: 32,
        }];
        node.launch_for_partition(
            0,
            module,
            "k_dep",
            &dep_args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect("queued launch behind failed alloc");
        let valid_args = [Arg::Buffer {
            id: existing.id,
            offset_bytes: 0,
            span_bytes: 128,
        }];
        node.launch_for_partition(
            1,
            module,
            "k_dep",
            &valid_args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect("valid launch immediately following failed-handle launch");

        let sibling = node
            .alloc_for_partition(
                1,
                256,
                true,
                DeviceClass::Backend(DeviceBackend::Cuda),
                sibling_dev,
            )
            .expect("sibling alloc_zeroed queues in same batch");
        assert_eq!(node.pending_alloc_ack_count(), 2);

        // Also queue a trailing write referencing the rejected handle AFTER the final allocation
        // so the Inspect recovery fence must consume its trailing StaleHandle fault.
        node.write_for_partition(0, oversized.id, 32, &[0x22u8; 32], false)
            .expect("trailing write behind failed alloc");

        node.flush_pipelined().expect("flush batch");
        let err = node
            .drain_pending_alloc_acks()
            .expect_err("worker must reject oversized AllocZeroed with Budget");
        assert_eq!(err.code, radix_device_core::error::E_DEVICE_OUT_OF_MEMORY);
        assert!(
            !node.closed,
            "recoverable worker-side Budget fault + dependent work must keep channel open"
        );
        assert!(
            !node.allocations.contains_key(&(0, oversized.id)),
            "failed deferred allocation must be reconciled out of local table"
        );
        assert!(
            node.allocations.contains_key(&(1, sibling.id)),
            "succeeded sibling allocation in the same batch must remain live"
        );
        node.partition_budgets.insert(0, 1 << 20);

        // Subsequent allocation, write, and read on partition 0 must succeed on the same channel.
        let recovered = node
            .alloc_for_partition(
                0,
                128,
                true,
                DeviceClass::Backend(DeviceBackend::Cuda),
                dev_id,
            )
            .expect("subsequent alloc_zeroed after recoverable OOM");
        node.write_for_partition(0, recovered.id, 0, &[0x99u8; 64], false)
            .expect("write after OOM");
        let bytes = node
            .read_for_partition(0, recovered.id, 0, 128)
            .expect("read after OOM");
        assert_eq!(&bytes[0..64], &[0x99u8; 64]);
        assert_eq!(&bytes[64..128], &[0u8; 64]);
        // Sync partition 1 and refresh worker stats to verify the valid launch queued
        // immediately after the failed-handle launch actually executed on the worker.
        node.sync_for_partition(1, true)
            .expect("sync partition 1 after recovery");
        assert_eq!(
            node.partition_stats[&1].gpu_launch_count, 1,
            "valid launch queued behind failed-handle launch must still execute"
        );
        node.release_for_partition(0, recovered)
            .expect("release recovered");
        node.release_for_partition(1, sibling)
            .expect("release sibling");
        node.release_for_partition(1, existing)
            .expect("release existing");
    }

    // And the full SpanningRuntime remains completely healthy.
    let ok_buf = opened
        .runtime
        .alloc_zeroed(512)
        .expect("spanning alloc after worker OOM");
    opened
        .runtime
        .write(ok_buf.clone(), 0, &[0x42u8; 32])
        .expect("spanning write");
    assert_eq!(
        opened
            .runtime
            .read(ok_buf.clone(), 0, 32)
            .expect("spanning read"),
        vec![0x42u8; 32]
    );
    opened.runtime.release(ok_buf).expect("spanning release");

    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn remote_gpu_cluster_propagates_terminal_context_lost_and_poisons_node() {
    use wire::{
        ARTIFACT_ABI, Admission, Channel, ChannelRole, Envelope, FEATURE_GPU_ASYNC,
        FEATURE_PEER_FANOUT, Identity, Limits, Message, PROTOCOL_VERSION, PartitionDescriptor,
        TlsServerConfig,
    };

    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let coord_id = identity_files("coordinator");
    let w1_id = identity_files("worker");
    let coord_fp = wire::Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let w1_fp = wire::Digest::of(&std::fs::read(&w1_id.certificate).unwrap());

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let job = wire::JobId([7; 16]);
    let session = wire::SessionId([8; 16]);
    let w1_inc = wire::Incarnation([3; 16]);
    let members = vec![
        MemberConfig {
            worker: wire::WorkerId(0),
            incarnation: wire::Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coord_fp,
            server_name: None,
        },
        MemberConfig {
            worker: wire::WorkerId(1),
            incarnation: w1_inc,
            endpoint: addr.clone(),
            certificate_sha256: w1_fp,
            server_name: None,
        },
    ];
    let w1_cfg = ClusterWorkerConfig {
        job,
        session,
        worker: wire::WorkerId(1),
        incarnation: w1_inc,
        device: WorkerDeviceKind::FakeCuda,
        endpoint: addr,
        allow_non_loopback: false,
        timeout_ms: 5_000,
        partitions: vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        identity: w1_id.clone(),
        members,
    };
    let cluster = ClusterConfig {
        coordinator: coord_id,
        workers: vec![w1_cfg],
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };

    let server_tls = TlsServerConfig::new(w1_id.credentials().unwrap(), [coord_fp]).unwrap();
    let build = executable_digest().unwrap();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept coordinator");
        let mut ch = Channel::accept(
            stream,
            &server_tls,
            Limits::default(),
            std::time::Duration::from_secs(5),
        )
        .expect("tls accept");
        let worker_identity = Identity {
            worker: wire::WorkerId(1),
            incarnation: w1_inc,
            role: ChannelRole::Worker,
        };
        let coord_identity = Identity {
            worker: wire::WorkerId(0),
            incarnation: wire::Incarnation([0; 16]),
            role: ChannelRole::Coordinator,
        };
        let admission = Admission {
            protocol: PROTOCOL_VERSION,
            artifact_abi: ARTIFACT_ABI,
            build,
            identity: worker_identity,
            device: wire::DeviceClass::Cuda,
            partitions: 1,
            memory_bytes: 1 << 20,
            threads: 0,
            features: FEATURE_GPU_ASYNC | FEATURE_PEER_FANOUT,
            limits: Limits::default(),
            partition_descriptors: vec![PartitionDescriptor {
                id: 0,
                memory_bytes: 1 << 20,
                compute_major: 9,
                compute_minor: 0,
                sm_count: 132,
                max_threads_per_workgroup: 1024,
                shared_memory_min_bytes: 49_152,
                shared_memory_max_bytes: 232_448,
                collective_width: 32,
                unified_memory: false,
                supports_fp16: true,
                supports_bf16: true,
                supports_fp64: true,
            }],
            non_peer_pairs: Vec::new(),
        };
        let mut coord_caps = admission.clone();
        coord_caps.identity = coord_identity;
        ch.authorize(wire::transport::PeerAuthorization {
            job,
            session,
            identity: coord_identity,
            certificate: coord_fp,
            capabilities: coord_caps,
        })
        .expect("authorize coordinator");
        let Envelope {
            request: admit_req,
            message: Message::Admit(_),
            ..
        } = ch.receive().expect("admit")
        else {
            panic!("expected Admit envelope");
        };
        ch.send(&Envelope {
            job,
            session,
            request: admit_req,
            message: Message::Admitted(admission),
        })
        .expect("send admitted");

        while let Ok(env) = ch.receive() {
            match env.message {
                Message::Close => {
                    let _ = ch.send(&Envelope {
                        job,
                        session,
                        request: env.request,
                        message: Message::Closed,
                    });
                    break;
                }
                Message::Sync { .. } | Message::AllocZeroed { .. } => {
                    ch.send(&Envelope {
                        job,
                        session,
                        request: env.request,
                        message: Message::Fault {
                            code: wire::FaultCode::ContextLost,
                            logical_call: None,
                            lane: None,
                        },
                    })
                    .expect("send context lost fault");
                    break;
                }
                _ => {}
            }
        }
    });

    let (mut opened, _receipt, nodes) = open_gpu_cluster(cluster).expect("open gpu cluster");
    let _buf = opened.runtime.alloc_zeroed(256).expect("pipelined alloc");
    let err = opened
        .runtime
        .sync()
        .expect_err("sync must surface terminal E_CUDA_CONTEXT_LOST");
    assert_eq!(err.code, "E_CUDA_CONTEXT_LOST");
    assert!(
        nodes[&wire::WorkerId(1)].lock().unwrap().closed,
        "terminal ContextLost must poison and close the NodeClient"
    );
    let err2 = opened
        .runtime
        .sync()
        .expect_err("poisoned node must continue failing closed");
    assert!(!err2.retryable);

    drop(nodes);
    drop(opened);
    server.join().expect("mock server thread");
}
