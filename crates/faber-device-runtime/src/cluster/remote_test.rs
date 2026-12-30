#![cfg(feature = "private-tests")]
use super::*;
use crate::cluster::config::{MemberConfig, PartitionConfig};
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
                "cluster::worker::tests::worker_subprocess_helper",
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
fn local_peer_batch_keeps_sources_across_completion_retirement() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _, nodes) = open_gpu_cluster(config).unwrap();
    let buf = opened.runtime.alloc_zeroed(128).unwrap();
    opened.runtime.write(buf.clone(), 0, &[42; 32]).unwrap();
    opened.runtime.sync().unwrap();
    {
        let mut node = nodes[&wire::WorkerId(1)].lock().unwrap();
        let handle = |partition| DeviceHandle {
            class: DeviceClass::Backend(DeviceBackend::Cuda),
            kind: DeviceHandleKind::Buffer { len_bytes: 128 },
            id: node
                .allocations
                .keys()
                .find(|(p, _)| *p == partition)
                .unwrap()
                .1,
            device: physical_id_for_remote_partition(
                wire::WorkerId(1),
                partition,
                WorkerDeviceKind::FakeCuda,
            ),
            partition: VirtualDevicePartitionId::new(u64::from(partition)),
        };
        let (src, dst) = (handle(0), handle(1));
        let source = node.register_peer_source(0, &src, 0, 32).unwrap();
        // The planner reuses a source across the barrier in a fan-out.
        node.unretired_completions = COMPLETION_RETIRE_THRESHOLD - 1;
        for offset in [32, 64, 96] {
            node.enqueue_local_peer_copy(1, &dst, offset, &source)
                .unwrap();
        }
        node.sync_for_partition(1, false).unwrap();
        assert!(node.peer_sources.is_empty());
        assert_eq!(
            node.read_for_partition(1, dst.id, 32, 96).unwrap(),
            [42; 96]
        );
    }
    opened.runtime.release(buf).unwrap();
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
        ARTIFACT_ABI, Admission, Channel, ChannelRole, Envelope, FEATURE_AXIS_COLLECTIVE,
        FEATURE_GPU_ASYNC, FEATURE_PEER_FANOUT, Identity, Limits, Message, PROTOCOL_VERSION,
        PartitionDescriptor, TlsServerConfig,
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
            features: FEATURE_GPU_ASYNC | FEATURE_PEER_FANOUT | FEATURE_AXIS_COLLECTIVE,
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

fn spawn_custom_fake_cuda_cluster(
    worker_specs: &[(&str, u32, u64)],
) -> (ClusterConfig, tempfile::TempDir, Vec<TestChildGuard>) {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let coord_id = identity_files("coordinator");
    let coord_fp = wire::Digest::of(&std::fs::read(&coord_id.certificate).unwrap());

    let mut members = vec![MemberConfig {
        worker: wire::WorkerId(0),
        incarnation: wire::Incarnation([0; 16]),
        endpoint: String::new(),
        certificate_sha256: coord_fp,
        server_name: None,
    }];
    let mut addrs = Vec::with_capacity(worker_specs.len());
    let mut ids = Vec::with_capacity(worker_specs.len());
    for (idx, &(fixture_name, _, _)) in worker_specs.iter().enumerate() {
        let id = identity_files(fixture_name);
        let fp = wire::Digest::of(&std::fs::read(&id.certificate).unwrap());
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        let worker_num = (idx + 1) as u64;
        members.push(MemberConfig {
            worker: wire::WorkerId(worker_num),
            incarnation: wire::Incarnation([worker_num as u8; 16]),
            endpoint: addr.clone(),
            certificate_sha256: fp,
            server_name: None,
        });
        addrs.push(addr);
        ids.push(id);
    }

    let dir = tempfile::tempdir().unwrap();
    let exe = std::env::current_exe().unwrap();
    let mut worker_cfgs = Vec::with_capacity(worker_specs.len());
    let mut guards = Vec::with_capacity(worker_specs.len());
    let job = wire::JobId([43; 16]);
    let session = wire::SessionId([98; 16]);
    let mut next_part_id = 0u32;

    for (idx, &(_, part_count, budget_bytes)) in worker_specs.iter().enumerate() {
        let worker_num = (idx + 1) as u64;
        let partitions: Vec<PartitionConfig> = (0..part_count)
            .map(|local| {
                let id = next_part_id;
                next_part_id += 1;
                PartitionConfig {
                    id,
                    threads: 0,
                    budget_bytes,
                    device_ordinal: Some(local),
                }
            })
            .collect();
        let cfg = ClusterWorkerConfig {
            job,
            session,
            worker: wire::WorkerId(worker_num),
            incarnation: wire::Incarnation([worker_num as u8; 16]),
            device: WorkerDeviceKind::FakeCuda,
            endpoint: addrs[idx].clone(),
            allow_non_loopback: false,
            timeout_ms: 15_000,
            partitions,
            identity: ids[idx].clone(),
            members: members.clone(),
        };
        let cfg_path = dir.path().join(format!("w{worker_num}.json"));
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = std::process::Command::new(&exe)
            .args([
                "--exact",
                "cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", &cfg_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn fake-cuda worker subprocess");
        guards.push(TestChildGuard(Some(child)));
        worker_cfgs.push(cfg);
    }

    let config = ClusterConfig {
        coordinator: coord_id,
        workers: worker_cfgs,
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    (config, dir, guards)
}

#[test]
fn slice_broadcast_ranges_splits_100_mib_with_exact_offsets_and_bounds_concurrency() {
    let limit = wire::Limits::default().max_inflight_bytes; // 64 MiB
    assert_eq!(limit, 64 * 1024 * 1024);

    // For every peer fanout 1..=16, concurrency * slice_cap must never exceed max_inflight_bytes.
    for peers in 1..=16usize {
        let concurrency = source_send_concurrency(peers, limit, 256);
        assert!(concurrency >= 1 && concurrency <= MAX_CONCURRENT_SENDS_PER_WORKER);
        let cap = broadcast_slice_cap(limit, concurrency);
        assert!(cap > 0 && cap <= MAX_BROADCAST_SLICE_BYTES);
        assert!(
            (concurrency as u64) * cap <= limit,
            "peers={peers} concurrency={concurrency} cap={cap} exceeds limit={limit}"
        );
    }

    // Sub-MiB negotiated limit stays exact without rounding down to 0.
    assert_eq!(broadcast_slice_cap(64 * 1024, 2), 32 * 1024);

    // 100 MiB broadcast with 32 MiB slice cap splits into 4 exact contiguous sub-ranges.
    let src = wire::RemoteHandle {
        worker: wire::WorkerId(1),
        incarnation: wire::Incarnation([1; 16]),
        id: 7,
        generation: 2,
    };
    let dsts = vec![
        PeerTarget {
            handle: wire::RemoteHandle {
                worker: wire::WorkerId(2),
                incarnation: wire::Incarnation([2; 16]),
                id: 10,
                generation: 1,
            },
            byte_offset: 4096,
        },
        PeerTarget {
            handle: wire::RemoteHandle {
                worker: wire::WorkerId(2),
                incarnation: wire::Incarnation([2; 16]),
                id: 11,
                generation: 1,
            },
            byte_offset: 8192,
        },
    ];
    let total_bytes = 100 * 1024 * 1024u64;
    let slice_cap = broadcast_slice_cap(limit, 1);
    assert_eq!(slice_cap, 32 * 1024 * 1024);
    let mut next_cid = 0u64;
    let slices = slice_broadcast_ranges(src, 1024, &dsts, total_bytes, slice_cap, || {
        next_cid += 1;
        Ok(CompletionId(next_cid))
    })
    .expect("slice 100 MiB broadcast");

    assert_eq!(slices.len(), 4);
    let expected_lens = [
        32 * 1024 * 1024u64,
        32 * 1024 * 1024u64,
        32 * 1024 * 1024u64,
        4 * 1024 * 1024u64,
    ];
    let mut covered = 0u64;
    for (idx, (slice, &expected_len)) in slices.iter().zip(&expected_lens).enumerate() {
        assert_eq!(slice.bytes, expected_len);
        assert_eq!(slice.source, src);
        assert_eq!(slice.source_byte_offset, 1024 + covered);
        assert_eq!(slice.completion, CompletionId((idx + 1) as u64));
        assert_eq!(slice.destinations.len(), 2);
        assert_eq!(slice.destinations[0].byte_offset, 4096 + covered);
        assert_eq!(slice.destinations[1].byte_offset, 8192 + covered);
        covered += slice.bytes;
    }
    assert_eq!(covered, total_bytes);
}

#[test]
fn remote_buffer_handles_recycle_across_more_than_16384_alloc_release_cycles() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut guards) = spawn_custom_fake_cuda_cluster(&[("worker", 1, 4 << 20)]);
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 1x1 FakeCuda");

    // 520 batches * 32 buffers = 16,640 alloc+release cycles (> 16,384 MAX_COLLECTION_ITEMS).
    // Without handle ID recycling, worker `ResourceTable` fails with `Budget` at cycle 16,385.
    const BATCH: usize = 32;
    const ROUNDS: usize = (wire::MAX_COLLECTION_ITEMS / BATCH) + 8;
    let mut observed_max_id = 0u64;
    for round in 0..ROUNDS {
        let mut handles = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let h = opened
                .runtime
                .alloc_zeroed(64)
                .unwrap_or_else(|err| panic!("alloc_zeroed failed on round {round}: {err:?}"));
            handles.push(h);
        }
        {
            let node = nodes[&wire::WorkerId(1)].lock().unwrap();
            let mut round_generations = Vec::with_capacity(BATCH);
            for alloc in node.allocations.values() {
                if let Some(remote) = alloc.remote {
                    observed_max_id = observed_max_id.max(remote.id);
                    round_generations.push(remote.generation);
                }
            }
            if round == 0 {
                assert!(
                    round_generations.iter().all(|&generation| generation == 1),
                    "fresh handles must start at generation 1"
                );
            } else {
                round_generations.sort_unstable();
                let expected_start = 2 + ((round - 1) as u64) * (BATCH as u64);
                let expected: Vec<u64> = (expected_start..expected_start + BATCH as u64).collect();
                assert_eq!(
                    round_generations, expected,
                    "reused handle IDs must carry strictly monotonic generations"
                );
            }
        }
        for h in handles {
            opened
                .runtime
                .release(h)
                .unwrap_or_else(|err| panic!("release failed on round {round}: {err:?}"));
        }
    }

    assert!(
        observed_max_id <= BATCH as u64,
        "handle IDs must be recycled within batch working set ({observed_max_id} > {BATCH})"
    );
    {
        let node = nodes[&wire::WorkerId(1)].lock().unwrap();
        assert_eq!(node.free_handle_count(), BATCH);
        assert!(node.free_handle_count() <= wire::MAX_COLLECTION_ITEMS);
        assert_eq!(node.cluster_worker_stats().allocated_bytes, 0);
    }

    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn tcp_cluster_fabric_slices_oversized_transfers_above_inflight_limit_end_to_end() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    // 2 workers * 1 partition with 128 MiB budget each so we can verify both a tight limit
    // (64 KiB cap -> 256 KiB transfer) and a real >64 MiB (68 MiB) cross-node broadcast.
    let (config, _dir, mut guards) =
        spawn_custom_fake_cuda_cluster(&[("worker", 1, 128 << 20), ("worker2", 1, 128 << 20)]);
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 2x1 FakeCuda");

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_slice(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_slice".to_owned()]))
        .expect("compile");

    // Part A: Lower worker 1's negotiated max_inflight_bytes to 64 KiB and broadcast 256 KiB.
    let original_limit = {
        let mut w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        let prev = w1.admitted.limits.max_inflight_bytes;
        w1.admitted.limits.max_inflight_bytes = 64 * 1024;
        prev
    };
    let small_len = 256 * 1024u64;
    let small_buf = opened
        .runtime
        .alloc_zeroed(small_len)
        .expect("alloc 256 KiB");
    let pattern: Vec<u8> = (0..(small_len as usize))
        .map(|i| ((i * 31 + 7) % 251) as u8)
        .collect();
    opened
        .runtime
        .write(small_buf.clone(), 0, &pattern)
        .expect("write 256 KiB");
    let span_small = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: small_len,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    let args_small = [Arg::Buffer {
        id: small_buf.id,
        offset_bytes: 0,
        span_bytes: small_len,
    }];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_slice",
            &args_small,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &span_small,
        )
        .expect("sliced 256 KiB broadcast");
    {
        let w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        assert_eq!(w1.cross_node_broadcast_count(), 4);
        assert_eq!(w1.cross_node_sent_bytes(), small_len);
    }
    // Read back directly from worker 2's partition 1 to verify every single byte arrived intact.
    {
        let mut w2 = nodes[&wire::WorkerId(2)].lock().unwrap();
        let (&(_, w2_handle_id), _) = w2.allocations.iter().next().expect("worker 2 allocation");
        let w2_bytes = w2
            .read_for_partition(1, w2_handle_id, 0, small_len)
            .expect("read worker 2 buffer");
        assert_eq!(w2_bytes, pattern);
    }
    opened
        .runtime
        .release(small_buf)
        .expect("release small_buf");

    // Part B: Restore default 64 MiB limit and broadcast a 68 MiB (> 64 MiB) buffer end-to-end.
    nodes[&wire::WorkerId(1)]
        .lock()
        .unwrap()
        .admitted
        .limits
        .max_inflight_bytes = original_limit;
    let large_len = 68 * 1024 * 1024u64;
    let large_buf = opened
        .runtime
        .alloc_zeroed(large_len)
        .expect("alloc 68 MiB");
    // Stamp distinct markers at each 32 MiB slice boundary and the tail so we verify zero drift.
    let probe_offsets = [
        0u64,
        32 * 1024 * 1024 - 16,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
        large_len - 16,
    ];
    for (idx, &off) in probe_offsets.iter().enumerate() {
        let marker = [(idx as u8) + 0xA1; 16];
        opened
            .runtime
            .write_async(large_buf.clone(), off, &marker)
            .expect("write boundary marker");
    }
    let span_large = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: large_len,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    let args_large = [Arg::Buffer {
        id: large_buf.id,
        offset_bytes: 0,
        span_bytes: large_len,
    }];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_slice",
            &args_large,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &span_large,
        )
        .expect("68 MiB broadcast must slice cleanly without snapshot budget exhaustion");
    {
        let w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        // 4 slices from Part A + 3 slices (32 + 32 + 4 MiB) from Part B = 7 total.
        assert_eq!(w1.cross_node_broadcast_count(), 7);
        assert_eq!(w1.cross_node_sent_bytes(), small_len + large_len);
    }
    {
        let mut w2 = nodes[&wire::WorkerId(2)].lock().unwrap();
        let (&(_, w2_handle_id), _) = w2.allocations.iter().next().expect("worker 2 large alloc");
        for (idx, &off) in probe_offsets.iter().enumerate() {
            let expected = vec![(idx as u8) + 0xA1; 16];
            let got = w2
                .read_for_partition(1, w2_handle_id, off, 16)
                .expect("read boundary marker on worker 2");
            assert_eq!(got, expected, "boundary mismatch at offset {off}");
        }
    }
    opened
        .runtime
        .release(large_buf)
        .expect("release large_buf");

    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn tcp_cluster_fabric_parallel_multi_peer_broadcasts_and_accurate_blocking_wait() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    // 3 workers * 2 partitions = 6 partitions. A First broadcast from partition 0 (worker 1)
    // fans out concurrently to worker 2 (partitions 2, 3) and worker 3 (partitions 4, 5).
    let (config, _dir, mut guards) = spawn_custom_fake_cuda_cluster(&[
        ("worker", 2, 1 << 20),
        ("worker2", 2, 1 << 20),
        ("worker3", 2, 1 << 20),
    ]);
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 3x2 FakeCuda");

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_bcast(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_bcast".to_owned()]))
        .expect("compile");
    let buf = opened.runtime.alloc_zeroed(4096).expect("alloc replica");
    let payload: Vec<u8> = (0..1024usize).map(|i| ((i * 17 + 3) % 253) as u8).collect();
    opened
        .runtime
        .write_async(buf.clone(), 0, &payload)
        .expect("write_async payload");

    let wait_before = opened.runtime.blocking_wait_ns();
    let count_before = opened.runtime.stats().blocking_wait_count;
    let span = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: 1024,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    let args = [Arg::Buffer {
        id: buf.id,
        offset_bytes: 0,
        span_bytes: 4096,
    }];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_bcast",
            &args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &span,
        )
        .expect("3-worker parallel First broadcast");

    let wait_after = opened.runtime.blocking_wait_ns();
    let stats = opened.runtime.stats();
    assert_eq!(
        wait_after, stats.blocking_wait_ns,
        "RemotePartition::blocking_wait_ns() must match SpanningRuntime::stats().blocking_wait_ns"
    );
    assert!(
        wait_after > wait_before,
        "transfer_batch wall wait must be recorded in blocking_wait_ns"
    );
    assert_eq!(
        stats.blocking_wait_count - count_before,
        1,
        "one transfer_batch barrier must record exactly 1 blocking wait, not W× worker waits"
    );

    // Worker 1 must have dispatched Worker 2 and Worker 3 in parallel using 2 auxiliary channels.
    {
        let w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        assert_eq!(w1.data_channel_count(), 2);
        assert_eq!(w1.cross_node_broadcast_count(), 2);
        assert_eq!(w1.cross_node_sent_bytes(), 2 * 1024);
    }
    // Verify both Worker 2 (part 2, 3) and Worker 3 (part 4, 5) received the exact payload.
    for (worker_id, parts) in [
        (wire::WorkerId(2), [2u32, 3]),
        (wire::WorkerId(3), [4u32, 5]),
    ] {
        let mut node = nodes[&worker_id].lock().unwrap();
        for part in parts {
            let (&(_, hid), _) = node
                .allocations
                .iter()
                .find(|&(&(p, _), _)| p == part)
                .expect("partition allocation");
            let got = node
                .read_for_partition(part, hid, 0, 1024)
                .expect("read destination payload");
            assert_eq!(
                got, payload,
                "payload mismatch on worker {} part {part}",
                worker_id.0
            );
        }
    }

    opened.runtime.release(buf).expect("release");
    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn sync_and_inspect_coalesce_per_worker_and_read_skips_redundant_inspect() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _receipt, nodes) =
        open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_coal(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_coal".to_owned()]))
        .expect("compile");
    let buf = opened.runtime.alloc_zeroed(256).expect("alloc_zeroed");
    opened
        .runtime
        .write_async(buf.clone(), 0, &[0xAB; 64])
        .expect("write_async");
    let args = [Arg::Buffer {
        id: buf.id,
        offset_bytes: 0,
        span_bytes: 256,
    }];
    let geom = LaunchGeometry::new([1, 1, 1], [32, 1, 1]);
    for _ in 0..10 {
        opened
            .runtime
            .launch_spanned(module, "k_coal", &args, geom, &LaunchSpan::Replicate)
            .expect("launch_spanned");
    }

    // Host read must NOT send an unconditional extra Inspect RPC.
    let bytes = opened.runtime.read(buf.clone(), 0, 64).expect("read");
    assert_eq!(bytes, vec![0xAB; 64]);
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        0,
        "read() must not issue an extra Inspect RPC"
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        0
    );

    // Syncing all 8 partitions across 2 workers must issue exactly 1 batched Sync+Inspect per worker.
    opened.runtime.sync().expect("first sync");
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(1)].lock().unwrap().sync_batch_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)].lock().unwrap().sync_batch_count(),
        1
    );

    // A back-to-back sync with no intervening work must issue 0 extra Sync or Inspect RPCs.
    opened.runtime.sync().expect("second no-op sync");
    assert_eq!(
        nodes[&wire::WorkerId(1)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(1)].lock().unwrap().sync_batch_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)]
            .lock()
            .unwrap()
            .inspect_rpc_count(),
        1
    );
    assert_eq!(
        nodes[&wire::WorkerId(2)].lock().unwrap().sync_batch_count(),
        1
    );

    opened.runtime.release(buf).expect("release");
    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn cluster_telemetry_reports_zero_allocated_post_teardown_gpu_busy_ns_h2d_d2h_and_clears_peer_sources()
 {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut child1, mut child2) = spawn_two_by_four_fake_cuda();
    let (mut opened, _receipt, nodes) =
        open_gpu_cluster(config).expect("open 2x4 FakeCuda cluster");

    let buf = opened.runtime.alloc_zeroed(4096).expect("alloc_zeroed");
    opened
        .runtime
        .write(buf.clone(), 0, &[0x55; 512])
        .expect("write");
    let _ = opened.runtime.read(buf.clone(), 0, 128).expect("read");
    opened.runtime.sync().expect("sync before teardown");

    // Verify H2D/D2H bytes were tracked on partition_stats, `gpu_busy_ns` propagates into
    // `ClusterPartitionStats`, and `retire_completions_now` clears `peer_sources` (L1).
    {
        let mut w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        assert_eq!(w1.partition_stats[&0].host_to_device_bytes, 512);
        assert_eq!(w1.partition_stats[&0].device_to_host_bytes, 128);
        assert!(
            w1.last_inspect.resource_bytes >= 4 * 4096,
            "pre-teardown Inspect should have recorded live worker resource bytes"
        );
        w1.partition_stats.get_mut(&0).unwrap().gpu_busy_ns = 987_654;

        let (&(_, hid), _) = w1
            .allocations
            .iter()
            .find(|&(&(p, _), _)| p == 0)
            .expect("part 0 alloc");
        let dh = DeviceHandle {
            class: DeviceClass::Backend(DeviceBackend::Cuda),
            kind: DeviceHandleKind::Buffer { len_bytes: 4096 },
            id: hid,
            device: physical_id_for_remote_partition(
                wire::WorkerId(1),
                0,
                WorkerDeviceKind::FakeCuda,
            ),
            partition: VirtualDevicePartitionId::new(0),
        };
        let _src = w1
            .register_peer_source(0, &dh, 0, 64)
            .expect("register peer source");
        assert!(!w1.peer_sources.is_empty());
        w1.unretired_completions = w1.unretired_completions.max(1);
        w1.retire_completions_now().expect("retire completions");
        assert!(
            w1.peer_sources.is_empty(),
            "retire_completions_now must clear peer_sources to prevent unbounded growth"
        );
    }

    // Release all buffers WITHOUT another Inspect RPC (matching `finish()` teardown order):
    // `cluster.workers[].allocated_bytes` MUST drop to 0 while `peak_allocated_bytes` stays > 0.
    opened.runtime.release(buf).expect("release buf");
    let stats = opened.runtime.stats();
    let cluster = stats.cluster.expect("cluster stats");
    assert_eq!(cluster.workers.len(), 2);
    for worker in &cluster.workers {
        assert_eq!(
            worker.allocated_bytes, 0,
            "worker {} live allocated_bytes must be 0 post-teardown (not stale last_inspect.resource_bytes)",
            worker.worker_id
        );
        assert!(
            worker.peak_allocated_bytes >= 4 * 4096,
            "worker {} peak_allocated_bytes must retain high-water mark",
            worker.worker_id
        );
        for part in &worker.partitions {
            assert_eq!(part.allocated_bytes, 0);
        }
    }
    let part0 = cluster.workers[0]
        .partitions
        .iter()
        .find(|p| p.id == 0)
        .expect("partition 0 stats");
    assert_eq!(part0.gpu_busy_ns, 987_654);

    // Also verify `reconcile_failed_alloc` rolls back `peak_allocated_bytes` on rejected AllocZeroed.
    {
        let mut w1 = nodes[&wire::WorkerId(1)].lock().unwrap();
        let peak_before = w1.partition_stats[&0].peak_allocated_bytes;
        let dev_id =
            physical_id_for_remote_partition(wire::WorkerId(1), 0, WorkerDeviceKind::FakeCuda);
        w1.partition_budgets.insert(0, 8 << 20);
        let _oversized = w1
            .alloc_for_partition(
                0,
                2 << 20,
                true,
                DeviceClass::Backend(DeviceBackend::Cuda),
                dev_id,
            )
            .expect("queue oversized alloc");
        w1.flush_pipelined().expect("flush");
        let err = w1
            .drain_pending_alloc_acks()
            .expect_err("must reject oversized alloc");
        assert_eq!(err.code, radix_device_core::error::E_DEVICE_OUT_OF_MEMORY);
        assert_eq!(
            w1.partition_stats[&0].peak_allocated_bytes, peak_before,
            "rejected AllocZeroed must not permanently inflate peak_allocated_bytes"
        );
    }

    drop(nodes);
    drop(opened);
    child1.wait_success();
    child2.wait_success();
}

#[test]
fn remote_partition_link_to_reports_host_staged_from_worker_admission() {
    use wire::{
        ARTIFACT_ABI, Admission, Channel, ChannelRole, Envelope, FEATURE_AXIS_COLLECTIVE,
        FEATURE_GPU_ASYNC, FEATURE_PEER_FANOUT, Identity, Limits, Message, PROTOCOL_VERSION,
        PartitionDescriptor, TlsServerConfig,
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
    let job = wire::JobId([11; 16]);
    let session = wire::SessionId([12; 16]);
    let w1_inc = wire::Incarnation([13; 16]);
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
        partitions: vec![
            PartitionConfig {
                id: 0,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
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
        let descriptor = |id: u32| PartitionDescriptor {
            id,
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
        };
        let admission = Admission {
            protocol: PROTOCOL_VERSION,
            artifact_abi: ARTIFACT_ABI,
            build,
            identity: worker_identity,
            device: wire::DeviceClass::Cuda,
            partitions: 2,
            memory_bytes: 2 << 20,
            threads: 0,
            features: FEATURE_GPU_ASYNC | FEATURE_PEER_FANOUT | FEATURE_AXIS_COLLECTIVE,
            limits: Limits::default(),
            partition_descriptors: vec![descriptor(0), descriptor(1)],
            non_peer_pairs: vec![(0, 1)],
        };
        let mut coord_caps = admission.clone();
        coord_caps.identity = coord_identity;
        coord_caps.non_peer_pairs.clear();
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
        .expect("send admitted with non_peer_pairs");

        while let Ok(env) = ch.receive() {
            if matches!(env.message, Message::Close) {
                let _ = ch.send(&Envelope {
                    job,
                    session,
                    request: env.request,
                    message: Message::Closed,
                });
                break;
            }
        }
    });

    let (opened, _receipt, nodes) = open_gpu_cluster(cluster).expect("open 1x2 cluster");
    let node_arc = nodes[&wire::WorkerId(1)].clone();
    let descriptors = {
        let node = node_arc.lock().unwrap();
        assert_eq!(
            node.non_peer_pairs,
            BTreeSet::from([(0, 1)]),
            "NodeClient::connect must populate non_peer_pairs from worker Admission"
        );
        node.partition_descriptors().to_vec()
    };

    let mut part0 = RemotePartition::new(
        node_arc.clone(),
        wire::WorkerId(1),
        0,
        WorkerDeviceKind::FakeCuda,
        physical_id_for_remote_partition(wire::WorkerId(1), 0, WorkerDeviceKind::FakeCuda),
        descriptors[0].clone(),
        0,
    );
    let mut part1 = RemotePartition::new(
        node_arc,
        wire::WorkerId(1),
        1,
        WorkerDeviceKind::FakeCuda,
        physical_id_for_remote_partition(wire::WorkerId(1), 1, WorkerDeviceKind::FakeCuda),
        descriptors[1].clone(),
        1,
    );

    let ep0 = part0.peer_endpoint().expect("ep0");
    let ep1 = part1.peer_endpoint().expect("ep1");
    let remote_ep = PeerEndpoint {
        device: 2,
        context: 2,
    };

    assert_eq!(part0.link_to(ep0).unwrap(), PeerLinkClass::SameDevice);
    assert_eq!(
        part1.link_to(ep0).unwrap(),
        PeerLinkClass::HostStaged,
        "admitted non-peer pair (0 -> 1) must report HostStaged"
    );
    assert_eq!(
        part0.link_to(ep1).unwrap(),
        PeerLinkClass::Peer,
        "unrestricted intra-node pair (1 -> 0) must still report Peer"
    );
    assert_eq!(
        part0.link_to(remote_ep).unwrap(),
        PeerLinkClass::ClusterPeer
    );

    drop(part0);
    drop(part1);
    drop(opened);
    drop(nodes);
    server.join().expect("mock admission server");
}

#[test]
fn sync_wait_timing_accounts_for_pipelined_flush_and_alloc_ack_drain_on_early_return() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let (config, _dir, mut guards) = spawn_custom_fake_cuda_cluster(&[("worker", 1, 1 << 20)]);
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 1x1 FakeCuda");

    // Queue a pipelined `AllocZeroed` without launching or dirtying any partition.
    let buf = opened
        .runtime
        .alloc_zeroed(4096)
        .expect("pipelined alloc_zeroed");
    {
        let mut node = nodes[&wire::WorkerId(1)].lock().unwrap();
        assert_eq!(node.pending_alloc_ack_count(), 1);
        assert!(node.dirty_partitions.is_empty());
        let wait_ns_before = node.partition_stats[&0].blocking_wait_ns;
        let wait_count_before = node.partition_stats[&0].blocking_wait_count;

        // `refresh_stats = false` with no dirty partitions takes the early-return path after
        // flushing the pipelined batch and blocking on `drain_pending_alloc_acks()`.
        node.sync_for_partition(0, false)
            .expect("sync draining pipelined alloc ack");
        assert_eq!(node.pending_alloc_ack_count(), 0);
        assert_eq!(
            node.partition_stats[&0].blocking_wait_count,
            wait_count_before + 1,
            "sync_for_partition must record wait when flushing/draining pipelined alloc acks"
        );
        assert!(
            node.partition_stats[&0].blocking_wait_ns > wait_ns_before,
            "blocking_wait_ns must capture flush_pipelined + drain_pending_alloc_acks wall time"
        );

        // A second clean sync with no pending work and no inspect must not add a spurious wait.
        let wait_ns_after_drain = node.partition_stats[&0].blocking_wait_ns;
        let wait_count_after_drain = node.partition_stats[&0].blocking_wait_count;
        node.sync_for_partition(0, false)
            .expect("second no-op sync");
        assert_eq!(
            node.partition_stats[&0].blocking_wait_count,
            wait_count_after_drain
        );
        assert_eq!(
            node.partition_stats[&0].blocking_wait_ns,
            wait_ns_after_drain
        );
    }

    opened.runtime.release(buf).expect("release");
    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn plan_binomial_tree_rounds_reaches_every_destination_once_in_log_rounds() {
    for dest_count in [0usize, 1, 2, 7, 8, 9, 15, 16, 255, 511, 2047] {
        let rounds = plan_binomial_tree_rounds(dest_count);
        let expected_rounds = if dest_count == 0 {
            0
        } else {
            usize::BITS as usize - dest_count.leading_zeros() as usize
        };
        assert_eq!(
            rounds.len(),
            expected_rounds,
            "dest_count={dest_count} must take ceil(log2(M+1))={expected_rounds} rounds"
        );
        let mut reached = BTreeSet::from([0usize]);
        let mut root_sends = 0usize;
        for round in &rounds {
            let mut round_senders = BTreeSet::new();
            let mut round_receivers = BTreeSet::new();
            for &(sender, receiver) in round {
                assert!(
                    reached.contains(&sender),
                    "sender {sender} must hold payload before forwarding"
                );
                assert!(
                    !reached.contains(&receiver),
                    "receiver {receiver} must not be reached twice"
                );
                assert!(
                    round_senders.insert(sender),
                    "sender {sender} must send at most once per round"
                );
                assert!(
                    round_receivers.insert(receiver),
                    "receiver {receiver} must receive at most once per round"
                );
                if sender == 0 {
                    root_sends += 1;
                }
            }
            reached.extend(round_receivers);
        }
        assert_eq!(reached.len(), dest_count + 1);
        assert!(root_sends <= expected_rounds);
    }
}

#[test]
fn tcp_cluster_fabric_binomial_tree_broadcast_delivers_payload_across_ten_workers() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    // 10 workers * 2 partitions = 20 partitions (9 destinations > TREE_BROADCAST_MIN_PEERS = 8)
    // exercises the O(log W) binomial tree broadcast end-to-end across real FakeCuda workers,
    // plus parallel prepare_module, sync_all, read_batch, and release_batch.
    const WORKERS: usize = 10;
    const PARTS_PER_WORKER: u32 = 2;
    let dir = tempfile::tempdir().unwrap();
    let pki = wire::bootstrap::EphemeralPki::generate().expect("ephemeral pki");
    let job = pki.job();
    let session = pki.session();

    let write_identity = |prefix: &str, creds: &wire::Credentials| -> IdentityFiles {
        let cert_path = dir.path().join(format!("{prefix}.cert.der"));
        let key_path = dir.path().join(format!("{prefix}.key.der"));
        let ca_path = dir.path().join(format!("{prefix}.ca.der"));
        std::fs::write(&cert_path, &creds.certificate_chain[0]).unwrap();
        std::fs::write(&key_path, &creds.private_key_der).unwrap();
        std::fs::write(&ca_path, &creds.trust_roots[0]).unwrap();
        IdentityFiles {
            certificate: cert_path,
            key: key_path,
            ca: ca_path,
            inline: None,
        }
    };

    let coord_fp = pki.coordinator_digest();
    let coord_id = write_identity("coord", pki.coordinator_credentials());

    let mut members = vec![MemberConfig {
        worker: wire::WorkerId(0),
        incarnation: pki.coordinator_incarnation(),
        endpoint: String::new(),
        certificate_sha256: coord_fp,
        server_name: None,
    }];
    let mut addrs = Vec::with_capacity(WORKERS);
    let mut ids = Vec::with_capacity(WORKERS);
    let mut incs = Vec::with_capacity(WORKERS);
    let san = vec!["127.0.0.1".to_owned()];
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let (creds, fp, inc) = pki
            .issue_worker(wire::WorkerId(worker_num), &san)
            .expect("worker creds");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        members.push(MemberConfig {
            worker: wire::WorkerId(worker_num),
            incarnation: inc,
            endpoint: addr.clone(),
            certificate_sha256: fp,
            server_name: None,
        });
        addrs.push(addr);
        ids.push(write_identity(&format!("w{worker_num}"), &creds));
        incs.push(inc);
    }

    let exe = std::env::current_exe().unwrap();
    let mut worker_cfgs = Vec::with_capacity(WORKERS);
    let mut guards = Vec::with_capacity(WORKERS);
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let base_part = (idx as u32) * PARTS_PER_WORKER;
        let partitions = (0..PARTS_PER_WORKER)
            .map(|local| PartitionConfig {
                id: base_part + local,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(local),
            })
            .collect();
        let cfg = ClusterWorkerConfig {
            job,
            session,
            worker: wire::WorkerId(worker_num),
            incarnation: incs[idx],
            device: WorkerDeviceKind::FakeCuda,
            endpoint: addrs[idx].clone(),
            allow_non_loopback: false,
            timeout_ms: 15_000,
            partitions,
            identity: ids[idx].clone(),
            members: members.clone(),
        };
        let cfg_path = dir.path().join(format!("w{worker_num}.json"));
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = std::process::Command::new(&exe)
            .args([
                "--exact",
                "cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", &cfg_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn tree fake-cuda worker");
        guards.push(TestChildGuard(Some(child)));
        worker_cfgs.push(cfg);
    }

    let config = ClusterConfig {
        coordinator: coord_id,
        workers: worker_cfgs,
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 10x2 FakeCuda");
    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_tree(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_tree".to_owned()]))
        .expect("parallel compile across 10 workers");

    let payload_len = 64 * 1024u64;
    let buf = opened
        .runtime
        .alloc_zeroed(payload_len)
        .expect("alloc replica");
    let payload: Vec<u8> = (0..(payload_len as usize))
        .map(|i| ((i * 29 + 11) % 251) as u8)
        .collect();
    opened
        .runtime
        .write_async(buf.clone(), 0, &payload)
        .expect("write_async");

    let span = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: payload_len,
        }],
        local: Vec::new(),
        reason: radix_device_core::runtime::SpanFallback::Recipe,
    };
    let args = [Arg::Buffer {
        id: buf.id,
        offset_bytes: 0,
        span_bytes: payload_len,
    }];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_tree",
            &args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &span,
        )
        .expect("10-worker binomial tree broadcast");

    // In a 10-worker binomial tree (9 destinations), ceil(log2(10)) = 4 rounds:
    // root worker 1 sends ONLY 4 peer broadcasts (not 9), while intermediate workers
    // forward the remaining 5 so total cross-node broadcasts equal 9.
    let w1_broadcasts = nodes[&wire::WorkerId(1)]
        .lock()
        .unwrap()
        .cross_node_broadcast_count();
    assert_eq!(
        w1_broadcasts, 4,
        "root worker must send only log2(W)=4 tree hops instead of W-1=9"
    );
    let total_broadcasts: u64 = nodes
        .values()
        .map(|n| n.lock().unwrap().cross_node_broadcast_count())
        .sum();
    let total_sent_bytes: u64 = nodes
        .values()
        .map(|n| n.lock().unwrap().cross_node_sent_bytes())
        .sum();
    assert_eq!(total_broadcasts, (WORKERS - 1) as u64);
    assert_eq!(total_sent_bytes, ((WORKERS - 1) as u64) * payload_len);

    // Every destination partition across all 9 remote workers must hold the exact payload.
    for idx in 1..WORKERS {
        let worker_id = wire::WorkerId((idx + 1) as u64);
        let base_part = (idx as u32) * PARTS_PER_WORKER;
        let mut node = nodes[&worker_id].lock().unwrap();
        for local in 0..PARTS_PER_WORKER {
            let part = base_part + local;
            let (&(_, hid), _) = node
                .allocations
                .iter()
                .find(|&(&(p, _), _)| p == part)
                .expect("partition allocation");
            let got = node
                .read_for_partition(part, hid, 0, payload_len)
                .expect("read broadcast payload");
            assert_eq!(
                got, payload,
                "tree broadcast payload mismatch on worker {} part {part}",
                worker_id.0
            );
        }
    }

    opened.runtime.sync().expect("parallel sync_all");
    opened.runtime.release(buf).expect("parallel release_batch");
    for node_arc in nodes.values() {
        assert_eq!(
            node_arc
                .lock()
                .unwrap()
                .cluster_worker_stats()
                .allocated_bytes,
            0
        );
    }

    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn plan_bruck_allgather_rounds_covers_all_blocks_in_log_rounds_for_power_and_non_power_of_two() {
    assert!(plan_bruck_allgather_rounds(0).is_empty());
    assert!(plan_bruck_allgather_rounds(1).is_empty());

    for workers in [2usize, 3, 5, 6, 8, 10, 16, 255, 512, 2048] {
        let rounds = plan_bruck_allgather_rounds(workers);
        let expected_rounds = (usize::BITS - (workers - 1).leading_zeros()) as usize;
        assert_eq!(
            rounds.len(),
            expected_rounds,
            "unexpected Bruck round count for W={workers}"
        );

        let mut sent_blocks = vec![0usize; workers];
        if workers <= 64 {
            let mut owned: Vec<BTreeSet<usize>> =
                (0..workers).map(|w| BTreeSet::from([w])).collect();
            for (r_idx, round) in rounds.iter().enumerate() {
                assert_eq!(round.len(), workers);
                let mut next_owned = owned.clone();
                for hop in round {
                    assert_ne!(hop.sender, hop.receiver);
                    assert_eq!(hop.block_start, hop.sender);
                    assert!(hop.block_count > 0 && hop.block_count < workers);
                    sent_blocks[hop.sender] += hop.block_count;
                    for offset in 0..hop.block_count {
                        let block = (hop.block_start + offset) % workers;
                        assert!(
                            owned[hop.sender].contains(&block),
                            "W={workers} round {r_idx}: sender {} lacks block {block}",
                            hop.sender
                        );
                        assert!(
                            next_owned[hop.receiver].insert(block),
                            "W={workers} round {r_idx}: receiver {} got duplicate block {block}",
                            hop.receiver
                        );
                    }
                }
                owned = next_owned;
            }
            for (w, set) in owned.iter().enumerate() {
                assert_eq!(
                    set.len(),
                    workers,
                    "W={workers}: worker {w} missing blocks after Bruck AllGather"
                );
            }
        } else {
            for round in &rounds {
                assert_eq!(round.len(), workers);
                for hop in round {
                    assert_ne!(hop.sender, hop.receiver);
                    sent_blocks[hop.sender] += hop.block_count;
                }
            }
        }
        for (w, &count) in sent_blocks.iter().enumerate() {
            assert_eq!(
                count,
                workers - 1,
                "W={workers}: worker {w} sent {count} blocks, expected optimal W-1={}",
                workers - 1
            );
        }
    }
}

#[test]
fn plan_mesh_ring_allgather_rounds_covers_all_blocks_with_bounded_peers_and_zero_wrap() {
    assert_eq!(factor_worker_mesh(6), None);
    assert_eq!(factor_worker_mesh(32), None);
    assert_eq!(factor_worker_mesh(64), Some(vec![8, 8]));
    assert_eq!(factor_worker_mesh(128), Some(vec![16, 8]));
    assert_eq!(factor_worker_mesh(256), Some(vec![16, 16]));
    assert_eq!(factor_worker_mesh(512), Some(vec![8, 8, 8]));
    assert_eq!(factor_worker_mesh(1024), Some(vec![16, 8, 8]));
    assert_eq!(factor_worker_mesh(2048), Some(vec![16, 16, 8]));

    for axes in [
        vec![2, 3],
        vec![4, 4],
        vec![8, 8],
        vec![8, 8, 8],
        vec![16, 8, 8],
        vec![16, 16, 8],
    ] {
        let workers: usize = axes.iter().product();
        let expected_rounds: usize = axes.iter().map(|&d| d - 1).sum();
        let rounds = plan_mesh_ring_allgather_rounds(&axes);
        assert_eq!(rounds.len(), expected_rounds, "axes={axes:?}");

        let mut sent_blocks = vec![0usize; workers];
        let mut distinct_peers: Vec<BTreeSet<usize>> =
            (0..workers).map(|_| BTreeSet::new()).collect();
        if workers <= 64 {
            let mut owned: Vec<BTreeSet<usize>> =
                (0..workers).map(|w| BTreeSet::from([w])).collect();
            for (r_idx, round) in rounds.iter().enumerate() {
                assert_eq!(round.len(), workers);
                let mut next_owned = owned.clone();
                for hop in round {
                    assert_ne!(hop.sender, hop.receiver);
                    assert!(
                        hop.block_start + hop.block_count <= workers,
                        "axes={axes:?} round {r_idx}: mesh ring hop must never wrap"
                    );
                    distinct_peers[hop.sender].insert(hop.receiver);
                    sent_blocks[hop.sender] += hop.block_count;
                    for block in hop.block_start..(hop.block_start + hop.block_count) {
                        assert!(
                            owned[hop.sender].contains(&block),
                            "axes={axes:?} round {r_idx}: sender {} lacks block {block}",
                            hop.sender
                        );
                        assert!(
                            next_owned[hop.receiver].insert(block),
                            "axes={axes:?} round {r_idx}: receiver {} got duplicate block {block}",
                            hop.receiver
                        );
                    }
                }
                owned = next_owned;
            }
            for (w, set) in owned.iter().enumerate() {
                assert_eq!(set.len(), workers, "axes={axes:?}: worker {w} incomplete");
            }
        } else {
            for round in &rounds {
                assert_eq!(round.len(), workers);
                for hop in round {
                    assert_ne!(hop.sender, hop.receiver);
                    assert!(hop.block_start + hop.block_count <= workers);
                    distinct_peers[hop.sender].insert(hop.receiver);
                    sent_blocks[hop.sender] += hop.block_count;
                }
            }
        }
        for w in 0..workers {
            assert_eq!(sent_blocks[w], workers - 1, "axes={axes:?} worker {w}");
            assert!(
                distinct_peers[w].len() <= axes.len(),
                "axes={axes:?} worker {w} opened {} peers > rank {}",
                distinct_peers[w].len(),
                axes.len()
            );
        }
    }
}

#[test]
fn tcp_cluster_fabric_autonomous_bruck_allgather_delivers_exact_slices_across_six_workers() {
    use radix_device_core::runtime::{InlineWord, LaunchSpan, SpanSyncKind, UnitExtent, UnitWrite};

    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }

    const WORKERS: usize = 6;
    const PARTS_PER_WORKER: u32 = 2;
    const TOTAL_PARTS: usize = WORKERS * (PARTS_PER_WORKER as usize);
    const LANES_PER_PART: u64 = 1024;
    const SLICE_BYTES: u64 = LANES_PER_PART * 4;
    const TOTAL_BYTES: u64 = (TOTAL_PARTS as u64) * SLICE_BYTES;

    let dir = tempfile::tempdir().expect("tempdir");
    let pki = wire::bootstrap::EphemeralPki::generate().expect("ephemeral pki");
    let job = pki.job();
    let session = pki.session();

    let write_identity = |prefix: &str, creds: &wire::Credentials| -> IdentityFiles {
        let cert = dir.path().join(format!("{prefix}.cert.der"));
        let key = dir.path().join(format!("{prefix}.key.der"));
        let ca = dir.path().join(format!("{prefix}.ca.der"));
        std::fs::write(&cert, &creds.certificate_chain[0]).unwrap();
        std::fs::write(&key, &creds.private_key_der).unwrap();
        std::fs::write(&ca, &creds.trust_roots[0]).unwrap();
        IdentityFiles {
            certificate: cert,
            key,
            ca,
            inline: None,
        }
    };

    let coord_fp = pki.coordinator_digest();
    let coord_id = write_identity("coord", pki.coordinator_credentials());

    let mut members = vec![MemberConfig {
        worker: wire::WorkerId(0),
        incarnation: pki.coordinator_incarnation(),
        endpoint: String::new(),
        certificate_sha256: coord_fp,
        server_name: None,
    }];
    let mut addrs = Vec::with_capacity(WORKERS);
    let mut ids = Vec::with_capacity(WORKERS);
    let mut incs = Vec::with_capacity(WORKERS);
    let san = vec!["127.0.0.1".to_owned()];
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let (creds, fp, inc) = pki
            .issue_worker(wire::WorkerId(worker_num), &san)
            .expect("worker creds");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        members.push(MemberConfig {
            worker: wire::WorkerId(worker_num),
            incarnation: inc,
            endpoint: addr.clone(),
            certificate_sha256: fp,
            server_name: None,
        });
        addrs.push(addr);
        ids.push(write_identity(&format!("w{worker_num}"), &creds));
        incs.push(inc);
    }

    let exe = std::env::current_exe().unwrap();
    let mut worker_cfgs = Vec::with_capacity(WORKERS);
    let mut guards = Vec::with_capacity(WORKERS);
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let base_part = (idx as u32) * PARTS_PER_WORKER;
        let partitions = (0..PARTS_PER_WORKER)
            .map(|local| PartitionConfig {
                id: base_part + local,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(local),
            })
            .collect();
        let cfg = ClusterWorkerConfig {
            job,
            session,
            worker: wire::WorkerId(worker_num),
            incarnation: incs[idx],
            device: WorkerDeviceKind::FakeCuda,
            endpoint: addrs[idx].clone(),
            allow_non_loopback: false,
            timeout_ms: 15_000,
            partitions,
            identity: ids[idx].clone(),
            members: members.clone(),
        };
        let cfg_path = dir.path().join(format!("w{worker_num}.json"));
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = std::process::Command::new(&exe)
            .args([
                "--exact",
                "cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", &cfg_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn bruck fake-cuda worker");
        guards.push(TestChildGuard(Some(child)));
        worker_cfgs.push(cfg);
    }

    let config = ClusterConfig {
        coordinator: coord_id,
        workers: worker_cfgs,
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 6x2 FakeCuda");
    let ptx =
        b".version 8.0\n.target sm_80\n.visible .entry k_allgather(.param .u64 p0, .param .u64 p1) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            ptx.to_vec(),
            vec!["k_allgather".to_owned()],
        ))
        .expect("compile across 6 workers");

    let buf = opened
        .runtime
        .alloc_zeroed(TOTAL_BYTES)
        .expect("alloc replicated output");

    // Seed each partition's own slice directly on its worker so the subsequent Split launch's
    // OwnWriteGather must assemble all 12 distinct 4 KiB slices via Stage 1 local NVLink +
    // Stage 2 autonomous 3-round Bruck AllGather across the 6 workers (non-power-of-two).
    let mut expected = vec![0u8; TOTAL_BYTES as usize];
    for part in 0..TOTAL_PARTS {
        let worker_id = wire::WorkerId((part / (PARTS_PER_WORKER as usize) + 1) as u64);
        let offset = (part as u64) * SLICE_BYTES;
        let slice_data: Vec<u8> = (0..(SLICE_BYTES as usize))
            .map(|i| (((part + 1) * 37 + i * 13) % 251) as u8)
            .collect();
        expected[(offset as usize)..((offset + SLICE_BYTES) as usize)].copy_from_slice(&slice_data);
        let mut node = nodes[&worker_id].lock().unwrap();
        let (&(_, hid), _) = node
            .allocations
            .iter()
            .find(|&(&(p, _), _)| p == part as u32)
            .expect("partition allocation");
        node.write_for_partition(part as u32, hid, offset, &slice_data, true)
            .expect("seed partition slice");
    }

    let lane_range = [0u8; 8];
    let total_lanes = (TOTAL_PARTS as u64) * LANES_PER_PART;
    let span = LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: total_lanes,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    };
    let args = [
        Arg::Buffer {
            id: buf.id,
            offset_bytes: 0,
            span_bytes: TOTAL_BYTES,
        },
        Arg::Bytes(&lane_range),
    ];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_allgather",
            &args,
            LaunchGeometry::new([(total_lanes / 64) as u32, 1, 1], [64, 1, 1]),
            &span,
        )
        .expect("6-worker autonomous Bruck AllGather");

    // Verify exact Bruck optimal cross-node byte volume `(W - 1) * TOTAL_BYTES` and
    // O(W log W) broadcast count (20 sends across 3 rounds for W=6, including wrap-around).
    let expected_cluster_bytes = ((WORKERS - 1) as u64) * TOTAL_BYTES;
    let total_broadcasts: u64 = nodes
        .values()
        .map(|n| n.lock().unwrap().cross_node_broadcast_count())
        .sum();
    let total_sent_bytes: u64 = nodes
        .values()
        .map(|n| n.lock().unwrap().cross_node_sent_bytes())
        .sum();
    assert_eq!(total_broadcasts, 20);
    assert_eq!(total_sent_bytes, expected_cluster_bytes);

    // Every partition on every worker must hold the exact gathered 48 KiB buffer.
    for part in 0..TOTAL_PARTS {
        let worker_id = wire::WorkerId((part / (PARTS_PER_WORKER as usize) + 1) as u64);
        let mut node = nodes[&worker_id].lock().unwrap();
        let (&(_, hid), _) = node
            .allocations
            .iter()
            .find(|&(&(p, _), _)| p == part as u32)
            .expect("partition allocation");
        let got = node
            .read_for_partition(part as u32, hid, 0, TOTAL_BYTES)
            .expect("read gathered buffer");
        assert_eq!(
            got, expected,
            "Bruck AllGather mismatch on worker {} part {part}",
            worker_id.0
        );
    }

    let stats = opened.runtime.stats();
    let span_stats = stats.span.as_ref().expect("span stats");
    let gather_sync = span_stats
        .syncs
        .iter()
        .find(|sync| sync.kind == SpanSyncKind::OwnWriteGather)
        .expect("OwnWriteGather sync row");
    assert_eq!(gather_sync.cluster_peer_bytes, expected_cluster_bytes);
    assert!(gather_sync.peer_bytes > 0);

    opened.runtime.sync().expect("sync_all");
    opened.runtime.release(buf).expect("release_batch");
    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}

#[test]
fn tcp_cluster_fabric_autonomous_mesh_ring_allgather_delivers_exact_slices_across_thirty_six_workers()
 {
    use radix_device_core::runtime::{InlineWord, LaunchSpan, SpanSyncKind, UnitExtent, UnitWrite};

    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }

    const WORKERS: usize = 36;
    const PARTS_PER_WORKER: u32 = 2;
    const TOTAL_PARTS: usize = WORKERS * (PARTS_PER_WORKER as usize);
    const LANES_PER_PART: u64 = 256;
    const SLICE_BYTES: u64 = LANES_PER_PART * 4;
    const WORKER_SLICE_BYTES: u64 = (PARTS_PER_WORKER as u64) * SLICE_BYTES;
    const TOTAL_BYTES: u64 = (TOTAL_PARTS as u64) * SLICE_BYTES;

    let axes = factor_worker_mesh(WORKERS).expect("36 workers must factor into a 2D mesh");
    assert_eq!(axes, vec![6, 6]);
    let expected_rounds_per_worker: u64 = axes.iter().map(|&d| (d - 1) as u64).sum();
    let expected_total_broadcasts = expected_rounds_per_worker * (WORKERS as u64);

    let dir = tempfile::tempdir().expect("tempdir");
    let pki = wire::bootstrap::EphemeralPki::generate().expect("ephemeral pki");
    let job = pki.job();
    let session = pki.session();

    let write_identity = |prefix: &str, creds: &wire::Credentials| -> IdentityFiles {
        let cert = dir.path().join(format!("{prefix}.cert.der"));
        let key = dir.path().join(format!("{prefix}.key.der"));
        let ca = dir.path().join(format!("{prefix}.ca.der"));
        std::fs::write(&cert, &creds.certificate_chain[0]).unwrap();
        std::fs::write(&key, &creds.private_key_der).unwrap();
        std::fs::write(&ca, &creds.trust_roots[0]).unwrap();
        IdentityFiles {
            certificate: cert,
            key,
            ca,
            inline: None,
        }
    };

    let coord_fp = pki.coordinator_digest();
    let coord_id = write_identity("coord", pki.coordinator_credentials());

    let mut members = vec![MemberConfig {
        worker: wire::WorkerId(0),
        incarnation: pki.coordinator_incarnation(),
        endpoint: String::new(),
        certificate_sha256: coord_fp,
        server_name: None,
    }];
    let mut addrs = Vec::with_capacity(WORKERS);
    let mut ids = Vec::with_capacity(WORKERS);
    let mut incs = Vec::with_capacity(WORKERS);
    let san = vec!["127.0.0.1".to_owned()];
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let (creds, fp, inc) = pki
            .issue_worker(wire::WorkerId(worker_num), &san)
            .expect("worker creds");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        members.push(MemberConfig {
            worker: wire::WorkerId(worker_num),
            incarnation: inc,
            endpoint: addr.clone(),
            certificate_sha256: fp,
            server_name: None,
        });
        addrs.push(addr);
        ids.push(write_identity(&format!("w{worker_num}"), &creds));
        incs.push(inc);
    }

    let exe = std::env::current_exe().unwrap();
    let mut worker_cfgs = Vec::with_capacity(WORKERS);
    let mut guards = Vec::with_capacity(WORKERS);
    for idx in 0..WORKERS {
        let worker_num = (idx + 1) as u64;
        let base_part = (idx as u32) * PARTS_PER_WORKER;
        let partitions = (0..PARTS_PER_WORKER)
            .map(|local| PartitionConfig {
                id: base_part + local,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(local),
            })
            .collect();
        let cfg = ClusterWorkerConfig {
            job,
            session,
            worker: wire::WorkerId(worker_num),
            incarnation: incs[idx],
            device: WorkerDeviceKind::FakeCuda,
            endpoint: addrs[idx].clone(),
            allow_non_loopback: false,
            timeout_ms: 30_000,
            partitions,
            identity: ids[idx].clone(),
            members: members.clone(),
        };
        let cfg_path = dir.path().join(format!("w{worker_num}.json"));
        std::fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = std::process::Command::new(&exe)
            .args([
                "--exact",
                "cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", &cfg_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn mesh-ring fake-cuda worker");
        guards.push(TestChildGuard(Some(child)));
        worker_cfgs.push(cfg);
    }

    let config = ClusterConfig {
        coordinator: coord_id,
        workers: worker_cfgs,
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    let (mut opened, _receipt, nodes) = open_gpu_cluster(config).expect("open 36x2 FakeCuda");
    let ptx =
        b".version 8.0\n.target sm_80\n.visible .entry k_allgather(.param .u64 p0, .param .u64 p1) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            ptx.to_vec(),
            vec!["k_allgather".to_owned()],
        ))
        .expect("compile across 36 workers");

    let buf = opened
        .runtime
        .alloc_zeroed(TOTAL_BYTES)
        .expect("alloc replicated output");

    // Seed each partition's own slice directly on its worker so the Split launch's
    // OwnWriteGather must assemble all 72 distinct 1 KiB slices via Stage 1 local fan-out +
    // Stage 2 autonomous 10-round [6, 6] 2D Mesh Ring AllGather (0 wrap-around splits).
    let mut expected = vec![0u8; TOTAL_BYTES as usize];
    for part in 0..TOTAL_PARTS {
        let worker_id = wire::WorkerId((part / (PARTS_PER_WORKER as usize) + 1) as u64);
        let offset = (part as u64) * SLICE_BYTES;
        let slice_data: Vec<u8> = (0..(SLICE_BYTES as usize))
            .map(|i| (((part + 1) * 37 + i * 13) % 251) as u8)
            .collect();
        expected[(offset as usize)..((offset + SLICE_BYTES) as usize)].copy_from_slice(&slice_data);
        let mut node = nodes[&worker_id].lock().unwrap();
        let (&(_, hid), _) = node
            .allocations
            .iter()
            .find(|&(&(p, _), _)| p == part as u32)
            .expect("partition allocation");
        node.write_for_partition(part as u32, hid, offset, &slice_data, true)
            .expect("seed partition slice");
    }

    let lane_range = [0u8; 8];
    let total_lanes = (TOTAL_PARTS as u64) * LANES_PER_PART;
    let span = LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: total_lanes,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    };
    let args = [
        Arg::Buffer {
            id: buf.id,
            offset_bytes: 0,
            span_bytes: TOTAL_BYTES,
        },
        Arg::Bytes(&lane_range),
    ];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_allgather",
            &args,
            LaunchGeometry::new([(total_lanes / 64) as u32, 1, 1], [64, 1, 1]),
            &span,
        )
        .expect("36-worker autonomous 2D Mesh Ring AllGather");

    let expected_cluster_bytes = ((WORKERS - 1) as u64) * TOTAL_BYTES;
    let expected_per_worker_bytes = ((WORKERS - 1) as u64) * WORKER_SLICE_BYTES;
    let mut total_broadcasts = 0u64;
    let mut total_sent_bytes = 0u64;
    for (&worker_id, node_arc) in &nodes {
        let node = node_arc.lock().unwrap();
        let broadcasts = node.cross_node_broadcast_count();
        let sent_bytes = node.cross_node_sent_bytes();
        assert_eq!(
            broadcasts, expected_rounds_per_worker,
            "worker {} issued {broadcasts} broadcasts, expected {expected_rounds_per_worker}",
            worker_id.0
        );
        assert_eq!(
            sent_bytes, expected_per_worker_bytes,
            "worker {} sent {sent_bytes} bytes, expected {expected_per_worker_bytes}",
            worker_id.0
        );
        total_broadcasts += broadcasts;
        total_sent_bytes += sent_bytes;
    }
    assert_eq!(total_broadcasts, expected_total_broadcasts);
    assert_eq!(total_sent_bytes, expected_cluster_bytes);

    // Every partition on every worker must hold the exact gathered 72 KiB buffer.
    for part in 0..TOTAL_PARTS {
        let worker_id = wire::WorkerId((part / (PARTS_PER_WORKER as usize) + 1) as u64);
        let mut node = nodes[&worker_id].lock().unwrap();
        let (&(_, hid), _) = node
            .allocations
            .iter()
            .find(|&(&(p, _), _)| p == part as u32)
            .expect("partition allocation");
        let got = node
            .read_for_partition(part as u32, hid, 0, TOTAL_BYTES)
            .expect("read gathered buffer");
        assert_eq!(
            got, expected,
            "Mesh Ring AllGather mismatch on worker {} part {part}",
            worker_id.0
        );
    }

    let stats = opened.runtime.stats();
    let span_stats = stats.span.as_ref().expect("span stats");
    let gather_sync = span_stats
        .syncs
        .iter()
        .find(|sync| sync.kind == SpanSyncKind::OwnWriteGather)
        .expect("OwnWriteGather sync row");
    assert_eq!(gather_sync.cluster_peer_bytes, expected_cluster_bytes);
    assert_eq!(gather_sync.peer_bytes, (WORKERS as u64) * TOTAL_BYTES);

    opened.runtime.sync().expect("sync_all");
    opened.runtime.release(buf).expect("release_batch");
    drop(nodes);
    drop(opened);
    for guard in &mut guards {
        guard.wait_success();
    }
}
