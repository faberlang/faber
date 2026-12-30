use super::*;
use crate::cluster::bootstrap::{WorkerJoinOptions, run_worker_join};
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::error::E_DEVICE_OUT_OF_MEMORY;
use radix_device_core::runtime::{
    Arg, BindingWriteRange, InlineWord, LaunchGeometry, LaunchSpan, Layout, ModuleSource,
    SlabBinding, SlabReadWindow, SlabSpec, SpanFallback, UnitExtent, UnitWrite,
};
use std::net::TcpListener;

fn pick_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn write_test_token(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("mesh-test.token");
    std::fs::write(&path, b"faber-controller-test-ephemeral-token-0123456789\n")
        .expect("write test token");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod test token");
    }
    path
}

fn spawn_leaf_worker(
    parent_addr: String,
    token_path: PathBuf,
    local_partitions: u32,
    budget_bytes: u64,
) -> std::thread::JoinHandle<Result<(), String>> {
    std::thread::spawn(move || {
        run_worker_join(&WorkerJoinOptions {
            join: parent_addr,
            device: "fake-cuda".to_owned(),
            bind: Some("127.0.0.1:0".to_owned()),
            token_file: Some(token_path),
            local_partitions: Some(local_partitions),
            join_timeout_ms: Some(15_000),
            partition_budget_bytes: Some(budget_bytes),
        })
    })
}

fn spawn_controller_daemon(
    parent_addr: String,
    listen_addr: String,
    mesh_slice: String,
    token_path: PathBuf,
    rank: u32,
) -> std::thread::JoinHandle<Result<(), String>> {
    std::thread::spawn(move || {
        run_controller(&ControllerJoinOptions {
            join: parent_addr,
            listen: listen_addr,
            mesh_slice,
            device: "fake-cuda".to_owned(),
            bind: Some("127.0.0.1:0".to_owned()),
            token_file: Some(token_path),
            rank: Some(rank),
            join_timeout_ms: Some(15_000),
        })
    })
}

fn open_root_mesh(
    mesh_str: &str,
    root_port: u16,
    token_path: &std::path::Path,
) -> (radix_device_core::registry::OpenedDevice, String) {
    let mesh = DeviceMesh::parse(mesh_str).expect("parse mesh");
    let token = load_bootstrap_token(Some(token_path)).expect("load token");
    let topo = accept_child_rendezvous(
        &mesh,
        WorkerDeviceKind::FakeCuda,
        IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        root_port,
        &token,
        Duration::from_secs(15),
    )
    .expect("root accept child controllers");
    let ChildTopology::SubClusters(sub_cfg) = topo else {
        panic!("expected SubClusters topology for rank >= 3 mesh `{mesh_str}`");
    };
    open_subcluster_mesh(sub_cfg).expect("open sub-cluster mesh")
}

#[test]
fn recursive_3d_controller_mesh_executes_slab_halo_first_broadcast_and_clean_eof_shutdown() {
    let dir = tempfile::tempdir().expect("tempdir");
    let token_path = write_test_token(dir.path());
    let root_port = pick_free_port();
    let root_addr = format!("127.0.0.1:{root_port}");

    // 3D [2, 2, 2]: 2 pod controllers, each owning 2 leaf FakeCuda workers x 2 GPUs (8 GPUs total),
    // with a tight 1 MiB per-leaf budget to also prove adaptive replica OOM refusal.
    let per_leaf_budget: u64 = 1024 * 1024;
    let mut threads = Vec::new();
    for pod in 0..2u32 {
        let pod_port = pick_free_port();
        let pod_addr = format!("127.0.0.1:{pod_port}");
        threads.push(spawn_controller_daemon(
            root_addr.clone(),
            pod_addr.clone(),
            "2x2".to_owned(),
            token_path.clone(),
            pod,
        ));
        for _w in 0..2u32 {
            threads.push(spawn_leaf_worker(
                pod_addr.clone(),
                token_path.clone(),
                2,
                per_leaf_budget,
            ));
        }
    }

    let (mut opened, receipt) = open_root_mesh("2x2x2", root_port, &token_path);
    assert_eq!(
        opened.runtime.class(),
        DeviceClass::Backend(DeviceBackend::Cuda)
    );
    assert!(opened.runtime.spans_partitions());
    assert_eq!(opened.partition_count(), 8);
    assert_eq!(opened.min_budget_bytes(), per_leaf_budget);
    assert_eq!(opened.budget_bytes(), per_leaf_budget * 8);
    assert!(
        receipt.contains("[2x2x2]") && receipt.contains("2 sub-cluster controllers (8 partitions"),
        "unexpected receipt: {receipt}"
    );

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_slab(.param .u64 p0, .param .u64 p1, .param .align 8 .b8 p2[48]) { ret; }\n.visible .entry k_first(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            ptx.to_vec(),
            vec!["k_slab".to_owned(), "k_first".to_owned()],
        ))
        .expect("compile PTX across 3D mesh");

    // Verify per-leaf budget check rejects oversized replica synchronously and retryably
    // (required for adaptive fault arena sizing under tight per-GPU memory budgets).
    let oom = opened
        .runtime
        .alloc_zeroed(4 * 1024 * 1024)
        .expect_err("4 MiB replica must exceed 1 MiB per-leaf budget");
    assert_eq!(oom.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(oom.retryable);

    // Allocate two 128 KiB slabs with 4-byte neighbor halos + one 64 KiB replica.
    let slab_bytes: u64 = 128 * 1024;
    let slab_layout = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 1,
        halo_bytes: 4,
    });
    let slab_a = opened
        .runtime
        .alloc_laid_out_zeroed(slab_bytes, &slab_layout)
        .expect("alloc slab_a");
    let slab_b = opened
        .runtime
        .alloc_laid_out_zeroed(slab_bytes, &slab_layout)
        .expect("alloc slab_b");
    let replica = opened
        .runtime
        .alloc_zeroed(64 * 1024)
        .expect("alloc replica");

    // Write distinct pattern to slab_a and verify round-trip readback across controller boundaries.
    let pattern: Vec<u8> = (0..(slab_bytes as usize))
        .map(|i| ((i * 31 + 7) % 251) as u8)
        .collect();
    opened
        .runtime
        .write(slab_a.clone(), 0, &pattern)
        .expect("write slab_a");
    let got_slab = opened
        .runtime
        .read(slab_a.clone(), 0, slab_bytes)
        .expect("read slab_a");
    assert_eq!(got_slab, pattern, "3D slab write/read must be byte-exact");

    // Launch Split over slab_a -> slab_b with LocalHalo (exercises inter-controller halo exchange).
    // Arg 2 holds packed inline constants:
    //   0..16:  [lane_first: u64, lane_end: u64]
    //   16..32: [origin_a_bytes: u64, len_a_bytes: u64]
    //   32..48: [origin_b_bytes: u64, len_b_bytes: u64]
    let mut constants = [0u8; 48];
    let lanes = slab_bytes / 4;
    constants[0..8].copy_from_slice(&0u64.to_le_bytes());
    constants[8..16].copy_from_slice(&lanes.to_le_bytes());
    let split_args = [
        Arg::Buffer {
            id: slab_a.id,
            offset_bytes: 0,
            span_bytes: slab_bytes,
        },
        Arg::Buffer {
            id: slab_b.id,
            offset_bytes: 0,
            span_bytes: slab_bytes,
        },
        Arg::Bytes(&constants),
    ];
    let split_span = LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        lanes,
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
                    argument: 2,
                    offset_bytes: 16,
                },
                element_bytes: 4,
                local_stride: 4,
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
                    argument: 2,
                    offset_bytes: 32,
                },
                element_bytes: 4,
                local_stride: 4,
                read_window: None,
            },
        ],
    };
    opened
        .runtime
        .launch_spanned(
            module,
            "k_slab",
            &split_args,
            LaunchGeometry::new([256, 1, 1], [128, 1, 1]),
            &split_span,
        )
        .expect("3D split slab halo launch");

    // Launch First with broadcast across controllers.
    let rep_payload: Vec<u8> = (0..(64 * 1024usize))
        .map(|i| ((i * 17 + 3) % 239) as u8)
        .collect();
    opened
        .runtime
        .write(replica.clone(), 0, &rep_payload)
        .expect("write replica");
    let first_args = [Arg::Buffer {
        id: replica.id,
        offset_bytes: 0,
        span_bytes: 64 * 1024,
    }];
    let first_span = LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: 64 * 1024,
        }],
        local: Vec::new(),
        reason: SpanFallback::Recipe,
    };
    opened
        .runtime
        .launch_spanned(
            module,
            "k_first",
            &first_args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &first_span,
        )
        .expect("3D first broadcast launch");

    opened.runtime.sync().expect("sync 3D mesh");
    let stats = opened.runtime.stats();
    let span = stats.span.as_ref().expect("span stats present");
    assert_eq!(span.partitions, 8);
    assert_eq!(
        stats.gpu_launch_count, 9,
        "8 split launches + 1 first launch"
    );
    let cluster = stats.cluster.as_ref().expect("cluster stats present");
    assert_eq!(cluster.configured_workers, 4);
    assert_eq!(cluster.global_partitions, 8);

    // Clean teardown: dropping `opened` must cascade clean-EOF shutdown to all controllers & workers.
    drop(opened);
    for handle in threads {
        let res = handle.join().expect("child thread did not panic");
        assert!(res.is_ok(), "child daemon exited with error: {res:?}");
    }
}

#[test]
fn recursive_4d_three_tier_controller_mesh_runs_and_tears_down_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let token_path = write_test_token(dir.path());
    let root_port = pick_free_port();
    let root_addr = format!("127.0.0.1:{root_port}");

    // 4D [2, 2, 2, 2]: 2 tier-0 controllers -> 4 tier-1 controllers -> 8 leaf workers x 2 GPUs
    // = 16 GPUs total with bounded fan-out <= 2 at every single tier.
    let mut threads = Vec::new();
    for zone in 0..2u32 {
        let zone_port = pick_free_port();
        let zone_addr = format!("127.0.0.1:{zone_port}");
        threads.push(spawn_controller_daemon(
            root_addr.clone(),
            zone_addr.clone(),
            "2x2x2".to_owned(),
            token_path.clone(),
            zone,
        ));
        for pod in 0..2u32 {
            let pod_port = pick_free_port();
            let pod_addr = format!("127.0.0.1:{pod_port}");
            threads.push(spawn_controller_daemon(
                zone_addr.clone(),
                pod_addr.clone(),
                "2x2".to_owned(),
                token_path.clone(),
                pod,
            ));
            for _w in 0..2u32 {
                threads.push(spawn_leaf_worker(
                    pod_addr.clone(),
                    token_path.clone(),
                    2,
                    8 * 1024 * 1024,
                ));
            }
        }
    }

    let (mut opened, receipt) = open_root_mesh("2x2x2x2", root_port, &token_path);
    assert_eq!(opened.partition_count(), 16);
    assert!(
        receipt.contains("[2x2x2x2]")
            && receipt.contains("2 sub-cluster controllers (16 partitions"),
        "unexpected 4D receipt: {receipt}"
    );

    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_4d(.param .u64 p0) { ret; }\n";
    let module = opened
        .runtime
        .compile(&ModuleSource::new(ptx.to_vec(), vec!["k_4d".to_owned()]))
        .expect("compile PTX across 4D 3-tier tree");
    let buf = opened
        .runtime
        .alloc_laid_out_zeroed(
            4096,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 4,
            }),
        )
        .expect("alloc 4D slab");
    let payload: Vec<u8> = (0..4096usize).map(|i| ((i * 13 + 5) % 251) as u8).collect();
    opened
        .runtime
        .write(buf.clone(), 0, &payload)
        .expect("write 4D slab");
    assert_eq!(
        opened
            .runtime
            .read(buf.clone(), 0, 4096)
            .expect("read 4D slab"),
        payload,
        "4D 3-tier slab readback must match bit-exact"
    );

    let rep_buf = opened.runtime.alloc_zeroed(256).expect("alloc 4D replica");
    let rep_args = [Arg::Buffer {
        id: rep_buf.id,
        offset_bytes: 0,
        span_bytes: 256,
    }];
    opened
        .runtime
        .launch_spanned(
            module,
            "k_4d",
            &rep_args,
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            &LaunchSpan::Replicate,
        )
        .expect("4D replicated launch");
    opened.runtime.sync().expect("sync 4D mesh");

    let stats = opened.runtime.stats();
    assert_eq!(stats.span.as_ref().expect("span").partitions, 16);
    assert_eq!(stats.gpu_launch_count, 16);
    let cluster = stats.cluster.as_ref().expect("cluster");
    assert_eq!(cluster.configured_workers, 8);
    assert_eq!(cluster.global_partitions, 16);

    drop(opened);
    for handle in threads {
        let res = handle.join().expect("4D child thread did not panic");
        assert!(res.is_ok(), "4D child daemon exited with error: {res:?}");
    }
}

#[test]
fn run_controller_rejects_non_gpu_and_rank_one_mesh_slice() {
    let dir = tempfile::tempdir().expect("tempdir");
    let token_path = write_test_token(dir.path());

    let cpu_err = run_controller(&ControllerJoinOptions {
        join: "127.0.0.1:29500".to_owned(),
        listen: "127.0.0.1:29501".to_owned(),
        mesh_slice: "2x2".to_owned(),
        device: "cpu".to_owned(),
        bind: None,
        token_file: Some(token_path.clone()),
        rank: Some(0),
        join_timeout_ms: Some(1_000),
    })
    .expect_err("CPU backend must be rejected by faber controller");
    assert!(
        cpu_err.contains("requires a GPU device backend"),
        "got: {cpu_err}"
    );

    let rank1_err = run_controller(&ControllerJoinOptions {
        join: "127.0.0.1:29500".to_owned(),
        listen: "127.0.0.1:29501".to_owned(),
        mesh_slice: "4".to_owned(),
        device: "fake-cuda".to_owned(),
        bind: None,
        token_file: Some(token_path),
        rank: Some(0),
        join_timeout_ms: Some(1_000),
    })
    .expect_err("rank-1 mesh slice must be rejected by faber controller");
    assert!(rank1_err.contains("rank >= 2"), "got: {rank1_err}");
}

#[test]
fn recursive_3d_controller_reports_asymmetric_per_leaf_peaks() {
    let dir = tempfile::tempdir().expect("tempdir");
    let token_path = write_test_token(dir.path());
    let root_port = pick_free_port();
    let root_addr = format!("127.0.0.1:{root_port}");

    // 3D [2, 2, 2]: 2 controllers, each owning 4 leaves across 2 workers.
    let per_leaf_budget: u64 = 1024 * 1024;
    let mut threads = Vec::new();
    for pod in 0..2u32 {
        let pod_port = pick_free_port();
        let pod_addr = format!("127.0.0.1:{pod_port}");
        threads.push(spawn_controller_daemon(
            root_addr.clone(),
            pod_addr.clone(),
            "2x2".to_owned(),
            token_path.clone(),
            pod,
        ));
        for _w in 0..2u32 {
            threads.push(spawn_leaf_worker(
                pod_addr.clone(),
                token_path.clone(),
                2,
                per_leaf_budget,
            ));
        }
    }

    let (mut opened, _receipt) = open_root_mesh("2x2x2", root_port, &token_path);

    // 9 rows * 64 B across 8 leaves -> owned bytes [128, 64, 64, 64, 64, 64, 64, 64];
    // with 16 B neighbor halos -> extents [144, 96, 96, 96, 96, 96, 96, 80].
    let slab = opened
        .runtime
        .alloc_laid_out_zeroed(
            9 * 64,
            &Layout::Slab(SlabSpec {
                row_bytes: 64,
                align_rows: 1,
                halo_bytes: 16,
            }),
        )
        .expect("alloc asymmetric 3D slab");
    opened.runtime.sync().expect("sync to inspect leaf peaks");

    let stats = opened.runtime.stats();
    let capacity = stats
        .span
        .as_ref()
        .expect("span stats")
        .capacity
        .as_ref()
        .expect("capacity stats");
    assert_eq!(
        capacity.peak_per_partition,
        vec![144, 96, 96, 96, 96, 96, 96, 80],
        "nested controllers must report observed asymmetric per-leaf peaks in partition order"
    );
    assert_eq!(capacity.sum_budget, per_leaf_budget * 8);
    assert_eq!(capacity.min_budget, per_leaf_budget);

    opened.runtime.release(slab).expect("release slab");
    drop(opened);
    for handle in threads {
        let res = handle.join().expect("child thread did not panic");
        assert!(res.is_ok(), "child daemon exited with error: {res:?}");
    }
}
