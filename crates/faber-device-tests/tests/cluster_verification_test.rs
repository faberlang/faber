//! Multi-process GPU cluster verification suite:
//! - Tier 1 (default CI, zero GPU): 2×4 and 4×2 `FakeCuda` multi-process end-to-end proofs.
//! - Tier 3 (opt-in `#[ignore]`, `verify:cuda` on a CUDA GPU): 2×4 and 4×2 real CUDA
//!   multi-process single-GPU private-copies proofs (`device_ordinal = Some(0)`).

use crate::support::faber_bin::faber_bin;
use faber_device_runtime::cluster::{ClusterTopology, run_worker_file};
use radix_device_cluster::Digest;
use radix_device_core::runtime::{
    Arg, DeviceRuntime, InlineWord, LaunchGeometry, LaunchSpan, Layout, ModuleSource, SlabBinding,
    SlabReadWindow, SlabSpec, UnitExtent, UnitWrite,
};
use serde_json::Value;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(faber_bin());
    command.stdin(Stdio::null());
    command
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../radix-device-cluster/tests/fixtures")
}

fn free_loopback_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let addr = listener.local_addr().expect("local addr").to_string();
    drop(listener);
    addr
}

fn sha256_bytes_array(path: &Path) -> Value {
    let digest = Digest::of(&fs::read(path).expect("read fixture cert"));
    Value::Array(digest.0.into_iter().map(Value::from).collect())
}

/// Write a `workers × partitions_per_worker` GPU cluster config using the loopback test CA.
///
/// Supports up to 4 workers using the 4 distinct CA-signed leaf certificates in
/// `device/radix-device-cluster/tests/fixtures/` (`worker`, `worker2`, `worker3`, `outsider`).
/// When `same_gpu_ordinal_zero` is true (Tier 3 single-GPU multi-process CUDA), every partition
/// targets `device_ordinal = 0` inside isolated worker OS processes.
fn write_gpu_cluster_config_with_mode(
    dir: &Path,
    filename: &str,
    device: &str,
    worker_count: usize,
    partitions_per_worker: u32,
    budget_bytes: u64,
    same_gpu_ordinal_zero: bool,
    spawn_local: bool,
) -> (PathBuf, Vec<String>, Vec<PathBuf>) {
    assert!(
        (1..=4).contains(&worker_count),
        "test fixtures support 1..=4 workers"
    );
    let fixtures = fixture_dir();
    let ca = fixtures.join("ca.cert.der");
    let coord_cert = fixtures.join("coordinator.cert.der");
    let coord_key = fixtures.join("coordinator.key.der");
    let worker_names = ["worker", "worker2", "worker3", "outsider"];

    let mut addrs = Vec::with_capacity(worker_count);
    let mut members = vec![serde_json::json!({
        "worker": 0,
        "incarnation": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "endpoint": "",
        "certificate_sha256": sha256_bytes_array(&coord_cert)
    })];
    let mut identities = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        let name = worker_names[idx];
        let cert = fixtures.join(format!("{name}.cert.der"));
        let key = fixtures.join(format!("{name}.key.der"));
        let addr = free_loopback_addr();
        let worker_id = (idx + 1) as u64;
        let inc_byte = (idx + 1) as u8;
        let inc = [inc_byte; 16];
        members.push(serde_json::json!({
            "worker": worker_id,
            "incarnation": inc,
            "endpoint": addr,
            "certificate_sha256": sha256_bytes_array(&cert)
        }));
        addrs.push(addr);
        identities.push((cert, key));
    }

    let mut workers = Vec::with_capacity(worker_count);
    let mut worker_files = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        let worker_id = (idx + 1) as u64;
        let inc_byte = (idx + 1) as u8;
        let base_part = (idx as u32) * partitions_per_worker;
        let parts: Vec<Value> = (0..partitions_per_worker)
            .map(|local| {
                let ordinal = if same_gpu_ordinal_zero { 0 } else { local };
                serde_json::json!({
                    "id": base_part + local,
                    "threads": 0,
                    "budget_bytes": budget_bytes,
                    "device_ordinal": ordinal
                })
            })
            .collect();
        let job = [71u8; 16];
        let session = [82u8; 16];
        let inc = [inc_byte; 16];
        let worker_value = serde_json::json!({
            "job": job,
            "session": session,
            "worker": worker_id,
            "incarnation": inc,
            "endpoint": addrs[idx],
            "device": device,
            "partitions": parts,
            "identity": {
                "certificate": identities[idx].0,
                "key": identities[idx].1,
                "ca": ca
            },
            "members": members,
            "allow_non_loopback": false,
            "timeout_ms": 30_000
        });
        if !spawn_local {
            let worker_path = dir.join(format!("{filename}.worker-{worker_id}.toml"));
            let worker_toml =
                toml::to_string(&worker_value).expect("serialize worker config to toml");
            fs::write(&worker_path, worker_toml).expect("write worker toml");
            worker_files.push(worker_path);
        }
        workers.push(worker_value);
    }

    let config = serde_json::json!({
        "coordinator": {
            "certificate": coord_cert,
            "key": coord_key,
            "ca": ca
        },
        "spawn_local": spawn_local,
        "local": false,
        "workers": workers
    });
    let path = dir.join(filename);
    let toml_text = toml::to_string(&config).expect("serialize cluster config to toml");
    fs::write(&path, toml_text).expect("write cluster toml");
    (path, addrs, worker_files)
}

fn write_gpu_cluster_config(
    dir: &Path,
    filename: &str,
    device: &str,
    worker_count: usize,
    partitions_per_worker: u32,
    budget_bytes: u64,
    same_gpu_ordinal_zero: bool,
) -> (PathBuf, Vec<String>) {
    let (path, addrs, _) = write_gpu_cluster_config_with_mode(
        dir,
        filename,
        device,
        worker_count,
        partitions_per_worker,
        budget_bytes,
        same_gpu_ordinal_zero,
        true,
    );
    (path, addrs)
}

fn assert_single_module_upload_per_worker(
    stats: &Value,
    expected_workers: usize,
    expected_partitions: u64,
    stats_text: &str,
) {
    let cluster = &stats["device"]["cluster"];
    assert_eq!(
        cluster["configured_workers"], expected_workers as u64,
        "expected configured_workers == {expected_workers}: {stats_text}"
    );
    assert_eq!(
        cluster["global_partitions"], expected_partitions,
        "expected global_partitions == {expected_partitions}: {stats_text}"
    );
    let expected_modules = stats["cold_start"]["image_kernel_count"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        expected_modules > 0,
        "expected image_kernel_count > 0: {stats_text}"
    );
    let workers = cluster["workers"]
        .as_array()
        .expect("expected device.cluster.workers array");
    assert_eq!(
        workers.len(),
        expected_workers,
        "expected {expected_workers} worker telemetry rows: {stats_text}"
    );
    let mut total_uploads = 0u64;
    for worker in workers {
        let uploads = worker["module_uploads"].as_u64().unwrap_or(0);
        let artifact_bytes = worker["artifact_bytes"].as_u64().unwrap_or(0);
        assert_eq!(
            uploads, expected_modules,
            "expected exactly 1 deduplicated upload per compiled module per worker (not per partition): {stats_text}"
        );
        assert!(
            artifact_bytes > 0,
            "expected worker artifact_bytes > 0 after upload: {stats_text}"
        );
        total_uploads += uploads;
    }
    assert_eq!(
        total_uploads,
        expected_modules * (expected_workers as u64),
        "expected {expected_modules} uploads × {expected_workers} workers (strictly fewer than per-partition uploads across {expected_partitions} partitions): {stats_text}"
    );
    assert!(
        total_uploads < expected_modules * expected_partitions,
        "expected worker-level module deduplication across {expected_partitions} partitions: {stats_text}"
    );
}

fn locate_or_clone_public_repo(env_var: &str, repo_name: &str, scratch: &Path) -> PathBuf {
    if let Ok(explicit) = std::env::var(env_var) {
        let path = PathBuf::from(explicit);
        if path.exists() {
            return path;
        }
    }
    let root = repo_root();
    for ancestor in root.ancestors().skip(1).take(2) {
        let candidate = ancestor.join(repo_name);
        if candidate.exists() {
            return candidate;
        }
    }
    let dest = scratch.join(repo_name);
    let url = format!("https://github.com/faberlang/{repo_name}.git");
    let status = Command::new("git")
        .args(["clone", "--depth", "1", &url])
        .arg(&dest)
        .status()
        .expect("git clone public repository");
    assert!(
        status.success(),
        "failed to clone public repository {url} (or set {env_var})"
    );
    dest
}

fn assert_workers_reaped(tmpdir: &Path, addrs: &[String]) {
    let leaked: Vec<_> = fs::read_dir(tmpdir)
        .expect("read isolated tmpdir")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("faber-cluster-")
        })
        .map(|entry| entry.path())
        .collect();
    assert!(
        leaked.is_empty(),
        "expected all spawned worker tempdirs to be cleaned up, found: {leaked:?}"
    );
    for addr in addrs {
        let rebound = TcpListener::bind(addr);
        assert!(
            rebound.is_ok(),
            "worker port {addr} remained bound after faber exit: {rebound:?}"
        );
    }
}

/// Multi-wave ping-pong 1D halo stencil (clamp + wrap) over 256 elements (32 lanes/partition on 8 GPUs).
///
/// Uses small exact integer values (max < 2^18) so IEEE-754 `f32` arithmetic matches the host
/// reference bit-for-bit (`mismatches=0`) on real CUDA hardware while triggering repeated intra-worker
/// D2D (`peer_bytes`) and inter-worker mTLS (`network_bytes`) halo exchanges plus pipelined batches.
fn write_halo_stencil_package(dir: &Path, name: &str, check_oracle: bool) -> PathBuf {
    let pkg = dir.join(name);
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create halo pkg src");
    fs::write(
        pkg.join("faber.toml"),
        format!(
            r#"[package]
name = "{name}"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("write halo manifest");

    let oracle_block = if check_oracle {
        r#"
    mut tensor<f32, [size N]> ref_a ← tf32[size N] {}
    mut tensor<f32, [size N]> ref_b ← tf32[size N] {}
    for exclusive 256 let i {
        ref_a[[i]] ← ((i % 13) + 1) ↦ f32
    }
    for exclusive 4 let step {
        for exclusive 256 let i {
            let signed left_i ← (i ≻ 0) ✓ (i - 1) ✗ 0
            let signed right_i ← (i ≺ 255) ✓ (i + 1) ✗ 255
            ref_b[[i]] ← ref_a[[left_i]] + ref_a[[i]] + ref_a[[right_i]]
        }
        for exclusive 256 let i {
            let signed left_i ← (i ≻ 0) ✓ (i - 1) ✗ 255
            let signed right_i ← (i ≺ 255) ✓ (i + 1) ✗ 0
            ref_a[[i]] ← ref_b[[left_i]] + ref_b[[i]] + ref_b[[right_i]]
        }
    }
    mut signed mismatches ← 0
    for exclusive 256 let i {
        if a[[i]] ≢ ref_a[[i]] {
            mismatches ← mismatches + 1
        }
    }
    print "mismatches="
    print mismatches
"#
    } else {
        r#"
    let f32 s0 ← a[[0]]
    let f32 s1 ← a[[255]]
    if (s0 + s1) ≽ 0.0 or (s0 + s1) ≺ 0.0 {
        print "done"
    }
"#
    };

    fs::write(
        src.join("main.fab"),
        format!(
            r#"@ public
kernel init_wave<size N>(mut tensor<f32, [N]> u) → void {{
    for from u at [i] thread lane {{
        u[[i]] ← ((i % 13) + 1) ↦ f32
    }}
}}

@ public
kernel smooth_clamp<size N>(tensor<f32, [N]> u, mut tensor<f32, [N]> v) → void {{
    for from u at [i] thread lane let center {{
        let tensor<f32, [N]> left ← u.shift([-1]).edge<via clamp>()
        let tensor<f32, [N]> right ← u.shift([1]).edge<via clamp>()
        v[[i]] ← left[[i]] + center + right[[i]]
    }}
}}

@ public
kernel smooth_wrap<size N>(tensor<f32, [N]> u, mut tensor<f32, [N]> v) → void {{
    for from u at [i] thread lane let center {{
        let tensor<f32, [N]> left ← u.shift([-1]).edge<via wrap>()
        let tensor<f32, [N]> right ← u.shift([1]).edge<via wrap>()
        v[[i]] ← left[[i]] + center + right[[i]]
    }}
}}

main {{
    const size N = 256
    mut tensor<f32, [size N]> a ← tf32[size N] {{}}
    mut tensor<f32, [size N]> b ← tf32[size N] {{}}
    # Run 3 waves without host readback between launches to exercise async pipelining.
    for exclusive 3 let wave {{
        init_wave(mut a)
        for exclusive 4 let step {{
            smooth_clamp(a, mut b)
            smooth_wrap(b, mut a)
        }}
    }}
    {oracle_block}
}}
"#
        ),
    )
    .expect("write halo main.fab");
    pkg
}

/// Owned-slab GEMV (`[128, 64] ⋅ [64]`) + split lane transform + cross-partition reduction.
///
/// Uses integer-valued `f32` inputs so every dot product and lane transform is exact across any
/// GPU fold order (`mismatches=0`).
fn write_owned_slab_gemv_package(dir: &Path, name: &str) -> PathBuf {
    let pkg = dir.join(name);
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create gemv pkg src");
    fs::write(
        pkg.join("faber.toml"),
        format!(
            r#"[package]
name = "{name}"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("write gemv manifest");
    fs::write(
        src.join("main.fab"),
        r#"@ public
kernel gemv<size M, size K>(tensor<f32, [M, K]> w, tensor<f32, [K]> x, mut tensor<f32, [M]> y) → void {
    y ⇇ w ⋅ x
}

@ public
kernel lane_bias<size M>(tensor<f32, [M]> y, mut tensor<f32, [M]> z) → void {
    for from y at [i] thread lane let v {
        z[[i]] ← v * 2.0 + ((i % 5) ↦ f32)
    }
}

@ public
kernel sum_all<size M>(tensor<f32, [M]> z) → f32 {
    return z.sum()
}

main {
    mut tensor<f32, [128, 64]> w ← tf32[128, 64] {}
    mut tensor<f32, [64]> x ← tf32[64] {}
    for exclusive 128 let r {
        for exclusive 64 let c {
            w[[r, c]] ← ((r * 7 + c * 3) % 11 - 5) ↦ f32
        }
    }
    for exclusive 64 let c {
        x[[c]] ← (c % 7 - 3) ↦ f32
    }

    mut tensor<f32, [128]> y ← tf32[128] {}
    mut tensor<f32, [128]> z ← tf32[128] {}
    # Pipeline multiple GEMV + lane_bias steps before host readback.
    for exclusive 4 let pass {
        gemv(w, x, mut y)
        lane_bias(y, mut z)
    }
    let f32 gpu_total ← sum_all(z)

    mut f32 ref_total ← 0.0
    mut signed mismatches ← 0
    for exclusive 128 let r {
        mut f32 dot ← 0.0
        for exclusive 64 let c {
            dot ← dot + w[[r, c]] * x[[c]]
        }
        let f32 want_z ← dot * 2.0 + ((r % 5) ↦ f32)
        ref_total ← ref_total + want_z
        if z[[r]] ≢ want_z {
            mismatches ← mismatches + 1
        }
    }
    if gpu_total ≢ ref_total {
        mismatches ← mismatches + 1
    }
    print "mismatches="
    print mismatches
}
"#,
    )
    .expect("write gemv main.fab");
    pkg
}

fn parse_embedded_stdout_golden(fab_path: &Path) -> String {
    let text = fs::read_to_string(fab_path).expect("read corpus source");
    let marker = "+++ text stdout\n";
    let start = text
        .find(marker)
        .expect("corpus fixture must contain `+++ text stdout`")
        + marker.len();
    text[start..].trim_end().to_owned()
}

fn require_cuda_or_skip() -> bool {
    let required = std::env::var("FABER_REQUIRE_CUDA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut rt = radix_device_cuda::system_runtime();
    let has_cuda = rt
        .discover()
        .ok()
        .is_some_and(|snap| !snap.devices().is_empty());
    if !has_cuda {
        assert!(
            !required,
            "FABER_REQUIRE_CUDA=1 is set, but no healthy NVIDIA CUDA device was discovered"
        );
        return false;
    }
    true
}

#[test]
fn tier1_fake_cuda_four_workers_eight_partitions_pipelined_and_peer_traffic() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) = write_gpu_cluster_config(
        dir.path(),
        "fake_cuda_4x2.toml",
        "fake-cuda",
        4,
        2,
        2 * 1024 * 1024,
        false,
    );
    let pkg = write_halo_stencil_package(dir.path(), "halo-tier1", false);
    let stats_path = dir.path().join("stats_4x2.json");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&pkg)
        .output()
        .expect("run faber on 4x2 fake-cuda cluster");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("done"), "stdout:\n{stdout}");
    assert!(
        stderr.contains("kernels: cuda-cluster, 4 workers, 8 partitions"),
        "expected 4-worker 8-partition cuda-cluster banner:\n{stderr}"
    );

    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["host_engine"], "clif-jit");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 4);
    assert_eq!(stats["partitions"], 8);

    // Live KIR PTX path with zero old_path fallbacks.
    let kir_launches = stats["device"]["kir"]["launches"]
        .as_array()
        .expect("kir launches array");
    assert!(
        !kir_launches.is_empty(),
        "expected KIR launches: {stats_text}"
    );
    assert!(
        kir_launches.iter().all(|row| row["target"] == "nvptx-sm80"),
        "expected nvptx-sm80 KIR targets: {stats_text}"
    );
    assert!(
        stats["device"]["kir"]["old_path"]
            .as_array()
            .map_or(true, Vec::is_empty),
        "expected zero old_path fallbacks: {stats_text}"
    );

    // 3 waves × (1 init + 8 halo passes) = 27 split launches × 8 partitions = 216 GPU launches.
    let gpu_launches = stats["device"]["runtime"]["gpu_launch_count"]
        .as_u64()
        .unwrap_or(0);
    let submits = stats["device"]["runtime"]["command_submit_count"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        gpu_launches >= 216 && submits > 0,
        "expected >= 216 GPU launches across 8 partitions (gpu_launch_count={gpu_launches}, command_submit_count={submits}): {stats_text}"
    );

    // Both same-worker peer copies (zero TCP) and cross-worker mTLS network transfers must occur.
    let span = &stats["device"]["runtime"]["span"];
    assert_eq!(span["partitions"], 8);
    assert!(
        span["split_launches"].as_u64().unwrap_or(0) >= 27,
        "expected >= 27 split launches: {stats_text}"
    );
    assert!(
        span["peer_bytes"].as_u64().unwrap_or(0) > 0,
        "expected intra-worker peer_bytes > 0: {stats_text}"
    );
    assert!(
        span["network_bytes"].as_u64().unwrap_or(0) > 0,
        "expected inter-worker network_bytes > 0: {stats_text}"
    );
    assert_single_module_upload_per_worker(&stats, 4, 8, &stats_text);

    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn tier1_fake_cuda_async_pipelining_batches_independent_launches() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) = write_gpu_cluster_config(
        dir.path(),
        "fake_cuda_2x4_pipeline.toml",
        "fake-cuda",
        2,
        4,
        2 * 1024 * 1024,
        false,
    );
    let pkg = dir.path().join("pipeline-tier1");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create pipeline pkg src");
    fs::write(
        pkg.join("faber.toml"),
        r#"[package]
name = "pipeline-tier1"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write pipeline manifest");
    fs::write(
        src.join("main.fab"),
        r#"@ public
kernel bump<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    const size N = 256
    mut tensor<f32, [size N]> a ← tf32[size N] {}
    mut tensor<f32, [size N]> b ← tf32[size N] {}
    for exclusive 20 let step {
        bump(a, mut b)
        bump(b, mut a)
    }
    let f32 sample ← a[[0]]
    if sample ≽ 0.0 or sample ≺ 0.0 {
        print "done"
    }
}
"#,
    )
    .expect("write pipeline main.fab");
    let stats_path = dir.path().join("stats_pipeline.json");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&pkg)
        .output()
        .expect("run faber pipelining test");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("done"), "stdout:\n{stdout}");

    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 2);
    assert_eq!(stats["partitions"], 8);
    // 40 logical launches × 8 partitions = 320 GPU launches must be pipelined into far fewer
    // command submits than launches (one flush at readback, not one per launch).
    let gpu_launches = stats["device"]["runtime"]["gpu_launch_count"]
        .as_u64()
        .unwrap_or(0);
    let submits = stats["device"]["runtime"]["command_submit_count"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        gpu_launches >= 320 && submits > 0 && gpu_launches >= submits * 4,
        "expected async launch pipelining (gpu_launch_count={gpu_launches}, command_submit_count={submits}): {stats_text}"
    );
    assert_single_module_upload_per_worker(&stats, 2, 8, &stats_text);

    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn tier1_fake_cuda_two_workers_eight_partitions_oom_fails_closed_and_reaps() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) = write_gpu_cluster_config(
        dir.path(),
        "fake_cuda_2x4_oom.toml",
        "fake-cuda",
        2,
        4,
        64, // tiny budget forces OOM after all 8 partitions across 2 OS processes admit
        false,
    );
    let pkg = write_halo_stencil_package(dir.path(), "halo-oom", false);

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg(&pkg)
        .output()
        .expect("run faber on 2x4 OOM fake-cuda cluster");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "expected nonzero exit on OOM\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("kernels: cuda-cluster, 2 workers, 8 partitions"),
        "expected 2-worker 8-partition admission before OOM:\n{stderr}"
    );
    assert!(
        stderr.contains("E_DEVICE_OUT_OF_MEMORY"),
        "expected explicit E_DEVICE_OUT_OF_MEMORY fault on OOM:\n{stderr}"
    );
    assert!(
        stderr.contains("recoverable"),
        "expected recoverable OOM classification on worker budget refusal:\n{stderr}"
    );
    assert!(!stdout.contains("done"), "stdout:\n{stdout}");
    assert_workers_reaped(worker_tmp.path(), &addrs);

    // Verify recovery on the exact same admitted 2×4 FakeCuda OS worker processes after a real
    // worker-side OOM refusal (`FaultCode::Budget` sent over mTLS from worker 1):
    // Worker 1's actual partition 0 budget is 512 B (while its total worker budget across 4
    // partitions still equals the coordinator's 4096 B admission total), so a 768 B synchronous
    // allocation passes coordinator pre-checks, travels over mTLS to worker 1's OS process, and
    // triggers a genuine worker-side `FaultCode::Budget` -> `E_DEVICE_OUT_OF_MEMORY` fault.
    let (recover_cluster, recover_addrs, worker_files) = write_gpu_cluster_config_with_mode(
        dir.path(),
        "fake_cuda_2x4_oom_recover.toml",
        "fake-cuda",
        2,
        4,
        1024, // coordinator sees 1024 B/partition (4096 B/worker)
        false,
        false,
    );
    let w1_text = fs::read_to_string(&worker_files[0]).expect("read worker 1 config");
    let mut w1_doc: Value = toml::from_str(&w1_text).expect("parse worker 1 toml");
    w1_doc["partitions"][0]["budget_bytes"] = Value::from(512u64);
    w1_doc["partitions"][1]["budget_bytes"] = Value::from(1536u64);
    fs::write(
        &worker_files[0],
        toml::to_string(&w1_doc).expect("serialize adjusted worker 1 toml"),
    )
    .expect("write adjusted worker 1 toml");

    struct ChildGuard(Vec<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let mut worker_children = ChildGuard(
        worker_files
            .into_iter()
            .map(|worker_path| {
                Command::new(std::env::current_exe().expect("integration test binary"))
                    .env("FABER_TEST_WORKER_CONFIG", &worker_path)
                    .args([
                        "--exact",
                        "cluster_verification_test::helper_cluster_worker_process",
                        "--nocapture",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn helper OS worker process")
            })
            .collect(),
    );
    let expected_pids: Vec<u32> = worker_children
        .0
        .iter()
        .map(std::process::Child::id)
        .collect();
    assert_eq!(expected_pids.len(), 2);
    assert_ne!(expected_pids[0], std::process::id());
    assert_ne!(expected_pids[1], std::process::id());
    assert_ne!(expected_pids[0], expected_pids[1]);

    let (mut opened, _receipt) = ClusterTopology::read(&recover_cluster)
        .expect("read recovery cluster topology")
        .open()
        .expect("admit 2x4 FakeCuda recovery cluster");

    let oom = opened
        .runtime
        .alloc(768)
        .expect_err("worker 1 OS process must reject 768 B allocation against 512 B budget");
    assert_eq!(oom.code, "E_DEVICE_OUT_OF_MEMORY");
    assert!(oom.retryable, "expected OOM refusal to be retryable");
    let oom_debug = format!("{oom:?}");
    assert!(
        oom_debug.contains("cluster worker 1 out of memory"),
        "expected worker-side FaultCode::Budget from worker 1 OS process, got: {oom_debug}"
    );

    // Reuse the exact same 2 admitted OS worker processes for a subsequent alloc + write +
    // compile + launch + sync + readback (256 B fits inside every partition's real budget).
    let buf = opened
        .runtime
        .alloc_zeroed(256)
        .expect("post-OOM allocation must succeed on the same admitted OS workers");
    let payload: Vec<u8> = (0u8..=255u8).collect();
    opened
        .runtime
        .write(buf.clone(), 0, &payload)
        .expect("post-OOM write must succeed");
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            b".version 8.0\n.target sm_80\n.visible .entry noop(.param .u64 p0) { ret; }\n"
                .to_vec(),
            vec!["noop".to_owned()],
        ))
        .expect("post-OOM module compile must succeed");
    opened
        .runtime
        .launch(
            module,
            "noop",
            &[Arg::Buffer {
                id: buf.id,
                offset_bytes: 0,
                span_bytes: 256,
            }],
            LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        )
        .expect("post-OOM kernel launch must succeed");
    opened.runtime.sync().expect("post-OOM sync must succeed");
    let readback = opened
        .runtime
        .read(buf, 0, 256)
        .expect("post-OOM readback must succeed");
    assert_eq!(readback, payload);

    let cluster_stats = opened
        .runtime
        .stats()
        .cluster
        .expect("cluster stats populated");
    let observed_pids: Vec<u32> = cluster_stats
        .workers
        .iter()
        .map(|worker| worker.process_id)
        .collect();
    assert_eq!(
        observed_pids, expected_pids,
        "expected cluster telemetry to match the 2 distinct OS worker process PIDs"
    );

    drop(opened);
    for child in &mut worker_children.0 {
        let status = child.wait().expect("reap helper OS worker process");
        assert!(
            status.success(),
            "helper OS worker process did not shut down cleanly: {status:?}"
        );
    }
    worker_children.0.clear();
    assert_workers_reaped(worker_tmp.path(), &recover_addrs);
}

#[test]
fn helper_cluster_worker_process() {
    let Some(path) = std::env::var_os("FABER_TEST_WORKER_CONFIG") else {
        return;
    };
    run_worker_file(Path::new(&path)).expect("helper cluster worker process failed");
}

/// Sanity-check both Tier 3 workload programs against their host `f32` oracles on CPU partitions
/// so any syntax or oracle drift is caught immediately in Tier 1 CI without waiting for CUDA.
#[test]
fn tier1_workload_oracles_match_on_cpu_partitions() {
    let dir = tempfile::tempdir().expect("scratch");
    let halo_pkg = write_halo_stencil_package(dir.path(), "halo-cpu-oracle", true);
    let gemv_pkg = write_owned_slab_gemv_package(dir.path(), "gemv-cpu-oracle");
    for (label, pkg) in [("halo", &halo_pkg), ("gemv", &gemv_pkg)] {
        let out = faber()
            .args(["run", "--device", "cpu", "--partitions", "4"])
            .arg(pkg)
            .output()
            .expect("run workload on cpu partitions");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{label} CPU oracle run failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains("mismatches=\n0"),
            "{label} expected mismatches=0\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

// FakeCuda recognizes the marker and emulates this byte-wise PTX fixture. The
// producer changes owned bytes; the consumer copies its neighbor with a sentinel XOR.
const HALO_COPY_PTX: &str = include_str!("../../../crates/faber/tests/support/halo_copy.ptx");

/// Position-sensitive byte of the cross-node halo slab fixture for absolute offset `i` in
/// half `half` (0 or 1). The half salt keeps the two halves of the slab distinct; the offset
/// mix carries bits 8..24 of `i` into the low byte, so that no two 32 MiB slices and no two
/// 1 MiB wire chunks of one half share a byte: the low byte of `31 * i + 17 * (i >> 8) + 7` alone repeats
/// every 65536 bytes, which made every 32 MiB slice and every 1 MiB wire chunk of one half
/// identical.
fn halo_fixture_byte(i: usize, half: usize) -> u8 {
    (half as u8).wrapping_mul(91)
        ^ ((i
            .wrapping_mul(31)
            .wrapping_add((i >> 8).wrapping_mul(17))
            .wrapping_add((i >> 16).wrapping_mul(13))
            .wrapping_add((i >> 20).wrapping_mul(7))
            .wrapping_add(7))
            & 0xFF) as u8
}

/// The fixture must reject a peer delivery that reads the wrong source offset: replaying the
/// first 32 MiB slice of a half in the second slice's slot, and swapping the first two 1 MiB
/// wire chunks of a half, both change every byte of the affected window.
#[test]
fn halo_fixture_distinguishes_replayed_slices_and_swapped_chunks() {
    const SLICE: usize = 32 * 1024 * 1024;
    const CHUNK: usize = 1024 * 1024;
    const HALF: usize = 96 * 1024 * 1024;
    for half in 0..2 {
        let replayed_first_slice_in_second_slot = (SLICE..2 * SLICE)
            .filter(|&i| halo_fixture_byte(i - SLICE, half) == halo_fixture_byte(i, half))
            .count();
        assert_eq!(
            replayed_first_slice_in_second_slot, 0,
            "half {half}: a replayed first slice must mismatch in the second slot"
        );
        let swapped_first_two_chunks = (0..CHUNK)
            .chain(CHUNK..2 * CHUNK)
            .filter(|&i| {
                let other = if i < CHUNK { i + CHUNK } else { i - CHUNK };
                halo_fixture_byte(other, half) == halo_fixture_byte(i, half)
            })
            .count();
        assert_eq!(
            swapped_first_two_chunks, 0,
            "half {half}: swapped first wire chunks must mismatch"
        );
        // Every byte of a half still differs from the same offset in the other half.
        let same_offset_across_halves = (0..HALF)
            .step_by(4099)
            .filter(|&i| halo_fixture_byte(i, 0) == halo_fixture_byte(i, 1))
            .count();
        assert_eq!(same_offset_across_halves, 0);
    }
}

/// Multi-chunk (> 1 MiB) cross-node transfer correctness across 2 OS worker processes:
/// exchanges 2.5 MiB (3 wire chunks) bidirectionally across a cross-node slab seam over mTLS
/// and verifies received halo bytes in owned output and exact network byte accounting.
#[test]
fn tier1_fake_cuda_multichunk_cross_node_transfer_byte_exact() {
    const HALF_BYTES: u64 = 2_621_440; // 2.5 MiB = 1 MiB + 1 MiB + 0.5 MiB (3 wire chunks)
    const TOTAL_BYTES: u64 = HALF_BYTES * 2; // 5 MiB
    const ROW_BYTES: u64 = 16;

    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs, worker_files) = write_gpu_cluster_config_with_mode(
        dir.path(),
        "fake_cuda_2x1_multichunk.toml",
        "fake-cuda",
        2,
        1,
        32 * 1024 * 1024,
        false,
        false,
    );

    struct ChildGuard(Vec<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let mut worker_children = ChildGuard(
        worker_files
            .into_iter()
            .map(|worker_path| {
                Command::new(std::env::current_exe().expect("integration test binary"))
                    .env("FABER_TEST_WORKER_CONFIG", &worker_path)
                    .args([
                        "--exact",
                        "cluster_verification_test::helper_cluster_worker_process",
                        "--nocapture",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn helper OS worker process")
            })
            .collect(),
    );

    let (mut opened, _receipt) = ClusterTopology::read(&cluster_path)
        .expect("read multichunk cluster topology")
        .open()
        .expect("admit 2x1 FakeCuda cluster");

    let slab = opened
        .runtime
        .alloc_laid_out(
            TOTAL_BYTES,
            &Layout::Slab(SlabSpec {
                row_bytes: ROW_BYTES,
                align_rows: 1,
                halo_bytes: HALF_BYTES,
            }),
        )
        .expect("alloc 5 MiB slab with 2.5 MiB cross-node halo");

    let expected: Vec<u8> = (0..usize::try_from(TOTAL_BYTES).expect("usize"))
        .map(|i| halo_fixture_byte(i, i / usize::try_from(HALF_BYTES).unwrap()))
        .collect();
    opened
        .runtime
        .write(slab.clone(), 0, &expected)
        .expect("multi-chunk slab write");

    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            HALO_COPY_PTX.as_bytes().to_vec(),
            vec!["produce_halo".to_owned(), "consume_halo".to_owned()],
        ))
        .expect("compile halo fixture module");

    let lane_range = [0u8; 8];
    let slab_origin = [0u8; 16];
    let args = [
        Arg::Buffer {
            id: slab.id,
            offset_bytes: 0,
            span_bytes: TOTAL_BYTES,
        },
        Arg::Bytes(&lane_range),
        Arg::Bytes(&slab_origin),
    ];
    let geom = LaunchGeometry::new([64, 1, 1], [64, 1, 1]);
    let lanes = TOTAL_BYTES / ROW_BYTES;
    // Producer split launch writes each partition's owned 2.5 MiB share, invalidating the remote
    // worker's 2.5 MiB halo region.
    opened
        .runtime
        .launch_spanned(
            module,
            "produce_halo",
            &args,
            geom,
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: ROW_BYTES,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect("producer split launch invalidating remote halos");

    // Consumer split launch reads the full 2.5 MiB neighbor halo across the cross-node seam,
    // triggering a bidirectional 2.5 MiB (3-chunk) mTLS PeerBroadcastChunk transfer.
    opened
        .runtime
        .launch_spanned(
            module,
            "consume_halo",
            &args,
            geom,
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: ROW_BYTES,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: ROW_BYTES,
                        before_bytes: HALF_BYTES,
                        after_bytes: HALF_BYTES,
                        align_units: 1,
                    }),
                }],
            },
        )
        .expect("launch_spanned triggering 2.5 MiB bidirectional cross-node halo exchange");

    opened.runtime.sync().expect("sync after multi-chunk halo");
    let readback = opened
        .runtime
        .read(slab.clone(), 0, TOTAL_BYTES)
        .expect("multi-chunk slab readback");
    assert_eq!(readback.len(), expected.len());
    let mismatches = readback
        .iter()
        .enumerate()
        .filter(|(i, byte)| {
            **byte != (expected[(*i + HALF_BYTES as usize) % expected.len()] ^ 0x3c ^ 0xa5)
        })
        .count();
    assert_eq!(
        mismatches, 0,
        "expected zero byte mismatches across 5 MiB slab"
    );

    let stats = opened.runtime.stats();
    let span = stats.span.expect("span stats");
    assert_eq!(
        span.cluster_peer_bytes, TOTAL_BYTES,
        "expected exact 2 x 2.5 MiB = 5 MiB cross-node mTLS transfer"
    );
    assert_eq!(span.peer_bytes, 0);
    let cluster_stats = stats.cluster.expect("cluster stats");
    assert_eq!(cluster_stats.workers.len(), 2);
    for worker in &cluster_stats.workers {
        assert_eq!(
            worker.peer_sent_bytes, HALF_BYTES,
            "expected each worker to send 2.5 MiB (3 chunks) over mTLS"
        );
        assert_eq!(
            worker.peer_received_bytes, HALF_BYTES,
            "expected each worker to receive 2.5 MiB (3 chunks) over mTLS"
        );
    }

    opened.runtime.release(slab).expect("release slab");
    drop(opened);
    for child in worker_children.0.drain(..) {
        let out = child.wait_with_output().expect("wait helper worker");
        assert!(
            out.status.success(),
            "helper worker exited nonzero:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

/// Sliced cross-node transfer beyond the former 64 MiB single-snapshot limit across 2 OS worker
/// processes: one consumer launch exchanges 96 MiB per direction — strictly above the worker's
/// 64 MiB `max_inflight_bytes` snapshot budget that refused any unsliced peer transfer before
/// The coordinator must split each direction into 3 x 32 MiB `BroadcastPeerRange`
/// slices (`MAX_BROADCAST_SLICE_BYTES`), each delivered as 32 x 1 MiB `PeerBroadcastChunk` wire
/// chunks. Each received halo is copied to owned output and compared byte-exact, with exact
/// per-worker network byte accounting.
#[test]
fn tier1_fake_cuda_sliced_cross_node_transfer_beyond_64mib_byte_exact() {
    const HALF_BYTES: u64 = 96 * 1024 * 1024; // 96 MiB = 3 x 32 MiB broadcast slices
    const TOTAL_BYTES: u64 = HALF_BYTES * 2; // 192 MiB slab
    const ROW_BYTES: u64 = 16;

    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs, worker_files) = write_gpu_cluster_config_with_mode(
        dir.path(),
        "fake_cuda_2x1_sliced_beyond_64mib.toml",
        "fake-cuda",
        2,
        1,
        256 * 1024 * 1024, // each partition holds its 96 MiB share plus 96 MiB halo
        false,
        false,
    );

    struct ChildGuard(Vec<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let mut worker_children = ChildGuard(
        worker_files
            .into_iter()
            .map(|worker_path| {
                Command::new(std::env::current_exe().expect("integration test binary"))
                    .env("FABER_TEST_WORKER_CONFIG", &worker_path)
                    .args([
                        "--exact",
                        "cluster_verification_test::helper_cluster_worker_process",
                        "--nocapture",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn helper OS worker process")
            })
            .collect(),
    );

    let (mut opened, _receipt) = ClusterTopology::read(&cluster_path)
        .expect("read sliced-transfer cluster topology")
        .open()
        .expect("admit 2x1 FakeCuda cluster for sliced transfer");

    let slab = opened
        .runtime
        .alloc_laid_out(
            TOTAL_BYTES,
            &Layout::Slab(SlabSpec {
                row_bytes: ROW_BYTES,
                align_rows: 1,
                halo_bytes: HALF_BYTES,
            }),
        )
        .expect("alloc 192 MiB slab with 96 MiB cross-node halo");

    let expected: Vec<u8> = (0..usize::try_from(TOTAL_BYTES).expect("usize"))
        .map(|i| halo_fixture_byte(i, i / usize::try_from(HALF_BYTES).unwrap()))
        .collect();
    opened
        .runtime
        .write(slab.clone(), 0, &expected)
        .expect("sliced-transfer slab write");

    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            HALO_COPY_PTX.as_bytes().to_vec(),
            vec!["produce_halo".to_owned(), "consume_halo".to_owned()],
        ))
        .expect("compile halo fixture module");

    let lane_range = [0u8; 8];
    let slab_origin = [0u8; 16];
    let args = [
        Arg::Buffer {
            id: slab.id,
            offset_bytes: 0,
            span_bytes: TOTAL_BYTES,
        },
        Arg::Bytes(&lane_range),
        Arg::Bytes(&slab_origin),
    ];
    let geom = LaunchGeometry::new([64, 1, 1], [64, 1, 1]);
    let lanes = TOTAL_BYTES / ROW_BYTES;
    // Producer split launch writes each partition's owned 96 MiB share, invalidating the remote
    // worker's 96 MiB halo region.
    opened
        .runtime
        .launch_spanned(
            module,
            "produce_halo",
            &args,
            geom,
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: ROW_BYTES,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                }],
            },
        )
        .expect("producer split launch invalidating remote halos");

    // Consumer split launch reads the full 96 MiB neighbor halo across the cross-node seam: one
    // unsliced 96 MiB peer snapshot would exceed the worker's 64 MiB `max_inflight_bytes` budget
    // ("peer snapshot budget exhausted"), so this only succeeds when the coordinator slices each
    // direction into 3 x 32 MiB `BroadcastPeerRange` transfers.
    opened
        .runtime
        .launch_spanned(
            module,
            "consume_halo",
            &args,
            geom,
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: 0,
                },
                lanes,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: ROW_BYTES,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 2,
                        offset_bytes: 0,
                    },
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: ROW_BYTES,
                        before_bytes: HALF_BYTES,
                        after_bytes: HALF_BYTES,
                        align_units: 1,
                    }),
                }],
            },
        )
        .expect("launch_spanned triggering 96 MiB sliced bidirectional cross-node halo exchange");

    opened.runtime.sync().expect("sync after sliced halo");
    let readback = opened
        .runtime
        .read(slab.clone(), 0, TOTAL_BYTES)
        .expect("sliced-transfer slab readback");
    assert_eq!(readback.len(), expected.len());
    let mismatches = readback
        .iter()
        .enumerate()
        .filter(|(i, byte)| {
            **byte != (expected[(*i + HALF_BYTES as usize) % expected.len()] ^ 0x3c ^ 0xa5)
        })
        .count();
    assert_eq!(
        mismatches, 0,
        "expected zero byte mismatches across 192 MiB slab"
    );

    let stats = opened.runtime.stats();
    let span = stats.span.expect("span stats");
    assert_eq!(
        span.cluster_peer_bytes, TOTAL_BYTES,
        "expected exact 2 x 96 MiB = 192 MiB sliced cross-node mTLS transfer"
    );
    assert_eq!(span.peer_bytes, 0);
    let cluster_stats = stats.cluster.expect("cluster stats");
    assert_eq!(cluster_stats.workers.len(), 2);
    for worker in &cluster_stats.workers {
        assert_eq!(
            worker.peer_sent_bytes, HALF_BYTES,
            "expected each worker to send exactly 96 MiB (3 x 32 MiB slices) over mTLS"
        );
        assert_eq!(
            worker.peer_received_bytes, HALF_BYTES,
            "expected each worker to receive exactly 96 MiB (3 x 32 MiB slices) over mTLS"
        );
    }

    opened.runtime.release(slab).expect("release slab");
    drop(opened);
    for child in worker_children.0.drain(..) {
        let out = child.wait_with_output().expect("wait helper worker");
        assert!(
            out.status.success(),
            "helper worker exited nonzero:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

/// Verify two multi-process worker lifecycle hardening guarantees:
/// 1. Flushing pipelined `write_async` frames followed by an idle pause > `timeout_ms` succeeds
///    cleanly with zero worker EOF/timeout disconnect noise.
/// 2. Killing a remote worker mid-run fails closed promptly without hanging and allows clean
///    teardown of the surviving worker.
#[test]
fn tier1_fake_cuda_write_async_idle_pause_and_midrun_worker_crash_fail_closed() {
    struct ChildGuard(Vec<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");

    let make_cluster = |name: &str, timeout_ms: u64| {
        let (cluster_path, addrs, worker_files) = write_gpu_cluster_config_with_mode(
            dir.path(),
            name,
            "fake-cuda",
            2,
            1,
            4 * 1024 * 1024,
            false,
            false,
        );
        let mut cluster_doc: Value =
            toml::from_str(&fs::read_to_string(&cluster_path).expect("read cluster toml"))
                .expect("parse cluster toml");
        for worker in cluster_doc["workers"]
            .as_array_mut()
            .expect("workers array")
        {
            worker["timeout_ms"] = Value::from(timeout_ms);
        }
        fs::write(
            &cluster_path,
            toml::to_string(&cluster_doc).expect("serialize cluster toml"),
        )
        .expect("write cluster toml");
        for wf in &worker_files {
            let mut w_doc: Value =
                toml::from_str(&fs::read_to_string(wf).expect("read worker toml"))
                    .expect("parse worker toml");
            w_doc["timeout_ms"] = Value::from(timeout_ms);
            fs::write(wf, toml::to_string(&w_doc).expect("serialize worker toml"))
                .expect("write worker toml");
        }
        let children = ChildGuard(
            worker_files
                .into_iter()
                .map(|worker_path| {
                    Command::new(std::env::current_exe().expect("integration test binary"))
                        .env("FABER_TEST_WORKER_CONFIG", &worker_path)
                        .args([
                            "--exact",
                            "cluster_verification_test::helper_cluster_worker_process",
                            "--nocapture",
                        ])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::piped())
                        .spawn()
                        .expect("spawn helper OS worker process")
                })
                .collect(),
        );
        (cluster_path, addrs, children)
    };

    // 1. `write_async` + idle pause (2500 ms) > worker `timeout_ms` (1500 ms) with eof_noise == 0.
    {
        let (cluster_path, addrs, mut workers) = make_cluster("idle_after_write_async.toml", 1500);
        let (mut opened, _receipt) = ClusterTopology::read(&cluster_path)
            .expect("read idle-pause topology")
            .open()
            .expect("open idle-pause cluster");

        let buf = opened
            .runtime
            .alloc_zeroed(4096)
            .expect("alloc buffer for write_async");
        // Send 36 pipelined `write_async` calls (> flush threshold 32) so `Message::Write { ack: false }`
        // frames are actually flushed over TCP to the workers before the idle pause.
        let mut expected = vec![0u8; 36 * 64];
        for i in 0..36usize {
            let byte = u8::try_from((i * 7 + 3) & 0xFF).expect("u8");
            let slice = [byte; 64];
            expected[i * 64..(i + 1) * 64].copy_from_slice(&slice);
            opened
                .runtime
                .write_async(buf.clone(), u64::try_from(i * 64).expect("u64"), &slice)
                .expect("pipelined write_async");
        }

        // Sleep longer than worker `timeout_ms` (2500 ms > 1500 ms).
        std::thread::sleep(std::time::Duration::from_millis(2500));

        let readback = opened
            .runtime
            .read(buf.clone(), 0, u64::try_from(expected.len()).expect("u64"))
            .expect("read after idle pause > timeout_ms must succeed");
        assert_eq!(readback, expected);

        opened.runtime.release(buf).expect("release buf");
        drop(opened);

        let mut eof_noise = 0usize;
        for child in workers.0.drain(..) {
            let out = child.wait_with_output().expect("wait idle worker");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "worker failed after idle pause > timeout_ms:\n{stderr}"
            );
            if stderr.contains("worker channel ended")
                || stderr.contains("unexpected end of file")
                || stderr.contains("Deadline")
            {
                eof_noise += 1;
            }
        }
        assert_eq!(
            eof_noise, 0,
            "expected zero worker EOF/timeout disconnect noise after write_async + idle pause"
        );
        assert_workers_reaped(worker_tmp.path(), &addrs);
    }

    // 2. Mid-run worker crash fails closed promptly without hanging and tears down cleanly.
    {
        let (cluster_path, addrs, mut workers) = make_cluster("midrun_crash.toml", 2500);
        let (mut opened, _receipt) = ClusterTopology::read(&cluster_path)
            .expect("read crash topology")
            .open()
            .expect("open crash cluster");

        let buf = opened
            .runtime
            .alloc_zeroed(1024)
            .expect("alloc buffer before crash");
        opened
            .runtime
            .write(buf.clone(), 0, &[0x42; 128])
            .expect("write before crash");
        opened.runtime.sync().expect("sync before crash");

        // Kill Worker 2's OS process mid-run.
        let mut crashed = workers.0.pop().expect("worker 2 child");
        crashed.kill().expect("kill worker 2 mid-run");
        let _ = crashed.wait();

        let started = std::time::Instant::now();
        let write_err = opened.runtime.write(buf.clone(), 128, &[0x99; 128]);
        let sync_err = opened.runtime.sync();
        assert!(
            write_err.is_err() || sync_err.is_err(),
            "expected operation after mid-run worker crash to fail closed"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "mid-run worker crash hung instead of failing closed promptly ({:?})",
            started.elapsed()
        );

        let teardown_started = std::time::Instant::now();
        drop(opened);
        let survivor = workers
            .0
            .pop()
            .expect("worker 1 child")
            .wait_with_output()
            .expect("wait surviving worker 1");
        assert!(
            teardown_started.elapsed() < std::time::Duration::from_secs(10),
            "teardown after worker crash hung ({:?})",
            teardown_started.elapsed()
        );
        assert!(
            survivor.status.success(),
            "surviving worker 1 failed to shut down cleanly:\n{}",
            String::from_utf8_lossy(&survivor.stderr)
        );
        assert_workers_reaped(worker_tmp.path(), &addrs);
    }
}

/// Verify that a recoverable deferred `AllocZeroed` OOM on a remote worker leaves
/// subsequent `RetireCompleted` barriers and work intact on the same admitted OS worker processes.
#[test]
fn tier1_fake_cuda_retire_completed_after_deferred_alloc_zeroed_oom() {
    struct ChildGuard(Vec<std::process::Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in &mut self.0 {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs, worker_files) = write_gpu_cluster_config_with_mode(
        dir.path(),
        "fake_cuda_2x2_retire_after_oom.toml",
        "fake-cuda",
        2,
        2,
        1024, // coordinator sees 1024 B/partition (2048 B/worker)
        false,
        false,
    );
    // Shrink Worker 1's actual partition 0 budget to 512 B (while keeping Worker 1's total
    // budget equal to 2048 B for admission) so a 768 B deferred `AllocZeroed` passes coordinator
    // pre-checks and triggers a genuine worker-side `FaultCode::Budget`.
    let mut w1_doc: Value =
        toml::from_str(&fs::read_to_string(&worker_files[0]).expect("read w1 toml"))
            .expect("parse w1 toml");
    w1_doc["partitions"][0]["budget_bytes"] = Value::from(512u64);
    w1_doc["partitions"][1]["budget_bytes"] = Value::from(1536u64);
    fs::write(
        &worker_files[0],
        toml::to_string(&w1_doc).expect("serialize w1 toml"),
    )
    .expect("write adjusted w1 toml");

    let mut worker_children = ChildGuard(
        worker_files
            .into_iter()
            .map(|worker_path| {
                Command::new(std::env::current_exe().expect("integration test binary"))
                    .env("FABER_TEST_WORKER_CONFIG", &worker_path)
                    .args([
                        "--exact",
                        "cluster_verification_test::helper_cluster_worker_process",
                        "--nocapture",
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn helper OS worker process")
            })
            .collect(),
    );

    let (mut opened, _receipt) = ClusterTopology::read(&cluster_path)
        .expect("read retire-after-oom topology")
        .open()
        .expect("open 2x2 FakeCuda cluster");

    // 1. Trigger deferred `AllocZeroed` OOM (pipelined on alloc_zeroed, surfaced at sync/read).
    let oversize = opened
        .runtime
        .alloc_zeroed(768)
        .expect("oversize allocation must return a provisional handle");
    let oom_err = opened
        .runtime
        .sync()
        .expect_err("deferred AllocZeroed OOM must surface on sync");
    drop(opened.runtime.release(oversize));
    assert_eq!(oom_err.code, "E_DEVICE_OUT_OF_MEMORY");
    assert!(oom_err.retryable);
    let oom_debug = format!("{oom_err:?}");
    assert!(
        oom_debug.contains("cluster worker 1 out of memory"),
        "expected worker-side FaultCode::Budget from worker 1 OS process, got: {oom_debug}"
    );

    // 2. Continue using the same admitted cluster through enough sync/read cycles to exercise
    //    completion tracking and retirement cleanly without `FaultCode::Dependency`.
    let ok_buf = opened
        .runtime
        .alloc_zeroed(256)
        .expect("post-OOM alloc_zeroed must succeed");
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            b".version 8.0\n.target sm_80\n.visible .entry noop(.param .u64 p0) { ret; }\n"
                .to_vec(),
            vec!["noop".to_owned()],
        ))
        .expect("post-OOM compile must succeed");
    for step in 0u8..16 {
        let payload = [step.wrapping_add(1); 64];
        opened
            .runtime
            .write(ok_buf.clone(), 0, &payload)
            .expect("post-OOM write");
        opened
            .runtime
            .launch(
                module,
                "noop",
                &[Arg::Buffer {
                    id: ok_buf.id,
                    offset_bytes: 0,
                    span_bytes: 256,
                }],
                LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
            )
            .expect("post-OOM launch");
        opened.runtime.sync().expect("post-OOM sync");
        let got = opened
            .runtime
            .read(ok_buf.clone(), 0, 64)
            .expect("post-OOM readback");
        assert_eq!(got, payload);
    }

    // 3. Drive enough completions through the same admitted workers to cross the host-side
    //    completion-retirement threshold, so the quiescent `RetireCompleted` barrier actually
    //    runs on both OS worker processes. The host retires a worker's completion history only
    //    once `COMPLETION_RETIRE_THRESHOLD` (`wire::MAX_COLLECTION_ITEMS / 2` = 8192) unretired
    //    completion IDs accumulate on that worker connection, and each launch or sync on this
    //    2x2 topology reserves exactly two IDs per worker (one per partition). The 16 verify
    //    iterations above therefore top out around 64 IDs per worker and never reach it.
    //    Every drive batch (512 launches + 1 sync) reserves 1026 IDs per worker, so 17 batches
    //    push each worker past `2 * COMPLETION_RETIRE_THRESHOLD` lifetime IDs. That proves both
    //    properties at once: a launch or sync whose reservation crosses the threshold returns
    //    `Ok` only after the worker acknowledged `Message::Retired` with the exact frontier at a
    //    drained barrier, and lifetime reservations beyond `MAX_COLLECTION_ITEMS` (16384) are
    //    accepted only because the barrier drained each worker's completion table. A run where
    //    the barrier never fires instead fails these drives with completion-budget exhaustion,
    //    and a barrier poisoned by an unexecuted OOM-era completion fails with
    //    "completion retirement requires a drained global barrier".
    const DRIVE_BATCHES: u32 = 17;
    const DRIVE_LAUNCHES_PER_BATCH: u32 = 512;
    for batch in 0..DRIVE_BATCHES {
        for drive_step in 0..DRIVE_LAUNCHES_PER_BATCH {
            opened
                .runtime
                .launch(
                    module,
                    "noop",
                    &[Arg::Buffer {
                        id: ok_buf.id,
                        offset_bytes: 0,
                        span_bytes: 256,
                    }],
                    LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
                )
                .unwrap_or_else(|error| {
                    panic!("retirement-drive launch failed (batch {batch}, step {drive_step}): {error:?}")
                });
        }
        opened.runtime.sync().unwrap_or_else(|error| {
            panic!("retirement-drive sync failed (batch {batch}): {error:?}")
        });
    }

    // 4. The retirement barriers drained the worker completion tables, so the OOM episode left
    //    no poisoned dependency behind: ordinary exactness still holds on the same buffers.
    let post_retire_payload = [0xA5u8; 64];
    opened
        .runtime
        .write(ok_buf.clone(), 0, &post_retire_payload)
        .expect("post-retirement write");
    opened
        .runtime
        .launch(
            module,
            "noop",
            &[Arg::Buffer {
                id: ok_buf.id,
                offset_bytes: 0,
                span_bytes: 256,
            }],
            LaunchGeometry::new([1, 1, 1], [32, 1, 1]),
        )
        .expect("post-retirement launch");
    opened.runtime.sync().expect("post-retirement sync");
    let post_retire = opened
        .runtime
        .read(ok_buf.clone(), 0, 64)
        .expect("post-retirement readback");
    assert_eq!(post_retire, post_retire_payload);

    opened.runtime.release(ok_buf).expect("release ok_buf");
    drop(opened);
    for child in worker_children.0.drain(..) {
        let out = child.wait_with_output().expect("wait helper worker");
        assert!(
            out.status.success(),
            "helper worker failed on clean shutdown:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

/// Tier 3 (`verify:cuda`): 2 OS worker processes × 4 CUDA partitions on GPU 0
/// (`device_ordinal = Some(0)`) = 8 global CUDA partitions across 2 isolated CUDA contexts.
#[test]
#[ignore = "requires real NVIDIA CUDA GPU (verify:cuda)"]
fn tier3_cuda_multiprocess_2x4_halo_stencil_exact_parity() {
    if !require_cuda_or_skip() {
        return;
    }
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) = write_gpu_cluster_config(
        dir.path(),
        "cuda_2x4.toml",
        "cuda",
        2,
        4,
        128 * 1024 * 1024,
        true,
    );

    // 1. Run unchanged `corpus/device/c4-ping-pong-halo` against its embedded golden stdout.
    let corpus_pkg = repo_root().join("corpus/device/c4-ping-pong-halo");
    let expected_golden = parse_embedded_stdout_golden(&corpus_pkg.join("src/main.fab"));
    let corpus_out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg(&corpus_pkg)
        .output()
        .expect("run c4-ping-pong-halo on 2x4 CUDA cluster");
    let corpus_stdout = String::from_utf8_lossy(&corpus_out.stdout);
    let corpus_stderr = String::from_utf8_lossy(&corpus_out.stderr);
    assert_eq!(
        corpus_out.status.code(),
        Some(0),
        "c4-ping-pong-halo failed\nstdout:\n{corpus_stdout}\nstderr:\n{corpus_stderr}"
    );
    assert_eq!(
        corpus_stdout.trim_end(),
        expected_golden,
        "c4-ping-pong-halo stdout mismatch on 2x4 multi-process CUDA"
    );
    assert_workers_reaped(worker_tmp.path(), &addrs);

    // 2. Run 3-wave × 8-step clamp+wrap halo stencil (256 elements across 8 CUDA partitions)
    //    verifying exact host-oracle parity (`mismatches=0`), intra-worker D2D (`peer_bytes > 0`),
    //    inter-worker mTLS (`network_bytes > 0`), and async batch pipelining.
    let (cluster_path2, addrs2) = write_gpu_cluster_config(
        dir.path(),
        "cuda_2x4_stencil.toml",
        "cuda",
        2,
        4,
        128 * 1024 * 1024,
        true,
    );
    let halo_pkg = write_halo_stencil_package(dir.path(), "halo-tier3", true);
    let stats_path = dir.path().join("stats_cuda_2x4.json");
    let out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path2)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&halo_pkg)
        .output()
        .expect("run halo stencil on 2x4 CUDA cluster");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "2x4 halo stencil failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("mismatches=\n0"),
        "expected mismatches=0 on 2x4 real CUDA cluster\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["host_engine"], "clif-jit");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 2);
    assert_eq!(stats["partitions"], 8);
    let gpu_launches = stats["device"]["runtime"]["gpu_launch_count"]
        .as_u64()
        .unwrap_or(0);
    let submits = stats["device"]["runtime"]["command_submit_count"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        gpu_launches >= 216 && submits > 0,
        "expected >= 216 CUDA launches across 8 partitions (gpu_launches={gpu_launches}, submits={submits}): {stats_text}"
    );
    let span = &stats["device"]["runtime"]["span"];
    assert_eq!(span["partitions"], 8);
    assert!(
        span["peer_bytes"].as_u64().unwrap_or(0) > 0,
        "expected intra-worker D2D peer_bytes > 0: {stats_text}"
    );
    assert!(
        span["network_bytes"].as_u64().unwrap_or(0) > 0,
        "expected inter-worker mTLS network_bytes > 0: {stats_text}"
    );
    assert_single_module_upload_per_worker(&stats, 2, 8, &stats_text);
    assert_workers_reaped(worker_tmp.path(), &addrs2);
}

/// Tier 3 (`verify:cuda`): 4 OS worker processes × 2 CUDA partitions
/// on GPU 0 (`device_ordinal = Some(0)`) = 8 global CUDA partitions across 4 isolated contexts.
#[test]
#[ignore = "requires real NVIDIA CUDA GPU (verify:cuda)"]
fn tier3_cuda_multiprocess_4x2_owned_slab_gemv_and_lanes_exact_parity() {
    if !require_cuda_or_skip() {
        return;
    }
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");

    // Run owned-slab GEMV + split lane bias + cross-partition reduction across 4x2 CUDA.
    let (cluster_path, addrs) = write_gpu_cluster_config(
        dir.path(),
        "cuda_4x2_gemv.toml",
        "cuda",
        4,
        2,
        128 * 1024 * 1024,
        true,
    );
    let gemv_pkg = write_owned_slab_gemv_package(dir.path(), "gemv-tier3");
    let stats_path = dir.path().join("stats_cuda_4x2.json");
    let out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&gemv_pkg)
        .output()
        .expect("run owned-slab gemv on 4x2 CUDA cluster");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "4x2 owned-slab gemv failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("mismatches=\n0"),
        "expected mismatches=0 on 4x2 real CUDA cluster\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["host_engine"], "clif-jit");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 4);
    assert_eq!(stats["partitions"], 8);
    let gpu_launches = stats["device"]["runtime"]["gpu_launch_count"]
        .as_u64()
        .unwrap_or(0);
    let submits = stats["device"]["runtime"]["command_submit_count"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        gpu_launches > 0 && submits > 0,
        "expected CUDA launches and submits (gpu_launches={gpu_launches}, submits={submits}): {stats_text}"
    );
    let span = &stats["device"]["runtime"]["span"];
    assert_eq!(span["partitions"], 8);
    assert!(
        span["peer_bytes"].as_u64().unwrap_or(0) > 0,
        "expected intra-worker D2D peer_bytes > 0: {stats_text}"
    );
    assert!(
        span["network_bytes"].as_u64().unwrap_or(0) > 0,
        "expected inter-worker mTLS network_bytes > 0: {stats_text}"
    );
    assert_single_module_upload_per_worker(&stats, 4, 8, &stats_text);
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

/// Tier 3 (`verify:cuda`): unchanged multi-GPU workloads from
/// `faberlang/proof` (`nvlink-stencil`, `fusion-containment`, `exl3-trellis-slab`) executed across
/// 2 OS worker processes × 4 CUDA partitions on GPU 0 = 8 global CUDA partitions.
#[test]
#[ignore = "requires real NVIDIA CUDA GPU (verify:cuda)"]
fn tier3_cuda_multiprocess_proof_workloads_exact_parity() {
    if !require_cuda_or_skip() {
        return;
    }
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let proof_repo = locate_or_clone_public_repo("FABER_PROOF_REPO", "proof", dir.path());
    let library_home = if let Ok(explicit) = std::env::var("FABER_LIBRARY_HOME") {
        PathBuf::from(explicit)
    } else {
        let gradus_repo = locate_or_clone_public_repo("FABER_GRADUS_REPO", "gradus", dir.path());
        gradus_repo
            .parent()
            .expect("gradus checkout has parent directory")
            .to_path_buf()
    };

    // 1. Unchanged `simulations/nvlink-stencil/smoke` (64 × 65,536 FP64 cells, 21 seam checks).
    let (nv_cluster, nv_addrs) = write_gpu_cluster_config(
        dir.path(),
        "cuda_2x4_nvlink_stencil.toml",
        "cuda",
        2,
        4,
        256 * 1024 * 1024,
        true,
    );
    let nv_stats_path = dir.path().join("stats_nvlink_stencil.json");
    let nv_pkg = proof_repo.join("simulations/nvlink-stencil/smoke");
    let nv_out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&nv_cluster)
        .arg("--stats-file")
        .arg(&nv_stats_path)
        .arg(&nv_pkg)
        .output()
        .expect("run nvlink-stencil smoke on 2x4 CUDA cluster");
    let nv_stdout = String::from_utf8_lossy(&nv_out.stdout);
    let nv_stderr = String::from_utf8_lossy(&nv_out.stderr);
    assert_eq!(
        nv_out.status.code(),
        Some(0),
        "nvlink-stencil smoke failed\nstdout:\n{nv_stdout}\nstderr:\n{nv_stderr}"
    );
    assert!(
        nv_stdout.contains("nvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0"),
        "nvlink-stencil smoke parity mismatch\nstdout:\n{nv_stdout}\nstderr:\n{nv_stderr}"
    );
    let nv_stats_text = fs::read_to_string(&nv_stats_path).expect("read nvlink stats");
    let nv_stats: Value = serde_json::from_str(&nv_stats_text).expect("parse nvlink stats");
    assert_eq!(nv_stats["kernel_engine"], "cuda-cluster");
    assert_eq!(nv_stats["workers"], 2);
    assert_eq!(nv_stats["partitions"], 8);
    assert!(
        nv_stats["device"]["runtime"]["span"]["network_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected cross-worker halo traffic in nvlink-stencil: {nv_stats_text}"
    );
    assert_single_module_upload_per_worker(&nv_stats, 2, 8, &nv_stats_text);
    assert_workers_reaped(worker_tmp.path(), &nv_addrs);

    // 2. Unchanged `simulations/fusion-containment/smoke` (5 device kernels, 256 particles).
    let (fu_cluster, fu_addrs) = write_gpu_cluster_config(
        dir.path(),
        "cuda_2x4_fusion.toml",
        "cuda",
        2,
        4,
        128 * 1024 * 1024,
        true,
    );
    let fu_stats_path = dir.path().join("stats_fusion.json");
    let fu_pkg = proof_repo.join("simulations/fusion-containment/smoke");
    let fu_out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&fu_cluster)
        .arg("--stats-file")
        .arg(&fu_stats_path)
        .arg(&fu_pkg)
        .output()
        .expect("run fusion-containment smoke on 2x4 CUDA cluster");
    let fu_stdout = String::from_utf8_lossy(&fu_out.stdout);
    let fu_stderr = String::from_utf8_lossy(&fu_out.stderr);
    assert_eq!(
        fu_out.status.code(),
        Some(0),
        "fusion-containment smoke failed\nstdout:\n{fu_stdout}\nstderr:\n{fu_stderr}"
    );
    assert!(
        fu_stdout.contains("fusion_smoke,pop,256,census,252,2,1,1,0,steps,8183,e_ok,1"),
        "fusion-containment smoke parity mismatch\nstdout:\n{fu_stdout}\nstderr:\n{fu_stderr}"
    );
    let fu_stats_text = fs::read_to_string(&fu_stats_path).expect("read fusion stats");
    let fu_stats: Value = serde_json::from_str(&fu_stats_text).expect("parse fusion stats");
    assert_eq!(fu_stats["kernel_engine"], "cuda-cluster");
    assert_single_module_upload_per_worker(&fu_stats, 2, 8, &fu_stats_text);
    assert_workers_reaped(worker_tmp.path(), &fu_addrs);

    // 3. Unchanged `inference/exl3-trellis-slab/main.fab` (1 pass, 1024 rows, 1 layer, 23 seams).
    let (exl3_cluster, exl3_addrs) = write_gpu_cluster_config(
        dir.path(),
        "cuda_2x4_exl3.toml",
        "cuda",
        2,
        4,
        128 * 1024 * 1024,
        true,
    );
    let exl3_stats_path = dir.path().join("stats_exl3.json");
    let exl3_entry = proof_repo.join("inference/exl3-trellis-slab/main.fab");
    let exl3_out = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&exl3_cluster)
        .arg("--library-home")
        .arg(&library_home)
        .arg("--stats-file")
        .arg(&exl3_stats_path)
        .arg(&exl3_entry)
        .args(["--", "1", "1024", "1"])
        .output()
        .expect("run exl3-trellis-slab on 2x4 CUDA cluster");
    let exl3_stdout = String::from_utf8_lossy(&exl3_out.stdout);
    let exl3_stderr = String::from_utf8_lossy(&exl3_out.stderr);
    assert_eq!(
        exl3_out.status.code(),
        Some(0),
        "exl3-trellis-slab failed\nstdout:\n{exl3_stdout}\nstderr:\n{exl3_stderr}"
    );
    assert!(
        exl3_stdout.contains("mismatches 0"),
        "exl3-trellis-slab parity mismatch\nstdout:\n{exl3_stdout}\nstderr:\n{exl3_stderr}"
    );
    let exl3_stats_text = fs::read_to_string(&exl3_stats_path).expect("read exl3 stats");
    let exl3_stats: Value = serde_json::from_str(&exl3_stats_text).expect("parse exl3 stats");
    assert_eq!(exl3_stats["kernel_engine"], "cuda-cluster");
    assert_single_module_upload_per_worker(&exl3_stats, 2, 8, &exl3_stats_text);
    assert_workers_reaped(worker_tmp.path(), &exl3_addrs);
}
