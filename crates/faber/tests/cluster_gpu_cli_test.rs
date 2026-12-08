#![cfg(all(feature = "run", feature = "device-runtime"))]

//! End-to-end CLI tests for `faber run --cluster <gpu-topology>` over `clif-jit`.

use radix_device_cluster::Digest;
use serde_json::Value;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

fn free_loopback_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let addr = listener.local_addr().expect("local addr").to_string();
    drop(listener);
    addr
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../radix-device-cluster/tests/fixtures")
}

fn sha256_bytes_array(path: &Path) -> Value {
    let digest = Digest::of(&fs::read(path).expect("read fixture cert"));
    Value::Array(digest.0.into_iter().map(Value::from).collect())
}

fn write_cluster_config(
    dir: &Path,
    filename: &str,
    device: &str,
    spawn_local: bool,
) -> (PathBuf, Vec<String>) {
    write_cluster_config_with_budget(dir, filename, device, spawn_local, 1_048_576)
}

fn write_cluster_config_with_budget(
    dir: &Path,
    filename: &str,
    device: &str,
    spawn_local: bool,
    budget_bytes: u64,
) -> (PathBuf, Vec<String>) {
    let fixtures = fixture_dir();
    let ca = fixtures.join("ca.cert.der");
    let coord_cert = fixtures.join("coordinator.cert.der");
    let coord_key = fixtures.join("coordinator.key.der");
    let w1_cert = fixtures.join("worker.cert.der");
    let w1_key = fixtures.join("worker.key.der");
    let w2_cert = fixtures.join("worker2.cert.der");
    let w2_key = fixtures.join("worker2.key.der");

    let w1_addr = free_loopback_addr();
    let w2_addr = free_loopback_addr();

    let members = serde_json::json!([
        {
            "worker": 0,
            "incarnation": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "endpoint": "",
            "certificate_sha256": sha256_bytes_array(&coord_cert)
        },
        {
            "worker": 1,
            "incarnation": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "endpoint": w1_addr,
            "certificate_sha256": sha256_bytes_array(&w1_cert)
        },
        {
            "worker": 2,
            "incarnation": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            "endpoint": w2_addr,
            "certificate_sha256": sha256_bytes_array(&w2_cert)
        }
    ]);
    let threads = if device == "cpu" { 1 } else { 0 };
    let make_parts = |base: u32| -> Value {
        if device == "cpu" {
            serde_json::json!([
                { "id": base, "threads": threads, "budget_bytes": budget_bytes },
                { "id": base + 1, "threads": threads, "budget_bytes": budget_bytes }
            ])
        } else {
            serde_json::json!([
                { "id": base, "threads": threads, "budget_bytes": budget_bytes, "device_ordinal": 0 },
                { "id": base + 1, "threads": threads, "budget_bytes": budget_bytes, "device_ordinal": 1 }
            ])
        }
    };

    let config = serde_json::json!({
        "coordinator": {
            "certificate": coord_cert,
            "key": coord_key,
            "ca": ca
        },
        "spawn_local": spawn_local,
        "local": false,
        "workers": [
            {
                "job": [42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42],
                "session": [99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                "worker": 1,
                "incarnation": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "endpoint": w1_addr,
                "device": device,
                "partitions": make_parts(0),
                "identity": {
                    "certificate": w1_cert,
                    "key": w1_key,
                    "ca": ca
                },
                "members": members,
                "allow_non_loopback": false,
                "timeout_ms": 15_000
            },
            {
                "job": [42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42],
                "session": [99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                "worker": 2,
                "incarnation": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                "endpoint": w2_addr,
                "device": device,
                "partitions": make_parts(2),
                "identity": {
                    "certificate": w2_cert,
                    "key": w2_key,
                    "ca": ca
                },
                "members": members,
                "allow_non_loopback": false,
                "timeout_ms": 15_000
            }
        ]
    });

    let path = dir.join(filename);
    if path.extension().is_some_and(|ext| ext == "toml") {
        let toml_text = toml::to_string(&config).expect("serialize cluster config to toml");
        fs::write(&path, toml_text).expect("write cluster toml");
    } else {
        fs::write(&path, serde_json::to_vec_pretty(&config).expect("json"))
            .expect("write cluster json");
    }
    (path, vec![w1_addr, w2_addr])
}

fn write_kernel_package(dir: &Path, main_prefix: &str) -> PathBuf {
    let pkg = dir.join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        pkg.join("faber.toml"),
        r#"[package]
name = "cluster-gpu-cli"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("main.fab"),
        format!(
            r#"@ public
kernel scale_vec(tf32[1024] a, tf32[1024] b) → tf32[1024] {{
    return a + b
}}

@ public
kernel cross_sum(tf32[1024] x) → f32 {{
    return x.sum()
}}

main {{
    {main_prefix}
    let tf32[1024] a ← tf32[1024] {{}}
    let tf32[1024] b ← tf32[1024] {{}}
    let tf32[1024] out ← scale_vec(a, b)
    let f32 total ← cross_sum(out)
    if total ≽ 0.0 or total ≺ 0.0 {{
        print "done"
    }}
}}
"#
        ),
    )
    .expect("write main.fab");
    pkg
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
        "expected spawned worker tempdirs to be cleaned up on exit, found: {leaked:?}"
    );
    for addr in addrs {
        let rebound = TcpListener::bind(addr);
        assert!(
            rebound.is_ok(),
            "worker port {addr} remained bound after faber exit: {rebound:?}"
        );
    }
}

#[test]
fn gpu_cluster_fake_cuda_runs_on_clif_jit_emits_cuda_cluster_stats_and_reaps_workers() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) =
        write_cluster_config(dir.path(), "fake_cuda.toml", "fake-cuda", true);
    let pkg = write_kernel_package(dir.path(), "");
    let stats_path = dir.path().join("stats.json");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&pkg)
        .output()
        .expect("run faber");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("done"),
        "expected program output in stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("ENGINE001"),
        "GPU cluster must not trigger legacy ENGINE001 refusal:\n{stderr}"
    );
    assert!(
        stderr.contains("engine: clif-jit"),
        "expected clif-jit host banner:\n{stderr}"
    );
    assert!(
        stderr.contains("kernels: cuda-cluster, 2 workers, 4 partitions"),
        "expected cuda-cluster kernel banner:\n{stderr}"
    );

    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["host_engine"], "clif-jit");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 2);
    assert_eq!(stats["partitions"], 4);
    assert!(
        stats["device"]["runtime"]["gpu_launch_count"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected non-zero gpu_launch_count in stats: {stats_text}"
    );
    assert!(
        stats["device"]["runtime"]["command_submit_count"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected non-zero command_submit_count in stats: {stats_text}"
    );
    assert_eq!(stats["device"]["runtime"]["span"]["partitions"], 4);
    assert!(
        stats["device"]["runtime"]["span"]["network_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected cross-worker network_bytes > 0 in stats: {stats_text}"
    );

    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn gpu_cluster_device_failure_reaps_spawned_workers() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    // Tiny per-partition budget forces a real E_DEVICE_* budget fault during kernel execution
    // after both local worker processes have spawned and admitted.
    let (cluster_path, addrs) =
        write_cluster_config_with_budget(dir.path(), "tiny_budget.toml", "fake-cuda", true, 32);
    let pkg = write_kernel_package(dir.path(), "");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg(&pkg)
        .output()
        .expect("run faber");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "expected nonzero exit on worker budget fault\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("done"),
        "failing kernel must not complete:\n{stdout}"
    );
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn gpu_cluster_host_runtime_trap_reaps_spawned_workers() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) =
        write_cluster_config(dir.path(), "host_trap.toml", "fake-cuda", true);
    // Launch on the admitted cluster first, then trigger a direct host runtime trap
    // (`__faber_clif_v1_trap` via out-of-bounds list index) that exits without returning
    // to `run_image_with_entry_policy`.
    let pkg = dir.path().join("trap_pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create trap pkg src");
    fs::write(
        pkg.join("faber.toml"),
        r#"[package]
name = "cluster-host-trap"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write trap manifest");
    fs::write(
        src.join("main.fab"),
        r#"@ public
kernel scale_vec(tf32[1024] a, tf32[1024] b) → tf32[1024] {
    return a + b
}

main {
    let tf32[1024] a ← tf32[1024] {}
    let tf32[1024] b ← tf32[1024] {}
    let tf32[1024] out ← scale_vec(a, b)
    let f32 first ← out[[0]]
    if first ≽ 0.0 or first ≺ 0.0 {
        let list<int> xs ← [10, 20, 30]
        mut int bad ← 9
        print xs[bad]
    }
    print "SHOULD_NOT_REACH"
}
"#,
    )
    .expect("write trap main.fab");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--cluster"])
        .arg(&cluster_path)
        .arg(&pkg)
        .output()
        .expect("run faber");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "expected nonzero exit on host runtime trap\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("SHOULD_NOT_REACH"),
        "trap must abort before trailing print:\n{stdout}"
    );
    assert!(
        stderr.contains("ERR019"),
        "expected direct host runtime trap (ERR019) in stderr:\n{stderr}"
    );
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn gpu_cluster_matching_explicit_device_and_partitions_succeeds() {
    let dir = tempfile::tempdir().expect("scratch");
    let worker_tmp = tempfile::tempdir().expect("worker tmp");
    let (cluster_path, addrs) =
        write_cluster_config(dir.path(), "fake_cuda.json", "fake-cuda", true);
    let pkg = write_kernel_package(dir.path(), "");

    let output = faber()
        .env("TMPDIR", worker_tmp.path())
        .args(["run", "--device", "cuda", "--partitions", "4", "--cluster"])
        .arg(&cluster_path)
        .arg(&pkg)
        .output()
        .expect("run faber");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("done"), "stdout:\n{stdout}");
    assert_workers_reaped(worker_tmp.path(), &addrs);
}

#[test]
fn gpu_cluster_mismatched_flags_and_cpu_cluster_fail_closed_before_execution() {
    let dir = tempfile::tempdir().expect("scratch");
    let (gpu_cluster, _) = write_cluster_config(dir.path(), "fake_cuda.toml", "fake-cuda", false);
    let (cpu_cluster, _) = write_cluster_config(dir.path(), "cpu.toml", "cpu", false);
    let pkg = write_kernel_package(dir.path(), "print \"SHOULD_NOT_RUN\"");

    let cases: &[(&[&str], &Path, i32, &str)] = &[
        (
            &["--device", "metal"],
            &gpu_cluster,
            64,
            "E_CLUSTER_DEVICE_MISMATCH",
        ),
        (
            &["--device", "cpu"],
            &gpu_cluster,
            64,
            "E_CLUSTER_DEVICE_MISMATCH",
        ),
        (
            &["--partitions", "2"],
            &gpu_cluster,
            64,
            "E_CLUSTER_PARTITIONS_MISMATCH",
        ),
        (&["--threads", "2"], &gpu_cluster, 64, "E_CLUSTER_THREADS"),
        (
            &["--target", "python"],
            &gpu_cluster,
            64,
            "E_CLUSTER_TARGET",
        ),
        (&[], &cpu_cluster, 69, "E0051"),
    ];

    for (extra_args, cluster_path, expected_exit, expected_stderr) in cases {
        let output = faber()
            .arg("run")
            .args(*extra_args)
            .arg("--cluster")
            .arg(cluster_path)
            .arg(&pkg)
            .output()
            .expect("run faber");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(*expected_exit),
            "case {extra_args:?} expected exit {expected_exit}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            !stdout.contains("SHOULD_NOT_RUN"),
            "case {extra_args:?} executed program code before failing closed:\n{stdout}"
        );
        assert!(
            stderr.contains(expected_stderr),
            "case {extra_args:?} expected `{expected_stderr}` in stderr:\n{stderr}"
        );
    }
}
