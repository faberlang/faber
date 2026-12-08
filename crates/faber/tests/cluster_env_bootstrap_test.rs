#![cfg(all(feature = "run", feature = "device-runtime"))]

//! Multi-process end-to-end tests for `--cluster env` and `faber worker --join` (#12458).

use serde_json::Value;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

fn free_loopback_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let port = listener.local_addr().expect("local addr").port();
    drop(listener);
    port
}

fn write_halo_package(dir: &Path, name: &str) -> PathBuf {
    let pkg = dir.join(name);
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create package src");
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
    .expect("write manifest");
    fs::write(
        src.join("main.fab"),
        r#"import from "norma:console"

@ public
kernel smooth<size N>(tensor<f32, [N]> a, mut tensor<f32, [N]> b) → void {
    for from a at [i] thread lane let center {
        let tensor<f32, [N]> left ← a.shift([-1]).edge<clamp>()
        let tensor<f32, [N]> right ← a.shift([1]).edge<clamp>()
        b[[i]] ← left[[i]] + center + right[[i]]
    }
}

main {
    const size N = 128
    mut tensor<f32, [size N]> a ← tf32[size N] {}
    mut tensor<f32, [size N]> b ← tf32[size N] {}
    for exclusive 4 {
        smooth(a, mut b)
        smooth(b, mut a)
    }
    let f32 sample ← a[[0]]
    if sample ≽ 0.0 or sample ≺ 0.0 {
        console.print("env-cluster-ok")
    }
}
"#,
    )
    .expect("write main.fab");
    pkg
}

struct ChildGuard(Vec<Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[test]
fn env_bootstrap_two_node_fake_cuda_executes_kernels_end_to_end() {
    let dir = tempfile::tempdir().expect("scratch");
    let isolated_tmp = tempfile::tempdir().expect("isolated tmp");
    let pkg = write_halo_package(dir.path(), "env-halo");
    let stats_path = dir.path().join("stats_env.json");
    let token_secret = "faber-secret-bootstrap-token-9f8e7d6c";
    let token_file = dir.path().join("cluster.token");
    fs::write(&token_file, format!("{token_secret}\n")).expect("write token file");

    let master_port = free_loopback_port();
    let worker_port = free_loopback_port();
    let master_endpoint = format!("127.0.0.1:{master_port}");
    let worker_bind = format!("127.0.0.1:{worker_port}");

    // Start remote rank-1 worker slightly before or concurrently with Node 0 coordinator.
    let worker_child = faber()
        .env("TMPDIR", isolated_tmp.path())
        .env("NODE_RANK", "1")
        .args([
            "worker",
            "--join",
            &master_endpoint,
            "--device",
            "fake-cuda",
            "--bind",
            &worker_bind,
            "--local-partitions",
            "2",
            "--join-timeout-ms",
            "20000",
            "--partition-budget-bytes",
            "2097152",
            "--token-file",
        ])
        .arg(&token_file)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rank-1 worker --join");
    let mut guard = ChildGuard(vec![worker_child]);

    // Run Node 0 coordinator with `--cluster env` (co-locates worker 1 with 2 FakeCuda partitions).
    let coord_out = faber()
        .env("TMPDIR", isolated_tmp.path())
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", master_port.to_string())
        .env("NODE_RANK", "0")
        .env("NUM_NODES", "2")
        .env("NUM_TRAINERS", "2")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
            "--join-timeout-ms",
            "20000",
            "--partition-budget-bytes",
            "2097152",
            "--token-file",
        ])
        .arg(&token_file)
        .arg("--stats-file")
        .arg(&stats_path)
        .arg(&pkg)
        .output()
        .expect("run coordinator with --cluster env");

    let worker_out = guard
        .0
        .pop()
        .expect("worker child")
        .wait_with_output()
        .expect("wait for rank-1 worker exit");

    let coord_stdout = String::from_utf8_lossy(&coord_out.stdout);
    let coord_stderr = String::from_utf8_lossy(&coord_out.stderr);
    let worker_stdout = String::from_utf8_lossy(&worker_out.stdout);
    let worker_stderr = String::from_utf8_lossy(&worker_out.stderr);

    assert_eq!(
        coord_out.status.code(),
        Some(0),
        "coordinator failed\nstdout:\n{coord_stdout}\nstderr:\n{coord_stderr}\nworker stderr:\n{worker_stderr}"
    );
    assert_eq!(
        worker_out.status.code(),
        Some(0),
        "rank-1 worker failed\nstdout:\n{worker_stdout}\nstderr:\n{worker_stderr}"
    );
    assert!(
        coord_stdout.contains("env-cluster-ok"),
        "expected env-cluster-ok\nstdout:\n{coord_stdout}"
    );
    assert!(
        coord_stderr.contains("kernels: cuda-cluster, 2 workers, 4 partitions"),
        "expected 2-worker 4-partition cuda-cluster banner:\n{coord_stderr}"
    );

    // Bootstrap secret must never appear in stdout or stderr of either process.
    for (label, text) in [
        ("coord stdout", coord_stdout.as_ref()),
        ("coord stderr", coord_stderr.as_ref()),
        ("worker stdout", worker_stdout.as_ref()),
        ("worker stderr", worker_stderr.as_ref()),
    ] {
        assert!(
            !text.contains(token_secret),
            "secret bootstrap token leaked into {label}"
        );
    }

    // Verify stats telemetry: 2 workers, 4 partitions, both intra-node peer and cross-node mTLS.
    let stats_text = fs::read_to_string(&stats_path).expect("read stats file");
    let stats: Value = serde_json::from_str(&stats_text).expect("parse stats json");
    assert_eq!(stats["host_engine"], "clif-jit");
    assert_eq!(stats["kernel_engine"], "cuda-cluster");
    assert_eq!(stats["workers"], 2);
    assert_eq!(stats["partitions"], 4);
    assert!(
        stats["device"]["runtime"]["span"]["peer_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected intra-worker peer_bytes > 0: {stats_text}"
    );
    assert!(
        stats["device"]["runtime"]["span"]["network_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected inter-worker mTLS network_bytes > 0: {stats_text}"
    );
    let cluster_workers = stats["device"]["cluster"]["workers"]
        .as_array()
        .expect("cluster workers telemetry");
    assert_eq!(cluster_workers.len(), 2);
    for worker in cluster_workers {
        assert_eq!(worker["module_uploads"], 1);
        assert!(worker["artifact_bytes"].as_u64().unwrap_or(0) > 0);
    }

    // Zero ephemeral private-key or cert files written to TMPDIR; ports must be free.
    let leaked_files: Vec<_> = fs::read_dir(isolated_tmp.path())
        .expect("read isolated tmp")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    assert!(
        leaked_files.is_empty(),
        "expected zero temporary key/config files in TMPDIR, found: {leaked_files:?}"
    );
    assert!(TcpListener::bind(&master_endpoint).is_ok());
    assert!(TcpListener::bind(&worker_bind).is_ok());
}

#[test]
fn env_bootstrap_rejects_missing_and_wrong_token_fail_closed() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = write_halo_package(dir.path(), "env-auth-fail");

    // 1. Missing `--token-file` on coordinator fails closed immediately.
    let port = free_loopback_port();
    let missing_coord = faber()
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", port.to_string())
        .env("NODE_RANK", "0")
        .env("NUM_NODES", "2")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
        ])
        .arg(&pkg)
        .output()
        .expect("run coordinator without token file");
    assert_ne!(missing_coord.status.code(), Some(0));

    // 2. Missing `--token-file` on worker --join fails closed immediately.
    let missing_worker = faber()
        .args([
            "worker",
            "--join",
            &format!("127.0.0.1:{port}"),
            "--device",
            "fake-cuda",
        ])
        .output()
        .expect("run worker without token file");
    assert_ne!(missing_worker.status.code(), Some(0));

    // 3. Wrong token on worker --join is rejected by coordinator without cert issuance,
    //    and both processes exit cleanly without leaking either secret.
    let auth_port = free_loopback_port();
    let auth_endpoint = format!("127.0.0.1:{auth_port}");
    let coord_secret = "coord-secret-alpha-111";
    let wrong_secret = "worker-secret-beta-222";
    let coord_token_file = dir.path().join("coord.token");
    let wrong_token_file = dir.path().join("wrong.token");
    fs::write(&coord_token_file, format!("{coord_secret}\n")).expect("write coord token");
    fs::write(&wrong_token_file, format!("{wrong_secret}\n")).expect("write wrong token");

    let bad_worker = faber()
        .env("NODE_RANK", "1")
        .args([
            "worker",
            "--join",
            &auth_endpoint,
            "--device",
            "fake-cuda",
            "--join-timeout-ms",
            "2500",
            "--token-file",
        ])
        .arg(&wrong_token_file)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bad-token worker");
    let mut guard = ChildGuard(vec![bad_worker]);

    let coord_out = faber()
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", auth_port.to_string())
        .env("NODE_RANK", "0")
        .env("NUM_NODES", "2")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
            "--join-timeout-ms",
            "1500",
            "--token-file",
        ])
        .arg(&coord_token_file)
        .arg(&pkg)
        .output()
        .expect("run coordinator expecting auth rejection");

    let worker_out = guard
        .0
        .pop()
        .expect("bad worker")
        .wait_with_output()
        .expect("wait bad worker");

    assert_ne!(coord_out.status.code(), Some(0));
    assert_ne!(worker_out.status.code(), Some(0));
    let coord_stderr = String::from_utf8_lossy(&coord_out.stderr);
    let worker_stderr = String::from_utf8_lossy(&worker_out.stderr);
    assert!(!coord_stderr.contains(coord_secret));
    assert!(!coord_stderr.contains(wrong_secret));
    assert!(!worker_stderr.contains(coord_secret));
    assert!(!worker_stderr.contains(wrong_secret));
    assert!(TcpListener::bind(&auth_endpoint).is_ok());
}

#[test]
fn env_bootstrap_partial_nodes_timeout_cleanly_and_nonzero_rank_is_refused() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = write_halo_package(dir.path(), "env-timeout");
    let token = "partial-timeout-token";
    let token_file = dir.path().join("partial.token");
    fs::write(&token_file, format!("{token}\n")).expect("write partial token file");

    // 1. Non-zero NODE_RANK on `faber run --cluster env` fails closed immediately.
    let bad_rank_port = free_loopback_port();
    let bad_rank = faber()
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", bad_rank_port.to_string())
        .env("NODE_RANK", "1")
        .env("NUM_NODES", "2")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
            "--token-file",
        ])
        .arg(&token_file)
        .arg(&pkg)
        .output()
        .expect("run coordinator with NODE_RANK=1");
    assert_ne!(bad_rank.status.code(), Some(0));
    let bad_rank_stderr = String::from_utf8_lossy(&bad_rank.stderr);
    assert!(
        bad_rank_stderr.contains("worker --join"),
        "expected guidance to use worker --join:\n{bad_rank_stderr}"
    );

    // 2. NUM_NODES=3 with only 1 remote worker joining: coordinator times out cleanly,
    //    notifies the waiting worker with rejection, and neither hangs nor leaks ports.
    let rdv_port = free_loopback_port();
    let worker_port = free_loopback_port();
    let rdv_endpoint = format!("127.0.0.1:{rdv_port}");
    let worker_bind = format!("127.0.0.1:{worker_port}");

    let waiting_worker = faber()
        .env("NODE_RANK", "1")
        .args([
            "worker",
            "--join",
            &rdv_endpoint,
            "--device",
            "fake-cuda",
            "--bind",
            &worker_bind,
            "--join-timeout-ms",
            "5000",
            "--token-file",
        ])
        .arg(&token_file)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn waiting rank-1 worker");
    let mut guard = ChildGuard(vec![waiting_worker]);

    let coord_out = faber()
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", rdv_port.to_string())
        .env("NODE_RANK", "0")
        .env("NUM_NODES", "3")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
            "--join-timeout-ms",
            "1500",
            "--token-file",
        ])
        .arg(&token_file)
        .arg(&pkg)
        .output()
        .expect("run coordinator expecting partial-node timeout");

    let worker_out = guard
        .0
        .pop()
        .expect("waiting worker")
        .wait_with_output()
        .expect("wait for waiting worker rejection");

    assert_ne!(coord_out.status.code(), Some(0));
    assert_ne!(worker_out.status.code(), Some(0));
    let coord_stderr = String::from_utf8_lossy(&coord_out.stderr);
    let worker_stderr = String::from_utf8_lossy(&worker_out.stderr);
    assert!(
        coord_stderr.contains("timed out"),
        "expected rendezvous timeout diagnostic:\n{coord_stderr}"
    );
    assert!(
        worker_stderr.contains("timed out") || worker_stderr.contains("rejected"),
        "expected waiting worker rejection diagnostic:\n{worker_stderr}"
    );
    assert!(TcpListener::bind(&rdv_endpoint).is_ok());
    assert!(TcpListener::bind(&worker_bind).is_ok());
}

#[test]
fn env_bootstrap_wildcard_bind_advertises_routable_address_not_unspecified() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = write_halo_package(dir.path(), "env-wildcard-bind");
    let token_file = dir.path().join("wildcard.token");
    fs::write(&token_file, "wildcard-bind-secret-token\n").expect("write wildcard token");
    let master_port = free_loopback_port();
    let master_endpoint = format!("127.0.0.1:{master_port}");

    // Bind worker with wildcard `0.0.0.0:0`: it must advertise the routable `127.0.0.1:<port>`
    // facing the coordinator rather than `0.0.0.0:<port>`, so mTLS SAN verification and admission
    // succeed cleanly.
    let worker_child = faber()
        .env("NODE_RANK", "1")
        .args([
            "worker",
            "--join",
            &master_endpoint,
            "--device",
            "fake-cuda",
            "--bind",
            "0.0.0.0:0",
            "--local-partitions",
            "2",
            "--join-timeout-ms",
            "20000",
            "--partition-budget-bytes",
            "2097152",
            "--token-file",
        ])
        .arg(&token_file)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn wildcard-bind worker");
    let mut guard = ChildGuard(vec![worker_child]);

    let coord_out = faber()
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", master_port.to_string())
        .env("NODE_RANK", "0")
        .env("NUM_NODES", "2")
        .env("NUM_TRAINERS", "2")
        .args([
            "run",
            "--device",
            "cuda",
            "--cluster",
            "env",
            "--cluster-device",
            "fake-cuda",
            "--join-timeout-ms",
            "20000",
            "--partition-budget-bytes",
            "2097152",
            "--token-file",
        ])
        .arg(&token_file)
        .arg(&pkg)
        .output()
        .expect("run coordinator against wildcard-bound worker");

    let worker_out = guard
        .0
        .pop()
        .expect("worker child")
        .wait_with_output()
        .expect("wait wildcard worker");

    assert_eq!(
        coord_out.status.code(),
        Some(0),
        "coordinator failed against wildcard-bound worker:\nstdout:\n{}\nstderr:\n{}\nworker stderr:\n{}",
        String::from_utf8_lossy(&coord_out.stdout),
        String::from_utf8_lossy(&coord_out.stderr),
        String::from_utf8_lossy(&worker_out.stderr),
    );
    assert_eq!(worker_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&coord_out.stdout).contains("env-cluster-ok"));
}
