//! Dispatch-level integration tests for the external `faber-device-*` plugin seam.
//!
//! Verifies that public `faber` hands off device, cluster, worker, and kernel-inspection
//! commands verbatim at the command boundary and fails closed with `UNAVAILABLE` (69)
//! when no device plugin is installed.

#![cfg(all(unix, feature = "run"))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn write_executable(dir: &Path, name: &str, script: &str) -> PathBuf {
    fs::create_dir_all(dir).expect("create plugin dir");
    let path = dir.join(name);
    fs::write(&path, script).expect("write fake plugin");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755))
        .expect("mark fake plugin executable");
    path
}

/// Copy `faber` into a fresh directory with no sibling `faber-device-*` executables so tests
/// control plugin discovery exclusively via `HOME` and `PATH`.
fn isolated_faber_copy(root: &Path) -> PathBuf {
    let bin_dir = root.join("isolated-bin");
    fs::create_dir_all(&bin_dir).expect("create isolated bin dir");
    let dst = bin_dir.join(format!("faber{}", std::env::consts::EXE_SUFFIX));
    fs::copy(env!("CARGO_BIN_EXE_faber"), &dst).expect("copy faber binary");
    dst
}

#[test]
fn run_device_metal_forwards_exact_raw_args_and_streams_to_backend_plugin() {
    let root = tempfile::tempdir().expect("tempdir");
    let faber = isolated_faber_copy(root.path());
    let home = root.path().join("home");
    let devices = home.join(".faber/devices");
    write_executable(
        &devices,
        "faber-device-metal",
        concat!(
            "#!/bin/sh\n",
            "printf 'stdout-plugin:%s\\n' \"$*\"\n",
            "printf 'stderr-plugin:metal\\n' >&2\n",
            "for arg in \"$@\"; do printf 'ARG:%s\\n' \"$arg\"; done\n",
            "exit 17\n",
        ),
    );

    let output = Command::new(&faber)
        .args(["run", "--device", "metal", "foo.fab", "--", "bar", "baz"])
        .env("HOME", &home)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber");

    assert_eq!(output.status.code(), Some(17));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stdout
            .contains("ARG:run\nARG:--device\nARG:metal\nARG:foo.fab\nARG:--\nARG:bar\nARG:baz\n"),
        "expected exact forwarded raw args, got stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("stderr-plugin:metal"),
        "expected plugin stderr propagation, got:\n{stderr}"
    );
}

#[test]
fn worker_cluster_and_debug_device_kernels_forward_to_device_plugins() {
    let root = tempfile::tempdir().expect("tempdir");
    let faber = isolated_faber_copy(root.path());
    let home = root.path().join("home");
    let devices = home.join(".faber/devices");
    write_executable(
        &devices,
        "faber-device-cluster",
        "#!/bin/sh\nprintf 'cluster-plugin:%s\\n' \"$*\"\nexit 23\n",
    );
    write_executable(
        &devices,
        "faber-device-runtime",
        "#!/bin/sh\nprintf 'runtime-plugin:%s\\n' \"$*\"\nexit 29\n",
    );

    // 1. `faber worker ...` -> `faber-device-cluster`
    let worker = Command::new(&faber)
        .args(["worker", "--join", "127.0.0.1:9000"])
        .env("HOME", &home)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber worker");
    assert_eq!(worker.status.code(), Some(23));
    assert_eq!(
        String::from_utf8_lossy(&worker.stdout).trim(),
        "cluster-plugin:worker --join 127.0.0.1:9000"
    );

    // 2. `faber run --cluster ...` -> `faber-device-cluster`
    let cluster = Command::new(&faber)
        .args(["run", "--cluster", "env", "main.fab"])
        .env("HOME", &home)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber run --cluster");
    assert_eq!(cluster.status.code(), Some(23));
    assert_eq!(
        String::from_utf8_lossy(&cluster.stdout).trim(),
        "cluster-plugin:run --cluster env main.fab"
    );

    // 3. `faber debug device-kernels ...` -> `faber-device-runtime`
    let debug = Command::new(&faber)
        .args(["debug", "device-kernels", "kernel.fab"])
        .env("HOME", &home)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber debug device-kernels");
    assert_eq!(debug.status.code(), Some(29));
    assert_eq!(
        String::from_utf8_lossy(&debug.stdout).trim(),
        "runtime-plugin:debug device-kernels kernel.fab"
    );
}

#[test]
fn missing_device_plugin_fails_closed_with_unavailable_and_install_guidance() {
    let root = tempfile::tempdir().expect("tempdir");
    let faber = isolated_faber_copy(root.path());
    let empty_home = root.path().join("empty-home");
    let empty_path = root.path().join("empty-path");
    fs::create_dir_all(&empty_home).expect("create empty home");
    fs::create_dir_all(&empty_path).expect("create empty path");

    let output = Command::new(&faber)
        .args(["run", "--device", "metal", "foo.fab"])
        .env("HOME", &empty_home)
        .env("PATH", &empty_path)
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber without plugins");

    assert_eq!(
        output.status.code(),
        Some(faber_cli::exit_status::UNAVAILABLE),
        "expected EX_UNAVAILABLE (69), got {:?}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("faber library install @faberlang/faber-device-runtime"),
        "missing actionable install guidance:\n{stderr}"
    );
}
