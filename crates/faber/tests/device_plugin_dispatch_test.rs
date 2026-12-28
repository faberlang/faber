//! Dispatch-level integration tests for in-tree device, cluster, worker, and kernel-inspection
//! commands.
//!
//! Verifies that `faber` serves `--device cpu`, `faber worker`, and `faber debug device-kernels`
//! directly in-tree without requiring any external `faber-device-*` plugin on `HOME` or `PATH`.

#![cfg(all(unix, feature = "run", feature = "device-runtime"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Copy `faber` into a fresh directory with no sibling plugin executables so tests prove
/// commands execute strictly in-tree.
fn isolated_faber_copy(root: &Path) -> PathBuf {
    let bin_dir = root.join("isolated-bin");
    fs::create_dir_all(&bin_dir).expect("create isolated bin dir");
    let dst = bin_dir.join(format!("faber{}", std::env::consts::EXE_SUFFIX));
    fs::copy(env!("CARGO_BIN_EXE_faber-bare"), &dst).expect("copy faber binary");
    dst
}

#[test]
fn in_tree_cpu_device_and_worker_and_debug_work_without_external_device_plugins() {
    let root = tempfile::tempdir().expect("tempdir");
    let faber = isolated_faber_copy(root.path());
    let empty_home = root.path().join("empty-home");
    fs::create_dir_all(&empty_home).expect("create empty home");
    // Standard system binaries only (so `sysctl`/host memory discovery works) with no faber plugins.
    let system_path = "/usr/sbin:/usr/bin:/bin";

    // 1. `faber worker` runs in-tree and reports its worker error directly (not exit 69).
    let worker = Command::new(&faber)
        .args(["worker", "--config"])
        .arg(root.path().join("missing-worker.toml"))
        .env("HOME", &empty_home)
        .env("PATH", system_path)
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber worker");
    assert_eq!(worker.status.code(), Some(1));
    let worker_err = String::from_utf8_lossy(&worker.stderr);
    assert!(
        worker_err.contains("worker:"),
        "expected in-tree worker error, got:\n{worker_err}"
    );

    // 2. `faber run --target clif-jit --device cpu` runs a real compute kernel in-tree.
    let kernel_src = root.path().join("scale.fab");
    fs::write(
        &kernel_src,
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

@ public
kernel scale(tf32[4] src) → tf32[4] {
    return src * 2.0
}

main {
    let tf32[4] a ← [1.0, 2.0, 3.0, 4.0] ↦ tf32[4]
    let tf32[4] b ← scale(a)
    console.out ⇇ "§\n"(b[[3]])
}
"#,
    )
    .expect("write kernel source");

    let run = Command::new(&faber)
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&kernel_src)
        .env("HOME", &empty_home)
        .env("PATH", system_path)
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber run --device cpu");
    assert_eq!(
        run.status.code(),
        Some(0),
        "expected exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "8.0");

    // 3. `faber debug device-kernels` runs in-tree without external device plugins.
    let debug = Command::new(&faber)
        .args(["debug", "device-kernels"])
        .arg(&kernel_src)
        .env("HOME", &empty_home)
        .env("PATH", system_path)
        .env_remove("FABER_CLUSTER")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber debug device-kernels");
    assert_eq!(
        debug.status.code(),
        Some(0),
        "expected exit 0, got {:?}\nstdout:\n{}\nstderr:\n{}",
        debug.status.code(),
        String::from_utf8_lossy(&debug.stdout),
        String::from_utf8_lossy(&debug.stderr)
    );
}
