//! Whole-tensor reductions over a length the kernel does not name launch through KIR on the CPU
//! device: `sum`, `mean`, `max`, `min` and an arg-reduction all read the call's extent, and each
//! gives the value the host arithmetic gives. Their calls appear in `device.kir.launches`, and the
//! CPU device names no kernel as left to another path. A call over an empty source is refused
//! before any launch, as a recoverable device error rather than a panic.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::process::{Command, Stdio};

const SOURCE: &str = r#"@ public
kernel total<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.sum()
}

@ public
kernel average<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.mean()
}

@ public
kernel largest<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.max()
}

@ public
kernel smallest<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.min()
}

@ kernel
@ public
fn argmax_token<size V>(tensor<f32, [V]> atx, mut tensor<i32, [1]> atid) → void {
    atid[0] ← reduce via argmax from atx at [i] thread lane let v {
        return v
    } coalesce 0
}

@ cli "cpu-runtime-reduction-kir"
@ operand int n
main args args {
    let size N ← args.n
    mut tensor<f32, [size N]> xs ← tf32[size N] {}
    for range 0 ‥ args.n let i {
        xs[i] ← (i ↦ f32) + 1.0
    }
    print total(xs)
    print average(xs)
    print largest(xs)
    print smallest(xs)
    mut tensor<i32, [1]> token ← ti32[1] {}
    argmax_token(xs, mut token)
    print token[0]
}
"#;

fn package() -> tempfile::TempDir {
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "cpu-runtime-reduction-kir"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    directory
}

#[test]
fn cpu_runtime_reductions_match_the_oracle_and_launch_through_kir() {
    let directory = package();
    let stats = directory.path().join("stats.json");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "cpu", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .args(["--", "1000"])
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    // 1 + 2 + ... + 1000; their mean; the largest and the smallest; the index of the largest.
    assert!(
        stdout.ends_with("500500.0\n500.5\n1000.0\n1.0\n999\n"),
        "{stdout}"
    );

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 5, "{kir}");
    assert!(
        launches
            .iter()
            .all(|launch| launch["target"] == "cranelift"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");

    // The empty source folds nothing: the call is refused before a launch, and the failure is a
    // reported device error (a zero exit would run it; a panic would lose the report).
    let empty = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "cpu"])
        .arg(directory.path())
        .args(["--", "0"])
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stderr = String::from_utf8_lossy(&empty.stderr);
    assert!(!empty.status.success(), "stderr={stderr:?}");
    assert!(stderr.contains("empty run-time source"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}
