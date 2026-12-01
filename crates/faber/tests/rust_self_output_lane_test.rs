//! End-to-end Rust proof for a lane loop that reads its own mutable output.
//! Checking or matching emitted text alone cannot catch the Rust borrow error:
//! build the generated crate and run its binary against an explicit oracle.
//!
//! Coordinate-free shared writes currently have no independence certificate.
//! Pin their existing named check refusal rather than treating a rejected
//! source as a successful Rust compilation proof.
#![cfg(feature = "hir-rust")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const COORDINATE_SOURCE: &str = r#"@ kernel
@ public
fn bump_literal(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let old {
        out[[i]] ← old + 1.0
    }
}

@ kernel
@ public
fn bump_runtime<size N>(mut tensor<f32, [N]> out) → void {
    for from out at [i] thread lane let old {
        out[[i]] ← old + 1.0
    }
}

main {
    mut tensor<f32, [4]> out ← [-2.0, -1.0, 0.0, 3.0] ↦ tensor<f32, [4]>
    bump_literal(mut out)
    bump_literal(mut out)
    print out.flatten()
    for from [0, 1, 4] let count {
        let size N ← count
        mut tensor<f32, [size N]> dynamic ← tf32[size N] {}
        bump_runtime(mut dynamic)
        bump_runtime(mut dynamic)
        print dynamic.flatten()
    }
}
"#;

const COORDINATE_FREE_SOURCE: &str = r#"@ kernel
@ public
fn bump(mut tensor<f32, [4]> out) → void {
    for from out thread lane let old {
        out[[0]] ← old + 1.0
    }
}

main {
    mut tensor<f32, [4]> out ← tf32[4] {}
    bump(mut out)
}
"#;

fn write_package(root: &Path, source: &str) {
    fs::create_dir_all(root.join("src")).expect("create source directory");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "rust-self-output-lane"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    fs::write(root.join("src/main.fab"), source).expect("write source");
}

fn faber(action: &str, package: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args([action, "--target", "rust", "--no-diagnostics"])
        .arg(package)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber")
}

#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, rustfmt, xcrun; run with scripta/toolchain-tests"]
fn coordinate_self_output_lane_builds_and_runs_on_rust() {
    let dir = tempfile::tempdir().expect("temporary package");
    write_package(dir.path(), COORDINATE_SOURCE);

    // Keep checking separate: a successful check was not sufficient to
    // prevent E0502 in the generated Rust. Neither phase may silently skip.
    let checked = faber("check", dir.path());
    assert!(
        checked.status.success(),
        "check failed:\n{}{}",
        String::from_utf8_lossy(&checked.stdout),
        String::from_utf8_lossy(&checked.stderr)
    );
    let built = faber("build", dir.path());
    assert!(
        built.status.success(),
        "Rust build failed:\n{}{}",
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );
    let artifact = String::from_utf8(built.stdout).expect("artifact path is UTF-8");
    let binary = Path::new(artifact.trim());
    assert!(binary.is_file(), "build returned no binary: {artifact}");
    let output = Command::new(binary)
        .stdin(Stdio::null())
        .output()
        .expect("run generated Rust binary");
    assert!(
        output.status.success(),
        "generated binary failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Repeated launches must observe the preceding writes, and every element
    // must change. Cover literal and runtime extents, including empty and
    // singleton tensors. Reading `old` keeps the destination-only fast path
    // from hiding the scalar-index carrier-clone regression.
    assert_eq!(
        String::from_utf8(output.stdout).expect("program output is UTF-8"),
        "[0.0, 1.0, 2.0, 5.0]\n[]\n[2.0]\n[2.0, 2.0, 2.0, 2.0]\n"
    );
}

#[test]
fn coordinate_free_self_output_lane_has_a_named_check_refusal() {
    let dir = tempfile::tempdir().expect("temporary package");
    write_package(dir.path(), COORDINATE_FREE_SOURCE);
    let checked = faber("check", dir.path());
    assert_eq!(
        checked.status.code(),
        Some(65),
        "shared writes without named coordinates must fail check:\n{}{}",
        String::from_utf8_lossy(&checked.stdout),
        String::from_utf8_lossy(&checked.stderr)
    );
    let stderr = String::from_utf8_lossy(&checked.stderr);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI exposes refusal identity only through rendered stderr.
    assert!(
        stderr.contains("SEM010:filum_independence_unproven"),
        "check must identify the independence refusal:\n{stderr}"
    );
    assert!(
        !dir.path().join("target/faber/Cargo.toml").exists(),
        "the refused source must not reach Cargo"
    );
}
