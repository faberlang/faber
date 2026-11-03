//! Black-box coverage for device buffer reuse across ordered kernel calls.

#![cfg(feature = "device-runtime")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const INITIALIZE_AND_REUSE: &str = r#"
@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    react(old, mut stage)
    finish(stage, mut old)
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const THREE_REUSED_STEPS: &str = r#"
@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    for range 0 ‥ 3 let step {
        react(old, mut stage)
        finish(stage, mut old)
    }
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const INDEPENDENT_KERNEL_ROOTS: &str = r#"
@ kernel
@ public
fn writer(tensor<f32, [4]> domain, mut tensor<f32, [4]> old) → void {
    for from domain at [i] thread lane let ignored {
        old[[i]] ← 99.0
    }
}

@ kernel
@ public
fn reader(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    let tensor<f32, [4]> domain ← tf32[4] {}
    reader(old, mut stage)
    writer(domain, mut old)
    print stage[[0]]
    print stage[[1]]
    print stage[[2]]
    print stage[[3]]
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const ONE_STEP_EXPECTED: &str = "4.0\n6.0\n8.0\n10.0\n";
const THREE_STEP_EXPECTED: &str = "22.0\n30.0\n38.0\n46.0\n";
const INDEPENDENT_ROOTS_EXPECTED: &str = "2.0\n3.0\n4.0\n5.0\n99.0\n99.0\n99.0\n99.0\n";

fn source_file(label: &str, source: &str) -> (TempDir, std::path::PathBuf) {
    let directory = TempDir::new("faber-device-buffer-reuse", label);
    let source_path = directory.join("main.fab");
    fs::write(&source_path, source).expect("write regression source");
    (directory, source_path)
}

fn run_faber(source: &Path, device: &str, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", device])
        .args(options)
        .arg(source)
        .output()
        .expect("spawn faber run")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn assert_cpu_matches_reference(label: &str, source: &str, expected: &str) {
    let (_directory, source_path) = source_file(label, source);
    let reference = run_faber(&source_path, "reference", &[]);
    assert!(
        reference.status.success(),
        "{label}: reference run failed:\n{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let reference_stdout = stdout(&reference);
    assert_eq!(reference_stdout, expected, "{label}: reference result");

    for (threads, partitions) in [("1", "1"), ("4", "3")] {
        let cpu = run_faber(
            &source_path,
            "cpu",
            &["--threads", threads, "--partitions", partitions],
        );
        assert!(
            cpu.status.success(),
            "{label}: CPU run with {threads} threads and {partitions} partitions failed:\n{}",
            String::from_utf8_lossy(&cpu.stderr)
        );
        let cpu_stdout = stdout(&cpu);
        assert_eq!(
            cpu_stdout, reference_stdout,
            "{label}: CPU/reference result"
        );
        assert_eq!(cpu_stdout, expected, "{label}: CPU result");
    }
}

#[test]
fn cpu_device_reuse_preserves_initialized_input_and_source_call_order() {
    assert_cpu_matches_reference(
        "ordered-two-kernel-cycle",
        INITIALIZE_AND_REUSE,
        ONE_STEP_EXPECTED,
    );
}

#[test]
fn cpu_device_reuse_survives_three_repeated_loop_steps() {
    assert_cpu_matches_reference("three-loop-steps", THREE_REUSED_STEPS, THREE_STEP_EXPECTED);
}

#[test]
fn cpu_device_reuse_preserves_call_order_between_independent_roots() {
    assert_cpu_matches_reference(
        "independent-roots-call-order",
        INDEPENDENT_KERNEL_ROOTS,
        INDEPENDENT_ROOTS_EXPECTED,
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires an available local Metal device"]
fn metal_device_buffer_reuse_preserves_ordered_and_repeated_calls() {
    for (label, source, expected) in [
        (
            "metal-ordered-two-kernel-cycle",
            INITIALIZE_AND_REUSE,
            ONE_STEP_EXPECTED,
        ),
        (
            "metal-three-loop-steps",
            THREE_REUSED_STEPS,
            THREE_STEP_EXPECTED,
        ),
        (
            "metal-independent-roots-call-order",
            INDEPENDENT_KERNEL_ROOTS,
            INDEPENDENT_ROOTS_EXPECTED,
        ),
    ] {
        let (_directory, source_path) = source_file(label, source);
        let metal = run_faber(&source_path, "metal", &[]);
        assert!(
            metal.status.success(),
            "{label}: Metal run failed:\n{}",
            String::from_utf8_lossy(&metal.stderr)
        );
        assert_eq!(stdout(&metal), expected, "{label}: Metal result");
    }
}
