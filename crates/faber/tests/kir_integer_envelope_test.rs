//! Integration tests for KIR's 64-bit integer envelope corpus cases (#130).
//!
//! Executes both `corpus/behavior/device-programs/` cases on the CPU device
//! (`--target clif-jit --device cpu`) and, on macOS, on Metal (`--device metal`,
//! failing if `FABER_REQUIRE_METAL` is set and no Metal device is available):
//!
//! * `a-kernel-store-one-past-i64-max-faults`: `i64::MAX + 1` stored into an
//!   `i64` cell faults with `E_DEVICE_KERNEL_FAULT` instead of wrapping.
//! * `a-kernel-sum-above-i64-max-divides-back-into-range`: `(a + 1) / 2` at
//!   `a = i64::MAX` is refused with `E_DEVICE_UNSUPPORTED` and
//!   `wide-integer-carrier` (exit 69) on both CPU and Metal rather than
//!   faulting or silently wrapping to `-4611686018427387904`.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn corpus_case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/device-programs")
        .join(name)
        .join("main.fab")
}

fn run_cpu(path: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .expect("run faber on cpu")
}

#[cfg(target_os = "macos")]
fn run_metal(path: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "metal"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .expect("run faber on metal")
}

#[cfg(target_os = "macos")]
fn metal_required() -> bool {
    std::env::var_os("FABER_REQUIRE_METAL").is_some()
}

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
}

fn assert_kernel_fault(output: &Output, wrapped_sentinel: &str, context: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "{context}: expected non-zero exit, got {:?}\nstdout={stdout:?}\nstderr={stderr:?}",
        output.status.code()
    );
    assert_eq!(
        output.status.code(),
        Some(70),
        "{context}: expected device fault exit 70\nstdout={stdout:?}\nstderr={stderr:?}"
    );
    assert!(
        has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_KERNEL_FAULT]"),
        "{context}: expected E_DEVICE_KERNEL_FAULT\nstdout={stdout:?}\nstderr={stderr:?}"
    );
    assert!(
        !stdout.contains(wrapped_sentinel),
        "{context}: silent wrap output {wrapped_sentinel:?} leaked to stdout={stdout:?}"
    );
}

fn assert_wide_carrier_refusal(output: &Output, wrapped_sentinel: &str, context: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "{context}: expected non-zero exit, got {:?}\nstdout={stdout:?}\nstderr={stderr:?}",
        output.status.code()
    );
    assert_eq!(
        output.status.code(),
        Some(69),
        "{context}: expected device unsupported exit 69\nstdout={stdout:?}\nstderr={stderr:?}"
    );
    assert!(
        has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNSUPPORTED]"),
        "{context}: expected E_DEVICE_UNSUPPORTED\nstdout={stdout:?}\nstderr={stderr:?}"
    );
    assert!(
        stderr.contains("wide-integer-carrier"),
        "{context}: expected wide-integer-carrier token in stderr\nstdout={stdout:?}\nstderr={stderr:?}"
    );
    assert!(
        !stdout.contains(wrapped_sentinel),
        "{context}: silent wrap output {wrapped_sentinel:?} leaked to stdout={stdout:?}"
    );
}

#[test]
fn store_one_past_i64_max_faults_on_cpu() {
    let path = corpus_case("a-kernel-store-one-past-i64-max-faults");
    let output = run_cpu(&path);
    assert_kernel_fault(
        &output,
        "-9223372036854775808",
        "store_one_past_i64_max_faults_on_cpu",
    );
}

#[cfg(target_os = "macos")]
#[test]
fn store_one_past_i64_max_faults_on_metal() {
    let path = corpus_case("a-kernel-store-one-past-i64-max-faults");
    let output = run_metal(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNAVAILABLE]") {
        assert!(
            !metal_required(),
            "FABER_REQUIRE_METAL is set but no Metal device admitted the run:\n{stderr}"
        );
        eprintln!("store_one_past_i64_max_faults_on_metal: no Metal device: skipped");
        return;
    }
    assert_kernel_fault(
        &output,
        "-9223372036854775808",
        "store_one_past_i64_max_faults_on_metal",
    );
}

#[test]
fn sum_above_i64_max_divides_back_into_range_on_cpu() {
    let path = corpus_case("a-kernel-sum-above-i64-max-divides-back-into-range");
    let output = run_cpu(&path);
    assert_wide_carrier_refusal(
        &output,
        "-4611686018427387904",
        "sum_above_i64_max_divides_back_into_range_on_cpu",
    );
}

#[cfg(target_os = "macos")]
#[test]
fn sum_above_i64_max_divides_back_into_range_on_metal() {
    let path = corpus_case("a-kernel-sum-above-i64-max-divides-back-into-range");
    let output = run_metal(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNAVAILABLE]") {
        assert!(
            !metal_required(),
            "FABER_REQUIRE_METAL is set but no Metal device admitted the run:\n{stderr}"
        );
        eprintln!("sum_above_i64_max_divides_back_into_range_on_metal: no Metal device: skipped");
        return;
    }
    assert_wide_carrier_refusal(
        &output,
        "-4611686018427387904",
        "sum_above_i64_max_divides_back_into_range_on_metal",
    );
}
