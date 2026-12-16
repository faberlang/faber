//! Portable ABI and device-less CUDA IR coverage for by-value vector params.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn vector_param_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-vector-param")
}

/// Run on the CPU device, requiring every kernel lane to use its compiled executor.
fn run_cpu(package: &Path) -> Vec<String> {
    let mut req = request(package, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(9);
    let run = run_package(req);
    assert_eq!(run.exit_status, 0, "CPU device run failed: {}", run.stderr);
    let receipt = run
        .runtime_receipt
        .as_ref()
        .expect("CPU execution records partition coverage");
    assert!(
        receipt.cpu_native_evaluations > 0,
        "the vector lanes ran natively"
    );
    assert_eq!(
        receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
        "every kernel evaluation must use the compiled CPU executor"
    );
    run.stdout_lines
}

/// By-value vector parameters are read from their packed lane bytes by the native CPU chunk executor.
#[test]
fn vector_kernel_parameters_run_on_the_cpu_device() {
    let package = vector_param_package();
    assert_eq!(run_cpu(&package), ["40.0"], "native CPU output");
}

/// Packed byte-vector parameters are read lane-by-lane by the native CPU executor.
#[test]
fn packed_byte_vector_params_run_on_the_cpu_device() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-byte-vector-param");
    let expected = ["12", "14", "33", "77"];
    assert_eq!(run_cpu(&package), expected, "native CPU output");
}
