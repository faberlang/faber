//! Hardware proofs for by-value vector kernel parameters.
//!
//! `corpus/device/c4-vector-param`: each `vf32[4]` parameter is a count-one
//! resource whose element is the vector — packed lane bytes at its own launch
//! slot, one constant-address-space value (`constant float4&`) on Metal. Both
//! CPU and Metal read the packed lanes natively; CUDA refuses the parameter by
//! name until it carries a lowered form.
//!
//! `corpus/device/c4-byte-vector-param`: Metal binds packed byte vector params
//! as their packed lane type (`uchar4` / `char4`) and reads each distinct lane
//! value from the byte buffers.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_package,
};
use std::path::{Path, PathBuf};

fn vector_param_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-vector-param")
}

fn byte_vector_param_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-byte-vector-param")
}

fn run_metal(package: &Path) -> Vec<String> {
    run_package(request(package, ClifTestTarget::Metal, &[]))
        .into_stdout_or_err()
        .unwrap_or_else(|failure| panic!("Metal vector-param run failed: {failure}"))
}

fn run_cpu(package: &Path) -> (Vec<String>, ClifRuntimeReceipt) {
    let mut req = request(package, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(9);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "CPU vector-param run failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .clone()
        .expect("CPU execution records partition coverage");
    (run.stdout_lines, receipt)
}

fn assert_cpu_native(receipt: &ClifRuntimeReceipt) {
    assert!(
        receipt.cpu_native_evaluations > 0,
        "vector lanes ran natively"
    );
    assert_eq!(
        receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
        "every kernel evaluation used the compiled CPU executor"
    );
}

/// The CPU device reads the packed vector lanes natively.
#[test]
fn vector_kernel_parameters_run_on_the_cpu_device() {
    let package = vector_param_package();
    let (cpu, receipt) = run_cpu(&package);
    assert_eq!(cpu, ["40.0"], "CPU output");
    assert_cpu_native(&receipt);
}

/// The dot product of two distinct vectors runs on Metal and prints the
/// oracle value: the vector parameters bind as `constant float4&` uniforms at
/// their own slots.
#[test]
fn vector_kernel_parameters_run_on_metal() {
    if faber_device_runtime::radix_device_metal::system_devices().is_empty() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let metal = run_metal(&vector_param_package());
    assert_eq!(metal, ["40.0"], "metal device output");
}

/// Metal binds packed byte vector params as their packed lane type (`uchar4`
/// / `char4`) and reads each distinct lane value from the byte buffers.
#[test]
fn vector_kernel_parameters_preserve_packed_byte_lanes_on_metal() {
    if faber_device_runtime::radix_device_metal::system_devices().is_empty() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let metal = run_metal(&byte_vector_param_package());
    assert_eq!(metal, ["12", "14", "33", "77"], "metal byte-vector output");
}
