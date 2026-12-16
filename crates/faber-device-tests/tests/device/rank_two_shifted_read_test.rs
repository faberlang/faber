//! Shifted-coordinate rank-two handled device reads on the CPU device
//! session: `corpus/behavior/kernel-call-default/rank-two-shifted-coordinates`
//! reads `src.get([i + 1, j + 1]) ⊥ 99.0` per lane, so every past-the-end
//! shift must take the `⊥` fallback, and the axis-split control
//! (`rank-two-shifted-axes`) checks each shifted axis independently. The MIR
//! host displays tensors as flat row-major lists, so the cases explicitly build
//! nested lists from the output coordinates before printing.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/kernel-call-default")
        .join(name)
}

#[test]
fn shifted_coordinates_read_the_bottom_fallback_on_the_cpu_device() {
    let run = run_package(request(
        &case("rank-two-shifted-coordinates"),
        ClifTestTarget::Cpu,
        &[],
    ));
    assert_eq!(
        run.exit_status, 0,
        "the cpu device session must not fail: diagnostics={:?}\nstderr={}",
        run.pre_exec_diagnostics, run.stderr
    );
    let receipt = run
        .receipt
        .as_deref()
        .expect("the kernel package runs on the device route");
    assert!(
        receipt.starts_with("device: selected backend `cpu`"),
        "the run carries its device receipt: {receipt}"
    );
    assert_eq!(
        run.stdout_lines,
        ["[[21.0, 22.0, 99.0], [99.0, 99.0, 99.0]]"]
    );
}

#[test]
fn shifted_axes_read_the_bottom_fallback_on_the_cpu_device() {
    let run = run_package(request(
        &case("rank-two-shifted-axes"),
        ClifTestTarget::Cpu,
        &[],
    ));
    assert_eq!(
        run.exit_status, 0,
        "the cpu device session must not fail: diagnostics={:?}\nstderr={}",
        run.pre_exec_diagnostics, run.stderr
    );
    let receipt = run
        .receipt
        .as_deref()
        .expect("the kernel package runs on the device route");
    assert!(
        receipt.starts_with("device: selected backend `cpu`"),
        "the run carries its device receipt: {receipt}"
    );
    assert_eq!(
        run.stdout_lines,
        [
            "[[20.0, 21.0, 22.0], [99.0, 99.0, 99.0]]",
            "[[11.0, 12.0, 88.0], [21.0, 22.0, 88.0]]"
        ]
    );
}
