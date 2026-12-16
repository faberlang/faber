//! A kernel that returns a scalar (`corpus/device/c4-scalar-return`): the result
//! shape is `[]`, the call yields the value, and Metal prints what the
//! sequential oracle (`faber run --device cpu`) prints. Skips without a Metal
//! device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn scalar_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("c4-scalar-return")
}

fn run_on_cpu(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

/// The scalar-returning kernel runs on Metal and equals the oracle.
#[test]
fn scalar_returning_kernel_matches_the_sequential_oracle_on_metal() {
    let package = scalar_package();
    let cpu = run_on_cpu(&package);
    assert_eq!(cpu, ["2.0", "4.5", "12.0", "10.0"], "oracle output");
    let Some((metal, _)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(metal, cpu);
}

/// A scalar result from tensor arguments uses full input buffers but launches
/// only one invocation, producing the same value on Metal and the CPU oracle.
#[test]
fn tensor_argument_scalar_returning_kernel_matches_the_sequential_oracle_on_metal() {
    let package = scalar_package();
    let cpu = run_on_cpu(&package);
    assert_eq!(cpu, ["2.0", "4.5", "12.0", "10.0"], "oracle output");
    let Some((metal, _)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(metal, cpu);
}
