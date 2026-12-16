//! acceptance package `c4-lane-extrema` prints the same twelve lines on the
//! reference route (host-form kernels on the MIR runner), on the `cpu` device
//! session and on a physical Metal device. `extrema` is a `thread lane` loop
//! over a six-element row whose body stores the IEEE-754 minimum and maximum
//! of the lane's own two cells: NaN from either operand gives NaN, and `-0.0`
//! orders below `0.0`. The Metal test skips only when no Metal device is
//! present, probed directly; with a device, every session, lowering, compile
//! or execution error fails the test.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-extrema")
}

/// The case's `+++ text stdout` oracle: `low[i]` then `high[i]` for `i` in
/// `0..6`, over `left = [NaN, 1.0, NaN, -0.0, 0.0, -3.0]` and
/// `right = [1.0, NaN, NaN, 0.0, -0.0, 2.0]`.
const EXPECTED: [&str; 12] = [
    "NaN", "NaN", "NaN", "NaN", "NaN", "NaN", "-0.0", "0.0", "-0.0", "0.0", "-3.0", "2.0",
];

/// `faber run --device cpu`: the package on the CPU device session, the same
/// session Metal and CUDA take.
fn run_on_cpu_device(input: &Path) -> Vec<String> {
    let run = run_package(request(input, ClifTestTarget::Cpu, &[]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "the run carries its device receipt: {:?}",
        run.receipt
    );
    run.into_stdout_or_err()
        .unwrap_or_else(|err| panic!("the cpu device session must not fail: {err}"))
}

#[cfg(target_os = "macos")]
fn metal_device_present() -> bool {
    faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| {
            faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
                .is_ok()
        })
}

#[cfg(not(target_os = "macos"))]
fn metal_device_present() -> bool {
    false
}

fn run_on_metal_device(input: &Path) -> Option<Vec<String>> {
    if !metal_device_present() {
        return None;
    }
    let run = run_package(request(input, ClifTestTarget::Metal, &[]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `metal`")),
        "the run carries its device receipt: {:?}",
        run.receipt
    );
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("the Metal device session must not fail: {err}"));
    Some(stdout)
}

#[test]
fn the_lane_extrema_package_matches_reference_on_the_cpu_device() {
    let input = package();
    assert_eq!(run_on_cpu_device(&input), EXPECTED);
}

#[test]
fn the_lane_extrema_package_matches_reference_on_metal() {
    let input = package();
    let Some(lines) = run_on_metal_device(&input) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(lines, EXPECTED);
}
