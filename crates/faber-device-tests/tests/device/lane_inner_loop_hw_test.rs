//! acceptance package `c4-lane-inner-loop` prints the same five lines on the
//! reference route (host-form kernels on the MIR runner), on the `cpu` device
//! session and on a physical Metal device. The inner loops are ordinary loops
//! in every kernel, never a second lane region: before the lane region was
//! keyed by node identity, a tail inner loop shared the lane loop's stale HIR
//! span and was re-lowered as a lane form keyed on the outer lane id. The
//! Metal test skips only when no Metal device is present, probed directly;
//! with a device, every session, lowering, compile or execution error fails
//! the test.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-inner-loop")
}

/// Both range-loop kernels compute `v * (1 + 2 + 3 + 4) = 10 * v` per lane;
/// the row-loop kernel writes each source value across its row, scaled by
/// `[1, 2, 3, 4]`, the repeated kernel reads and rewrites each cell of the
/// lane's own row four times, and the components kernel writes all six columns
/// of that row in straight-line code. Every route prints the same five lines.
const EXPECTED: [&str; 5] = [
    "[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]",
    "[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]",
    "[1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0, 3.0, 6.0, 9.0, 12.0, 4.0, 8.0, 12.0, 16.0, 5.0, 10.0, 15.0, 20.0, 6.0, 12.0, 18.0, 24.0]",
    "[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0]",
    "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0]",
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
fn the_inner_loop_package_matches_reference_on_the_cpu_device() {
    let input = package();
    assert_eq!(run_on_cpu_device(&input), EXPECTED);
}

#[test]
fn the_inner_loop_package_matches_reference_on_metal() {
    let input = package();
    let Some(lines) = run_on_metal_device(&input) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(lines, EXPECTED);
}
