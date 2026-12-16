//! `corpus/device/c4-single-lane`, the registered `thread lane` row whose
//! kernel has no lane loop and so runs as ONE lane: the sequential body
//! (`bump`, a scalar parameter, one `mut` tensor it reads and writes, a fixed
//! `for range` loop whose later passes see the earlier writes) prints the CPU
//! oracle on the `cpu` device session and on a physical Metal device. The row
//! is the one registered thread-lane row with a CUDA route test and no Metal
//! one. The Metal test skips only when no Metal device is present, probed
//! directly; with a device, every session, lowering, compile or execution
//! error fails the test.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-single-lane")
}

/// The case's `+++ text stdout` oracle, the sequential one: the eight cells
/// after the two `bump` calls. The data are small whole and dyadic numbers,
/// so the values are exact.
fn expected() -> Vec<String> {
    crate::package::test_support::stdout_section_lines(&package().join("src/main.fab"))
}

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

/// Whether this machine admits a Metal device, probed directly the way the
/// other Metal hardware tests do. Off macOS no Metal runtime registers, so no
/// device can exist there.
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

/// No Metal runtime registers off macOS: there is never a Metal device.
#[cfg(not(target_os = "macos"))]
fn metal_device_present() -> bool {
    false
}

/// `faber run --device metal`: the package on a physical Metal device, `None`
/// when no Metal device exists. Past that check a present device cannot
/// produce an admission skip, so every session, lowering, compile or
/// execution error fails the run.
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
fn the_single_lane_package_matches_the_oracle_on_the_cpu_device() {
    let input = package();
    assert_eq!(run_on_cpu_device(&input), expected());
}

#[test]
fn the_single_lane_package_matches_the_oracle_on_metal() {
    let input = package();
    let Some(lines) = run_on_metal_device(&input) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(lines, expected());
}
