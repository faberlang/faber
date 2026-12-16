//! `corpus/device/c4-group-softmax`, the device twin of the behavior case
//! `filum-group/en-group-softmax`: a strict-prefix `thread group` row softmax
//! prints the CPU oracle on the `cpu` device session and on a physical Metal
//! device. One workgroup takes each row: the row maximum and total are
//! workgroup-scope folds, and the normalized pass is strided over the
//! workgroup's threads, each ending at a barrier. The Metal test skips only
//! when no Metal device is present, probed directly; with a device, every
//! session, lowering, compile or execution error fails the test.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-group-softmax")
}

/// The case's `+++ text stdout` oracle, the behavior case's: each row's
/// maximum, its total, then its normalized cells. The data are small whole
/// numbers and dyadic quotients, so the values are exact.
const EXPECTED: [&str; 12] = [
    "4.0", "7.0", "10.0", "16.0", "0.1", "0.2", "0.3", "0.4", "0.0625", "0.1875", "0.3125",
    "0.4375",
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
fn the_group_softmax_package_matches_the_oracle_on_the_cpu_device() {
    let input = package();
    assert_eq!(run_on_cpu_device(&input), EXPECTED);
}

#[test]
fn the_group_softmax_package_matches_the_oracle_on_metal() {
    let input = package();
    let Some(lines) = run_on_metal_device(&input) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(lines, EXPECTED);
}
