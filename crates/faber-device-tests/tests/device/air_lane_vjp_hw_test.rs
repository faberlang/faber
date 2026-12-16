//! Physical-Metal regression coverage for the air-lane VJP acceptance package.
//!
//! Running the package successfully means its forward-loss and all 32 gradient
//! assertions passed; the output checks below make the loss and final PASS
//! marker part of the hardware evidence. The test skips only when no Metal
//! device is available.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use faber_device_runtime::radix_device_metal::SystemMetalDriver;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/air-lane-vjp")
}

/// Probe enumeration and driver open directly, rather than treating a failed
/// package run as evidence that no hardware is available.
fn metal_device_present() -> bool {
    faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| SystemMetalDriver::open(info.registry_id).is_ok())
}

#[test]
fn air_lane_vjp_package_assertions_pass_on_metal() {
    if !metal_device_present() {
        eprintln!("no Metal device: skipped");
        return;
    }

    let run = run_package(request(&package(), ClifTestTarget::Metal, &[]));
    let receipt = run
        .receipt
        .as_deref()
        .expect("Metal run should emit a device receipt");
    assert!(
        receipt.starts_with("device: selected backend `metal`"),
        "the run carries its Metal receipt: {receipt}"
    );
    let stdout = run.into_stdout_or_err().unwrap_or_else(|err| {
        panic!("the Metal device session must run the acceptance package: {err}")
    });

    assert_eq!(
        stdout.first().map(String::as_str),
        Some("loss actual=17.5 oracle=17.5"),
        "the package prints the asserted loss"
    );
    assert_eq!(
        stdout.last().map(String::as_str),
        Some("PASS: all 32 gradient elements match the hand-derived VJP"),
        "the package reached the end after all its assertions passed"
    );
}
