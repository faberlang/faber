//! Faults through the run route's `SessionKernelDispatcher` on a physical Metal device.
//!
//! `lane_copy_hw_test::run_on_metal` runs the package through the run route's own dispatcher,
//! which installs the image's fault sites: the dispatcher binds a fault record only for an
//! entry that has sites. Without them a kernel whose emitted signature declares `u9_fault`
//! launches with that buffer unbound (a Metal validation abort under `MTL_DEBUG_LAYER=1`, an
//! unchecked write otherwise) and a faulting lane goes unreported.
//! Each test makes a lane fault on that path and checks the fault is delivered. Skips without
//! Metal.

use super::lane_copy_hw_test::try_run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

fn assert_kernel_fault(error: &str, lane: usize) {
    assert!(
        error.contains(faber_device_runtime::radix_device_core::error::E_DEVICE_KERNEL_FAULT),
        "expected kernel fault: {error}"
    );
    assert!(
        error.contains(&format!("(lane {lane})")),
        "lowest faulting lane {lane}: {error}"
    );
}

#[test]
fn a_lane_kernel_index_fault_is_delivered() {
    // Shift 1 at [7, 5]: the last column of each row reads one past the row end; lane 4 is the
    // lowest. The in-range run on the same route prints normally.
    let package = acceptance_package("c4-index-fault");
    let Some((_, clean)) = try_run_on_metal(&package, &["7", "5", "0", "0"]) else {
        return;
    };
    clean.expect("an in-range stencil runs clean");
    let (_, faulted) = try_run_on_metal(&package, &["7", "5", "1", "0"]).expect("metal");
    assert_kernel_fault(&faulted.expect_err("the stencil faults"), 4);
}

#[test]
fn a_vector_gather_index_fault_is_delivered() {
    // `pick[i] = shift + i` over five table rows: shift 3 first leaves the table at lane 2.
    let package = acceptance_package("c4-index-fault");
    let Some((_, faulted)) = try_run_on_metal(&package, &["7", "5", "3", "1"]) else {
        return;
    };
    assert_kernel_fault(&faulted.expect_err("the gather faults"), 2);
}

#[test]
fn a_kernel_throw_is_delivered_to_its_handler() {
    // Mode 1: several negative lanes, `do all` delivers the lowest lane's thrown text.
    let package = acceptance_package("c4-kernel-throw");
    let Some((stdout, outcome)) = try_run_on_metal(&package, &["7", "5", "1"]) else {
        return;
    };
    outcome.expect("the throw is caught by `do all`");
    assert_eq!(stdout, ["negative lane", "done"]);
}
