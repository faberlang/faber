//! The single-lane index fault on a physical Metal device.
//!
//! `corpus/device/c4-single-lane-index-fault` runs `poke`, a kernel with no lane
//! loop (the SingleLane plan, one sequential lane). Its loop reads
//! `src[k + read]` and writes `dst[k + write]`, indexes the compiler cannot
//! prove in range (WARN033: "stays checked at run time"). The device checks
//! them as it checks a lane kernel's: an out-of-range index records the fault
//! and ends the run with `E_DEVICE_KERNEL_FAULT` for lane 0, the one lane. The
//! reference runner stops on the same programs. An in-range run prints the
//! reference's lines. Skips without Metal.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-single-lane-index-fault")
}

fn have_metal() -> bool {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("metal spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok()
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run.
fn run_on(device: &str, args: &[&str]) -> Result<Vec<String>, String> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&acceptance_package(), target, args)).into_stdout_or_err()
}

fn assert_single_lane_fault(text: &str) {
    assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
    assert!(text.contains("(lane 0)"), "the one lane faults: {text}");
}

#[test]
fn an_in_range_single_lane_kernel_matches_the_reference() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let args = ["0", "4", "0"];
    let metal = run_on("metal", &args).unwrap_or_else(|e| panic!("metal run failed: {e}"));
    let reference = run_on("cpu", &args).unwrap_or_else(|e| panic!("cpu reference: {e}"));
    assert_eq!(metal, reference);
    assert_eq!(
        metal,
        [
            "0.5", "0.0", "0.0", "0.0", "3.0", "5.0", "7.0", "9.0", "done"
        ]
    );
}

#[test]
fn an_unproven_single_lane_index_out_of_range_faults_on_metal() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    // A read past the end, a write past the end, a negative read; uncaught
    // (mode 0), and inside `do all` with a read (mode 1) and without (mode 2).
    for (read, write) in [("1", "0"), ("0", "5"), ("-1", "0")] {
        for mode in ["0", "1", "2"] {
            let args = [read, write, mode];
            let text = run_on("metal", &args).expect_err("the device checks the index");
            assert_single_lane_fault(&text);
            run_on("cpu", &args).expect_err("the cpu device stops on the index");
        }
    }
}
