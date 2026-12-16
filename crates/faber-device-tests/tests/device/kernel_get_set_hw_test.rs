//! An unhandled checked `get` / `set` in a `⇥ text` kernel, delivered to
//! `do all ... catch`, on a physical Metal device.
//!
//! `corpus/device/c4-kernel-get-set` runs lane kernels that declare `⇥ string` and
//! call `src.get([i, j + 1])` / `dst.set([i, j], v)` without a handler, plus a
//! one-lane kernel whose `dst.set` runs out of range. The run on `--device metal`
//! must print exactly what the sequential oracle (`--device cpu`) prints:
//!
//! - mode 0: every access in range, the normal result is printed;
//! - mode 1: the last column's `get` is out of range, `do all` delivers ONE error;
//! - mode 2: the same with a plain `do`, caught at the call;
//! - mode 3: thrown through a `⇥ string` function and uncaught in `main`;
//! - mode 4: a one-lane kernel whose `set` is out of range.
//!
//! Skips without Metal.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

const PACKAGE: &str = "c4-kernel-get-set";

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(PACKAGE)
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
fn run_on(device: &str, args: &[&str]) -> Result<Vec<String>, Vec<String>> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&acceptance_package(), target, args)).into_stdout_or_debug_lines()
}

const SHAPES: [[&str; 2]; 2] = [["7", "5"], ["9", "6"]];

/// Run `mode` on both devices at both shapes, assert the outputs agree, return
/// the last.
fn modes_match_the_oracle(mode: &str) -> Vec<String> {
    let mut last = Vec::new();
    for shape in SHAPES {
        let args = [shape[0], shape[1], mode];
        let metal = run_on("metal", &args);
        let cpu = run_on("cpu", &args);
        assert_eq!(metal, cpu, "shape {shape:?} mode {mode}");
        last = match metal {
            Ok(lines) => lines,
            Err(errors) => errors,
        };
    }
    last
}

#[test]
fn an_out_of_range_get_is_delivered_to_the_omnia_handler() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let lines = modes_match_the_oracle("1");
    assert_eq!(lines, ["tensor get invalid index", "done"]);
}

#[test]
fn a_plain_do_catches_an_out_of_range_get_at_the_call() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let lines = modes_match_the_oracle("2");
    assert_eq!(lines, ["tensor get invalid index", "done"]);
}

#[test]
fn an_out_of_range_set_in_a_one_lane_kernel_is_delivered_to_the_omnia_handler() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let lines = modes_match_the_oracle("4");
    assert_eq!(lines, ["tensor set invalid index", "done"]);
}
