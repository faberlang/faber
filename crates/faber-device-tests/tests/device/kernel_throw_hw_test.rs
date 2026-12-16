//! A constant throw from a lane kernel, delivered to `do all ... catch`, on a
//! physical Metal device.
//!
//! `corpus/device/c4-kernel-throw` runs `scale`, a lane kernel declaring `⇥ string`
//! that throws a constant text at a negative cell (two throw sites, see the
//! package). The run on `--device metal` must print exactly what the sequential
//! oracle (`--device cpu`, which runs the throw on the host) prints:
//!
//! - mode 0: a clean input prints the normal result;
//! - mode 1: several negative lanes, `do all` delivers ONE error (the lowest
//!   lane's, whichever site it came from);
//! - mode 2: the same with a plain `do`, caught at the call;
//! - mode 3: thrown through a `⇥ string` function and uncaught in `main`: the
//!   run aborts with the thrown text;
//! - mode 4: the `do all` body reads a cell of the faulted output right after
//!   the call: the fault is delivered at that host read, so the read prints
//!   nothing.
//!
//! `corpus/device/c4-kernel-throw-inline` pins a throwing kernel inlined into
//! another kernel: the callee's throws are throw sites of the caller.
//!
//! Skips without Metal.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection as CoreDeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

fn have_metal() -> bool {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        CoreDeviceSelection::from_spelling("metal").expect("metal spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok()
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run.
fn run_on(device: &str, args: &[&str]) -> Result<Vec<String>, Vec<String>> {
    run_package_on("c4-kernel-throw", device, args)
}

fn run_package_on(package: &str, device: &str, args: &[&str]) -> Result<Vec<String>, Vec<String>> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&acceptance_package(package), target, args)).into_stdout_or_debug_lines()
}

const SHAPES: [[&str; 2]; 2] = [["7", "5"], ["9", "6"]];

#[test]
fn recoverable_kernel_prefix_matches_the_reference_on_compiled_cpu_chunks() {
    let source_dir = acceptance_package("c4-kernel-throw");
    let temp = tempfile::tempdir().expect("temporary package directory");
    std::fs::create_dir_all(temp.path().join("src")).expect("create source directory");
    std::fs::copy(
        source_dir.join("faber.toml"),
        temp.path().join("faber.toml"),
    )
    .expect("copy package manifest");
    let source = std::fs::read_to_string(source_dir.join("src/main.fab"))
        .expect("read throwing-kernel fixture");
    let marker = "    if mode ≡ 0 {";
    let source = source.replacen(
        marker,
        "    for range 0 ‥ rows let i {\n        for range 0 ‥ cols let j {\n            print dst[[i, j]]\n        }\n    }\n    if mode ≡ 0 {",
        1,
    );
    assert_ne!(
        source,
        std::fs::read_to_string(source_dir.join("src/main.fab")).unwrap()
    );
    std::fs::write(temp.path().join("src/main.fab"), source).expect("write regression package");

    let args = ["7", "5", "1"];
    // Compare every pre-fault write, including the unchanged suffix, on real CPU chunks.
    let mut req = request(temp.path(), ClifTestTarget::Cpu, &args);
    req.cpu_workers = Some(2);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "native throwing kernel failed: {}",
        run.stderr
    );
    let stdout = &run.stdout_lines;
    assert_eq!(stdout.len(), 37, "error, 35 tensor values, and completion");
    assert_eq!(stdout[0], "negative lane");
    assert_eq!(&stdout[1..4], ["2.0", "4.0", "6.0"]);
    assert!(stdout[4..36].iter().all(|line| line == "0.0"));
    assert_eq!(stdout[36], "done");
    let receipt = run.runtime_receipt.as_ref().expect("CPU work counters");
    assert!(receipt.cpu_native_evaluations > 0);
    assert_eq!(
        receipt.cpu_native_evaluations,
        receipt.cpu_evaluator_invocations
    );
}

/// Run `mode` on both devices, assert the outputs agree, return them.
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
fn do_all_delivers_one_error_from_the_lowest_lane() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    // Lane 3 (site 1) beats the last row's cell (site 0): lowest lane wins
    // across sites.
    let lines = modes_match_the_oracle("1");
    assert_eq!(lines, ["negative lane", "done"]);
}

#[test]
fn a_plain_do_catches_at_the_call() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let lines = modes_match_the_oracle("2");
    assert_eq!(lines, ["negative lane", "done"]);
}

#[test]
fn a_host_read_of_a_faulted_output_delivers_before_the_read_completes() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    // The cell would read as a number if the read completed first; the oracle
    // (`--device cpu`) throws at the call and never reaches the read.
    let lines = modes_match_the_oracle("4");
    assert_eq!(lines, ["negative lane", "done"]);
}

/// A throwing kernel inlined into another kernel: `shape` picks the 8- or
/// 13-cell kernel, `mode` the input.
fn inline_matches_the_oracle(mode: &str) -> Vec<String> {
    let mut last = Vec::new();
    for shape in ["0", "1"] {
        let args = [shape, mode];
        let metal = run_package_on("c4-kernel-throw-inline", "metal", &args);
        let cpu = run_package_on("c4-kernel-throw-inline", "cpu", &args);
        assert_eq!(metal, cpu, "shape {shape} mode {mode}");
        last = metal.unwrap_or_else(|errors| errors);
    }
    last
}

#[test]
fn an_inlined_throw_is_delivered_to_the_omnia_handler() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    assert_eq!(inline_matches_the_oracle("1"), ["negative lane", "done"]);
}

#[test]
fn the_first_inlined_throw_in_program_order_wins() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    assert_eq!(
        inline_matches_the_oracle("2"),
        ["very negative lane", "done"]
    );
}
