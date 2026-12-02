//! Execution receipts for the dynamic-gather behavior fixtures on the Cranelift
//! JIT device lanes.
//!
//! The cases are spawned directly, so the trapping fixture's
//! `[build] target = "rust"` corpus pin (which keeps the checked store away from
//! the device backends that have no checked-store guard, AMD and WGSL) does not
//! select their lane here:
//!
//! ```text
//! faber run --target clif-jit --device cpu   corpus/behavior/dynamic-ranged-tensor-gather/main.fab -- 1
//! faber run --target clif-jit --device metal corpus/behavior/dynamic-ranged-tensor-gather/main.fab -- 1
//! faber run --target clif-jit --device cpu   corpus/behavior/dynamic-trapping-tensor-gather/main.fab -- 1
//! faber run --target clif-jit --device metal corpus/behavior/dynamic-trapping-tensor-gather/main.fab -- 1
//! ```
//!
//! `dynamic-ranged-tensor-gather` converts a runtime id through a saturating
//! `0 ‥ 4` range and gathers expert rows; every id is clamped in range, so no
//! device refuses the kernel and both device rows print the fixture's `bad 0`
//! stdout oracle. The CPU row runs on any host. The Metal row runs on macOS and
//! skips when the runtime reports no Metal device (`error[E0477]`), failing
//! instead when `FABER_REQUIRE_METAL` is set so an unavailable device cannot
//! count as proof. Recorded device: Apple M5 Max (32-core GPU, Metal 4), both
//! rows `bad 0`.
//!
//! `dynamic-trapping-tensor-gather` stores the same runtime id straight into a
//! `trapping<i32, 0 ‥ 4>` cell. Its device rows are ignored because the fixture
//! does not reach the device lane yet: MIR lowering refuses its host check's
//! `let int e ← idx[[t]]` binding with `error[E0470]` (phase `mir`, span over the
//! `idx[[t]]` element read, no message) before any device starts. The minimal
//! repro is a host `let int` binding initialized directly from an `i32` tensor
//! element read, which fails to lower even for a kernel-free program:
//!
//! ```text
//! main {
//!     mut tensor<i32, [4]> t ← ti32[4] {}
//!     t[[0]] ← 7
//!     let int x ← t[[0]]
//!     print "§(x)"
//! }
//! ```
//!
//! Binding the same read through an intermediate `i32` cell and then into the
//! `int` cell lowers and runs, so the gap is the direct element-read widening,
//! not the trapping store or the device guard. The fixture keeps its Rust pin
//! and its `let int` host check unchanged.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const RANGED: &str = "dynamic-ranged-tensor-gather";
const TRAPPING: &str = "dynamic-trapping-tensor-gather";

fn case_source(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior")
        .join(case)
        .join("main.fab")
}

/// The case's `+++ text stdout` section, the exact bytes a passing run prints.
fn stdout_oracle(source: &Path) -> String {
    let text = fs::read_to_string(source).expect("corpus case");
    radix::module::driver::stream_section_text(&text, radix::module::driver::SectionStream::Stdout)
        .expect("corpus stdout oracle")
}

fn run_case(source: &Path, device: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", device])
        .arg(source)
        .arg("--")
        .arg("1")
        .stdin(Stdio::null())
        .output()
        .expect("run faber on the clif-jit device lane")
}

fn assert_oracle(output: &Output, case: &str, device: &str) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{case} on {device} failed: {:?}\nstdout={stdout:?}\nstderr={stderr:?}",
        output.status.code()
    );
    let expected = stdout_oracle(&case_source(case));
    assert_eq!(
        stdout, expected,
        "{case} on {device} diverged from its stdout oracle; stderr={stderr:?}"
    );
}

/// Assert a device row against the case's stdout oracle, skipping only when the
/// runtime reports no Metal device.
fn assert_device_row(case: &str, device: &str) {
    let output = run_case(&case_source(case), device);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.lines().any(|line| line.starts_with("error[E0477]")) {
        assert!(
            std::env::var_os("FABER_REQUIRE_METAL").is_none(),
            "FABER_REQUIRE_METAL is set but {case} found no Metal device:\n{stderr}"
        );
        eprintln!("{case} on {device}: no Metal device: skipped");
        return;
    }
    assert_oracle(&output, case, device);
}

#[test]
fn ranged_gather_runs_on_the_cpu_device() {
    assert_device_row(RANGED, "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn ranged_gather_runs_on_the_metal_device() {
    assert_device_row(RANGED, "metal");
}

#[test]
#[ignore = "the fixture's host check binds `let int e ← idx[[t]]`, which MIR lowering refuses with E0470 before any device starts"]
fn trapping_gather_runs_on_the_cpu_device() {
    assert_device_row(TRAPPING, "cpu");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "the fixture's host check binds `let int e ← idx[[t]]`, which MIR lowering refuses with E0470 before any device starts"]
fn trapping_gather_runs_on_the_metal_device() {
    assert_device_row(TRAPPING, "metal");
}
