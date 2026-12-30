//! One-case `faber test` execution over an explicitly admitted Metal session.
//!
//! The case below is the standalone device case from the issue: a kernel fills
//! one element and the test asserts the written value. Over
//! `MetalRuntime<FakeMetalDriver>` the fake driver's `launch` only validates
//! and captures the launch — it never computes — so the readback stays zero
//! and both the correct assertion (7) and a wrong one (8) fail as assertion
//! failures, never as device refusals. The proof of dispatch is the receipt:
//! the selected-backend line plus a runtime receipt whose launch and KIR
//! launch counts are at least one, snapshotted after dispatch so the
//! assertion abort (which exits the process directly) cannot bypass it.
//! A registry with no Metal runtime must refuse explicitly with no receipt,
//! no launches, and no CPU fallback (a CPU fallback would make the correct
//! assertion pass). Public `faber test --device metal` admission is unchanged
//! and is not exercised here.

use crate::package::clif_device::test_support::{
    ClifTestRequest, ClifTestRun, ClifTestTarget, request, run_package,
};
use std::path::PathBuf;
use tempfile::TempDir;

const CASE_NAME: &str = "device writes one value";

fn write_source(name: &str, source: &str) -> (TempDir, PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix("faber-device-metal-case-")
        .tempdir()
        .expect("temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, source).expect("write case source");
    (dir, path)
}

/// The issue's case with `expected` as the asserted written value.
fn device_case_source(expected: i32) -> String {
    format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel fill(mut tensor<i32, [1]> out) → void {{\n    for from out at [i] thread lane {{ out[[i]] ← 7 }}\n}}\n\n+++ faber test\ntest \"{CASE_NAME}\" {{\n    mut tensor<i32, [1]> out ← empty\n    do device {{ fill(mut out) }}\n    assert out[[0]] ≡ {expected}\n}}\n"
    )
}

fn metal_case_request(path: &PathBuf, target: ClifTestTarget) -> ClifTestRequest {
    let mut request = request(path, target, &[]);
    request.case_name = Some(CASE_NAME.to_owned());
    request
}

/// The case ran on Metal: a metal selected-backend receipt line and a runtime
/// receipt recording at least one launch.
fn assert_metal_dispatch(run: &ClifTestRun) {
    let receipt = run
        .receipt
        .as_deref()
        .expect("metal session prints its selected-backend receipt");
    assert!(
        receipt.starts_with("device: selected backend `metal` on "),
        "receipt line names metal: {receipt}"
    );
    let Some(runtime) = run.runtime_receipt.as_ref() else {
        panic!(
            "runtime receipt recorded from the dispatch snapshot: exit={} stderr={}",
            run.exit_status, run.stderr
        );
    };
    let launches = runtime.launch_count.max(runtime.gpu_launch_count);
    assert!(launches >= 1, "at least one launch recorded: {runtime:?}");
    let kir_launches: u64 = runtime
        .kir_launches
        .iter()
        .map(|(_, _, _, count)| *count)
        .sum();
    assert!(
        kir_launches >= 1 || !runtime.launch_log_entries.is_empty(),
        "a KIR or logged launch was recorded: {runtime:?}"
    );
    if kir_launches >= 1 {
        assert!(
            runtime
                .kir_launches
                .iter()
                .any(|(_, _, target, _)| target.contains("metal")),
            "a KIR launch targeted metal: {:?}",
            runtime.kir_launches
        );
    }
}

/// The outcome is an assertion failure, not a device refusal: the child
/// aborted on the assertion (never the refusal status 125, never a pass).
fn assert_assertion_failure_not_refusal(run: &ClifTestRun) {
    assert_ne!(run.exit_status, 0, "assertion must fail: {}", run.stderr);
    assert_ne!(
        run.exit_status, 125,
        "case must not be refused: {}",
        run.stderr
    );
    assert!(
        run.stderr.contains("abort:"),
        "assertion abort line present: {}",
        run.stderr
    );
    assert!(
        !run.stderr.contains("faber test refused:"),
        "no refusal line: {}",
        run.stderr
    );
}

#[test]
fn fake_metal_case_dispatches_and_assert_seven_fails_as_assertion() {
    let (_dir, path) = write_source("device.fab", &device_case_source(7));
    let run = run_package(metal_case_request(&path, ClifTestTarget::FakeMetalCase));
    assert_metal_dispatch(&run);
    assert_assertion_failure_not_refusal(&run);
}

#[test]
fn fake_metal_case_wrong_assert_also_dispatches_as_assertion() {
    let (_dir, path) = write_source("device.fab", &device_case_source(8));
    let run = run_package(metal_case_request(&path, ClifTestTarget::FakeMetalCase));
    assert_metal_dispatch(&run);
    assert_assertion_failure_not_refusal(&run);
}

#[test]
fn missing_metal_case_refuses_explicitly_without_fallback() {
    let (_dir, path) = write_source("device.fab", &device_case_source(7));
    let run = run_package(metal_case_request(&path, ClifTestTarget::MissingMetalCase));
    // Explicit refusal by name, with no Metal receipt, no runtime receipt,
    // and no CPU fallback (which would have made assertion 7 pass).
    assert_eq!(run.exit_status, 125, "stderr: {}", run.stderr);
    assert!(
        run.stderr.contains("faber test refused:"),
        "refusal is named: {}",
        run.stderr
    );
    assert!(
        !run.stderr.contains("abort:"),
        "no assertion abort ran: {}",
        run.stderr
    );
    assert_eq!(run.receipt, None, "no backend was admitted");
    assert_eq!(run.runtime_receipt, None, "zero launches were recorded");
}

#[test]
fn host_only_case_runs_without_metal_dispatch() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn one() → i32 {\n    return 1\n}\n\n+++ faber test\ntest \"host only\" {\n    assert one() ≡ 1\n}\n";
    let (_dir, path) = write_source("host.fab", source);
    let mut host_request = request(&path, ClifTestTarget::FakeMetalCase, &[]);
    host_request.case_name = Some("host only".to_owned());
    let run = run_package(host_request);
    assert_eq!(run.exit_status, 0, "stderr: {}", run.stderr);
    assert_eq!(run.runtime_receipt, None, "no device launch recorded");
    assert!(
        run.receipt.is_none(),
        "no device session was opened: {:?}",
        run.receipt
    );
}

#[test]
fn cpu_oracle_prints_the_written_value() {
    // The ordinary CPU run route over the same kernel: the value really is 7
    // there, which is why a CPU fallback for the missing-Metal case above
    // would have passed instead of refusing.
    let source = device_case_source(7).replace(
        "+++ faber test\ntest \"device writes one value\" {\n    mut tensor<i32, [1]> out ← empty\n    do device { fill(mut out) }\n    assert out[[0]] ≡ 7\n}\n",
        "main {\n    mut tensor<i32, [1]> out ← empty\n    do device { fill(mut out) }\n    print out[[0]]\n}\n",
    );
    assert!(source.contains("main {"), "cpu oracle source: {source}");
    let (_dir, path) = write_source("device_main.fab", &source);
    let run = run_package(request(&path, ClifTestTarget::Cpu, &[]));
    let receipt_line = run.receipt.clone();
    // A host whose total memory cannot be read admits a CPU session with a
    // zero-byte budget, so no device allocation can run there; the oracle
    // asserts on every host that reports a budget.
    if receipt_line
        .as_deref()
        .is_some_and(|line| line.contains("memory budget 0 bytes"))
    {
        eprintln!("cpu oracle skipped: host reports a zero-byte memory budget");
        return;
    }
    let stderr = run.stderr.clone();
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("cpu oracle failed: {err}\nstderr: {stderr}"));
    assert_eq!(stdout, ["7"]);
    assert!(
        receipt_line
            .as_deref()
            .is_some_and(|line| line.starts_with("device: selected backend `cpu` on ")),
        "cpu receipt line: {receipt_line:?}"
    );
}
