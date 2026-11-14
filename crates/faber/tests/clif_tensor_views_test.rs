//! Native fault exits, scalar arguments and storage-sharing tensor views use the corpus oracle.

#![cfg(all(feature = "runner", feature = "mir-clif", feature = "device"))]

use std::path::Path;
use std::process::Command;

#[test]
fn checked_kernel_exits_and_tensor_views_match_the_corpus() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for case in [
        "lista-tensor-conversio/tensor-fractus-to-numerus-conversio-typechecks",
        "lista-tensor-conversio/tensor-numerus-to-fractus-conversio-typechecks",
        "kernel-requirements/a-kernel-conversion-without-a-default-fails-through-its-error-channel",
        "kernel-requirements/a-kernel-range-step-that-is-not-positive-traps",
        "kernel-requirements/a-kernel-range-takes-a-run-time-step",
        "tensor-type-directed/dynamic-tensor-conversions-accept-payload-first",
        "tensor-type-directed/static-formata-accepts-equal-element-count-reshape",
        "tensor-type-directed/static-tensor-formata-accepts-complete-type-arg",
        "host-kernel/an-f64-kernel-adds-a-half",
        "lista-tensor-conversio/sparse-tensor-conversio-typechecks-both-directions",
        "kernel-arg-exclusivity/a-scalar-argument-never-overlaps",
        "borrow-nonmut-tensor-write/kernel-write-through-a-mut-tensor-param-is-accepted",
        "tensor-math/a-matmul-cell-past-the-element-range-is-checked",
        "tensor-math/an-elementwise-lane-store-is-checked-per-element",
        "tensor-math/tensor-matmul-dot-products-are-exact-and-store-per-element",
        "matrix-bracket-access/bracket-sugar-reads-writes-and-queries",
        "matrix-bracket-access/computed-coordinate-methods-read-write-and-fall-back",
        "matrix-bracket-access/computed-out-of-range-bracket-read-traps",
        "tensor-bracket-range/matrix-bracket-slot-range-runs",
        "tensor-bracket-range/tensor-bracket-range-rank2-slots-slice-and-drop",
    ] {
        let path = root.join("corpus/behavior").join(case).join("main.fab");
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .arg("corpus")
            .arg(path)
            .args(["--target", "clif-jit"])
            .output()
            .expect("corpus child");
        assert!(
            output.status.success(),
            "{case}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: serde_json::Value = serde_json::from_slice(
            output
                .stdout
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .next_back()
                .expect("summary"),
        )
        .expect("JSON summary");
        assert_eq!(summary["passed"], 1, "{case}: {summary}");
        assert_eq!(summary["expected_failures"], 0, "{case}: {summary}");
    }
}
