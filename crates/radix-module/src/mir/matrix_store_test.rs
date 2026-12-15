#![cfg(all(feature = "mir-clif", feature = "private-tests"))]

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

#[test]
fn matrix_i8_matmul_traps_when_a_finished_cell_leaves_i8() {
    let source = "incipit {\nsit matrix<i8, [1, 2]> a ← [[100, 100]] ↦ matrix<i8, [1, 2]>\nsit matrix<i8, [2, 1]> c ← [[1], [1]] ↦ matrix<i8, [2, 1]>\nsit matrix<i8, [1, 1]> d ← a ⋅ c\nnota d\n}\n";
    let out = run_source_clif_jit(&ClifRunRequest::latin("matrix-store.fab", source));
    assert!(!out.compile_failed, "compile failed: {}", out.stderr);
    assert!(out.stdout_lines.is_empty(), "printed {:?}", out.stdout_lines);
    assert_eq!(out.exit_code, Some(70), "expected store trap exit 70: {}", out.stderr);
}

#[test]
fn matrix_i8_matmul_in_range_cell_runs_and_partial_stay_exact() {
    let source = "incipit {\nsit matrix<i8, [1, 2]> a ← [[100, 100]] ↦ matrix<i8, [1, 2]>\nsit matrix<i8, [2, 1]> b ← [[1], [-1]] ↦ matrix<i8, [2, 1]>\nsit matrix<i8, [1, 1]> d ← a ⋅ b\nnota d\n}\n";
    let out = run_source_clif_jit(&ClifRunRequest::latin("matrix-store.fab", source));
    assert_eq!(out.assert_ok(), &["[[0]]"]);
}
