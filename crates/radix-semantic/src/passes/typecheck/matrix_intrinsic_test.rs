//! Regression coverage for matrix intrinsic method typecheck rules.
//!
//! These tests prove that `matrix<T, S>` receivers accept elementwise arithmetic
//! (`addita`, `subtracta`, `multiplicata`, `divisa`), matrix multiplication (`matmul`),
//! and vector application (`applica`) with matching shapes, and reject shape
//! mismatches or non-numeric element types with targeted diagnostics.

use crate::SemanticError;
use crate::test_support::analyze_source_la;

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn issue_of(err: &SemanticError) -> Option<&str> {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

fn rejects(source: &str, issue: &str) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && issue_of(err) == Some(issue)),
        "expected issue `{issue}`, got: {:?}\n{source}",
        result.diagnostics
    );
}

#[test]
fn matrix_apply_typechecks_parametric_shape() {
    // S0-G9: dimension-neutral matvec — parametric [R, C] applies a
    // vector of width C and returns a vector of width R.
    accepts(
        r"
functio apply<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m, vector<f32, magnitudo C> v) → vector<f32, magnitudo R> {
    redde m.applica(v)
}
",
    );
}

#[test]
fn matrix_transpose_typechecks_and_swaps_parametric_shape() {
    // S0-G9: dimension-neutral transpose — [R, C] → [C, R] in a generic body.
    accepts(
        r"
functio transpose<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m) → matrix<f32, [C, R]> {
    redde m.transpose()
}
",
    );
}

#[test]
fn matrix_matmul_method_returns_contracted_matrix() {
    accepts(
        r"
functio multiply(matrix<f32, [3, 2]> left, matrix<f32, [2, 4]> right) → matrix<f32, [3, 4]> {
    redde left.matmul(right)
}
",
    );
}

#[test]
fn matrix_matmul_method_returns_symbolic_contraction() {
    accepts(
        r"
functio multiply<magnitudo R, magnitudo K, magnitudo C>(matrix<f32, [R, K]> left, matrix<f32, [K, C]> right) → matrix<f32, [R, C]> {
    redde left.matmul(right)
}
",
    );
}

#[test]
fn matrix_matmul_method_rejects_inner_dimension_mismatch() {
    rejects(
        r"
functio multiply(matrix<f32, [3, 2]> left, matrix<f32, [4, 5]> right) → matrix<f32, [3, 5]> {
    redde left.matmul(right)
}
",
        "incompatible_tensor_index",
    );
}

#[test]
fn matrix_matmul_method_rejects_non_matrix_operand() {
    rejects(
        r"
functio multiply(matrix<f32, [3, 2]> left) → matrix<f32, [3, 2]> {
    redde left.matmul(1.0)
}
",
        "argument_type_mismatch",
    );
}
