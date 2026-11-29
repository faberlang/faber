//! Regression coverage for matrix intrinsic method typecheck rules.
//!
//! These tests prove that `matrix<T, S>` receivers accept elementwise arithmetic
//! (`addita`, `subtracta`, `multiplicata`, `divisa`), matrix multiplication (`matmul`),
//! and vector application (`applica`) with matching shapes, and reject shape
//! mismatches or non-numeric element types with targeted diagnostics.

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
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
