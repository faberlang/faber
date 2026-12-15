//! Regression coverage for matrix intrinsic method typecheck rules.
//!
//! These tests prove that `matrix<T, S>` receivers accept elementwise arithmetic
//! (`addita`, `subtracta`, `multiplicata`, `divisa`), matrix multiplication (`matmul`),
//! and vector application (`applica`) with matching shapes, and reject shape
//! mismatches or non-numeric element types with targeted diagnostics.

use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn rejects(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.diagnostic_id == Some(expected)),
        "expected diagnostic `{expected:?}`, got: {:?}\n{source}",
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

/// A rank-two receiver takes a batched argument whose batch prefix extends
/// its own (none): the result carries the argument's batch dims.
#[test]
fn matrix_matmul_method_accepts_a_symmetric_batch_prefix_argument() {
    accepts(
        r"
functio multiply(tensor<f32, [4, 4]> left, tensor<f32, [256, 4, 512]> right) → tensor<f32, [256, 4, 512]> {
    redde left.matmul(right)
}
",
    );
    accepts(
        r"
functio multiply(tensor<f32, [2, 4, 4]> left, tensor<f32, [2, 4, 4, 512]> right) → tensor<f32, [2, 4, 4, 512]> {
    redde left.matmul(right)
}
",
    );
}

#[test]
fn matrix_matmul_method_rejects_mismatched_symmetric_batch_prefix() {
    rejects(
        r"
functio multiply(tensor<f32, [2, 3, 4]> left, tensor<f32, [4, 3, 4, 512]> right) → tensor<f32, [4, 3, 3, 512]> {
    redde left.matmul(right)
}
",
        DiagnosticId::IncompatibleTensorIndex,
    );
    // The batch prefix must extend the shorter one; rank above four is refused.
    rejects(
        r"
functio multiply(tensor<f32, [2, 4, 4]> left, tensor<f32, [2, 2, 4, 4, 512]> right) → tensor<f32, [2, 2, 4, 4, 512]> {
    redde left.matmul(right)
}
",
        DiagnosticId::MatmulArgumentRankMustBeTwo,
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
        DiagnosticId::IncompatibleTensorIndex,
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
        DiagnosticId::SemanticArgumentTypeMismatch,
    );
}

#[test]
fn determinant_admits_only_supported_float_squares() {
    for ty in ["f32", "f64"] {
        for n in 2..=4 {
            accepts(&format!(
                "functio det(matrix<{ty}, [{n}, {n}]> m) → {ty} {{ redde m.{}() }}",
                radix_intrinsics::IntrinsicId::Determinant.canonical_key()
            ));
        }
    }
    for (ty, shape) in [
        ("i32", "2, 2"),
        ("f32", "2, 3"),
        ("f64", "5, 5"),
        ("f32", "1, 1"),
        ("f16", "2, 2"),
    ] {
        rejects(
            &format!(
                "functio det(matrix<{ty}, [{shape}]> m) → {ty} {{ redde m.{}() }}",
                radix_intrinsics::IntrinsicId::Determinant.canonical_key()
            ),
            DiagnosticId::MatrixDeterminantUnsupported,
        );
    }
}
