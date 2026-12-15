//! Operator consistency (2026-10-04): the K4 lifting rule applies to a
//! register `matrix` exactly as to a `vector` or a tensor (rule 15.1, "the
//! same lifting rule applies to `vector` and `matrix`"): `+ - * / % ÷` against
//! a scalar on either side, unary `-`, and `÷`, `⊔`, `⊓` between two matrices
//! of one shape. `matrix * matrix` and `matrix / matrix` point at the
//! elementwise glyphs, `matrix % matrix` says `%` takes a scalar, `≈ ≉` wait
//! for the tensor ruling, and matrix with matrix `+ -` and the glyph products
//! are unchanged. Each cell is typed by the scalar range rule for the operator
//! (operator ruling 2026-10-15, prior work; width applies only at the
//! store).

use crate::SemanticErrorKind;
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

const M: &str = "matrix<f32, [2, 3]>";

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

fn rejects(source: &str, kind: SemanticErrorKind, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.kind == kind && err.diagnostic_id == Some(expected)),
        "expected {kind:?} `{expected:?}`, got: {:?}\n{source}",
        result.diagnostics
    );
}

fn function(params: &str, ret: &str, body: &str) -> String {
    format!("functio lifted({params}) → {ret} {{\n    redde {body}\n}}")
}

#[test]
fn a_scalar_on_either_side_lifts_every_arithmetic_operator() {
    for op in ["+", "-", "*", "/", "%", "÷"] {
        accepts(&function(&format!("{M} a, f32 s"), M, &format!("a {op} s")));
        accepts(&function(&format!("{M} a, f32 s"), M, &format!("s {op} a")));
    }
}

#[test]
fn an_untyped_literal_adopts_the_matrix_element() {
    accepts(&function(&format!("{M} a"), M, "a * 0.5"));
    accepts(&function(&format!("{M} a"), M, "2.0 * a"));
    accepts(&function(&format!("{M} a"), M, "a + 1"));
    accepts(&function(
        "matrix<i32, [2, 2]> a",
        "matrix<i64, [2, 2]>",
        "a / 2",
    ));
}

#[test]
fn unary_minus_keeps_the_matrix_type() {
    accepts(&function(&format!("{M} a"), M, "-a"));
    accepts(&function(
        "matrix<i32, [2, 2]> a",
        "matrix<i32, [2, 2]>",
        "-a",
    ));
}

#[test]
fn the_shape_is_kept_and_a_wrong_result_shape_is_rejected() {
    rejects(
        &function(&format!("{M} a, f32 s"), "matrix<f32, [3, 2]>", "a * s"),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
    );
}

#[test]
fn a_float_lane_joins_as_scalars_do() {
    accepts(&function(
        &format!("{M} a, f64 s"),
        "matrix<f64, [2, 3]>",
        "a * s",
    ));
    rejects(
        &function(&format!("{M} a, f64 s"), M, "a * s"),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
    );
}

#[test]
fn an_integer_cell_takes_the_scalar_range_rule() {
    // Each cell is typed by the scalar range rule for its operator (operator
    // ruling 2026-10-15, prior work): an integer intermediate widens and
    // the width applies only at the store. `a * 2` over `i8` is [-256, 254]
    // (`i16`); `10 - a` over `u8` is [-245, 10] (`i16`).
    accepts(&function(
        "matrix<i8, [2, 2]> a",
        "matrix<i16, [2, 2]>",
        "a * 2",
    ));
    accepts(&function(
        "matrix<u8, [2, 2]> a",
        "matrix<i16, [2, 2]>",
        "10 - a",
    ));
    // Ruling 23: integers divide to a float, `i32` to `f64`, `u8` to `f32`.
    accepts(&function(
        "matrix<i32, [2, 2]> a",
        "matrix<f64, [2, 2]>",
        "a ÷ 2",
    ));
    accepts(&function(
        "matrix<u8, [2, 2]> a",
        "matrix<f32, [2, 2]>",
        "a ÷ 2",
    ));
}

#[test]
fn a_family_crossing_needs_an_explicit_conversion() {
    rejects(
        &function(&format!("{M} a, i32 s"), M, "a * s"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
}

#[test]
fn a_non_numeric_peer_is_rejected() {
    rejects(
        &function(&format!("{M} a, textus s"), M, "a * s"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn matrix_times_matrix_points_at_the_glyphs() {
    rejects(
        &function(&format!("{M} a, {M} b"), M, "a * b"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::MatrixMultiplyRequiresGlyph,
    );
}

/// `a / b` and `a % b` between two matrices point at the elementwise glyphs
/// and the scalar rule, naming the aggregate.
#[test]
fn matrix_by_matrix_division_and_remainder_point_at_the_alternatives() {
    for (op, expected) in [
        ("/", DiagnosticId::ElementwiseDivisionRequiresGlyph),
        ("%", DiagnosticId::ElementwiseRemainderRequiresScalar),
    ] {
        let source = function(&format!("{M} a, {M} b"), M, &format!("a {op} b"));
        let result = analyze_source_la(&source);
        assert!(
            result.diagnostics.iter().any(|err| err.is_error()
                && err.kind == SemanticErrorKind::OperandTypesInvalid
                && err.diagnostic_id == Some(expected)
                && err
                    .args
                    .iter()
                    .any(|arg| arg.name == "kind" && arg.value == "matrix")),
            "{expected:?}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn matrix_with_matrix_plus_minus_and_the_glyph_products_are_unchanged() {
    for op in ["+", "-", "⊙", "⊘"] {
        accepts(&function(&format!("{M} a, {M} b"), M, &format!("a {op} b")));
    }
}

#[test]
fn true_division_and_the_extrema_pair_matrices_of_one_shape_only() {
    accepts(&function(&format!("{M} a, {M} b"), M, "a ÷ b"));
    for op in ["÷", "⊔", "⊓"] {
        rejects(
            &function(
                &format!("{M} a, matrix<f32, [3, 2]> b"),
                M,
                &format!("a {op} b"),
            ),
            SemanticErrorKind::TypeMismatch,
            DiagnosticId::IncompatibleTensorIndex,
        );
    }
}

#[test]
fn the_extrema_lift_over_a_matrix() {
    for op in ["⊔", "⊓"] {
        accepts(&function(&format!("{M} a, f32 s"), M, &format!("a {op} s")));
        accepts(&function(&format!("{M} a"), M, &format!("a {op} 1.0")));
        accepts(&function(&format!("{M} a, {M} b"), M, &format!("a {op} b")));
        rejects(
            &function(
                &format!("{M} a, vector<f32, magnitudo 3> v"),
                M,
                &format!("a {op} v"),
            ),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::SemanticArgumentTypeMismatch011,
        );
    }
}

#[test]
fn approximate_equality_over_a_matrix_pair_returns_bool_and_rejects_scalar() {
    for op in ["≈", "≉"] {
        accepts(&function(
            &format!("{M} a, {M} b"),
            "bivalens",
            &format!("a {op} b"),
        ));
        rejects(
            &function(&format!("{M} a, f32 b"), "bivalens", &format!("a {op} b")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
        );
    }
}

#[test]
fn a_matrix_beside_a_tensor_or_vector_keeps_its_own_rule() {
    for peer in ["tensor<f32, [2, 3]> t", "vector<f32, magnitudo 3> t"] {
        let result = analyze_source_la(&function(&format!("{M} a, {peer}"), M, "a * t"));
        assert!(!result.is_ok(), "{peer}: {:?}", result.diagnostics);
    }
}
