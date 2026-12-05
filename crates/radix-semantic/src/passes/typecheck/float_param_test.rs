//! Body typing tests for `float`-constrained generic type parameters (`float F`).

use radix_diagnostics::DiagnosticId;
use radix_types::MirMathFunction;

fn compile_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    crate::test_support::analyze_source_with_config(source, config)
}

fn accepts_en(source: &str) {
    let result = compile_en(source);
    assert!(
        result.is_ok(),
        "diagnostics: {:?}\n{source}",
        result.diagnostics
    );
}

fn accepts_la(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "diagnostics: {:?}\n{source}",
        result.diagnostics
    );
}

fn rejects_primary_error(
    source: &str,
    expected_kind: crate::SemanticErrorKind,
    expected_id: DiagnosticId,
    expected_args: &[(&'static str, &str)],
) {
    let result = compile_en(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}\n{source}",
        result.diagnostics
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert!(
        !errors.is_empty(),
        "expected at least 1 error diagnostic, got: {errors:?}\n{source}"
    );
    assert!(
        errors
            .iter()
            .all(|diag| diag.kind != crate::SemanticErrorKind::LoweringError),
        "unexpected lowering error in: {errors:?}\n{source}"
    );
    let diag = errors[0];
    assert_eq!(diag.kind, expected_kind, "diagnostic: {diag:?}");
    assert_eq!(
        diag.diagnostic_id,
        Some(expected_id),
        "diagnostic: {diag:?}"
    );
    for (key, value) in expected_args {
        assert!(
            crate::test_support::has_arg(diag, key, value),
            "expected arg {key}={value} in diagnostic: {diag:?}"
        );
    }
}

#[test]
fn float_param_arithmetic_unary_neg_and_untyped_literals() {
    accepts_en(
        r"fn scale<float F>(F x, F y) → F {
    let F zero ← 0.0
    let F one ← 1
    let F sum ← x + y + 2.5 - 1.0
    let F prod ← -x * 2.0 / 4
    let F const_sum ← 1 + 2
    return sum + prod + zero + one + const_sum
}

main {
    let f32 a ← 1.5
    let f32 b ← 2.5
    print scale(a, b)
}",
    );
}

#[test]
fn float_param_comparisons_and_finite_test() {
    accepts_en(
        r"fn cmp<float F>(F x, F y) → bool {
    let bool a ← x ≺ y
    let bool b ← x ≼ 1.0
    let bool c ← 1.0 ≺ x
    let bool d ← x ≻ 0
    let bool e ← x ≅ y
    let bool f ← x ≅ 1.0
    let bool g ← x ≈ y
    let bool h ← x ≈ 1.0
    let bool k ← x ≇ y
    let bool l ← x ≇ 1.0
    let bool i ← x is finite
    let bool j ← x not is finite
    return a and b and c and d and e and f and g and h and k and l and i and j
}

main {
    let f32 a ← 1.5
    let f32 b ← 2.0
    print cmp(a, b)
}",
    );
}

#[test]
fn float_param_every_mir_math_function_and_numeric_methods() {
    for function in MirMathFunction::SCALAR {
        let name = function.latin_name();
        accepts_la(&format!(
            "functio lifted<fractus F>(F x) → F {{\n    redde x.{name}()\n}}"
        ));
    }
    accepts_en(
        r"fn math_ops<float F>(F x, F y) → F {
    let F a ← x.abs()
    let F b ← x.sqrt()
    let F c ← x.sin() + y.cos()
    let F d ← x.tan() + y.exp() + x.ln() + y.log10()
    return a + b + c + d
}

main {
    let f32 a ← 1.5
    let f32 b ← 2.5
    print math_ops(a, b)
}",
    );
}

#[test]
fn float_param_conversions_both_directions() {
    accepts_en(
        r"fn conv<float F>(F x, i32 n, f64 d) → F ⇥ string {
    let F from_int ← n ↦ F
    let F from_f64 ← d ↦ F
    let f64 to_f64 ← x ↦ f64
    let f32 to_f32 ← x ↦ f32
    let i32 to_i32 ← x ↦ i32 via trunc
    return from_int + from_f64 + (to_f64 ↦ F) + (to_f32 ↦ F) + (to_i32 ↦ F)
}",
    );
}

#[test]
fn float_param_tensor_vector_matrix_positions() {
    accepts_en(
        r"fn agg<float F>(tensor<F, [4]> t, vector<F, size 4> v, matrix<F, [2, 2]> m) → F {
    let tensor<F, [4]> t2 ← (t + t) * 2.0
    let tensor<F, [4]> t3 ← t2.sqrt()
    let vector<F, size 4> v2 ← (v + v) * 0.5
    let vector<F, size 4> v3 ← v2.abs()
    let matrix<F, [2, 2]> m2 ← m + m
    let F s ← t3[0] + v3[0] + m2[[0, 0]]
    return s
}",
    );
}

#[test]
fn float_param_refuses_mixing_with_concrete_f64() {
    rejects_primary_error(
        r"fn bad<float F>(F x, f64 y) → F {
    return x + y
}",
        crate::SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
        &[],
    );
}

#[test]
fn float_param_refuses_mixing_two_distinct_float_params() {
    rejects_primary_error(
        r"fn bad<float F, float G>(F x, G y) → F {
    return x + y
}",
        crate::SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
        &[],
    );
}

#[test]
fn float_param_refuses_comparing_with_concrete_f64() {
    rejects_primary_error(
        r"fn bad<float F>(F x, f64 y) → bool {
    return x ≺ y
}",
        crate::SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
        &[],
    );
}

#[test]
fn float_param_refuses_out_of_range_int_constant_70000() {
    rejects_primary_error(
        r"fn bad<float F>(F x) → F {
    return x + 70000
}",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::FloatConstantOutOfRange,
        &[],
    );
}

#[test]
fn float_param_refuses_out_of_range_int_conversion_70000() {
    rejects_primary_error(
        r"fn bad<float F>() → F {
    return 70000 ↦ F
}",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::FloatConstantOutOfRange,
        &[],
    );
}

#[test]
fn float_param_refuses_inexact_int_constant_for_bf16() {
    rejects_primary_error(
        r"fn bad<float F>() → F {
    let F x ← 257
    return x
}",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::FloatConstantInexact,
        &[],
    );
}

#[test]
fn float_param_refuses_out_of_range_float_literal_70000() {
    rejects_primary_error(
        r"fn bad<float F>() → F {
    let F x ← 70000.0
    return x
}",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::FloatConstantOutOfRange,
        &[],
    );
}

#[test]
fn float_param_refuses_float_to_int_without_rounding_hint() {
    rejects_primary_error(
        r"fn bad<float F>(F x) → i32 {
    return x ↦ i32
}",
        crate::SemanticErrorKind::ConversionInvalid,
        DiagnosticId::FloatToIntegerRequiresRounding,
        &[],
    );
}
