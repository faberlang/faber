//! Admission tests for `float`-constrained generic type parameters.

use radix_diagnostics::DiagnosticId;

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
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_single_sem011(source: &str, expected_id: DiagnosticId, rejected: &str, param: &str) {
    let result = compile_en(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert_eq!(
        errors.len(),
        1,
        "expected exactly 1 error diagnostic, got: {errors:?}"
    );
    let diag = errors[0];
    assert_eq!(diag.kind, crate::SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        diag.diagnostic_id,
        Some(expected_id),
        "diagnostic: {diag:?}"
    );
    assert!(
        crate::test_support::has_arg(diag, "rejected", rejected),
        "expected rejected={rejected} in diagnostic: {diag:?}"
    );
    assert!(
        crate::test_support::has_arg(diag, "param", param),
        "expected param={param} in diagnostic: {diag:?}"
    );
}

#[test]
fn float_param_accepts_binary_widths_and_default_f32() {
    accepts_en(
        r"fn id<float F = f32>(F value) → F {
    return value
}

fn zero<float F = f32>() → i32 {
    return 0
}

main {
    let f16 a ← 1.0
    let bf16 b ← 1.0
    let f32 c ← 1.5
    let f64 d ← 2.5
    print id<f16>(a)
    print id<bf16>(b)
    print id<f32>(c)
    print id<f64>(d)
    print zero()
}",
    );
}

#[test]
fn float_param_rejects_bare_float_in_explicit_inferred_and_default() {
    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let float x ← 3.5
    print id<float>(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "float",
        "F",
    );

    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let float x ← 3.5
    print id(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "float",
        "F",
    );

    rejects_single_sem011(
        r"fn zero<float F = float>() → i32 {
    return 0
}

main {
    print 0
}",
        DiagnosticId::FloatParamDefaultNotFloat,
        "float",
        "F",
    );

    rejects_single_sem011(
        r"class Box<float F = float> {
    let F value
}

main {
    print 0
}",
        DiagnosticId::FloatParamDefaultNotFloat,
        "float",
        "F",
    );
}

#[test]
fn float_param_rejects_explicit_non_float() {
    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let i32 x ← 1
    print id<i32>(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "i32",
        "F",
    );
}

#[test]
fn float_param_rejects_inferred_non_float() {
    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let i32 x ← 1
    print id(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "i32",
        "F",
    );
}

#[test]
fn float_param_rejects_explicit_and_inferred_policy_float() {
    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let trapping<f32> x ← 1.5
    print id<trapping<f32>>(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "trapping<f32>",
        "F",
    );

    rejects_single_sem011(
        r"fn id<float F>(F value) → F {
    return value
}

main {
    let saturating<f32> x ← 1.5
    print id(x)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "saturating<f32>",
        "F",
    );
}

#[test]
fn float_param_accepts_rigid_enclosing_float_param_in_function_and_genus() {
    accepts_en(
        r"fn inner<float F>(F value) → F {
    return value
}

fn outer<float G>(G value) → G {
    return inner(value)
}

class Box<float H> {
    let H value

    fn read() → H {
        return inner(self.value)
    }
}

fn use_box(Box<f32> box) → f32 {
    return box.read()
}

main {
    let f32 x ← 1.5
    print outer(x)
}",
    );
}

#[test]
fn float_param_rejects_unconstrained_rigid_type_param() {
    rejects_single_sem011(
        r"fn inner<float F>(F value) → F {
    return value
}

fn outer<T>(T value) {
    inner(value)
}

main {
    outer(1)
}",
        DiagnosticId::FloatParamTypeArgNotFloat,
        "T",
        "F",
    );
}

#[test]
fn float_param_rejects_non_float_default_on_function_without_duplicate_at_call() {
    rejects_single_sem011(
        r"fn zero<float F = i32>() → i32 {
    return 0
}

main {
    print 0
}",
        DiagnosticId::FloatParamDefaultNotFloat,
        "i32",
        "F",
    );

    rejects_single_sem011(
        r"fn zero<float F = i32>() → i32 {
    return 0
}

main {
    let _ x ← zero()
    print x
}",
        DiagnosticId::FloatParamDefaultNotFloat,
        "i32",
        "F",
    );
}

#[test]
fn float_param_rejects_non_float_default_on_genus_even_when_uncalled() {
    rejects_single_sem011(
        r"class Box<float F = trapping<f32>> {
    let F value
}

main {
    print 0
}",
        DiagnosticId::FloatParamDefaultNotFloat,
        "trapping<f32>",
        "F",
    );
}
