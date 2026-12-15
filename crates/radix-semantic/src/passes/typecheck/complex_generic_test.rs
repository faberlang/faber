//! Post-specialization validation tests for `complex<T>` components across
//! generic functions, symbolic parameterized floats, aliases, and structs.

use radix_diagnostics::DiagnosticId;

fn compile_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    crate::test_support::analyze_source_with_config(source, config)
}

fn expect_sem008(source: &str, expected_id: DiagnosticId) {
    let result = compile_en(source);
    assert!(
        !result.is_ok(),
        "expected SEM008:{expected_id:?}, but analysis succeeded:\n{source}"
    );
    let has_expected = result.diagnostics.iter().any(|diag| {
        diag.kind == crate::SemanticErrorKind::LoweringError
            && diag.diagnostic_id == Some(expected_id)
    });
    assert!(
        has_expected,
        "expected SEM008:{expected_id:?}, got diagnostics: {:?}\n{source}",
        result.diagnostics
    );
}

fn expect_ok(source: &str) {
    let result = compile_en(source);
    assert!(
        result.is_ok(),
        "expected success, got diagnostics: {:?}\n{source}",
        result.diagnostics
    );
}

#[test]
fn generic_function_explicit_non_float_component_rejected() {
    expect_sem008(
        r"fn id<T>(complex<T> z) → complex<T> {
    return z
}

main {
    let i32 x ← 1
    let _ z ← id<i32>(x)
    print z
}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn generic_function_inferred_non_float_component_rejected() {
    expect_sem008(
        r"fn make<T>(T x) → complex<T> {
    return complex<T> { re ← x, im ← x }
}

main {
    let i32 x ← 1
    let _ z ← make(x)
    print z
}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn generic_function_body_only_complex_component_rejected() {
    expect_sem008(
        r"fn body_only<T>(T x) → T {
    let complex<T> z ← complex<T> { re ← x, im ← x }
    return z.re
}

main {
    let i32 x ← 1
    print body_only(x)
}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn generic_function_policy_float_component_rejected() {
    expect_sem008(
        r"fn make<T>(T x) → complex<T> {
    return complex<T> { re ← x, im ← x }
}

main {
    let trapping<f32> x ← 1.0
    let _ z ← make<trapping<f32>>(x)
    print z
}",
        DiagnosticId::ComplexComponentPolicyFloat,
    );
}

#[test]
fn generic_symbolic_float_unsigned_and_exponent_only_rejected() {
    expect_sem008(
        r"fn make<size S, size E, size M>(float[S, E, M] x) → complex<float[S, E, M]> {
    return complex<float[S, E, M]> { re ← x, im ← x }
}

main {
    let float[0, 4, 3] x ← 1.0
    let _ z ← make<size 0, size 4, size 3>(x)
    print z
}",
        DiagnosticId::ComplexComponentUnsignedFloat,
    );

    expect_sem008(
        r"fn make<size S, size E, size M>(float[S, E, M] x) → complex<float[S, E, M]> {
    return complex<float[S, E, M]> { re ← x, im ← x }
}

main {
    let float[1, 8, 0] x ← 1.0
    let _ z ← make<size 1, size 8, size 0>(x)
    print z
}",
        DiagnosticId::ComplexComponentExponentOnlyFloat,
    );
}

#[test]
fn generic_alias_and_struct_invalid_complex_component_rejected() {
    expect_sem008(
        r"type Pair<T> = complex<T>

fn take(Pair<i32> z) → i32 {
    return z.re
}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );

    expect_sem008(
        r"class Box<T> {
    let complex<T> z
}

fn take(Box<i32> b) → i32 {
    return b.z.re
}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn generic_complex_valid_specializations_accepted() {
    expect_ok(
        r"fn make<T>(T x) → complex<T> {
    return complex<T> { re ← x, im ← x }
}

fn make_param<size S, size E, size M>(float[S, E, M] x) → complex<float[S, E, M]> {
    return complex<float[S, E, M]> { re ← x, im ← x }
}

type Pair<T> = complex<T>

class Box<T> {
    let complex<T> z
}

main {
    let f32 a ← 1.5
    let cf32 z1 ← make(a)
    let float[1, 4, 3] b ← 1.5
    let complex<float[1, 4, 3]> z2 ← make_param<size 1, size 4, size 3>(b)
    let Pair<f32> z3 ← cf32 { re ← 1.0, im ← 2.0 }
    let Box<f64> bx ← Box<f64> { z = cf64 { re ← 1.0, im ← 2.0 } }
    print z1
    print z2
    print z3
    print bx.z
}",
    );
}

#[test]
fn generic_symbolic_decimal_invalid_bounds_rejected_after_substitution() {
    expect_sem008(
        r"fn make<size W, size S>() → decimal[W, S] {
    let decimal[W, S] x ← 0.0
    return x
}

main {
    let _ bad ← make<size 8, size 3>()
    print bad
}",
        DiagnosticId::ParamDecimalInvalidFormat,
    );

    expect_sem008(
        r"fn body_only<size W, size S>() → i64 {
    let decimal[W, S] x ← 0.0
    print x
    return 0
}

main {
    let _ n ← body_only<size 8, size 3>()
    print n
}",
        DiagnosticId::ParamDecimalInvalidFormat,
    );

    expect_sem008(
        r"type Money<size W, size S> = decimal[W, S]

fn take(Money<size 8, size 3> x) → Money<size 8, size 3> {
    return x
}",
        DiagnosticId::ParamDecimalInvalidFormat,
    );
}

#[test]
fn real_complex_arithmetic_and_refusals() {
    expect_ok(
        r"main {
    let cf32 a ← cf32 { re ← 4.0, im ← 4.0 }
    let f32 x ← 4.0
    let cf32 p ← 2.0 * a
    let cf32 q ← a - 1.0
    print x + a
    print a + x
    print x - a
    print a - x
    print x * a
    print a * x
    print x / a
    print a / x
    print x ÷ a
    print a ÷ x
    print p
    print q
}",
    );
    let result = compile_en(
        r"main {
    let cf32 a ← cf32 { re ← 4.0, im ← 4.0 }
    let f64 x ← 4.0
    let f32 y ← 4.0
    let cf64 b ← cf64 { re ← 4.0, im ← 4.0 }
    print x + a
    print a * x
    print y + b
    print a ≡ y
}",
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ComplexOperandMismatch))
            .count(),
        4,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn recursive_reapplication_validates_nested_complex_component() {
    expect_sem008(
        r"class Carrier<T, size N> {
    let Carrier<tensor<f32, [N]>, N> next optional
    let complex<T> value
}

fn take<size N>(Carrier<f32, N> carrier) → void {}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn recursive_reapplication_accepts_valid_complex_component() {
    expect_ok(
        r"class Carrier<T, size N> {
    let Carrier<tensor<f32, [N]>, N> next optional
    let complex<f32> value
}

fn take<size N>(Carrier<f32, N> carrier) → void {}",
    );
}

#[test]
fn growing_recursive_reapplication_terminates_and_validates_sibling() {
    expect_sem008(
        r"class Carrier<T> {
    let Carrier<list<T>> next optional
    let complex<T> value
}

fn take(Carrier<f32> carrier) → void {}",
        DiagnosticId::ComplexComponentNotBinaryFloat,
    );
}

#[test]
fn duplicating_recursive_reapplication_refuses_unvalidated_fields() {
    expect_sem008(
        r"class Carrier<T> {
    let Carrier<tuple<T, T>> next optional
}

fn take(Carrier<f32> carrier) → void {}",
        DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded,
    );
}

#[test]
fn growing_recursive_reapplication_refuses_unvalidated_fields() {
    expect_sem008(
        r"class Carrier<T> {
    let Carrier<list<T>> next optional
    let Carrier<list<T>> other optional
    let complex<f32> value
}

fn take(Carrier<f32> carrier) → void {}",
        DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded,
    );
}

// Distinct nominal applications must not consume one another's recursion budget.
fn finite_application_chain(component: &str, count: usize) -> String {
    let mut source = String::new();
    for i in 0..count {
        source.push_str(&format!("class Link{i}<T> {{\n"));
        if i + 1 < count {
            source.push_str(&format!("    let Link{}<list<T>> next optional\n", i + 1));
        } else {
            source.push_str(&format!("    let complex<{component}> value\n"));
        }
        source.push_str("}\n");
    }
    source.push_str("fn take(Link0<f32> carrier) → void {}\n");
    source
}

#[test]
fn recursive_reapplication_finite_chain_validates_last_field() {
    for count in [63, 70] {
        expect_sem008(
            &finite_application_chain("T", count),
            DiagnosticId::ComplexComponentNotBinaryFloat,
        );
    }
}

#[test]
fn recursive_reapplication_finite_chain_accepts_valid_last_field() {
    for count in [63, 70] {
        expect_ok(&finite_application_chain("f32", count));
    }
}
