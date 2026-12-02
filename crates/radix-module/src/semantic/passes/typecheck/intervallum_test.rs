//! Typecheck and Rust-codegen probes for `intervallum<T>`.

use crate::diagnostics::DiagnosticId;
use crate::{Compiler, Config, Target};

fn compile(source: &str) -> crate::CompileResult {
    Compiler::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    )
    .compile_str("test.fab", source)
}

fn rust_code(result: crate::CompileResult) -> String {
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };
    output.code
}

fn accepts(result: &crate::CompileResult) {
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_id(result: &crate::CompileResult, id: DiagnosticId) {
    assert!(!result.success(), "expected failure, got: {:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn range_runtime_step_in_a_binding_rejects() {
    // A step known only at run time stays inline-only: it is refused, never
    // silently dropped to step 1.
    let source = r"incipit {
  varia numerus k ← 2
  sit _ fines ← 0‥10 per k
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn range_step_binding_literal_mismatch_rejects() {
    // A literal step must match the declared `S` either way; it is a type
    // error, never a silent conversion.
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10 per 3
}";
    rejects_with_id(&compile(source), DiagnosticId::InitializerAnnotationMismatch);
}

#[test]
fn range_step_binding_missing_step_rejects() {
    // A step-less value is `intervallum<T, 1>`: declaring step 2 mismatches.
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10
}";
    rejects_with_id(&compile(source), DiagnosticId::InitializerAnnotationMismatch);
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_step_binding_emits_the_stride() {
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10 per 2
  sit intervallum<numerus> fines ← 0‥10
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(
        code.contains("faber::Intervallum::exclusive_per(0, 10, 2)"),
        "stepped binding should carry its stride: {code}"
    );
    assert!(
        code.contains("faber::Intervallum::exclusive(0, 10)"),
        "a step-less binding keeps the step-one constructor: {code}"
    );
}

#[test]
fn text_within_range_rejects() {
    let source = r#"incipit { si "a" ∈ 0‥3 { nota "bad" } }"#;
    rejects_with_id(&compile(source), DiagnosticId::RangeOperandMustBeNumeric);
}

#[test]
fn membership_scalar_rhs_is_not_a_range() {
    // A scalar right operand uses collection admission rather than the
    // range-bound validation selected for an interval right operand.
    let source = r#"incipit { si 1 ∈ 2 { nota "bad" } }"#;
    rejects_with_id(&compile(source), DiagnosticId::MembershipRequiresCollection);
}

#[test]
fn range_unknown_type_rejects() {
    let source = r"incipit {
  sit intervallum<textus> fines ← 0‥10
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalBound);
}

#[test]
fn range_float_rejects() {
    let source = r"incipit {
  sit intervallum<fractus> fines ← 0‥10
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalBound);
}

#[test]
fn range_sized_float_rejects() {
    let source = r"incipit {
  sit intervallum<f32> fines ← 0‥10
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalBound);
}

#[cfg(feature = "hir-rust")]
#[test]
fn within_half_open_codegen_honors_exclusive_end() {
    let source = r#"incipit { si 5 ∈ 0‥10 { nota "ok" } }"#;
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::exclusive"));
    assert!(code.contains(".continet(&"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn within_inclusive_codegen_honors_inclusive_end() {
    let source = r#"incipit { si 10 ∈ 0…10 { nota "ok" } }"#;
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::inclusive"));
    assert!(code.contains(".continet(&"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_literal_codegen_emits_carrier() {
    let source = r"incipit {
  sit _ fines ← 0‥10
  nota fines
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("faber::Intervallum::exclusive"));
    assert!(!code.contains("Valor::from((0, 10))"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_value_clamp_half_open_codegen() {
    let source = r"incipit {
  sit _ clamped ← (0‥10).clamp(15)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::exclusive(0, 10).coercere(15)"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_value_clamp_inclusive_codegen() {
    let source = r"incipit {
  sit _ clamped ← (0…10).clamp(15)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::inclusive(0, 10).coercere(15)"));
}

#[ignore = "slow: spawns cargo check of generated Rust; run with --ignored"]
#[test]
fn range_materialize_half_open_codegen() {
    let source = r"incipit {
  sit lista<numerus> xs ← 0‥10 ↦ lista<numerus>
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("faber::Intervallum::exclusive(0, 10).ad_lista()"));
    crate::backend_smoke::assert_hir_emitted_smoke(crate::Target::HirRust, &code, "intervallum-materialize-lista");
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_materialize_inclusive_codegen() {
    let source = r"incipit {
  sit lista<numerus> xs ← 0…10 ↦ lista<numerus>
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("faber::Intervallum::inclusive(0, 10).ad_lista()"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_materialize_tensor_half_open_codegen() {
    let source = r"incipit {
  sit tensor<numerus, [10]> grid ← 0‥10 ↦ tensor<numerus, [10]>
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::exclusive(0, 10).ad_tensor()"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_materialize_tensor_inclusive_codegen() {
    let source = r"incipit {
  sit tensor<numerus, [4]> grid ← 0…3 ↦ tensor<numerus, [4]>
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("Intervallum::inclusive(0, 3).ad_tensor()"));
}

#[test]
fn range_materialize_tensor_element_mismatch_rejects() {
    let source = r"incipit {
  sit tensor<fractus, [10]> grid ← 0‥10 ↦ tensor<fractus, [10]>
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalMaterializeTensorElementMismatch);
}

#[test]
fn range_sized_integer_materialize_rejects_until_runtime_helpers_exist() {
    let source = r"incipit {
  sit u8 lo ← 1 ∷ u8
  sit u8 hi ← 4 ∷ u8
  sit intervallum<u8> fines ← lo‥hi
  sit lista<u8> xs ← fines ↦ lista<u8>
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalHelperBoundUnsupported);
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_range_clamp_codegen_inherits_target_inclusivity() {
    let source = r"incipit {
  sit intervallum<numerus> wide ← 0‥100
  sit intervallum<numerus> narrow ← wide.clamp(10…50)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains(".coercere_intervallum(&"));
    assert!(code.contains("Intervallum::inclusive(10, 50)"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_contains_method_codegen() {
    let source = r"incipit {
  sit intervallum<numerus> fines ← 0‥10
  sit _ ok ← fines.continet(5)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("fines.continet(&5)"));
}

#[test]
fn interval_conversion_retirement_rejects_range_and_stored_targets() {
    for source in [
        r"incipit { sit _ clamped ← 15 ↦ 0‥10 }",
        r"incipit { sit _ clamped ← 15 ↦ 0…10 }",
        r"incipit { sit numerus clamped ← 15 ↦ 0 ‥ 10 }",
        r"incipit { sit numerus clamped ← 15 ↦ 0 … 10 }",
        r"incipit { sit _ clamped ← 15 ↦ -5‥5 }",
        r"incipit { sit _ clamped ← 15 ↦ -5…5 }",
    ] {
        let result = compile(source);
        assert!(!result.success(), "expected rejection for {source}");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diag| diag.is_error() && diag.diagnostic_id == Some(DiagnosticId::ExpectedTypeName)),
            "diagnostics for {source:?}: {:?}",
            result.diagnostics
        );
    }
    let stored = r"incipit {
  sit intervallum<numerus> fines ← 0‥10
  sit _ clamped ← 15 ↦ fines
}";
    rejects_with_id(&compile(stored), DiagnosticId::UnknownType);
}

#[test]
fn range_sized_integer_clamp_rejects_until_runtime_helpers_exist() {
    let source = r"incipit {
  sit u8 x ← 7 ∷ u8
  sit u8 lo ← 1 ∷ u8
  sit u8 hi ← 4 ∷ u8
  sit intervallum<u8> fines ← lo‥hi
  sit u8 clamped ← fines.clamp(x)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalHelperBoundUnsupported);
}

#[test]
fn range_sized_integer_range_clamp_rejects_until_runtime_helpers_exist() {
    let source = r"incipit {
  sit u8 zero ← 0 ∷ u8
  sit u8 one ← 1 ∷ u8
  sit u8 four ← 4 ∷ u8
  sit u8 ten ← 10 ∷ u8
  sit intervallum<u8> wide ← zero‥ten
  sit intervallum<u8> narrow ← one‥four
  sit intervallum<u8> clipped ← wide.clamp(narrow)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalHelperBoundUnsupported);
}

#[test]
fn range_clamp_stepped_receiver_literal_rejects() {
    let source = r"incipit {
  sit numerus x ← (0…10 per 2).clamp(15)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_intersection_overlapping_codegen() {
    let source = r"incipit {
  sit intervallum<numerus> left ← 0‥10
  sit intervallum<numerus> right ← 5‥15
  sit _ hit ← left.inter(right)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains(".inter("));
}

/// The method `inter` (en `intersect`) is untouched by the retirement of the
/// membership words: the Latin spelling checks, and the English reader knows
/// only `intersect` (`inter` is not an en intervallum method).
#[cfg(feature = "hir-rust")]
#[test]
fn range_intersection_method_spellings_survive_the_membership_retirement() {
    let latin = r"incipit {
  sit intervallum<numerus> left ← 0‥10
  sit intervallum<numerus> right ← 5‥15
  sit _ hit ← left.inter(right)
}";
    accepts(&compile(latin));
    let en = |method: &str| {
        format!(
            "+++\nlocale = \"en\"\n+++\nmain {{\n    let range<int> a ← 0‥10\n    let range<int> b ← 5‥15\n    let _ x ← a.{method}(b)\n    print x\n}}\n"
        )
    };
    accepts(&compile(&en("intersect")));
    rejects_with_id(&compile(&en("inter")), DiagnosticId::UnknownMethod);
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_union_adjacent_codegen() {
    let source = r"incipit {
  sit intervallum<numerus> left ← 0‥5
  sit intervallum<numerus> right ← 5‥10
  sit _ merged ← left.union(right)
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains(".union("));
}

#[cfg(feature = "hir-rust")]
#[test]
fn range_length_codegen() {
    let source = r"incipit {
  sit intervallum<numerus> fines ← 0‥10
  sit _ span ← fines.longitudo()
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains(".longitudo()"));
}

#[test]
fn range_instant_length_rejects() {
    let source = r"functio probe(intervallum<instans> fines) → numerus {
  redde fines.longitudo()
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalLongitudoBound);
}

#[test]
fn range_sized_integer_length_rejects_until_runtime_helpers_exist() {
    let source = r"functio probe(intervallum<u8> fines) → numerus {
  redde fines.longitudo()
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalLongitudoBound);
}

#[test]
fn range_step_zero_rejects_not_positive() {
    let source = r"functio probe(intervallum<numerus, 0> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::RangeStepNotPositive);
}

#[test]
fn range_step_name_rejects_must_be_constant() {
    let source = r"functio probe(intervallum<numerus, n> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalStepMustBeConstant);
}

#[test]
fn range_step_instant_bound_rejects_not_integer() {
    let source = r"functio probe(intervallum<instans, 2> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalStepBoundNotInteger);
}

#[test]
fn range_step_arity_still_rejects_three_args() {
    let source = r"functio probe(intervallum<numerus, 2, 3> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalArity);
}

#[test]
fn range_stepped_receiver_clamp_rejects() {
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10 per 2
  sit _ clamped ← evens.clamp(3)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn stepped_range_intersection_rejects() {
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10 per 2
  sit _ hit ← evens.inter(evens)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn range_stepped_receiver_union_rejects() {
    let source = r"incipit {
  sit intervallum<numerus, 2> evens ← 0‥10 per 2
  sit _ merged ← evens.union(evens)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}
