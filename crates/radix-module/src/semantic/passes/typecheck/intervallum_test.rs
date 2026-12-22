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
  varia signatus k ← 2
  sit _ fines ← 0‥10 per k
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn range_step_binding_literal_mismatch_rejects() {
    // A literal step must match the declared `S` either way; it is a type
    // error, never a silent conversion.
    let source = r"incipit {
  sit intervallum<signatus, 2> evens ← 0‥10 per 3
}";
    rejects_with_id(&compile(source), DiagnosticId::InitializerAnnotationMismatch);
}

#[test]
fn range_step_binding_missing_step_rejects() {
    // A step-less value is `intervallum<T, 1>`: declaring step 2 mismatches.
    let source = r"incipit {
  sit intervallum<signatus, 2> evens ← 0‥10
}";
    rejects_with_id(&compile(source), DiagnosticId::InitializerAnnotationMismatch);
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

#[ignore = "slow: spawns cargo check of generated Rust; run with --ignored"]
#[test]
fn range_materialize_half_open_codegen() {
    let source = r"incipit {
  sit lista<signatus> xs ← 0‥10 ↦ lista<signatus>
}";
    let result = compile(source);
    accepts(&result);
    let code = rust_code(result);
    assert!(code.contains("faber::Intervallum::exclusive(0, 10).ad_lista()"));
    crate::backend_smoke::assert_hir_emitted_smoke(crate::Target::HirRust, &code, "intervallum-materialize-lista");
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

#[test]
fn interval_conversion_retirement_rejects_range_and_stored_targets() {
    for source in [
        r"incipit { sit _ clamped ← 15 ↦ 0‥10 }",
        r"incipit { sit _ clamped ← 15 ↦ 0…10 }",
        r"incipit { sit signatus clamped ← 15 ↦ 0 ‥ 10 }",
        r"incipit { sit signatus clamped ← 15 ↦ 0 … 10 }",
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
  sit intervallum<signatus> fines ← 0‥10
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
  sit signatus x ← (0…10 per 2).clamp(15)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn range_instant_length_rejects() {
    let source = r"functio probe(intervallum<instans> fines) → signatus {
  redde fines.longitudo()
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalLongitudoBound);
}

#[test]
fn range_sized_integer_length_rejects_until_runtime_helpers_exist() {
    let source = r"functio probe(intervallum<u8> fines) → signatus {
  redde fines.longitudo()
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalLongitudoBound);
}

#[test]
fn range_step_zero_rejects_not_positive() {
    let source = r"functio probe(intervallum<signatus, 0> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::RangeStepNotPositive);
}

#[test]
fn range_step_name_rejects_must_be_constant() {
    let source = r"functio probe(intervallum<signatus, n> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalStepMustBeConstant);
}

#[test]
fn range_step_instant_bound_rejects_not_integer() {
    let source = r"functio probe(intervallum<instans, 2> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalStepBoundNotInteger);
}

#[test]
fn range_step_arity_still_rejects_three_args() {
    let source = r"functio probe(intervallum<signatus, 2, 3> fines) → vacuum { }";
    rejects_with_id(&compile(source), DiagnosticId::IntervalArity);
}

#[test]
fn range_stepped_receiver_clamp_rejects() {
    let source = r"incipit {
  sit intervallum<signatus, 2> evens ← 0‥10 per 2
  sit _ clamped ← evens.clamp(3)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn stepped_range_intersection_rejects() {
    let source = r"incipit {
  sit intervallum<signatus, 2> evens ← 0‥10 per 2
  sit _ hit ← evens.inter(evens)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}

#[test]
fn range_stepped_receiver_union_rejects() {
    let source = r"incipit {
  sit intervallum<signatus, 2> evens ← 0‥10 per 2
  sit _ merged ← evens.union(evens)
}";
    rejects_with_id(&compile(source), DiagnosticId::IntervalValueStepUnsupported);
}
